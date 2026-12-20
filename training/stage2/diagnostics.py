"""Bounded frozen validation interventions. Normal training never calls contrast()."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace

import torch

from hicod.dit import predict_joint
from training.objective import joint_loss
from training.stage1.active import timestamp
from training.stage2.active import prepare, read_draw


def _distribution(x):
    x = x.detach().float().reshape(-1)
    quantiles = torch.quantile(x.abs(), x.new_tensor([0, 0.25, 0.5, 0.9, 0.99, 1]))
    return {
        "count": x.numel(),
        "abs_quantiles": quantiles.tolist(),
        "zero_fraction": (x == 0).float().mean().item(),
        "positive_fraction": (x > 0).float().mean().item(),
        "mean": x.mean().item(),
    }


@torch.no_grad()
def describe(aux):
    result = {
        "blocks": aux.blocks,
        "ids": aux.layout.ids,
        "kinds": aux.layout.kinds,
        "u": _distribution(aux.u[aux.valid]),
        "bias": _distribution(aux.bias[aux.valid]),
        "mass": aux.mass,
    }
    result["by_group"] = {}
    for kind in ("observed", "generated", "memory"):
        selected = torch.tensor([value == kind for value in aux.layout.kinds], device=aux.valid.device)
        valid = aux.valid & selected
        result["by_group"][kind] = {
            "u": _distribution(aux.u[valid]) if valid.any() else {"count": 0},
            "bias": _distribution(aux.bias[valid]) if valid.any() else {"count": 0},
        }
    return result


def _agreement(estimate, truth, eps=1e-12):
    """Use average ranks for ties. Do not score zeros as correct directions."""
    x, y = estimate.flatten().double(), truth.flatten().double()
    usable = (x.abs() > eps) & (y.abs() > eps)

    def ranks(a):
        _, inv, counts = a.unique(sorted=True, return_inverse=True, return_counts=True)
        return (counts.cumsum(0) - 0.5 * (counts.double() + 1))[inv]

    score = None
    if usable.sum() > 1:
        a, b = ranks(x[usable]), ranks(y[usable])
        if a.max() > a.min() and b.max() > b.min():
            score = torch.corrcoef(torch.stack((a, b)))[0, 1].item()
    return {
        "count": x.numel(),
        "near_zero": int((~usable).sum()),
        "usable": int(usable.sum()),
        "sign_match": (x[usable].sign() == y[usable].sign()).float().mean().item() if usable.any() else None,
        "spearman": score,
    }


def _shuffle(window):
    """Rotate complete frames among positions having the same compression and geometry."""
    memory = window.memory
    by_shape = defaultdict(list)
    for (a, b), kernel in zip(memory.frame_token_ranges.values(), memory.kernel_sizes, strict=True):
        by_shape[(kernel, b - a)].append((window.active_count + a, window.active_count + b))
    tokens = window.tokens.clone()
    moved = 0
    for spans in by_shape.values():
        if len(spans) < 2:
            continue
        for (a, b), (c, d) in zip(spans, spans[1:] + spans[:1], strict=True):
            tokens[:, a:b] = window.tokens[:, c:d]
            moved += 1
    return replace(window, tokens=tokens), moved


def _full(model, example, sample, cfg):
    full = dict(cfg, memory="full")
    draw = read_draw(sample, full, example.plan, example.plan.seed, validation=True)
    reference = prepare(model, draw, full, None, profile=True)
    window = reference.window
    # VAE chunk boundaries can round BF16 differently. Preserve all shared input tokens.
    source = example.window
    tokens = window.tokens.clone()
    n = window.active_count
    tokens[:, :n] = source.tokens[:, :n]
    for frame_id, (start, stop) in source.memory.frame_token_ranges.items():
        a, b = window.memory.frame_token_ranges[frame_id]
        tokens[:, n + a : n + b] = source.tokens[:, n + start : n + stop]
    return replace(window, tokens=tokens), reference.info


@torch.no_grad()
def contrast(model, example, velocity, aux, sample, cfg):
    """Change one factor per call on the same held-out noisy input. Never update model parameters."""
    settings = cfg["validation"]
    mode = settings["contrast"]
    window, plan = example.window, example.plan
    result = {"mode": mode}
    if not window.memory or not window.memory.token_count:
        return dict(result, skipped="no_memory")
    if mode not in ("shuffle", "full") and (aux is None or not aux.valid.any()):
        return dict(result, skipped="utility_disabled_or_empty")
    start = timestamp(model.device, True)

    def predict(**kwargs):
        return predict_joint(
            model,
            window,
            example.context,
            example.context_mask,
            prompt_sigma=cfg["hierarchical"]["prompt_sigma"],
            **kwargs,
        )

    def fm(pred):
        return joint_loss(window, pred, example.target)

    if mode == "shuffle":
        window, result["swapped_frames"] = _shuffle(window)
        if not result["swapped_frames"]:
            return dict(result, skipped="no_equal_kernel_donor")
        alt = predict()
    elif mode == "full":
        if cfg["memory"] != "sparse":
            return dict(result, skipped="already_full")
        window, result["full_input"] = _full(model, example, sample, cfg)
        alt = predict()
    elif mode == "zero":
        alt = predict(utility_override=torch.zeros_like(aux.bias))
    elif mode == "summary":
        result["replacement"] = "earliest_permitted_or_zero_if_single"
        alt, alternative = predict(utility_summary="earliest", return_aux=True)
        result["summary_u_delta"] = _distribution((alternative.u - aux.u)[aux.valid])
    elif mode in ("new_observed", "new_generated"):
        new = {i for i, is_new in zip(plan.ids, plan.new, strict=True) if is_new}
        existing = torch.zeros(window.active_count, dtype=torch.bool, device=model.device)
        for frame, (a, b) in window.active_ranges.items():
            if frame not in new:
                existing[a:b] = True
        groups = torch.tensor(
            [i in new and kind == mode[4:] for i, kind in zip(aux.layout.ids, aux.layout.kinds, strict=True)],
            device=model.device,
        )
        selected = aux.valid & existing[:, None] & groups
        if not selected.any():
            return dict(result, skipped="no_existing_to_new_split_groups")
        alt = predict(utility_override=aux.bias + settings["delta"] * selected)
        generated = existing & window.generation_mask[0, : window.active_count]

        def existing_fm(pred):
            return (pred[:, generated].float() - example.target[:, generated].float()).square().mean().item()

        result.update(
            delta=settings["delta"],
            affected_pairs=int(selected.sum()),
            existing_fm=existing_fm(velocity),
            existing_control_fm=existing_fm(alt),
        )
    elif mode in ("gradient", "perturb"):
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError("Explicit g diagnostics require a frozen validation model")
        with torch.enable_grad():
            # Measure g at the same Revision bias used by normal validation.
            leaf = aux.bias.detach().clone().requires_grad_(True)
            prediction, measured = predict(utility_override=leaf, return_aux=True)
            (g,) = torch.autograd.grad(fm(prediction), leaf)
            alt = prediction.detach()
        # Later selected blocks see different inputs when earlier biases shift.
        # The explicit target is diagnostic-only and is measured at Revision bias.
        valid = measured.valid
        u, truth = aux.u.detach()[valid], -cfg["utility"]["target_scale"] * g[valid]
        first = valid.nonzero()[0]
        block, _, query = first[:3].tolist()
        row = (block, 0, query)
        result.update(
            g=_distribution(g[valid]),
            row_sum_abs_max=g.sum(-1).abs().max().item(),
            utility_target_mse=(u - truth).square().mean().item(),
            zero_target_mse=truth.square().mean().item(),
            agreement=_agreement(u, truth),
            trace={
                "block": aux.blocks[block],
                "query": query,
                "owner": plan.ids[int(aux.layout.owner[query])],
                "valid": valid[row].tolist(),
                "g": g[row].tolist(),
                "u": aux.u[row].tolist(),
                "b": aux.bias[row].tolist(),
            },
        )
        if mode == "perturb":
            # Probe the strongest local signals, with both signs, no extra train-time graphs.
            n = min(settings["probes"], int(valid.sum()))
            indices = g.abs().masked_fill(~valid, -1).flatten().topk(n).indices
            probes = []
            # SDPA can choose a different kernel for a differentiable mask.
            # Probe around the actual Revision bias on the same no-grad backend.
            baseline = fm(predict(utility_override=aux.bias)).item()
            result["revision_forward_fm"] = baseline
            result["revision_kernel_delta"] = baseline - fm(alt).item()
            for idx in indices.tolist():
                for delta in (settings["delta"], -settings["delta"]):
                    bias = aux.bias.clone()
                    bias.view(-1)[idx] += delta
                    actual = fm(predict(utility_override=bias)).item()
                    probes.append(
                        {
                            "index": idx,
                            "delta": delta,
                            "predicted_drop": -delta * g.flatten()[idx].item(),
                            "actual_drop": baseline - actual,
                        }
                    )
            result.update(
                probes=probes,
                directional=_agreement(
                    torch.tensor([p["predicted_drop"] for p in probes]),
                    torch.tensor([p["actual_drop"] for p in probes]),
                ),
            )
    else:
        raise ValueError("Unknown utility diagnostic")
    result.update(
        control_fm=fm(alt).item(),
        control_minus_normal_fm=(fm(alt) - fm(velocity)).item(),
        velocity_delta_mse=joint_loss(window, alt, velocity).item(),
        memory_tokens=window.memory.token_count,
        elapsed_s=timestamp(model.device, True) - start,
    )
    return result
