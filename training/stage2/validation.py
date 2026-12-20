"""One fixed supervised prediction for every held-out original."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter
from statistics import fmean

import torch
from safetensors import safe_open

from hicod.dit import predict_joint
from hicod.utility import UtilityAux
from models.ltx import project_path
from training.objective import joint_loss
from training.observation import STRIDE
from training.stage1.active import _frame_count, timestamp
from training.stage1.index import Sample
from training.stage2.active import Example, prepare, read_draw
from training.stage2.sampling import SamplerConfig, Stage2Plan, plan_sample

SCORE_WEIGHTS = {"short": 0.2, "long": 0.8}


def descriptor(sample: Sample) -> tuple[str, int, str]:
    sample.assert_unchanged()
    return (
        f"{sample.subset}/{sample.id}",
        1 + (_frame_count(sample) - 1) // STRIDE,
        "short" if sample.subset == "121f" else "long",
    )


def cases_for(sample: Sample, cfg: dict, *, validation: bool = False) -> list[Stage2Plan]:
    """Return exactly one deterministic draw, independent of the inference schedule."""
    key, total, source = descriptor(sample)
    epoch = -1 if validation else 0
    return [
        plan_sample(
            key,
            total,
            source,
            SamplerConfig.from_dict(cfg["sampling"]),
            seed=cfg["seed"],
            epoch=epoch,
        )
    ]


def validation_spec(cfg: dict, held_out: list[Sample], *, partial: bool = False) -> dict:
    """Bind the complete validation split and fixed draw policy to a checkpoint."""
    policy = {
        key: cfg[key]
        for key in (
            "seed",
            "precision",
            "spatial_mask",
            "hierarchical",
            "memory",
            "sampling",
            "utility",
        )
    }
    policy["version"] = 3
    policy["score"] = "short_mean" if cfg.get("overfit_manifest") else SCORE_WEIGHTS

    def digest(value) -> str:
        return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

    members: dict[str, str] = {
        f"{sample.subset}/{sample.id}": digest((sample.group, sample.source, sample.frames, sample.snapshot()))
        for sample in held_out
    }
    policy_digest = digest(policy)
    spec = {"policy": policy_digest, "members": members}
    if cfg["resume"]:
        with safe_open(project_path(cfg["resume"]), framework="pt") as stream:
            saved = json.loads((stream.metadata() or {}).get("hicod_validation", "{}"))
        saved_members = saved.get("members", {}) if isinstance(saved, dict) else {}
        if not isinstance(saved_members, dict):
            saved_members = {}
        same_members = members.items() <= saved_members.items() if partial else members == saved_members
        if policy_digest != (saved.get("policy") if isinstance(saved, dict) else None) or not same_members:
            raise ValueError("Different validation settings, split or source files from this Stage 2 adapter")
    return spec


def _metrics(example: Example, velocity: torch.Tensor) -> dict:
    mask = example.window.generation_mask[:, : velocity.size(1)]
    error = (velocity.detach().float() - example.target.float()).square().mean(-1)
    plan = example.plan
    count = len(plan.ids)
    flat_mask = mask.reshape(count, -1)
    per_frame = ((error * mask).reshape(count, -1).sum(1) / flat_mask.sum(1).clamp_min(1)).tolist()
    stats: dict = {
        "frame_fm": per_frame,
        "active_tokens": velocity.size(1),
        "span": plan.ids[-1] - plan.ids[0],
    }
    for name, wanted in (("new", True), ("existing", False)):
        values = [loss for loss, is_new in zip(per_frame, plan.new, strict=True) if is_new == wanted]
        stats[name + "_frames"] = len(values)
        stats[name + "_fm"] = fmean(values) if values else None
    return stats


def _prediction(model, example: Example, cfg: dict, *, profile: bool, utility_mode: str):
    """Run one DiT prediction. Normal validation does not calculate a Utility target."""
    window, info = example.window, example.info
    enabled = bool(cfg["utility"]["enabled"] and window.memory and window.memory.token_count)
    if enabled and utility_mode not in ("joint", "revision"):
        raise ValueError("Memory draws require joint training or revision validation")
    start = timestamp(model.device, profile)
    result = predict_joint(
        model,
        window,
        example.context,
        example.context_mask,
        prompt_sigma=cfg["hierarchical"]["prompt_sigma"],
        utility_mode=utility_mode,
        disable_utility=not enabled,
        return_aux=enabled,
        profile=profile,
    )
    velocity, aux = result if isinstance(result, tuple) else (result, None)
    if enabled and not isinstance(aux, UtilityAux):
        raise RuntimeError("Missing Stage 2 Utility outputs")
    predicted = timestamp(model.device, profile)
    fm = joint_loss(window, velocity, example.target)
    penalty = aux.weighted_u2 if utility_mode == "joint" and aux is not None else fm.new_zeros(())
    if aux is None or not aux.valid.any():
        surrogate_u2 = fm.new_zeros(())
    elif utility_mode == "joint":
        surrogate_u2 = aux.weighted_u2
    else:
        surrogate_u2 = float(cfg["utility"]["loss_weight"]) * aux.u[aux.valid].float().square().mean()
    total = fm + penalty
    count = int(aux.valid.sum()) if aux is not None else 0
    info["utility_mode"] = utility_mode if count else "off"
    info["losses"] = {
        "loss_fm": fm.detach().item(),
        "surrogate_weighted_u2": surrogate_u2.detach().item(),
        "loss_train": total.detach().item(),
        "valid_groups": count,
        "utility_target_mse": None,
    }
    if profile and count:
        from training.stage2.diagnostics import describe

        info["utility"] = describe(aux)
    if profile:
        info.update(forward_s=predicted - start, **_metrics(example, velocity))
    return total, velocity, aux


def predict_loss(model, example: Example, cfg: dict, *, profile: bool, utility_mode: str = "joint"):
    total, velocity, _ = _prediction(model, example, cfg, profile=profile, utility_mode=utility_mode)
    return total, velocity


def peak(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"allocated_gib": 0, "reserved_gib": 0}
    return {
        "allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
    }


class _Distribution:
    """Constant-memory aggregate for valid Utility predictions."""

    def __init__(self) -> None:
        self.count = 0
        self.total = 0.0
        self.square = 0.0
        self.zeros = 0
        self.positive = 0
        self.minimum = math.inf
        self.maximum = -math.inf

    def add(self, value: torch.Tensor) -> None:
        value = value.detach().float().reshape(-1)
        if not value.numel():
            return
        if not torch.isfinite(value).all():
            raise FloatingPointError("Non-finite validation Utility statistic")
        self.count += value.numel()
        self.total += value.sum().item()
        self.square += value.square().sum().item()
        self.zeros += int((value == 0).sum())
        self.positive += int((value > 0).sum())
        self.minimum = min(self.minimum, value.min().item())
        self.maximum = max(self.maximum, value.max().item())

    def result(self) -> dict:
        if not self.count:
            return {
                "count": 0,
                "mean": None,
                "rms": None,
                "min": None,
                "max": None,
                "zero_fraction": None,
                "positive_fraction": None,
            }
        return {
            "count": self.count,
            "mean": self.total / self.count,
            "rms": math.sqrt(self.square / self.count),
            "min": self.minimum,
            "max": self.maximum,
            "zero_fraction": self.zeros / self.count,
            "positive_fraction": self.positive / self.count,
        }


def _add_utility(accumulators: dict[str, dict[str, _Distribution]], aux: UtilityAux | None) -> None:
    if aux is None:
        return
    selections = [
        (
            "all",
            torch.ones(len(aux.layout.kinds), dtype=torch.bool, device=aux.valid.device),
        )
    ]
    selections.extend(
        (
            kind,
            torch.tensor([value == kind for value in aux.layout.kinds], device=aux.valid.device),
        )
        for kind in ("observed", "generated", "memory")
    )
    for name, selection in selections:
        valid = aux.valid & selection
        accumulators[name]["u"].add(aux.u[valid])
        accumulators[name]["bias"].add(aux.bias[valid])


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


@torch.no_grad()
def evaluate(model, held_out, cfg, *, diagnose=False) -> dict:
    """Evaluate every held-out original once with fixed revision-biased inputs."""
    mode, python_rng = model.training, random.getstate()
    rows: list[dict] = []
    utility = {
        kind: {quantity: _Distribution() for quantity in ("u", "bias")}
        for kind in ("all", "observed", "generated", "memory")
    }
    try:
        model.eval()
        devices = [model.device] if model.device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            random.seed(cfg["seed"])
            torch.random.default_generator.manual_seed(cfg["seed"])
            if devices:
                torch.cuda.manual_seed(cfg["seed"])
            for sample in held_out:
                plan = cases_for(sample, cfg, validation=True)[0]
                if devices:
                    torch.cuda.reset_peak_memory_stats(model.device)
                draw = read_draw(sample, cfg, plan, plan.seed, validation=True)
                ex = prepare(model, draw, cfg, None, profile=True)
                total, velocity, aux = _prediction(model, ex, cfg, profile=True, utility_mode="revision")
                if not torch.isfinite(total):
                    raise FloatingPointError("Non-finite Stage 2 validation loss")
                _add_utility(utility, aux)
                ex.info.update(peak(model.device))
                if diagnose:
                    if devices:
                        torch.cuda.reset_peak_memory_stats(model.device)
                    from training.stage2.diagnostics import contrast

                    ex.info["diagnostic"] = {
                        **contrast(model, ex, velocity, aux, sample, cfg),
                        **peak(model.device),
                    }
                rows.append(ex.info)
                del draw, ex, velocity, aux
    finally:
        model.train(mode)
        random.setstate(python_rng)
    if not rows:
        raise ValueError("No held-out cases")

    by_source = {}
    for source in ("short", "long"):
        selected = [row for row in rows if row["source"] == source]
        by_source[source] = {
            "samples": len(selected),
            "fm": _mean([row["losses"]["loss_fm"] for row in selected]),
        }
    short_fm, long_fm = by_source["short"]["fm"], by_source["long"]["fm"]
    overfit = bool(cfg.get("overfit_manifest"))
    if overfit and (short_fm is None or by_source["long"]["samples"]):
        raise ValueError("The overfit validation set must contain fixed Short originals only")
    score = short_fm if overfit else None
    if not overfit and short_fm is not None and long_fm is not None:
        score = SCORE_WEIGHTS["short"] * short_fm + SCORE_WEIGHTS["long"] * long_fm
    by_active = {
        name: {
            "frames": sum(row[name + "_frames"] for row in rows),
            "fm": _mean([row[name + "_fm"] for row in rows if row[name + "_fm"] is not None]),
        }
        for name in ("existing", "new")
    }
    noise: dict[str, list[float]] = {
        "[0,.25)": [],
        "[.25,.5)": [],
        "[.5,.75)": [],
        "[.75,1]": [],
    }
    for row in rows:
        for sigma, loss in zip(row["sigmas"], row["frame_fm"], strict=True):
            key = (
                "[0,.25)" if sigma < 0.25 else "[.25,.5)" if sigma < 0.5 else "[.5,.75)" if sigma < 0.75 else "[.75,1]"
            )
            noise[key].append(loss)
    return {
        "loss": fmean(row["losses"]["loss_train"] for row in rows),
        "fm": fmean(row["losses"]["loss_fm"] for row in rows),
        "score": score,
        "score_weights": {"short": 1.0, "long": 0.0} if overfit else dict(SCORE_WEIGHTS),
        "surrogate_weighted_u2": fmean(row["losses"]["surrogate_weighted_u2"] for row in rows),
        "utility_target_mse": None,
        "utility_target_mse_measured": False,
        "by_source": by_source,
        "by_active": by_active,
        "by_noise": {key: {"frames": len(values), "fm": _mean(values)} for key, values in noise.items()},
        "valid_utility_groups": utility["all"]["u"].count,
        "utility": {
            kind: {quantity: distribution.result() for quantity, distribution in values.items()}
            for kind, values in utility.items()
        },
        "stride_counts": dict(Counter(row["stride"] for row in rows)),
        "samples": rows,
    }
