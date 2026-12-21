"""One fixed supervised prediction for every held-out original."""

from __future__ import annotations

import hashlib
import json
import random
from collections import Counter
from statistics import fmean

import torch
from safetensors import safe_open

from hicod.dit import predict_joint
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
    """Replay one fixed validation or dry-run draw with the shared V2 clock."""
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
            "compression",
            "sampling",
            "fusion",
            "training",
        )
    }
    policy["version"] = 4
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
    moving = tuple(getattr(plan, "moving", ()) or (True,) * count)
    for name, wanted in (("moving", True), ("paused", False)):
        values = [loss for loss, is_moving in zip(per_frame, moving, strict=True) if is_moving == wanted]
        stats[name + "_frames"] = len(values)
        stats[name + "_fm"] = fmean(values) if values else None
    return stats


def _active_mask(example: Example, cfg: dict) -> torch.Tensor | None:
    nonzero = torch.tensor([sigma > 0 for sigma in example.plan.sigmas], dtype=torch.bool, device=example.target.device)
    if cfg["training"]["waiting_loss"] == "include":
        return None if bool(nonzero.all()) else nonzero
    moving = tuple(getattr(example.plan, "moving", ()) or (True,) * len(example.plan.ids))
    return nonzero & torch.tensor(moving, dtype=torch.bool, device=example.target.device)


def _prediction(model, example: Example, cfg: dict, *, profile: bool, disable_memory: bool = False):
    """Run the single V2 FM objective, optionally disabling Memory for validation."""
    window, info = example.window, example.info
    has_memory = bool(window.memory and window.memory.token_count)
    fusion_stats: dict = {}
    start = timestamp(model.device, profile)
    velocity = predict_joint(
        model,
        window,
        example.context,
        example.context_mask,
        prompt_sigma=cfg["hierarchical"]["prompt_sigma"],
        disable_memory=disable_memory,
        fusion_stats=fusion_stats if profile and has_memory and not disable_memory else None,
        profile=profile,
    )
    predicted = timestamp(model.device, profile)
    fm = joint_loss(window, velocity, example.target, active_mask=_active_mask(example, cfg))
    info["losses"] = {
        "loss_fm": fm.detach().item(),
        "loss_train": fm.detach().item(),
    }
    if profile:
        serial_stats: dict[int, dict[str, float]] = {int(block): {} for block in fusion_stats}
        tensor_entries = [
            (int(block), name, value.detach().float().reshape(()))
            for block, values in fusion_stats.items()
            for name, value in values.items()
            if isinstance(value, torch.Tensor)
        ]
        tensor_values = torch.stack([value for _, _, value in tensor_entries]).cpu().tolist() if tensor_entries else []
        for (block, name, _), value in zip(tensor_entries, tensor_values, strict=True):
            serial_stats[block][name] = value
        for block, values in fusion_stats.items():
            for name, value in values.items():
                if not isinstance(value, torch.Tensor):
                    serial_stats[int(block)][name] = float(value)
        info["fusion"] = {
            "enabled": has_memory and not disable_memory,
            "blocks": serial_stats,
        }
        if serial_stats:
            info["fusion_signals"] = {
                key: _mean([stats[key] for stats in serial_stats.values() if key in stats])
                for key in ("gate_mean", "active_rms", "memory_rms", "memory_active_ratio")
            }
        info.update(forward_s=predicted - start, **_metrics(example, velocity))
    return fm, velocity


def predict_loss(model, example: Example, cfg: dict, *, profile: bool):
    return _prediction(model, example, cfg, profile=profile)


def peak(device: torch.device) -> dict:
    if device.type != "cuda":
        return {"allocated_gib": 0, "reserved_gib": 0}
    return {
        "allocated_gib": torch.cuda.max_memory_allocated(device) / 2**30,
        "reserved_gib": torch.cuda.max_memory_reserved(device) / 2**30,
    }


def _mean(values: list[float]) -> float | None:
    return fmean(values) if values else None


@torch.no_grad()
def evaluate(model, held_out, cfg, *, diagnose=False) -> dict:
    """Evaluate fixed FM draws and measure identical-input Memory ON/OFF deltas."""
    mode, python_rng = model.training, random.getstate()
    rows: list[dict] = []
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
                total, velocity = _prediction(model, ex, cfg, profile=True)
                if not torch.isfinite(total):
                    raise FloatingPointError("Non-finite Stage 2 validation loss")
                ex.info.update(peak(model.device))
                has_memory = bool(ex.window.memory and ex.window.memory.token_count)
                if has_memory and (diagnose or cfg["validation"]["memory_ablation"]):
                    if devices:
                        torch.cuda.reset_peak_memory_stats(model.device)
                    on_losses = dict(ex.info["losses"])
                    fm_off, velocity_off = _prediction(model, ex, cfg, profile=False, disable_memory=True)
                    ex.info["losses"] = on_losses
                    delta = velocity.detach().float() - velocity_off.detach().float()
                    ex.info["memory_ablation"] = {
                        "fm_on": total.item(),
                        "fm_off": fm_off.item(),
                        "fm_delta": total.item() - fm_off.item(),
                        "velocity_delta_rms": delta.square().mean().sqrt().item(),
                        "velocity_delta_relative": (
                            delta.square().mean().sqrt()
                            / velocity_off.detach().float().square().mean().sqrt().clamp_min(1e-12)
                        ).item(),
                        **peak(model.device),
                    }
                rows.append(ex.info)
                del draw, ex, velocity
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
            "frames": sum(row.get(name + "_frames", 0) for row in rows),
            "fm": _mean([row[name + "_fm"] for row in rows if row.get(name + "_fm") is not None]),
        }
        for name in ("existing", "new", "moving", "paused")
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
    ablations = [row["memory_ablation"] for row in rows if "memory_ablation" in row]
    fusion_blocks = [stats for row in rows for stats in row.get("fusion", {}).get("blocks", {}).values()]
    fusion_summary = {
        key: _mean([float(stats[key]) for stats in fusion_blocks if key in stats])
        for key in ("gate_mean", "active_rms", "memory_rms", "memory_active_ratio")
    }
    for key, reduce in (("gate_min", min), ("gate_max", max)):
        fusion_summary[key] = reduce((float(stats[key]) for stats in fusion_blocks if key in stats), default=None)
    return {
        "loss": fmean(row["losses"]["loss_train"] for row in rows),
        "fm": fmean(row["losses"]["loss_fm"] for row in rows),
        "score": score,
        "score_weights": {"short": 1.0, "long": 0.0} if overfit else dict(SCORE_WEIGHTS),
        "by_source": by_source,
        "by_active": by_active,
        "by_noise": {key: {"frames": len(values), "fm": _mean(values)} for key, values in noise.items()},
        "memory_ablation": {
            "samples": len(ablations),
            "fm_on": _mean([row["fm_on"] for row in ablations]),
            "fm_off": _mean([row["fm_off"] for row in ablations]),
            "fm_delta": _mean([row["fm_delta"] for row in ablations]),
            "velocity_delta_rms": _mean([row["velocity_delta_rms"] for row in ablations]),
            "velocity_delta_relative": _mean([row["velocity_delta_relative"] for row in ablations]),
        },
        "fusion": {"blocks": len(fusion_blocks), **fusion_summary},
        "stride_counts": dict(Counter(row["stride"] for row in rows)),
        "samples": rows,
    }
