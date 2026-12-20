"""Single-device Stage 2 training over immutable source groups."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import torch
from safetensors import safe_open

from hicod.utility import install_utilities
from models.lora import MixedVideoLoRA, read_adapter_lora
from models.ltx import LTXVideo, project_path, stage2_metadata
from training.stage1.active import _frame_count, inspect_contents, timestamp
from training.stage1.index import Sample, build_index
from training.stage1.runner import (
    _checkpoint_due,
    _claim,
    _publish_checkpoint_alias,
    _record,
    _subset,
    prefetch,
)
from training.stage2.active import prepare, read_draw
from training.stage2.config import checked_config
from training.stage2.long_clip import load_adapter
from training.stage2.sampling import (
    MAX_LONG_STRIDE,
    SamplerConfig,
    epoch_counts,
    epoch_plans,
    simulate,
)
from training.stage2.signals import capture_utility_signals
from training.stage2.validation import (
    SCORE_WEIGHTS,
    cases_for,
    descriptor,
    evaluate,
    peak,
    predict_loss,
    validation_spec,
)
from training.trainer import accumulated_step, resume, save_checkpoint

DEFAULT_STAGE1_ADAPTER = "outputs/stage1/best.safetensors"


def _adapter(cfg: dict, *, verify: bool) -> None:
    """Validate the cheap checkpoint contract before loading the 22B model."""
    path = cfg["resume"] or cfg["stage1_adapter"]
    if not path:
        return
    with safe_open(project_path(path), framework="pt") as stream:
        metadata = stream.metadata() or {}
        if "hicod_lora" not in metadata:
            raise ValueError("Stage 1/2 initialization requires HiCoD LoRA metadata")
        spec = stage2_metadata(metadata)
        if cfg["resume"]:
            if not spec or spec["version"] != 3:
                raise ValueError("Only Stage 2 v3 checkpoints can resume joint Utility training")
            if any(spec[key] != cfg[key] for key in ("utility", "hierarchical")):
                raise ValueError("Stage 2 Utility or inference schedule differs from checkpoint")
            if not verify and not project_path(path).with_suffix(".pt").is_file():
                raise ValueError("Training resume also requires the matching .pt state")
        elif spec:
            raise ValueError("Use --resume for a Stage 2 checkpoint and --stage1-adapter for Stage 1")
        if read_adapter_lora(metadata["hicod_lora"]) != MixedVideoLoRA.from_settings(cfg["lora"]):
            raise ValueError("Stage 2 requires the matching mixed video LoRA from Stage 1 or a Stage 2 resume pair")


def _model(cfg: dict, *, validation: bool, random_init: bool):
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    start = timestamp(device, True)
    model = LTXVideo(
        cfg["base_config"],
        device=device,
        precision=cfg["precision"],
        lora=cfg.get("lora"),
    )
    empty_prompt = None
    if cfg["caption_dropout"] and not validation:
        empty_prompt = model.encode_text("")
        model.release_auxiliaries()
    if random_init:
        net = model.load_transformer(train_lora=True)
    else:
        net = load_adapter(model, stage1_adapter=cfg["stage1_adapter"], resume=cfg["resume"])
    adapter = model.strategy_config.lora
    base = net.get_base_model()
    base.set_gradient_checkpointing(cfg["gradient_checkpointing"] and not validation)
    if not cfg["resume"]:
        if cfg["utility"]["enabled"]:
            install_utilities(base, cfg["utility"])
        model.stage2_spec = {
            "version": 3,
            "base": model.base_identity,
            "hierarchical": cfg["hierarchical"],
            "utility": cfg["utility"],
        }
    groups: dict[str, list] = {"lora": []}
    if cfg["utility"]["enabled"]:
        groups["utility"] = []
    names: dict[str, list[str]] = {key: [] for key in groups}
    seen = set()
    for name, parameter in model.named_parameters(remove_duplicate=False):
        if not parameter.requires_grad:
            continue
        group = "utility" if ".hicod_utilities." in name else "lora" if ".lora_" in name else None
        if group not in groups or id(parameter) in seen:
            raise RuntimeError(f"Unexpected or repeated trainable parameter: {name}")
        groups[group].append(parameter)
        names[group].append(name)
        seen.add(id(parameter))
    if not all(groups.values()):
        raise RuntimeError("An expected trainable parameter group is empty")
    if validation:
        model.requires_grad_(False).eval()
    _record(
        None,
        event="ready",
        initialization="verification_only" if random_init else cfg["resume"] or cfg["stage1_adapter"],
        lora=adapter.model_dump(),
        gradient_checkpointing=base._enable_gradient_checkpointing,
        load_s=timestamp(device, True) - start,
        parameters={
            key: {
                "numel": sum(p.numel() for p in params),
                "tensors": len(params),
                "dtype": sorted({str(p.dtype) for p in params}),
                "examples": names[key][:4],
            }
            for key, params in groups.items()
        },
        utility=cfg["utility"],
        validation=validation,
    )
    return model, groups, empty_prompt


def _norm(params) -> float:
    norms = [p.grad.detach().float().norm() for p in params if p.grad is not None]
    return torch.stack(norms).norm().item() if norms else 0.0


def _group(model, groups, cfg, draws, empty_prompt, optimizer, *, profile):
    device = model.device
    if profile and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = timestamp(device, profile)
    rows = []
    grad_norms = {}
    utility = groups.get("utility", [])
    # A Short-only first group initializes Adam state for LoRA but has no
    # Utility gradient. Capture the first *Utility* update when a Long group
    # eventually supplies valid Observation Memory.
    first_update = optimizer is not None and utility and not any(parameter in optimizer.state for parameter in utility)
    before = torch.cat([p.detach().flatten() for p in utility]) if first_update else None

    def load(draw):
        sample, plan = draw
        try:
            return read_draw(sample, cfg, plan, plan.seed)
        except Exception as exc:
            exc.add_note(f"Stage 2 draw {plan.seed}, {plan.sample_key}")
            raise

    def losses():
        for decoded in prefetch(draws, load, cfg["cpu_prefetch"]):
            example = prepare(model, decoded, cfg, empty_prompt, profile=profile)
            memory = example.window.memory
            mode = "joint" if cfg["utility"]["enabled"] and memory and memory.token_count else "off"
            example.info["utility_mode"] = mode
            observe = capture_utility_signals(len(draws)) if profile and mode == "joint" else nullcontext()
            with observe as capture:
                loss, velocity = predict_loss(model, example, cfg, profile=profile, utility_mode=mode)
                tick = timestamp(device, profile)
                yield loss
            if profile:
                example.info["backward_s"] = timestamp(device, profile) - tick
                if capture is not None:
                    example.info["utility_signals"] = capture.result()
                    signals = example.info["utility_signals"]
                    example.info["losses"]["utility_target_mse"] = signals["prediction_mse"]
                    if cfg.get("overfit_manifest") and (
                        not signals["supervision_abs_target"]["count"]
                        or signals["supervision_abs_target"]["count"] != example.info["losses"]["valid_groups"]
                    ):
                        raise RuntimeError("Missing supervision for a valid Utility group")
            rows.append(example.info)
            del example, decoded, loss, velocity
        if profile:
            grad_norms.update({key: _norm(params) for key, params in groups.items()})

    params = [parameter for group in groups.values() for parameter in group]
    from training.metrics import update_metrics

    with update_metrics(optimizer, model, profile and bool(cfg.get("overfit_manifest"))) as metrics:
        loss, norm, _ = accumulated_step(params, optimizer, losses(), len(draws), cfg["max_grad_norm"])
    update = {}
    # Adam creates state lazily only for parameters that received a gradient.
    # Do not label a Short-only no-op as the first Utility update.
    if before is not None and any(parameter in optimizer.state for parameter in utility):
        after = torch.cat([p.detach().flatten() for p in utility])
        delta = after - before
        update["utility_first_update"] = {
            "before_norm": before.norm().item(),
            "after_norm": after.norm().item(),
            "delta_norm": delta.norm().item(),
            "max_abs_delta": delta.abs().max().item(),
            "changed": delta.count_nonzero().item(),
            "parameters": before.numel(),
        }
    return {
        "loss": loss,
        "grad_norm": norm,
        "group_grad_norms": grad_norms,
        **metrics,
        **update,
        "effective_batch": len(draws),
        "samples": rows,
        "seconds": timestamp(device, profile) - start,
        **peak(device),
    }


def _signature(cfg, report):
    mutable = {
        "stage1_adapter",
        "resume",
        "device",
        "output_dir",
        "save_every_samples",
        "log_every",
        "cpu_prefetch",
    }
    settings = {key: value for key, value in cfg.items() if key not in mutable}
    return {
        "stage": "stage2",
        "version": 3,
        "max_long_stride": MAX_LONG_STRIDE,
        "score_weights": {"short": 1.0, "long": 0.0} if cfg.get("overfit_manifest") else dict(SCORE_WEIGHTS),
        "index": report["fingerprint"],
        "members": report["members"],
        "config": settings,
        "base_sha256": hashlib.sha256(project_path(cfg["base_config"]).read_bytes()).hexdigest(),
    }


def _training_index(samples: list[Sample]) -> dict[tuple[str, int, str], Sample]:
    """Resolve missing MP4 lengths once, in stable order, before occupying the accelerator."""

    def resolve(sample: Sample):
        if sample.frames is None:
            sample = replace(sample, frames=_frame_count(sample))
        return descriptor(sample), sample

    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(pool.map(resolve, samples))


def _validation_value(metrics: dict) -> float:
    value = metrics.get("score")
    if not isinstance(value, (float, int)) or isinstance(value, bool) or not math.isfinite(value):
        raise FloatingPointError("Validation did not return a finite weighted Short/Long score")
    return float(value)


def _training_subset(samples: list[Sample], cfg: dict) -> list[Sample]:
    """Apply stable per-subset caps without changing the persisted source split."""
    result = []
    for subset, key in (("121f", "short_limit"), ("longvideos", "long_limit")):
        rows = [sample for sample in samples if sample.split == "train" and sample.subset == subset]
        rows.sort(key=lambda sample: sample.id)
        random.Random(f"{cfg['seed']}/train/{subset}").shuffle(rows)
        limit = cfg.get(key, 0)
        result.extend(rows[:limit] if limit else rows)
    return result


def _check_stage1_validation_members(
    cfg: dict,
    held_out: list[Sample],
    *,
    partial: bool = False,
    training_members: list | None = None,
) -> None:
    """Check validation identities and prevent train/test reassignment on a fresh run."""
    path = cfg.get("stage1_adapter")
    if not path:
        return
    adapter = project_path(path)
    with safe_open(adapter, framework="pt") as stream:
        encoded = (stream.metadata() or {}).get("hicod_validation")
    if training_members is not None:
        split = adapter.with_name("split.json")
        # Adapter metadata only lists validation. It cannot distinguish test from train.
        if not split.is_file():
            raise ValueError("Cannot verify the Stage 1 split. Keep its split.json beside the adapter")
        if json.loads(split.read_text()) != training_members:
            raise ValueError("Stage 1 and Stage 2 train/validation/test splits differ")
    if encoded is None:
        return
    saved = json.loads(encoded)
    current = {
        f"{sample.subset}/{sample.id}": hashlib.sha256(
            json.dumps((sample.group, sample.source, sample.frames, sample.snapshot())).encode()
        ).hexdigest()
        for sample in held_out
    }
    members = saved.get("members") if isinstance(saved, dict) else None
    if not isinstance(members, dict) or not (current.items() <= members.items() if partial else current == members):
        raise ValueError("Stage 1 adapter and Stage 2 use different validation originals or source files")


def _train(model, groups, cfg, training_index, held_out, report, empty_prompt, output: Path):
    overfit = bool(cfg.get("overfit_manifest"))
    accum = cfg["gradient_accumulation_steps"] * cfg.get("batch_size", 1)
    sampler = SamplerConfig.from_dict(cfg["sampling"])
    sources = [key[2] for key in training_index]
    long_count, short_count = epoch_counts(sources.count("long"), sources.count("short"), sampler)
    per_epoch = long_count + short_count
    updates = math.ceil(per_epoch / accum)
    total_updates = updates * cfg["epochs"]
    signature = _signature(cfg, report)
    state: dict = {
        "epoch": 0,
        "next_sample": 0,
        "completed_samples": 0,
        "best": None,
        "history": [],
        "validation": validation_spec(cfg, held_out),
    }
    specs = list(training_index)
    by_key = {key[0]: sample for key, sample in training_index.items()}
    optimizer = torch.optim.AdamW(
        [
            {
                "name": key,
                "params": params,
                "lr": cfg["learning_rate" if key == "lora" else "utility_learning_rate"],
            }
            for key, params in groups.items()
        ],
        weight_decay=cfg["weight_decay"],
    )
    minimum = cfg.get("final_learning_rate")
    if minimum is None:
        lora_schedule = lambda _: 1.0
    else:
        ratio = minimum / cfg["learning_rate"]
        lora_schedule = lambda completed: 1.0 + (ratio - 1.0) * min(completed, total_updates) / total_updates
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        [lora_schedule if group["name"] == "lora" else (lambda _: 1.0) for group in optimizer.param_groups],
    )
    step = 0
    if cfg["resume"]:
        step = resume(
            project_path(cfg["resume"]),
            optimizer,
            model.device,
            signature,
            stage_state=state,
        )
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        if (
            not 0 <= state["epoch"] < cfg["epochs"]
            or not 0 <= state["next_sample"] < per_epoch
            or state["next_sample"] % accum
            or step != state["epoch"] * updates + state["next_sample"] // accum
            or state["completed_samples"] != state["epoch"] * per_epoch + state["next_sample"]
            or scheduler.last_epoch != step
        ):
            raise ValueError("Invalid Stage 2 checkpoint cursor or epoch budget exhausted")
    log = output / "train.jsonl"
    split = output / "split.json"
    if split.exists():
        if json.loads(split.read_text()) != report["members"]:
            raise ValueError("Recorded split and Stage 2 inventory disagree")
    else:
        with split.open("x") as stream:
            json.dump(report["members"], stream)
    from training.metrics import save_config

    save_config(output, cfg)
    _record(
        log,
        event="setup",
        resumed_step=step,
        config=cfg,
        fingerprint=report["fingerprint"],
        samples_per_epoch=per_epoch,
        source_samples={"long": long_count, "short": short_count},
        updates_per_epoch=updates,
        total_updates=total_updates,
        validation_after_samples=[
            per_epoch * epoch
            for epoch in range(1, cfg["epochs"] + 1)
            if epoch % cfg.get("validate_every_epochs", 1) == 0 or epoch == cfg["epochs"]
        ],
        checkpoint_every_samples=cfg["save_every_samples"],
    )

    def save_canonical(name: str, *, best: bool) -> None:
        started = timestamp(model.device, True)
        state.update(scheduler=scheduler.state_dict(), scaler=None, python_rng=random.getstate())
        path = output / f"{name}.safetensors"
        save_checkpoint(path, model, optimizer, step, model.device, signature, stage_state=state)
        latest = output / "last.safetensors"
        if path != latest:
            _publish_checkpoint_alias(path, latest)
        if best:
            _publish_checkpoint_alias(latest, output / "best.safetensors")
        _record(
            log,
            event="checkpoint",
            checkpoint_s=timestamp(model.device, True) - started,
            epoch_s=timestamp(model.device, True) - epoch_started if not state["next_sample"] and full_epoch else None,
            path=(Path(cfg.get("output_dir", "outputs/stage2")) / path.name).as_posix(),
            step=step,
            epoch=state["epoch"],
            next_sample=state["next_sample"],
            completed_samples=state["completed_samples"],
            latest="last.safetensors",
            best=best,
        )

    def validate_epoch(epoch: int, *, baseline: bool = False) -> tuple[dict, float]:
        tick = timestamp(model.device, True)
        metrics = evaluate(model, held_out, cfg)
        seconds = timestamp(model.device, True) - tick
        if cfg.get("render_validation"):
            from training.render import render_validation

            rendered = render_validation(model, held_out, cfg, output, epoch)
            _record(log, event="render", baseline=baseline, **rendered)
        return metrics, seconds

    if overfit and not cfg["resume"]:
        baseline, baseline_s = validate_epoch(0, baseline=True)
        state["baseline_validation"] = baseline
        _record(
            log,
            event="validation",
            step=0,
            epoch=0,
            completed_samples=0,
            baseline=True,
            validation_s=baseline_s,
            **baseline,
        )

    for epoch in range(state["epoch"], cfg["epochs"]):
        epoch_started = timestamp(model.device, True)
        full_epoch = state["next_sample"] == 0
        stats: dict = {}
        plans = epoch_plans(specs, sampler, seed=cfg["seed"], epoch=epoch, stats=stats)
        if len(plans) != per_epoch or len({p.sample_key for p in plans if p.source == "long"}) != long_count:
            raise RuntimeError("Stage 2 epoch sampler violated its original-level budget")
        _record(log, event="sampling", epoch=epoch, distribution=stats)
        for start in range(state["next_sample"], per_epoch, accum):
            selected = plans[start : start + accum]
            group = [(by_key[plan.sample_key], plan) for plan in selected]
            step += 1
            end = start + len(group)
            previous_samples = state["completed_samples"]
            profile = overfit or step == 1 or step % cfg["log_every"] == 0 or end == per_epoch
            applied_lr = [group["lr"] for group in optimizer.param_groups]
            result = _group(model, groups, cfg, group, empty_prompt, optimizer, profile=profile)
            if overfit:
                if not result["group_grad_norms"].get("lora", 0):
                    raise RuntimeError("Missing Stage 2 LoRA gradient during the overfit experiment")
                has_signal = any(row.get("losses", {}).get("valid_groups", 0) for row in result["samples"])
                if has_signal and not result["group_grad_norms"].get("utility", 0):
                    raise RuntimeError("Missing Utility gradient for a Memory-bearing overfit group")
            scheduler.step()
            state.update(
                epoch=epoch + int(end == per_epoch),
                next_sample=end % per_epoch,
                completed_samples=previous_samples + len(group),
            )
            if profile:
                _record(
                    log,
                    event="train",
                    step=step,
                    epoch=epoch,
                    next_sample=state["next_sample"],
                    completed_samples=state["completed_samples"],
                    lr=applied_lr,
                    next_lr=scheduler.get_last_lr(),
                    **result,
                )
            epoch_end = end == per_epoch
            improved = False
            validation_due = epoch_end and (
                state["epoch"] % cfg.get("validate_every_epochs", 1) == 0 or state["epoch"] == cfg["epochs"]
            )
            if validation_due:
                optimizer.zero_grad(set_to_none=True)
                metrics, validation_s = validate_epoch(state["epoch"])
                value = _validation_value(metrics)
                state["history"].append([state["completed_samples"], value])
                improved = state["best"] is None or value < state["best"]
                if improved:
                    state["best"] = value
                _record(
                    log,
                    event="validation",
                    step=step,
                    epoch=state["epoch"],
                    completed_samples=state["completed_samples"],
                    best_score=state["best"],
                    history=state["history"],
                    validation_s=validation_s,
                    **metrics,
                )
            periodic = _checkpoint_due(previous_samples, state["completed_samples"], cfg["save_every_samples"])
            if periodic or epoch_end:
                name = (
                    f"epoch_{state['epoch']:03d}"
                    if overfit and epoch_end
                    else f"sample_{state['completed_samples']:09d}"
                    if periodic
                    else "last"
                )
                save_canonical(name, best=improved)


def _distributed_launch() -> bool:
    return torch.distributed.is_initialized() or int(os.environ.get("WORLD_SIZE", "1")) > 1


def run(
    cfg: dict,
    *,
    check_data=False,
    simulate_count=None,
    dry_run=False,
    validate=False,
    allow_partial=False,
    staging=False,
    selected=None,
    diagnose=False,
    allow_random_init=False,
    _overfit_index: tuple[list[Sample], dict] | None = None,
):
    """The training branch is the only branch that creates an optimizer or output."""
    raw = dict(cfg)
    if not raw.get("resume") and not allow_random_init and not check_data and simulate_count is None:
        raw["stage1_adapter"] = raw.get("stage1_adapter") or DEFAULT_STAGE1_ADAPTER
    cfg = checked_config(raw)
    if _distributed_launch():
        raise ValueError("Stage 2 currently requires one process and one GPU")
    if sum((check_data, simulate_count is not None, dry_run, validate)) > 1:
        raise ValueError("Choose one Stage 2 action")
    if (allow_partial or staging or selected) and not (check_data or dry_run or validate):
        raise ValueError("Partial data is restricted to verification")
    if (selected or staging) and not allow_partial:
        raise ValueError("--sample and --staging require --allow-partial")
    if diagnose and not validate:
        raise ValueError("--diagnose requires --validate")
    if allow_random_init and not (dry_run or validate):
        raise ValueError("Random LoRA initialization is for dry run and validation only")
    choices = sum((bool(cfg["stage1_adapter"]), bool(cfg["resume"]), allow_random_init))
    if choices > 1 or (not check_data and simulate_count is None and choices != 1):
        raise ValueError("Choose exactly one --stage1-adapter or --resume (verification can use --allow-random-init)")
    sampler = SamplerConfig.from_dict(cfg["sampling"])
    if simulate_count is not None:
        _record(
            None,
            event="simulation",
            **simulate(sampler, simulate_count, seed=cfg["seed"]),
        )
        return
    if not check_data:
        _adapter(cfg, verify=validate or dry_run)
    if _overfit_index is not None:
        samples, report = _overfit_index
    elif cfg.get("overfit_manifest"):
        from training.overfit import experiment_index

        samples, report = experiment_index(cfg)
    else:
        samples, report = build_index(cfg, staging=staging, partial=allow_partial, selected=selected)
    if (
        not check_data
        and selected
        and any(sample.split != ("validation" if validate else "train") for sample in samples)
    ):
        raise ValueError("Named samples must belong to the requested split and cannot be test originals")
    training = _training_subset(samples, cfg)
    held_out = [sample for sample in samples if sample.split == "validation"]
    validation_limit = cfg.get("validation_limit", 0)
    if not cfg.get("overfit_manifest") and validation_limit:
        held_out = _subset(held_out, "validation", validation_limit, cfg["seed"])
    long_count, short_count = epoch_counts(
        sum(sample.subset == "longvideos" for sample in training),
        sum(sample.subset == "121f" for sample in training),
        sampler,
    )
    budget = {
        "samples_per_epoch": long_count + short_count,
        "source_samples": {"long": long_count, "short": short_count},
        "updates_per_epoch": math.ceil(
            (long_count + short_count) / (cfg["gradient_accumulation_steps"] * cfg.get("batch_size", 1))
        ),
    }
    _record(
        None,
        event="inventory",
        budget=budget,
        **{key: value for key, value in report.items() if key != "members"},
    )
    if check_data:
        rows = inspect_contents(samples, cfg, selected=bool(selected))
        _record(
            None,
            event="content_check",
            inspected=len(rows),
            samples=rows,
            budget=budget,
        )
        return
    if (not validate and not training) or (not dry_run and not held_out):
        raise ValueError("Missing complete training or validation quartets")
    if not (dry_run and selected):
        _check_stage1_validation_members(
            cfg,
            held_out,
            partial=allow_partial,
            training_members=None if dry_run or validate else report["members"],
        )
    if not (dry_run or validate) and not long_count:
        raise ValueError("Stage 2 training requires at least one valid Long original")
    probes = []
    if dry_run:
        pool = training if selected else _subset(training, "train", 1, cfg["seed"])
        probes = [(sample, plan) for sample in pool for plan in cases_for(sample, cfg)]
    validation_specification = validation_spec(cfg, held_out, partial=allow_partial) if validate else None
    output = project_path(cfg["output_dir"])
    if (
        cfg["resume"]
        and not (dry_run or validate)
        and project_path(cfg["resume"]).parent == output
        and project_path(cfg["resume"]).name != "last.safetensors"
    ):
        raise ValueError("Use last.safetensors for in-place resume, or choose an empty output directory")
    with nullcontext() if dry_run or validate else _claim(output, cfg["resume"], stage="stage2"):
        training_index = {} if dry_run or validate else _training_index(training)
        model, groups, empty_prompt = _model(cfg, validation=validate, random_init=allow_random_init)
        if validate:
            assert validation_specification is not None
            _record(
                None,
                event="validation",
                policy=validation_specification["policy"],
                checkpoint=cfg["resume"],
                **evaluate(model, held_out, cfg, diagnose=diagnose),
            )
        elif dry_run:
            for draw in probes:
                try:
                    result = _group(model, groups, cfg, [draw], empty_prompt, None, profile=True)
                    if not result["group_grad_norms"]["lora"]:
                        raise RuntimeError("Missing Stage 2 LoRA gradient")
                    signal = (
                        cfg["utility"]["loss_weight"] != 0
                        and cfg["utility"]["target_scale"] != 0
                        and any(row.get("losses", {}).get("valid_groups", 0) > 0 for row in result["samples"])
                    )
                    if signal and not result["group_grad_norms"].get("utility", 0):
                        raise RuntimeError("Missing Stage 2 Utility gradient")
                finally:
                    model.zero_grad(set_to_none=True)
                _record(
                    None,
                    event="dry_run",
                    optimizer_steps=0,
                    gradients_cleared=all(parameter.grad is None for parameter in model.parameters()),
                    **result,
                )
        else:
            _train(
                model,
                groups,
                cfg,
                training_index,
                held_out,
                report,
                empty_prompt,
                output,
            )
