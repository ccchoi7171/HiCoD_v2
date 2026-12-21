"""Stage 1 schedule over one globally ordered, immutable source split."""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import random
import shutil
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from datetime import timedelta
from itertools import islice
from pathlib import Path

import torch
import torch.distributed as dist

from models.lora import validate_stage_lora
from models.ltx import LTXVideo, project_path
from training.data import read_conditions
from training.masking import sample_mask
from training.stage1.active import (
    Decoded,
    forward_loss,
    inspect_contents,
    prepare,
    read_draw,
    timestamp,
)
from training.stage1.index import Sample, build_index
from training.stage1.sampling import simulate
from training.stage1.validation import check_validation, evaluate, validation_spec
from training.trainer import accumulated_step, load_lora, resume, save_checkpoint
from training.validation import validate_checkpoint


def _check_config(cfg: dict) -> None:
    if cfg.get("stage") != "stage1" or cfg["spatial_mask"]["canvas_size"] != 768:
        raise ValueError("Stage 1 requires its own 768px configuration")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**63:
        raise ValueError("Expected a nonnegative 63-bit seed")
    for name in (
        "epochs",
        "batch_size",
        "gradient_accumulation_steps",
        "active_count",
        "long_min_stride",
        "long_repeats",
        "save_every_samples",
        "log_every",
        "validate_every_epochs",
    ):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"Expected positive integer {name}")
    if cfg.get("render_on_error", "stop") not in ("stop", "skip"):
        raise ValueError("render_on_error must be stop or skip")
    if type(cfg.get("render_timeout", 600)) is not int or cfg.get("render_timeout", 600) < 1:
        raise ValueError("Expected positive integer render_timeout")
    if type(cfg["cpu_prefetch"]) is not bool or type(cfg["gradient_checkpointing"]) is not bool:
        raise ValueError("cpu_prefetch and gradient_checkpointing must be true or false")
    if (cfg["active_count"], cfg["long_min_stride"]) != (16, 2):
        raise ValueError("Stage 1 requires 16 actives and minimum Long stride 2")
    for name in ("validation_limit", "short_limit", "long_limit"):
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    if not 0 <= cfg["prompt_sigma"] <= 1 or not 0 <= cfg["caption_dropout"] <= 1:
        raise ValueError("prompt_sigma and caption_dropout must lie in [0,1]")
    for key in ("learning_rate", "final_learning_rate", "max_grad_norm", "weight_decay"):
        if not math.isfinite(cfg[key]) or cfg[key] < 0 or (key != "weight_decay" and cfg[key] == 0):
            raise ValueError(f"Invalid {key}")
    if cfg["final_learning_rate"] > cfg["learning_rate"]:
        raise ValueError("final_learning_rate must not exceed learning_rate")
    schedule = cfg.get("schedule")
    if not isinstance(schedule, dict) or set(schedule) != {
        "cycle_steps",
        "insertion_intervals",
        "waiting_steps",
        "mode_probabilities",
        "waiting_loss",
    }:
        raise ValueError("Stage 1 requires the complete V2 schedule configuration")
    if schedule["cycle_steps"] != 30 or schedule["waiting_loss"] not in ("exclude", "include"):
        raise ValueError("Stage 1 requires a 30-step cycle and a valid waiting_loss policy")
    from hicod.schedule import sample_training_state

    sample_training_state(
        random.Random(0),
        cfg["active_count"],
        {key: value for key, value in schedule.items() if key != "waiting_loss"},
    )
    validate_stage_lora(cfg.get("lora", {}))
    obsolete = {"save_every", "validations_per_epoch", "early_stopping"} & cfg.keys()
    if obsolete:
        raise ValueError(f"Obsolete Stage 1 settings: {sorted(obsolete)}")
    sample_mask(random.Random(0), cfg["spatial_mask"])


def _record(path: Path | None, /, **values) -> None:
    line = json.dumps(values, allow_nan=False)
    print(line, flush=True)
    if path is not None:
        with path.open("a") as stream:
            stream.write(line + "\n")


def _epoch(samples: list[Sample], cfg: dict, epoch: int) -> list[tuple[Sample, int]]:
    draws = [(s, i) for s in samples for i in range(cfg["long_repeats"] if s.subset == "longvideos" else 1)]
    random.Random(f"order/{cfg['seed']}/{epoch}").shuffle(draws)
    return draws


def _subset(samples: list[Sample], split: str, limit: int, seed: int) -> list[Sample]:
    rows = []
    for subset in ("121f", "longvideos"):
        group = [s for s in samples if s.subset == subset and s.split == split]
        random.Random(f"{seed}/{split}/{subset}").shuffle(group)
        rows.extend(group[:limit] if limit else group)
    return rows


def _training_subset(samples: list[Sample], cfg: dict) -> list[Sample]:
    """Choose a stable per-subset pool before epoch shuffling and resampling."""
    if not cfg["short_limit"] and not cfg["long_limit"]:
        return [sample for sample in samples if sample.split == "train"]
    rows = []
    for subset, key in (("121f", "short_limit"), ("longvideos", "long_limit")):
        group = [sample for sample in samples if sample.subset == subset and sample.split == "train"]
        group.sort(key=lambda sample: sample.id)
        random.Random(f"{cfg['seed']}/train/{subset}").shuffle(group)
        limit = cfg[key]
        rows.extend(group[:limit] if limit else group)
    return rows


def _inputs(draws: list[tuple[Sample, int]], cfg: dict, epoch: int) -> Iterator[Decoded]:
    """Overlap at most one CPU read with GPU work, preserving exact draw order."""

    def load(draw: tuple[Sample, int]) -> Decoded:
        sample, repeat = draw
        try:
            return read_draw(sample, cfg, epoch=epoch, repeat=repeat)
        except Exception as error:
            error.add_note(f"Stage 1 sample {sample.subset}/{sample.id}, epoch {epoch}, repeat {repeat}")
            raise

    yield from prefetch(draws, load, cfg["cpu_prefetch"])


def prefetch(draws, load, enabled: bool) -> Iterator:
    """Read at most one extra draw without advancing a sampler or a checkpoint cursor."""
    if not enabled or len(draws) < 2:
        yield from map(load, draws)
        return
    with ThreadPoolExecutor(max_workers=1) as reader:
        pending = reader.submit(load, draws[0])
        for draw in draws[1:]:
            current = pending.result()
            pending = reader.submit(load, draw)
            yield current
            del current
        yield pending.result()


def _rank_world() -> tuple[int, int]:
    return (dist.get_rank(), dist.get_world_size()) if dist.is_initialized() else (0, 1)


@contextmanager
def _writer() -> Iterator[bool]:
    """Propagate rank-zero validation and I/O errors before the next collective."""
    rank, world = _rank_world()
    status: list[str | None] = [None]
    try:
        yield rank == 0
    except Exception as exc:
        status[0] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if world > 1:
            dist.broadcast_object_list(status, src=0)
    if status[0] is not None:
        raise RuntimeError(f"Stage 1 rank zero failed: {status[0]}")


def _step(model, params, optimizer, inputs, count, cfg, empty_prompt, profile):
    device = model.device
    rank, world = _rank_world() if optimizer is not None else (0, 1)
    local_count = len(range(rank, count, world))
    cuda = device.type == "cuda"
    if profile and cuda:
        torch.cuda.reset_peak_memory_stats(device)
    tick = timestamp(device, profile)
    samples = []

    def losses() -> Iterator[torch.Tensor]:
        for draw in islice(inputs, local_count):
            info = draw.info
            try:
                example = prepare(model, draw, empty_prompt=empty_prompt, profile=profile)
                start = timestamp(device, profile)
                loss = forward_loss(model, example, cfg)
                forward = timestamp(device, profile)
                yield loss
                if profile:
                    example.info.update(
                        forward_s=forward - start,
                        backward_s=timestamp(device, profile) - forward,
                        loss=loss.item(),
                    )
                samples.append(example.info)
            except Exception as error:
                error.add_note(f"Stage 1 sample {info['subset']}/{info['id']}, repeat {info['repeat']}")
                raise

    from training.metrics import update_metrics

    with update_metrics(optimizer, model, profile and bool(cfg.get("overfit_manifest"))) as metrics:
        loss, norm, _ = accumulated_step(
            params, optimizer, losses(), local_count, cfg["max_grad_norm"], global_count=count if world > 1 else None
        )
    if world > 1 and profile:
        shards: list[list[dict]] = [[] for _ in range(world)]
        dist.all_gather_object(shards, samples)
        samples = [shards[i % world][i // world] for i in range(count)]
    return {
        "loss": loss,
        "grad_norm": norm,
        "samples": samples,
        "effective_batch": count,
        "seconds": timestamp(device, profile) - tick,
        "peak_gib": torch.cuda.max_memory_allocated(device) / 2**30 if cuda else 0,
        **metrics,
    }


def _signature(cfg: dict, fingerprint: str) -> dict:
    # Epoch budget determines the LR horizon and therefore belongs to the
    # exact resume contract. Logging and device placement do not.
    mutable = {"output_dir", "resume", "log_every", "device", "cpu_prefetch", "render_on_error", "render_timeout"}
    settings = {k: v for k, v in cfg.items() if k not in mutable}
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    digest.update(project_path(cfg["base_config"]).read_bytes())
    return {
        "stage": "stage1",
        "version": 4,
        "world_size": _rank_world()[1],
        "seed": cfg["seed"],
        "index": fingerprint,
        "config": digest.hexdigest(),
    }


def _linear_scheduler(optimizer, *, total_updates: int, initial: float, final: float):
    """Decay after each optimizer update, reaching ``final`` after the run."""
    if total_updates < 1 or not 0 < final <= initial:
        raise ValueError("Expected positive updates and 0 < final LR <= initial LR")
    ratio = final / initial

    def factor(completed: int) -> float:
        return 1.0 + (ratio - 1.0) * min(completed, total_updates) / total_updates

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _optimizer(params, cfg: dict, total_updates: int):
    """Build the exact AdamW and update-count based linear schedule used by Stage 1."""
    optimizer = torch.optim.AdamW(params, lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    scheduler = _linear_scheduler(
        optimizer,
        total_updates=total_updates,
        initial=cfg["learning_rate"],
        final=cfg["final_learning_rate"],
    )
    return optimizer, scheduler


def _checkpoint_due(previous_samples: int, completed_samples: int, interval: int) -> bool:
    """Return true once when a safe optimizer boundary crosses an interval."""
    return previous_samples // interval < completed_samples // interval


def _publish_checkpoint_alias(source: Path, alias: Path) -> None:
    """Replace each file atomically. Resume also checks the pair’s shared run ID."""
    for src, dst in (
        (source, alias),
        (source.with_suffix(".pt"), alias.with_suffix(".pt")),
    ):
        tmp = dst.with_name(f".{dst.name}.{os.getpid()}.tmp")
        try:
            try:
                os.link(src, tmp)
            except OSError:
                shutil.copyfile(src, tmp)
            tmp.replace(dst)
        finally:
            if tmp.exists():
                tmp.unlink()


def _train(cfg, model, params, empty_prompt, training, held_out, report, output):
    rank, world = _rank_world()
    accum = cfg["batch_size"] * cfg["gradient_accumulation_steps"] * world
    per_epoch = len(_epoch(training, cfg, 0))
    updates = math.ceil(per_epoch / accum)
    total_updates = updates * cfg["epochs"]
    data_spec = _signature(cfg, report["fingerprint"])
    if world > 1:
        signatures = [None] * world
        dist.all_gather_object(signatures, (data_spec, cfg["epochs"], cfg["resume"]))
        if any(sig != signatures[0] for sig in signatures):
            raise ValueError("All ranks must use the same training data, settings and resume point")
        with torch.no_grad():
            for param in params:
                dist.broadcast(param, src=0)
    optimizer, scheduler = _optimizer(params, cfg, total_updates)
    step = 0
    state: dict = {
        "epoch": 0,
        "next_sample": 0,
        "completed_samples": 0,
        "best": None,
        "history": [],
    }
    state["validation"] = validation_spec(cfg, held_out)
    if cfg["resume"]:
        step = resume(
            project_path(cfg["resume"]),
            optimizer,
            model.device,
            data_spec,
            stage_state=state,
        )
        scheduler.load_state_dict(state["scheduler"])
        random.setstate(state["python_rng"])
        if world > 1:
            py_rng, cpu_rng, cuda_rng = state["rank_rng"][rank]
            random.setstate(py_rng)
            torch.set_rng_state(cpu_rng)
            if model.device.type == "cuda":
                torch.cuda.set_rng_state(cuda_rng, model.device)
        if (
            not 0 <= state["epoch"] <= cfg["epochs"]
            or (state["epoch"] == cfg["epochs"] and (state["next_sample"] or "validation_id" not in state))
            or not 0 <= state["next_sample"] < per_epoch
            or state["next_sample"] % accum
            or step != state["epoch"] * updates + state["next_sample"] // accum
            or state["completed_samples"] != state["epoch"] * per_epoch + state["next_sample"]
            or scheduler.last_epoch != step
        ):
            raise ValueError("Invalid checkpoint cursor or epoch budget exhausted")
    log = output / "train.jsonl"
    split_path = output / "split.json"
    with _writer() as writer:
        if writer:
            from training.metrics import save_config

            save_config(output, cfg)
            if split_path.exists():
                if json.loads(split_path.read_text()) != report["members"]:
                    raise ValueError("Recorded split and index disagree")
            else:
                with split_path.open("x") as f:
                    json.dump(report["members"], f)
            _record(
                log,
                event="setup",
                config=cfg,
                signature=data_spec,
                resumed_step=step,
                pending_validation=state.get("pending_validation", False),
                pending_render=state.get("pending_render", False),
                samples_per_epoch=per_epoch,
                effective_batch=accum,
                updates_per_epoch=updates,
                total_updates=total_updates,
                validation_after_samples=[
                    per_epoch * epoch
                    for epoch in range(1, cfg["epochs"] + 1)
                    if epoch % cfg["validate_every_epochs"] == 0 or epoch == cfg["epochs"]
                ],
                validate_every_epochs=cfg["validate_every_epochs"],
                checkpoint_every_samples=cfg["save_every_samples"],
            )

    def finish_validation() -> None:
        validate_checkpoint(
            model,
            held_out,
            cfg,
            output,
            state,
            step,
            evaluate=evaluate,
            record=_record,
            publish=_publish_checkpoint_alias,
        )

    def save_canonical(name: str, *, validation_due: bool) -> None:
        started = timestamp(model.device, True)
        state.update(scheduler=scheduler.state_dict(), scaler=None, python_rng=random.getstate())
        path = output / f"{name}.safetensors"
        if validation_due:
            state["pending_validation"] = True
        token = save_checkpoint(path, model, optimizer, step, model.device, data_spec, stage_state=state)
        latest = output / "last.safetensors"
        if path != latest:
            _publish_checkpoint_alias(path, latest)
        if not state["next_sample"] and name.startswith("sample_"):
            _publish_checkpoint_alias(path, output / f"epoch_{state['epoch']:03d}.safetensors")
        _record(
            log,
            event="checkpoint",
            checkpoint_s=timestamp(model.device, True) - started,
            epoch_s=timestamp(model.device, True) - epoch_started if not state["next_sample"] and full_epoch else None,
            path=(
                path.relative_to(project_path(".")).as_posix()
                if path.is_relative_to(project_path("."))
                else path.as_posix()
            ),
            step=step,
            epoch=state["epoch"],
            next_sample=state["next_sample"],
            completed_samples=state["completed_samples"],
            latest="last.safetensors",
            pending_validation=validation_due,
            run_id=token,
        )
        if validation_due:
            state["validation_id"] = token
            finish_validation()

    if "validation_id" in state:
        with _writer() as writer:
            if writer:
                finish_validation()

    if cfg.get("overfit_manifest") and not cfg["resume"]:
        with _writer() as writer:
            if writer:
                started = timestamp(model.device, True)
                baseline = evaluate(model, held_out, cfg)
                _record(
                    log,
                    event="validation",
                    epoch=0,
                    completed_samples=0,
                    baseline=True,
                    validation_s=timestamp(model.device, True) - started,
                    **baseline,
                    best=state["best"],
                    history=state["history"],
                )
                if cfg.get("render_validation"):
                    from training.render import render_validation

                    _record(log, event="render", **render_validation(model, held_out, cfg, output, 0))

    for epoch in range(state["epoch"], cfg["epochs"]):
        epoch_started = timestamp(model.device, True)
        full_epoch = state["next_sample"] == 0
        draws = _epoch(training, cfg, epoch)
        for start in range(state["next_sample"], per_epoch, accum):
            group = draws[start : start + accum]
            step += 1
            end = start + len(group)
            previous_samples = state["completed_samples"]
            applied_lr = optimizer.param_groups[0]["lr"]
            profile = bool(cfg.get("overfit_manifest")) or step == 1 or step % cfg["log_every"] == 0 or end == per_epoch
            stats = _step(
                model,
                params,
                optimizer,
                _inputs(group[rank::world], cfg, epoch),
                len(group),
                cfg,
                empty_prompt,
                profile,
            )
            scheduler.step()
            if cfg.get("overfit_manifest") and (
                not stats["grad_norm"] or any(parameter.grad is None for parameter in params)
            ):
                raise RuntimeError("Missing Stage 1 LoRA gradient in overfit training")
            state.update(
                epoch=epoch + int(end == per_epoch),
                next_sample=end % per_epoch,
                completed_samples=previous_samples + len(group),
            )
            if profile and rank == 0:
                _record(
                    log,
                    event="train",
                    step=step,
                    epoch=epoch,
                    next_sample=state["next_sample"],
                    lr=applied_lr,
                    next_lr=scheduler.get_last_lr()[0],
                    completed_samples=state["completed_samples"],
                    **stats,
                )
            epoch_end = end == per_epoch
            validation_due = epoch_end and (
                state["epoch"] % cfg["validate_every_epochs"] == 0 or state["epoch"] == cfg["epochs"]
            )
            if validation_due:
                optimizer.zero_grad(set_to_none=True)
            periodic = _checkpoint_due(previous_samples, state["completed_samples"], cfg["save_every_samples"])
            if periodic or epoch_end:
                if world > 1:
                    gpu_rng = torch.cuda.get_rng_state(model.device) if model.device.type == "cuda" else None
                    state["rank_rng"] = [None] * world
                    dist.all_gather_object(state["rank_rng"], (random.getstate(), torch.get_rng_state(), gpu_rng))
                with _writer() as writer:
                    if writer:
                        name = (
                            f"sample_{state['completed_samples']:09d}"
                            if periodic and not (epoch_end and cfg.get("overfit_manifest"))
                            else f"epoch_{state['epoch']:03d}"
                        )
                        save_canonical(name, validation_due=validation_due)


@contextmanager
def _claim(output: Path, adapter: str | None, *, stage: str = "stage1") -> Iterator[None]:
    """Exclude concurrent writers, including two resumes of the same run."""
    distributed = dist.is_initialized() or int(os.environ.get("WORLD_SIZE", "1")) > 1
    if distributed and (stage != "stage1" or not dist.is_initialized() or dist.get_rank() != 0):
        raise ValueError(f"{stage} requires a single output writer")
    if not output.is_relative_to(project_path("outputs")) or output == project_path("outputs"):
        raise ValueError("Choose a dedicated subdirectory of outputs/")
    output.mkdir(parents=True, exist_ok=True)
    lock = output / f".{stage}.lock"
    with lock.open("a") as owner:
        try:
            fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"{stage} output is already in use: {output}") from exc
        if any(p != lock for p in output.iterdir()) and (not adapter or project_path(adapter).parent != output):
            raise ValueError(f"Use an empty {stage} output directory or resume its matching checkpoint")
        yield


@contextmanager
def _training_session(cfg: dict, output: Path) -> Iterator[None]:
    """Under torchrun, bind the local device before any NCCL collective or model allocation."""
    launch = int(os.environ.get("WORLD_SIZE", "1")) > 1 and not dist.is_initialized()
    if launch:
        cuda = torch.device(cfg["device"]).type == "cuda"
        if cuda:
            local = int(os.environ["LOCAL_RANK"])
            torch.cuda.set_device(local)
            cfg["device"] = f"cuda:{local}"
        # The other ranks wait while rank zero does a full held-out evaluation.
        dist.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=3))
    try:
        with ExitStack() as stack:
            with _writer() as writer:
                if writer:
                    stack.enter_context(_claim(output, cfg["resume"]))
            yield
    finally:
        if launch:
            dist.destroy_process_group()


def run(
    cfg: dict,
    *,
    check_data: bool = False,
    simulate_count: int | None = None,
    dry_run: bool = False,
    validate: bool = False,
    allow_partial: bool = False,
    staging: bool = False,
    selected: list[str] | None = None,
    diagnose: bool = False,
    inference_steps: int = 0,
    _overfit_index: tuple[list[Sample], dict] | None = None,
) -> None:
    """Only the default action can write checkpoints or construct an optimizer."""
    _check_config(cfg)
    if sum((check_data, dry_run, validate, simulate_count is not None)) > 1:
        raise ValueError("Choose exactly one verification action")
    if (staging or allow_partial) and not (check_data or dry_run or validate):
        raise ValueError("Partial or staging data can only be used for verification")
    if selected and not allow_partial:
        raise ValueError("--sample requires --allow-partial")
    if inference_steps < 0 or ((diagnose or inference_steps) and not validate):
        raise ValueError("Diagnostics and positive inference steps require --validate")
    if simulate_count is not None:
        _record(None, event="simulation", **simulate(cfg, simulate_count))
        return
    if _overfit_index is not None:
        samples, report = _overfit_index
    elif cfg.get("overfit_manifest"):
        from training.overfit import experiment_index

        samples, report = experiment_index(cfg)
    else:
        samples, report = build_index(cfg, staging=staging, partial=allow_partial, selected=selected)
    world = dist.get_world_size() if dist.is_initialized() else int(os.environ.get("WORLD_SIZE", "1"))
    training = _training_subset(samples, cfg)
    selected_samples = len(_epoch(training, cfg, 0))
    plan = {}
    for name in ("splits", "usable_splits"):
        split = report[name]
        n = split["121f"]["train"] + cfg["long_repeats"] * split["longvideos"]["train"]
        plan[name] = {
            "samples": n,
            "updates": math.ceil(n / (cfg["batch_size"] * cfg["gradient_accumulation_steps"] * world)),
        }
    plan["selected"] = {
        "samples": selected_samples,
        "updates": math.ceil(selected_samples / (cfg["batch_size"] * cfg["gradient_accumulation_steps"] * world)),
    }
    _record(
        None,
        event="inventory",
        **{k: v for k, v in report.items() if k != "members"},
        epoch_plan=plan,
    )
    if check_data:
        rows = inspect_contents(samples, cfg, selected=bool(selected))
        _record(None, event="content_check", inspected=len(rows), samples=rows)
        return
    if selected and any(s.split != ("validation" if validate else "train") for s in samples):
        raise ValueError("Named samples must belong to the requested split. Test IDs are excluded.")
    held_out = (
        [sample for sample in samples if sample.split == "validation"]
        if cfg.get("overfit_manifest")
        else _subset(samples, "validation", cfg["validation_limit"], cfg["seed"])
    )
    if dry_run and not selected:
        training = _subset(training, "train", 1, cfg["seed"])
    if (not validate and not training) or (not dry_run and not held_out):
        raise ValueError("Missing complete train or held-out quartets for the requested action")
    output = project_path(cfg["output_dir"])
    if (
        cfg["resume"]
        and not (dry_run or validate)
        and project_path(cfg["resume"]).parent == output
        and project_path(cfg["resume"]).name != "last.safetensors"
    ):
        raise ValueError("Use last.safetensors for in-place resume, or choose an empty output directory")
    validation = check_validation(cfg, held_out, selected=bool(selected)) if validate else None
    with nullcontext() if dry_run or validate else _training_session(cfg, output):
        _execute(cfg, training, held_out, report, output, dry_run, validation, diagnose, inference_steps)


def _execute(cfg, training, held_out, report, output, dry_run, validation, diagnose, inference_steps):
    device = torch.device(cfg["device"])
    if device.type == "cuda":
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
        torch.cuda.reset_peak_memory_stats()
    start = timestamp(device, True)
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    model = LTXVideo(cfg["base_config"], device=device, precision=cfg["precision"], lora=cfg["lora"])
    if validation is not None:
        model.eval()
        model.load_transformer(adapter_path=cfg["resume"]).requires_grad_(False)
        result = evaluate(model, held_out, cfg, diagnose=diagnose, inference_steps=inference_steps)
        _record(
            None,
            event="validation",
            checkpoint=cfg["resume"],
            **validation,
            **result,
            seconds=timestamp(device, True) - start,
            peak_gib=torch.cuda.max_memory_allocated(device) / 2**30 if device.type == "cuda" else 0,
        )
        return

    empty_prompt = None
    if cfg["caption_dropout"]:
        empty_prompt = model.encode_text("")
        model.release_auxiliaries()
    trainable = load_lora(model, cfg["resume"])
    base = model.load_transformer().get_base_model()
    base.set_gradient_checkpointing(cfg["gradient_checkpointing"])
    params = list(trainable.values())
    # Initialize the frozen connector before restoring the training RNG.
    first = training[0]
    first.assert_unchanged()
    model.connect_text({k: v[None] for k, v in read_conditions(first.condition, first.id).items()})
    _record(
        None,
        event="ready",
        load_s=timestamp(device, True) - start,
        trainable=sum(p.numel() for p in params),
        lora=model.strategy_config.lora.model_dump(),
        gradient_checkpointing=base._enable_gradient_checkpointing,
        prompt_sigma=cfg["prompt_sigma"],
        caption_dropout=cfg["caption_dropout"],
    )
    if dry_run:
        inputs = _inputs([(sample, 0) for sample in training], cfg, 0)
        for _ in training:
            try:
                result = _step(model, params, None, inputs, 1, cfg, empty_prompt, True)
                if not result["grad_norm"] or any(p.grad is None for p in params):
                    raise RuntimeError("Expected connected LoRA gradients and a positive total norm")
            finally:
                model.zero_grad(set_to_none=True)
            _record(
                None,
                event="dry_run",
                **result,
                optimizer_steps=0,
                gradients_cleared=all(p.grad is None for p in params),
            )
        return
    _train(cfg, model, params, empty_prompt, training, held_out, report, output)
