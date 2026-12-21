"""Supervise a fresh or explicitly resumed Stage 1 -> Best -> Stage 2 experiment."""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import torch
import yaml
from safetensors import safe_open

from models.ltx import project_path, stage2_metadata
from training import monitor, overfit
from training.validation import checkpoint_progress


def _selection(root: Path) -> dict:
    relative = root.relative_to(project_path(".")).as_posix()
    selected = json.loads((root / "selection.json").read_text())
    if {**overfit.check(relative), "production_fingerprint": selected["production_fingerprint"]} != selected:
        raise ValueError("The experiment roster no longer matches selection.json")
    for stage in ("stage1", "stage2"):
        cfg = yaml.safe_load((root / "configs" / f"{stage}.yaml").read_text())
        cfg.setdefault("render_on_error", "skip")
        cfg.setdefault("render_timeout", 600)
        if cfg != overfit._config(stage, relative, selected["manifest"]):
            raise ValueError(f"The fixed {stage} sequence settings have changed")
    return selected


def _v2_contract(cfg: dict) -> dict | None:
    """Return the V2 fields that every saved adapter/render must preserve exactly."""
    if cfg.get("compression") != "v2" and "fusion" not in cfg:
        return None
    return {
        "version": 4,
        "hierarchical": cfg["hierarchical"],
        "compression": "v2",
        "fusion": cfg["fusion"],
    }


def _check_v2_spec(spec: dict | None, expected: dict | None, where: Path) -> None:
    if expected is None:
        return
    if spec is None or any(spec.get(key) != value for key, value in expected.items()):
        raise RuntimeError(f"V2 architecture metadata mismatch at {where}")


def _checkpoint(path: Path, stage: str, fingerprint: str, cfg: dict | None = None) -> dict:
    # Verify optimizer metadata without allocating several GiB of Adam state on the host or GPU.
    state = torch.load(path.with_suffix(".pt"), map_location="meta", mmap=True, weights_only=True)
    with safe_open(path, framework="pt") as weights:
        meta = weights.metadata() or {}
    spec = stage2_metadata(meta) if stage == "stage2" else None
    _check_v2_spec(spec, _v2_contract(cfg or {}), path)
    progress = state[stage]
    if (
        meta.get("run_id") != state["run_id"]
        or int(meta["step"]) != state["step"]
        or state["data"]["stage"] != stage
        or state["data"]["index"] != fingerprint
        or state["step"] != progress["scheduler"]["last_epoch"]
        or not state["optimizer"]["state"]
        or progress["next_sample"] != 0
    ):
        raise RuntimeError(f"Inconsistent checkpoint pair at {path}")
    return checkpoint_progress(path, state)


def _check_render(output: Path, epoch: int, expected: list[str], cfg: dict | None = None) -> None:
    directory = output / "validation" / f"epoch_{epoch:03d}"
    report = json.loads((directory / "summary.json").read_text())
    _check_v2_spec(report.get("stage2_spec"), _v2_contract(cfg or {}), directory / "summary.json")
    rendered = [row["id"] for row in report["samples"]]
    skipped = report.get("skipped", [])
    accounted = rendered + [row["id"] for row in skipped]
    if (
        report["epoch"] != epoch
        or report.get("stopped", False)
        or sorted(accounted) != sorted(expected)
        or (skipped and (report.get("policy") != "skip" or any(not row.get("reason") for row in skipped)))
        or any(
            not (directory / f"{sid}.mp4").is_file() or not (directory / f"{sid}.mp4").stat().st_size
            for sid in rendered
        )
    ):
        raise RuntimeError(f"Missing or inconsistent fixed validation output in {directory}")
    metrics = directory / "metrics.json"
    if epoch and (metrics.exists() or "validation_id" in report):
        result = json.loads(metrics.read_text())
        with safe_open(output / f"epoch_{epoch:03d}.safetensors", framework="pt") as weights:
            token = (weights.metadata() or {})["run_id"]
        if result["run_id"] != token or report.get("validation_id") != token or result["render_pending"]:
            raise RuntimeError(f"Validation belongs to a different or unfinished checkpoint in {directory}")


def _completed(root: Path, stage: str, selected: dict) -> None:
    """Only a complete, finite training run with its own winning checkpoint can advance."""
    output = root / stage
    cfg = yaml.safe_load((root / "configs" / f"{stage}.yaml").read_text())
    epochs = cfg["epochs"]
    short, long = selected["counts"]["121f"], selected["counts"]["longvideos"]
    per_epoch = short + long * cfg.get("long_repeats", 1)
    updates = math.ceil(per_epoch / (cfg["batch_size"] * cfg["gradient_accumulation_steps"]))
    summary = monitor.summarize(root)["stages"][stage]
    if (
        summary["status"] != "completed"
        or summary["invalid_or_partial_records"]
        or summary["updates"]["completed"] != epochs * updates
        or summary["updates"]["logged"] != epochs * updates
        or summary["validation"]["count"] != epochs + 1
        or summary["renders"]["count"] != epochs + 1
    ):
        raise RuntimeError(f"Incomplete or invalid telemetry for {stage}")
    for epoch in range(epochs + 1):
        _check_render(output, epoch, selected["validation"], cfg)
        if epoch:
            for suffix in ("pt", "safetensors"):
                if not (output / f"epoch_{epoch:03d}.{suffix}").is_file():
                    raise RuntimeError(f"Missing {stage} checkpoint for epoch {epoch}")
    last, best = (
        _checkpoint(output / f"{alias}.safetensors", stage, selected["fingerprint"], cfg) for alias in ("last", "best")
    )
    history = last["history"]
    if (
        "validation_id" in last
        or "validation_id" in best
        or last["epoch"] != epochs
        or last["completed_samples"] != epochs * per_epoch
        or last["scheduler"]["last_epoch"] != updates * epochs
        or [row[0] for row in history] != [i * per_epoch for i in range(1, epochs + 1)]
        or not all(math.isfinite(row[1]) for row in history)
    ):
        raise RuntimeError(f"Invalid final training cursor for {stage}")
    winning_samples, score = min(history, key=lambda row: row[1])
    if (best["completed_samples"], best["best"], last["best"]) != (winning_samples, score, score):
        raise RuntimeError(f"{stage} Best does not match the minimum fixed validation loss")


def _run(root: Path, stage: str, *, resume: bool = False, render_on_error=None, render_timeout=None) -> None:
    config = (root / "configs" / f"{stage}.yaml").relative_to(project_path("."))
    cmd = [sys.executable, "-u", "train.py", "--stage", stage, "--config", str(config)]
    if resume:
        checkpoint = (root / stage / "last.safetensors").relative_to(project_path("."))
        cmd.extend(["--resume", str(checkpoint)])
    if render_on_error is not None:
        cmd.extend(["--render-on-error", render_on_error])
    if render_timeout is not None:
        cmd.extend(["--render-timeout", str(render_timeout)])
    print(json.dumps({"command": cmd}), flush=True)
    path = root / f"{stage}.console.log"
    with (
        path.open("a" if resume else "x") as log,
        subprocess.Popen(cmd, cwd=project_path("."), stdout=log, stderr=subprocess.STDOUT) as child,
    ):
        while child.poll() is None:
            monitor.record(root, monitor.resource_snapshot(os.getpid(), 0))
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                continue
        if child.returncode:
            with path.open("rb") as stream:
                stream.seek(max(0, path.stat().st_size - 2048))
                reason = stream.read().decode(errors="replace")
            raise RuntimeError(f"{stage} exited with code {child.returncode}\n{reason}")


def _retry_stage2_start(root: Path) -> bool:
    """Archive an interrupted cold start only if Stage 2 has no checkpoint files."""
    output = root / "stage2"
    console = root / "stage2.console.log"
    if output.is_symlink() or console.is_symlink():
        raise ValueError("Cannot archive a linked Stage 2 output")
    output.mkdir(exist_ok=True)
    with (output / ".stage2.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if any(path.suffix in (".pt", ".safetensors") for path in output.iterdir()):
            return False  # Even a partial pair requires inspection, never a fresh start.
        archive = root / "recovery" / f"stage2-start-{time.time_ns()}"
        archive.mkdir(parents=True)
        if console.exists():
            console.rename(archive / console.name)
        output.rename(archive / output.name)
        print(json.dumps({"stage2_start_archived": archive.relative_to(root).as_posix()}), flush=True)
        return True


def run(value: str, *, resume: bool = False, render_on_error=None, render_timeout=None) -> None:
    root = overfit._experiment(value)
    with (root / ".sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = root / "status.json"
        interrupted = None
        if resume:
            previous = json.loads(status.read_text())
            interrupted = previous["stage"]
            if previous["status"] not in ("running", "failed") or interrupted not in ("stage1", "stage2"):
                raise ValueError("Resume requires an interrupted experiment")
            if interrupted == "stage1" and (root / "stage2").exists():
                raise ValueError("Cannot resume Stage 1 after Stage 2 has started")
        elif status.exists() or any((root / name).exists() for name in ("stage1", "stage2")):
            raise FileExistsError("Use --resume for an interrupted experiment")
        if int(os.getenv("WORLD_SIZE", "1")) != 1 or os.getenv("CUDA_VISIBLE_DEVICES", "0") != "0":
            raise ValueError("The isolated sequence uses physical GPU 0 only")
        gpu = monitor.resource_snapshot(os.getpid(), 0)["gpu"]
        if not gpu or "H100" not in gpu["name"] or gpu["memory_used_mib"] >= 1024:
            raise RuntimeError("Expected one free H100 on GPU 0")
        selected = _selection(root)
        restart_stage2 = False
        if interrupted:
            if interrupted == "stage2":
                _completed(root, "stage1", selected)
                restart_stage2 = _retry_stage2_start(root)
            if not restart_stage2:
                resume_cfg = yaml.safe_load((root / "configs" / f"{interrupted}.yaml").read_text())
                saved = _checkpoint(
                    root / interrupted / "last.safetensors",
                    interrupted,
                    selected["fingerprint"],
                    resume_cfg,
                )
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        progress = {"pid": os.getpid(), "started_at": time.time(), "stage": "stage1", "status": "running"}
        try:
            for stage in ("stage1", "stage2"):
                if interrupted == "stage2" and stage == "stage1":
                    continue
                progress.update(stage=stage, stage_started_at=time.time())
                monitor._atomic_json(status, progress)
                if stage == "stage2" and _selection(root) != selected:
                    raise RuntimeError("Dataset changed between stages")
                resuming = stage == interrupted and not restart_stage2
                if resuming:
                    epochs = yaml.safe_load((root / "configs" / f"{stage}.yaml").read_text())["epochs"]
                    if saved["epoch"] == epochs and "validation_id" not in saved:
                        _completed(root, stage, selected)
                        continue
                _run(root, stage, resume=resuming, render_on_error=render_on_error, render_timeout=render_timeout)
                _completed(root, stage, selected)
            progress.update(status="completed")
        except BaseException as error:
            progress.update(status="failed", error=str(error))
            raise
        finally:
            progress.update(finished_at=time.time())
            monitor._atomic_json(status, progress)
            monitor.record(root, monitor.resource_snapshot(os.getpid(), 0))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--experiment", default=overfit.DEFAULT)
    parser.add_argument("--resume", action="store_true", help="Continue the interrupted stage from its last pair")
    parser.add_argument("--render-on-error", choices=("skip", "stop"))
    parser.add_argument("--render-timeout", type=int, help="Per-video decoder timeout in seconds")
    args = parser.parse_args()
    if args.render_timeout is not None and args.render_timeout < 1:
        parser.error("--render-timeout must be positive")
    run(args.experiment, resume=args.resume, render_on_error=args.render_on_error, render_timeout=args.render_timeout)


if __name__ == "__main__":
    main()
