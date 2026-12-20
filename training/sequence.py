"""Supervise a fresh, isolated Stage 1 -> Best -> Stage 2 memorization experiment."""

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

from models.ltx import project_path
from training import monitor, overfit


def _selection(root: Path) -> dict:
    relative = root.relative_to(project_path(".")).as_posix()
    selected = json.loads((root / "selection.json").read_text())
    if {**overfit.check(relative), "production_fingerprint": selected["production_fingerprint"]} != selected:
        raise ValueError("The experiment roster no longer matches selection.json")
    for stage in ("stage1", "stage2"):
        cfg = yaml.safe_load((root / "configs" / f"{stage}.yaml").read_text())
        if cfg != overfit._config(stage, relative, selected["manifest"]):
            raise ValueError(f"The fixed {stage} sequence settings have changed")
    return selected


def _checkpoint(path: Path, stage: str, fingerprint: str) -> dict:
    # Verify optimizer metadata without allocating several GiB of Adam state on the host or GPU.
    state = torch.load(path.with_suffix(".pt"), map_location="meta", mmap=True, weights_only=True)
    with safe_open(path, framework="pt") as weights:
        meta = weights.metadata() or {}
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
    return progress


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
        directory = output / "validation" / f"epoch_{epoch:03d}"
        if not (directory / "summary.json").is_file() or any(
            (directory / f"{sid}.mp4").stat().st_size == 0 for sid in selected["validation"]
        ):
            raise RuntimeError(f"Missing fixed validation output in {directory}")
        if epoch:
            for suffix in ("pt", "safetensors"):
                if not (output / f"epoch_{epoch:03d}.{suffix}").is_file():
                    raise RuntimeError(f"Missing {stage} checkpoint for epoch {epoch}")
    last, best = (
        _checkpoint(output / f"{alias}.safetensors", stage, selected["fingerprint"]) for alias in ("last", "best")
    )
    history = last["history"]
    if (
        last["epoch"] != epochs
        or last["completed_samples"] != epochs * per_epoch
        or last["scheduler"]["last_epoch"] != updates * epochs
        or [row[0] for row in history] != [i * per_epoch for i in range(1, epochs + 1)]
        or not all(math.isfinite(row[1]) for row in history)
    ):
        raise RuntimeError(f"Invalid final training cursor for {stage}")
    winning_samples, score = min(history, key=lambda row: row[1])
    if (best["completed_samples"], best["best"], last["best"]) != (winning_samples, score, score):
        raise RuntimeError(f"{stage} Best does not match the minimum fixed validation loss")


def _run(root: Path, stage: str) -> None:
    config = (root / "configs" / f"{stage}.yaml").relative_to(project_path("."))
    cmd = [sys.executable, "-u", "train.py", "--stage", stage, "--config", str(config)]
    print(json.dumps({"command": cmd}), flush=True)
    path = root / f"{stage}.console.log"
    with (
        path.open("x") as log,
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


def run(value: str) -> None:
    root = overfit._experiment(value)
    with (root / ".sequence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status = root / "status.json"
        if status.exists() or any((root / name).exists() for name in ("stage1", "stage2")):
            raise FileExistsError("Sequence requires a fresh experiment. Resume interrupted stages individually.")
        if int(os.getenv("WORLD_SIZE", "1")) != 1 or os.getenv("CUDA_VISIBLE_DEVICES", "0") != "0":
            raise ValueError("The isolated sequence uses physical GPU 0 only")
        gpu = monitor.resource_snapshot(os.getpid(), 0)["gpu"]
        if not gpu or "H100" not in gpu["name"] or gpu["memory_used_mib"] >= 1024:
            raise RuntimeError("Expected one free H100 on GPU 0")
        selected = _selection(root)
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        progress = {"pid": os.getpid(), "started_at": time.time(), "stage": "stage1", "status": "running"}
        try:
            for stage in ("stage1", "stage2"):
                progress.update(stage=stage, stage_started_at=time.time())
                monitor._atomic_json(status, progress)
                if stage == "stage2" and _selection(root) != selected:
                    raise RuntimeError("Dataset changed between stages")
                _run(root, stage)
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
    run(parser.parse_args().experiment)


if __name__ == "__main__":
    main()
