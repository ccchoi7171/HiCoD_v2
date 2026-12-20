"""Prepare and run the isolated 80-Short/20-Long memorization experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import replace
from pathlib import Path

import yaml

from models.ltx import project_path
from training.stage1.index import Sample, build_index
from training.stage2.sampling import SamplerConfig, epoch_counts

COUNTS = {"121f": 80, "longvideos": 20}
DEFAULT = "outputs/overfit100"
PATHS = {
    "videos": "dataset/videos",
    "captions": "dataset/captions",
    "latents": "cache/videos",
    "conditions": "cache/captions",
}


def _experiment(value: str) -> Path:
    path = project_path(value)
    if path.parent != project_path("outputs") or path.name in {"stage1", "stage2", "checkpoints"}:
        raise ValueError("Use a separate experiment directory directly under outputs/")
    return path


def select_originals(samples: list[Sample], seed: int) -> list[Sample]:
    """Select train-only clips, with distinct known parent groups across both subsets."""

    def order(sample: Sample) -> bytes:
        return hashlib.sha256(f"{seed}/overfit100/{sample.subset}/{sample.group}/{sample.id}".encode()).digest()

    selected = []
    used: set[str] = set()
    for subset, count in COUNTS.items():
        remaining = count
        for sample in sorted((s for s in samples if s.subset == subset and s.split == "train"), key=order):
            if sample.group not in used:
                selected.append(sample)
                used.add(sample.group)
                remaining -= 1
                if not remaining:
                    break
        if remaining:
            raise ValueError(f"Need {count} distinct train groups from {subset}")
    return selected


def _config(stage: str, root: str) -> dict:
    cfg = yaml.safe_load(project_path(f"configs/{stage}.yaml").read_text())
    cfg["output_dir"] = f"{root}/{stage}"
    cfg["resume"] = None
    cfg["data"].update(
        {key: f"{root}/{suffix}" for key, suffix in PATHS.items()},
        expected=COUNTS,
        manifest=None,
        groups=None,
        validation_ids=None,
        test_ids=None,
        staging_root=f"{root}/cache/staging",
        validation_fraction=0.0,
    )
    if stage == "stage2":
        cfg["stage1_adapter"] = f"{root}/stage1/best.safetensors"
        # Use all 100 train originals in the dedicated memorization run.
        cfg["sampling"]["short_per_long"] = COUNTS["121f"] / COUNTS["longvideos"]
    return cfg


def prepare(value: str = DEFAULT) -> dict:
    experiment = _experiment(value)
    if experiment.exists():
        raise ValueError(f"Refusing to overwrite {value}")
    cfg = yaml.safe_load(project_path("configs/stage1.yaml").read_text())
    samples, report = build_index(cfg)
    return _prepare(experiment, select_originals(samples, cfg["seed"]), report["fingerprint"])


def _prepare(experiment: Path, selected: list[Sample], production_fingerprint: str) -> dict:
    root = experiment.relative_to(project_path(".")).as_posix()
    if experiment != _experiment(root) or any(s.split != "train" for s in selected):
        raise ValueError("Only production train originals may enter the isolated experiment")
    experiment.mkdir(parents=True, exist_ok=False)
    configs = experiment / "configs"
    configs.mkdir()
    for s in selected:
        s.assert_unchanged()
        for role, source in zip(PATHS, (s.video, s.caption, s.latent, s.condition), strict=True):
            destination = experiment / PATHS[role] / s.subset / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            with source.open("rb") as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
            if destination.stat().st_size != source.stat().st_size:
                raise OSError(f"Incomplete overfit copy of {s.id}")
        s.assert_unchanged()
    for stage in ("stage1", "stage2"):
        (configs / f"{stage}.yaml").write_text(yaml.safe_dump(_config(stage, root), sort_keys=False))
    samples, report = build_index(_config("stage1", root))
    if {x.group for x in samples} != {x.group for x in selected} or len(samples) != len(selected):
        raise ValueError("The copied dataset does not match the selected production groups")
    catalog = {
        "production_fingerprint": production_fingerprint,
        "fingerprint": report["fingerprint"],
        "members": report["members"],
    }
    (experiment / "selection.json").write_text(json.dumps(catalog, indent=2))
    return check(root)


def _load(value: str, stage: str):
    directory = _experiment(value)
    root = directory.relative_to(project_path(".")).as_posix()
    cfg = yaml.safe_load((directory / f"configs/{stage}.yaml").read_text())
    expected = _config(stage, root)
    for key in ("stage", "output_dir", "data", "stage1_adapter", "resume"):
        if cfg.get(key) != expected.get(key):
            raise ValueError(f"Invalid isolated experiment {key}")
    for path in [cfg["output_dir"], *[cfg["data"][key] for key in PATHS]]:
        if not project_path(path).is_relative_to(directory):
            raise ValueError("Overfit path leaves its experiment")
    catalog = json.loads((directory / "selection.json").read_text())
    samples, report = build_index(cfg)
    if (
        report["fingerprint"] != catalog["fingerprint"]
        or report["members"] != catalog["members"]
        or report["groups"] != sum(COUNTS.values())
        or any(s.split != "train" for s in samples)
    ):
        raise ValueError("Overfit dataset, source groups or membership changed after preparation")
    # Reuse training originals for a fixed memorization metric only in this explicit entry point.
    report["overfit_validation_reuses_train"] = True
    return cfg, ([*samples, *(replace(s, split="validation") for s in samples)], report)


def check(value: str = DEFAULT) -> dict:
    one, (_, report) = _load(value, "stage1")
    two, _ = _load(value, "stage2")
    long, short = epoch_counts(COUNTS["longvideos"], COUNTS["121f"], SamplerConfig.from_dict(two["sampling"]))
    return {
        "experiment": value,
        "counts": COUNTS,
        "groups": report["groups"],
        "fingerprint": report["fingerprint"],
        "stage1_samples_per_epoch": COUNTS["121f"] + one["long_repeats"] * COUNTS["longvideos"],
        "stage2_samples_per_epoch": long + short,
        "stage2_short_per_epoch": short,
        "validation_reuses_train": True,
    }


def run_stage(value: str, stage: str, *, dry_run: bool, validate: bool, epochs: int | None, resume: str | None) -> None:
    cfg, view = _load(value, stage)
    if epochs is not None:
        cfg["epochs"] = epochs
    if resume:
        if project_path(resume).parent != project_path(cfg["output_dir"]):
            raise ValueError("Resume must belong to this experiment and stage")
        cfg["resume"] = resume
    if stage == "stage1":
        from training.stage1.runner import run as stage1

        stage1(cfg, dry_run=dry_run, validate=validate, _overfit_index=view)
    else:
        from training.stage2.runner import run as stage2

        if resume:
            cfg["stage1_adapter"] = None
        elif project_path(cfg["stage1_adapter"]).parent != _experiment(value) / "stage1":
            raise ValueError("Use the isolated Stage 1 Best")
        stage2(cfg, dry_run=dry_run, validate=validate, _overfit_index=view)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("action", choices=("prepare", "check", "stage1", "stage2"))
    parser.add_argument("--experiment", default=DEFAULT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--validate", action="store_true")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--resume")
    args = parser.parse_args()
    if args.action in ("prepare", "check"):
        if args.dry_run or args.validate or args.epochs is not None or args.resume is not None:
            parser.error("prepare and check only accept --experiment")
        result = prepare(args.experiment) if args.action == "prepare" else check(args.experiment)
        print(json.dumps(result, indent=2))
    else:
        run_stage(
            args.experiment,
            args.action,
            dry_run=args.dry_run,
            validate=args.validate,
            epochs=args.epochs,
            resume=args.resume,
        )


if __name__ == "__main__":
    main()
