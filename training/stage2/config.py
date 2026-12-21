"""Validate the Stage 2 experiment before touching data or model weights."""

from __future__ import annotations

import math
import random

import yaml

from inference.hierarchical import JointConfig
from models.lora import validate_stage_lora
from models.ltx import project_path
from training.masking import sample_mask
from training.stage2.sampling import SamplerConfig


def _keys(value: dict, names: str, section: str) -> None:
    expected = set(names.split())
    if not isinstance(value, dict) or set(value) != expected:
        keys = set(value) if isinstance(value, dict) else set()
        raise ValueError(f"Invalid {section} settings, missing {expected - keys}, unexpected {keys - expected}")


def _number(x, low: float, high: float = math.inf) -> bool:
    return type(x) in (float, int) and math.isfinite(x) and low <= x <= high


def checked_config(raw: dict) -> dict:
    """Validate the v2 schedule-conditioned Observation integration experiment."""
    from hicod.fusion import validate_fusion

    raw = dict(raw)
    raw.setdefault("render_on_error", "skip" if raw.get("overfit_manifest") else "stop")
    raw.setdefault("render_timeout", 600)
    saved_timeline = raw.pop("hierarchical", None)
    _keys(
        raw,
        """stage base_config inference_config device precision seed stage1_adapter resume output_dir
          data caption_dropout memory compression spatial_mask sampling fusion training cpu_prefetch lora
          gradient_checkpointing gradient_accumulation_steps epochs learning_rate fusion_learning_rate
          final_learning_rate weight_decay max_grad_norm batch_size save_every_samples log_every
          validate_every_epochs validation_limit short_limit long_limit overfit_manifest
          render_validation render_on_error render_timeout validation""",
        "Stage 2",
    )
    cfg = dict(raw)
    if cfg["stage"] != "stage2" or cfg["precision"] not in ("fp32", "bf16"):
        raise ValueError("Expected stage2 with fp32 or bf16")
    if type(cfg["seed"]) is not int or not 0 <= cfg["seed"] < 2**63:
        raise ValueError("Expected a nonnegative 63-bit seed")
    for name in (
        "base_config",
        "inference_config",
        "output_dir",
        "stage1_adapter",
        "resume",
    ):
        if name in ("stage1_adapter", "resume") and cfg[name] is None:
            continue
        if not isinstance(cfg[name], str) or not cfg[name]:
            raise ValueError(f"Expected a relative path for {name}")
        project_path(cfg[name])
    for name in (
        "epochs",
        "gradient_accumulation_steps",
        "batch_size",
        "save_every_samples",
        "log_every",
        "validate_every_epochs",
        "render_timeout",
    ):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"Expected a positive integer for {name}")
    for name in ("validation_limit", "short_limit", "long_limit"):
        if type(cfg[name]) is not int or cfg[name] < 0:
            raise ValueError(f"Expected a nonnegative integer for {name}")
    validate_stage_lora(cfg["lora"])
    for name in ("cpu_prefetch", "gradient_checkpointing", "render_validation"):
        if type(cfg[name]) is not bool:
            raise ValueError(f"Expected true/false for {name}")
    if cfg["render_on_error"] not in ("stop", "skip"):
        raise ValueError("render_on_error must be stop or skip")
    for name in (
        "learning_rate",
        "fusion_learning_rate",
        "max_grad_norm",
        "weight_decay",
    ):
        if not _number(cfg[name], 0) or (name != "weight_decay" and cfg[name] == 0):
            raise ValueError(f"Invalid {name}")
    minimum = cfg["final_learning_rate"]
    if minimum is not None and (not _number(minimum, 0) or minimum == 0 or minimum > cfg["learning_rate"]):
        raise ValueError("final_learning_rate must be null or lie in (0, learning_rate]")
    manifest = cfg["overfit_manifest"]
    if manifest is not None:
        if not isinstance(manifest, str) or not manifest:
            raise ValueError("overfit_manifest must be a project-relative path or null")
        project_path(manifest)
    if (
        cfg["memory"] not in ("sparse", "full")
        or cfg["compression"] != "v2"
        or not _number(cfg["caption_dropout"], 0, 1)
    ):
        raise ValueError("Use v2 compression, sparse/full memory and caption_dropout in [0,1]")
    _keys(cfg["training"], "train_lora waiting_loss", "training")
    if type(cfg["training"]["train_lora"]) is not bool:
        raise ValueError("training.train_lora must be true/false")
    if cfg["training"]["waiting_loss"] not in ("exclude", "include"):
        raise ValueError("training.waiting_loss must be exclude or include")
    data = cfg["data"]
    _keys(
        data,
        """videos captions latents conditions expected manifest staging_root groups validation_fraction
           validation_ids test_ids""",
        "data",
    )
    if data["expected"] is not None:
        _keys(data["expected"], "121f longvideos", "data.expected")
        if any(type(n) is not int or n < 0 for n in data["expected"].values()):
            raise ValueError("Expected nonnegative integer dataset sizes")
    for key in (
        "videos",
        "captions",
        "latents",
        "conditions",
        "staging_root",
        "manifest",
        "groups",
        "validation_ids",
        "test_ids",
    ):
        if data[key] is not None:
            project_path(data[key])
    mask = cfg["spatial_mask"]
    _keys(
        mask,
        "canvas_size probabilities generation_ratio all_directions symmetry_probability asymmetric_split",
        "spatial_mask",
    )
    _keys(mask["all_directions"], "generation_ratio min_margin_px", "all_directions")
    _keys(mask["symmetry_probability"], "opposite all", "symmetry_probability")
    if mask["canvas_size"] != 768 or not all(_number(p, 0, 1) for p in mask["symmetry_probability"].values()):
        raise ValueError("Expected 768px and valid mask probabilities")
    for bounds in (
        mask["generation_ratio"],
        mask["all_directions"]["generation_ratio"],
    ):
        if len(bounds) != 2 or not 0.25 <= bounds[0] <= bounds[1] <= 0.75:
            raise ValueError("Generated areas must lie in [0.25,0.75]")
    sample_mask(random.Random(0), mask)
    timeline = yaml.safe_load(project_path(cfg["inference_config"]).read_text())["hierarchical"]
    JointConfig(**timeline)
    if timeline.get("schedule_version") != "v2" or timeline.get("memory_compression") != "v2":
        raise ValueError("Stage 2 V2 requires the V2 inference schedule and Memory compression")
    if saved_timeline is not None and saved_timeline != timeline:
        raise ValueError("Saved configuration and current inference schedule disagree")
    cfg["hierarchical"] = timeline
    if SamplerConfig.from_dict(cfg["sampling"]).schedule is None:
        raise ValueError("V2 training requires sampling.schedule")
    if timeline["window_size"] != 16 or timeline["window_overlap"] != 4:
        raise ValueError("V2 scheduled training uses 16-Active windows with overlap 4")
    val = cfg["validation"]
    _keys(val, "memory_ablation", "validation")
    if type(val["memory_ablation"]) is not bool:
        raise ValueError("validation.memory_ablation must be true/false")
    validate_fusion(cfg["fusion"])
    if not cfg["fusion"]["enabled"]:
        raise ValueError("Stage 2 training requires fusion; use inference flags for no-fusion ablations")
    return cfg
