"""Video-only LoRA contract shared by Stage 1, Stage 2 and portable adapters."""

from __future__ import annotations

import json
import re

import torch
from ltx_trainer.training_strategies.shared_config import LoraConfig

ATTENTION = tuple(f"attn{i}.{projection}" for i in (1, 2) for projection in ("to_k", "to_q", "to_v", "to_out.0"))
SELF_ATTENTION = tuple(name for name in ATTENTION if name.startswith("attn1."))
CROSS_ATTENTION = tuple(name for name in ATTENTION if name.startswith("attn2."))
FFN = ("ff.net.0.proj", "ff.net.2")
ADALN = "adaln_single.linear"
_OPTIONAL = {
    "self_rank",
    "self_alpha",
    "cross_rank",
    "cross_alpha",
    "text_rank",
    "text_alpha",
    "adaln_rank",
    "adaln_alpha",
    "ffn_rank",
    "ffn_alpha",
}
_REQUIRED = {"rank", "alpha", "dropout"}


def validate_stage_lora(settings: dict) -> None:
    if not isinstance(settings, dict) or not _REQUIRED <= settings.keys() or settings.keys() - _REQUIRED - _OPTIONAL:
        raise ValueError(f"Expected LoRA fields {_REQUIRED} and optional per-module overrides {_OPTIONAL}")
    if any(
        type(settings[key]) is not int or settings[key] < (2 if key.endswith("rank") else 1)
        for key in settings
        if key != "dropout"
    ):
        raise ValueError("LoRA ranks must be integers >= 2 and alphas must be integers >= 1")
    if type(settings["dropout"]) not in (int, float) or not 0 <= settings["dropout"] <= 1:
        raise ValueError("LoRA dropout must lie in [0, 1]")
    for suffix in ("rank", "alpha"):
        if f"cross_{suffix}" in settings and f"text_{suffix}" in settings:
            raise ValueError(f"Use text_{suffix}; cross_{suffix} is a legacy alias")


def _pair(settings: dict, group: str) -> tuple[int, int]:
    aliases = ("text", "cross") if group == "cross" else (group,)

    def value(suffix: str) -> int:
        return next(
            (settings[f"{name}_{suffix}"] for name in aliases if f"{name}_{suffix}" in settings),
            settings[suffix],
        )

    return value("rank"), value("alpha")


def _patterns(settings: dict, index: int) -> dict[str, int]:
    patterns = {}
    for group, targets in (
        ("self", SELF_ATTENTION),
        ("cross", CROSS_ATTENTION),
        ("adaln", (ADALN,)),
        ("ffn", FFN),
    ):
        value = _pair(settings, group)[index]
        default = settings[("rank", "alpha")[index]]
        if value != default:
            patterns.update({re.escape(name): value for name in targets})
    return patterns


def _complete_patterns(patterns: dict[str, int]) -> bool:
    for targets in (SELF_ATTENTION, CROSS_ATTENTION, (ADALN,), FFN):
        keys = {re.escape(name) for name in targets}
        present = keys & patterns.keys()
        if present and (len(present) != len(targets) or len({patterns[key] for key in present}) != 1):
            return False
    return True


class MixedVideoLoRA(LoraConfig):
    """The pinned trainer's scalar LoRA config plus PEFT's per-module overrides."""

    rank_pattern: dict[str, int]
    alpha_pattern: dict[str, int]

    @classmethod
    def from_settings(cls, settings: dict) -> MixedVideoLoRA:
        validate_stage_lora(settings)
        return cls(
            rank=settings["rank"],
            alpha=settings["alpha"],
            dropout=settings["dropout"],
            target_modules=[*ATTENTION, ADALN, *FFN],
            rank_pattern=_patterns(settings, 0),
            alpha_pattern=_patterns(settings, 1),
        )

    def pair_for(self, name: str) -> tuple[int, int]:
        suffix = next(
            (target for target in (*ATTENTION, ADALN, *FFN) if name.endswith(target)),
            None,
        )
        if suffix is None:
            raise ValueError(f"Unknown video LoRA target {name}")
        key = re.escape(suffix)
        rank = self.rank_pattern.get(key, self.rank)
        alpha = self.alpha_pattern.get(key, self.alpha)
        if type(rank) is not int or type(alpha) is not int:
            raise ValueError("LoRA rank and alpha metadata must be integers")
        return rank, alpha

    def attach(self, base: torch.nn.Module) -> torch.nn.Module:
        from peft import LoraConfig as PeftLoraConfig
        from peft import get_peft_model

        # Exact paths also catch a missing projection in just one transformer block.
        expected = {ADALN} | {
            f"transformer_blocks.{i}.{suffix}"
            for i in range(len(base.transformer_blocks))
            for suffix in (*ATTENTION, *FFN)
        }
        adapter = get_peft_model(
            base,
            PeftLoraConfig(
                r=self.rank,
                lora_alpha=self.alpha,
                lora_dropout=self.dropout,
                target_modules=self.target_modules,
                rank_pattern=self.rank_pattern,
                alpha_pattern=self.alpha_pattern,
                init_lora_weights=True,
            ),
        )
        actual = {name for name, module in base.named_modules() if hasattr(module, "lora_A")}
        if actual != expected:
            raise ValueError(f"Incorrect video LoRA coverage. Missing {expected - actual}, extra {actual - expected}")
        for name in actual:
            layer = base.get_submodule(name)
            if (layer.r["default"], layer.lora_alpha["default"]) != self.pair_for(name):
                raise ValueError(f"Incorrect LoRA rank or alpha for {name}")
        return adapter


def read_adapter_lora(encoded: str) -> LoraConfig:
    """Reject incomplete mixed metadata before it can silently change the scale."""
    data = json.loads(encoded)
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a nonempty LoRA metadata object")
    targets = data.get("target_modules")
    if "rank_pattern" in data or "alpha_pattern" in data or (isinstance(targets, list) and ADALN in targets):
        saved = MixedVideoLoRA.model_validate(data, strict=True)
        expected_targets = [*ATTENTION, ADALN, *FFN]
        allowed = {re.escape(name) for name in expected_targets}
        if (
            saved.target_modules != expected_targets
            or set(saved.rank_pattern) - allowed
            or set(saved.alpha_pattern) - allowed
            or not _complete_patterns(saved.rank_pattern)
            or not _complete_patterns(saved.alpha_pattern)
            or any(value < 2 for value in saved.rank_pattern.values())
            or any(value < 1 for value in saved.alpha_pattern.values())
        ):
            raise ValueError("Incomplete or incompatible mixed video LoRA metadata")
        return saved
    return LoraConfig.model_validate(data)
