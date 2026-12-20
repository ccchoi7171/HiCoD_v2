"""Video-only LoRA contract shared by Stage 1, Stage 2 and portable adapters."""

from __future__ import annotations

import json
import re

import torch
from ltx_trainer.training_strategies.shared_config import LoraConfig

ATTENTION = tuple(f"attn{i}.{projection}" for i in (1, 2) for projection in ("to_k", "to_q", "to_v", "to_out.0"))
FFN = ("ff.net.0.proj", "ff.net.2")
ADALN = "adaln_single.linear"
_SETTINGS = {"rank": 128, "alpha": 128, "dropout": 0.0, "ffn_rank": 64, "ffn_alpha": 64}


def validate_stage_lora(settings: dict) -> None:
    if settings != _SETTINGS or any(type(settings[k]) is not int for k in _SETTINGS if k != "dropout"):
        raise ValueError("Expected video LoRA 128/128 for attention and AdaLN, 64/64 for FFN, zero dropout")
    if type(settings["dropout"]) not in (int, float):
        raise ValueError("Expected numeric LoRA dropout")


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
            rank_pattern={re.escape(name): settings["ffn_rank"] for name in FFN},
            alpha_pattern={re.escape(name): settings["ffn_alpha"] for name in FFN},
        )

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
            pair = (_SETTINGS["ffn_rank"], _SETTINGS["ffn_alpha"]) if name.endswith(FFN) else (self.rank, self.alpha)
            if (layer.r["default"], layer.lora_alpha["default"]) != pair:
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
        if saved != MixedVideoLoRA.from_settings(_SETTINGS):
            raise ValueError("Incomplete or incompatible mixed video LoRA metadata")
        return saved
    return LoraConfig.model_validate(data)
