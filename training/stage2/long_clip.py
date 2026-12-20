"""Shared adapter initialization and legacy prefix helpers for CachedDataset callers.

Stage 2 training uses active.read_draw and active.prepare on global IDs.
"""

from pathlib import Path

from torch import Tensor, nn

from hicod.denoising import training_pair
from hicod.dit import JointInput
from hicod.memory import build_observation_memory
from models.ltx import LTXVideo
from training.observation import encode_bank
from training.stage2.sampling import Stage2Layout


def load_adapter(
    model: LTXVideo, *, stage1_adapter: str | Path | None = None, resume: str | Path | None = None
) -> nn.Module:
    """Load one trainable LoRA before creating the optimizer.

    A fresh stage starts from Stage 1 weights only. For a Stage 2 resume, restore
    its paired optimizer and RNG state with training.trainer.resume afterwards.
    """
    if (stage1_adapter is None) == (resume is None):
        raise ValueError("Choose exactly one Stage 1 adapter or Stage 2 resume checkpoint")
    return model.load_transformer(
        train_lora=True, adapter_path=stage1_adapter if resume is None else resume, inherit_lora_rank=True
    )


def prepare_pair(
    model: LTXVideo, item: dict, layout: Stage2Layout, sigmas: Tensor, noise: Tensor
) -> tuple[JointInput, Tensor]:
    """Build references in original video time, including the real right flank."""
    ids = layout.indices
    if tuple(item["mask_metadata"]["latent_range"]) != (0, ids[-1] + layout.radius + 1):
        raise ValueError("Load a Stage 2 prefix with dataset.load_clip(..., layout=layout)")
    bank = encode_bank(model, item)
    memory = build_observation_memory(bank, None, ids, ids, noise.device, clip_radius=layout.radius)
    return training_pair(model, bank, item["gt"], ids, sigmas, noise, memory=memory)
