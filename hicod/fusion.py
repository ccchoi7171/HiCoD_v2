"""Independent Observation Memory attention adapters and cooperation-aware gates."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn

_MODES = {"cafn", "constant", "no_coverage", "no_noise"}


def _inverse_softplus(value: float) -> float:
    return value + math.log(-math.expm1(-value))


def validate_fusion(cfg: dict) -> None:
    """Validate the complete V2 fusion contract without adding defaults."""
    expected = {
        "enabled",
        "mode",
        "blocks",
        "width",
        "rank",
        "gate_init",
        "value_scale",
    }
    if not isinstance(cfg, dict) or set(cfg) != expected:
        keys = set(cfg) if isinstance(cfg, dict) else set()
        raise ValueError(f"Invalid fusion settings, missing {expected - keys}, unexpected {keys - expected}")
    if type(cfg["enabled"]) is not bool or cfg["mode"] not in _MODES:
        raise ValueError("Expected a boolean fusion toggle and a supported mode")
    blocks = cfg["blocks"]
    if (
        not isinstance(blocks, list)
        or any(type(i) is not int or i < 0 for i in blocks)
        or len(set(blocks)) != len(blocks)
    ):
        raise ValueError("Fusion blocks must be unique nonnegative indices")
    for name in ("width", "rank"):
        if type(cfg[name]) is not int or cfg[name] < 1:
            raise ValueError(f"Fusion {name} must be a positive integer")
    for name in ("gate_init", "value_scale"):
        value = cfg[name]
        if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Fusion {name} must be finite and positive")


class _ResidualAdapter(nn.Module):
    """LoRA-shaped residual projection with a stable identity initialization."""

    def __init__(self, dim: int, rank: int) -> None:
        super().__init__()
        self.down = nn.Linear(dim, rank, bias=False)
        self.up = nn.Linear(rank, dim, bias=False)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, value: Tensor) -> Tensor:
        hidden = F.linear(value, self.down.weight.to(value.dtype))
        return value + F.linear(hidden, self.up.weight.to(value.dtype))


class CooperationGate(nn.Module):
    """One positive Memory coefficient per Active frame and DiT block."""

    def __init__(self, mode: str, width: int, initial: float) -> None:
        super().__init__()
        self.mode = mode
        if mode == "constant":
            self.raw = nn.Parameter(torch.tensor(_inverse_softplus(initial), dtype=torch.float32))
            self.mlp = None
        else:
            self.raw = None
            self.mlp = nn.Sequential(nn.Linear(7, width), nn.SiLU(), nn.Linear(width, 1))
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.constant_(self.mlp[-1].bias, _inverse_softplus(initial))

    def forward(self, context: Tensor) -> Tensor:
        if context.ndim != 2 or context.shape[1] != 7:
            raise ValueError("CAFN context must be [active_frames,7]")
        if self.mode == "constant":
            assert self.raw is not None
            return F.softplus(self.raw).expand(context.shape[0])
        features = context
        if self.mode == "no_coverage":
            features = torch.cat((torch.zeros_like(context[:, :2]), context[:, 2:]), dim=-1)
        elif self.mode == "no_noise":
            # Neighbor-validity bits are part of the sigma condition too.
            features = torch.cat((context[:, :2], torch.zeros_like(context[:, 2:])), dim=-1)
        assert self.mlp is not None
        return F.softplus(self.mlp(features.float()).squeeze(-1))


class FusionBlock(nn.Module):
    """Block-local Memory K/V adapters and cooperation-aware gate."""

    def __init__(
        self,
        dim: int,
        rank: int,
        width: int,
        mode: str,
        gate_init: float,
        value_scale: float,
    ) -> None:
        super().__init__()
        self.key = _ResidualAdapter(dim, rank)
        self.value = _ResidualAdapter(dim, rank)
        self.gate = CooperationGate(mode, width, gate_init)
        self.value_scale = float(value_scale)


@dataclass
class FusionRuntime:
    module: FusionBlock
    context: Tensor
    memory_hidden: Tensor
    attention: nn.Module
    stats: dict | None = None
    block: int = -1

    def gates(self) -> Tensor:
        return self.module.gate(self.context)

    def key_value(self) -> tuple[Tensor, Tensor]:
        """Project immutable Memory only to K/V for this block."""
        to_k = getattr(self.attention.to_k, "base_layer", self.attention.to_k)
        to_v = getattr(self.attention.to_v, "base_layer", self.attention.to_v)
        key = self.attention.k_norm(to_k(self.memory_hidden))
        value = to_v(self.memory_hidden)
        return self.module.key(key), self.module.value(value) * self.module.value_scale

    def record(self, gates: Tensor, active_output: Tensor, memory_output: Tensor) -> None:
        if self.stats is None:
            return
        active_rms = active_output.float().square().mean().sqrt()
        memory_rms = memory_output.float().square().mean().sqrt()
        self.stats[self.block] = {
            "gate_mean": gates.float().mean().detach(),
            "gate_min": gates.float().min().detach(),
            "gate_max": gates.float().max().detach(),
            "active_rms": active_rms.detach(),
            "memory_rms": memory_rms.detach(),
            "memory_active_ratio": (memory_rms / active_rms.clamp_min(1e-12)).detach(),
        }


def install_fusion(net: nn.Module, cfg: dict) -> nn.ModuleDict:
    """Install V2 modules without changing the frozen backbone's parameters."""
    validate_fusion(cfg)
    if hasattr(net, "hicod_fusion"):
        raise RuntimeError("Fusion modules are already installed")
    blocks = cfg["blocks"] or list(range(len(net.transformer_blocks)))
    if any(index >= len(net.transformer_blocks) for index in blocks):
        raise ValueError("Fusion block index is outside the video Transformer")
    modules = nn.ModuleDict()
    if cfg["enabled"]:
        for index in blocks:
            projection = net.transformer_blocks[index].attn1.to_q
            dim = projection.out_features
            modules[str(index)] = FusionBlock(
                dim,
                cfg["rank"],
                cfg["width"],
                cfg["mode"],
                float(cfg["gate_init"]),
                float(cfg["value_scale"]),
            ).to(device=projection.weight.device, dtype=torch.float32)
    net.add_module("hicod_fusion", modules)
    net.hicod_fusion_config = copy.deepcopy(cfg)
    return modules
