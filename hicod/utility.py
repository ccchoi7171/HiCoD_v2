"""Predict the local value of changing logit mass in the current video self-attention."""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn

if TYPE_CHECKING:
    from hicod.attention import JointAttention


_SignalRecorder = Callable[[Tensor, Tensor, Tensor, float], None]
_SIGNAL_RECORDER: ContextVar[_SignalRecorder | None] = ContextVar("hicod_utility_signal_recorder", default=None)


@contextmanager
def utility_signal_recorder(recorder: _SignalRecorder) -> Iterator[None]:
    """Install a draw-local observer without changing the Utility computation."""
    token: Token = _SIGNAL_RECORDER.set(recorder)
    try:
        yield
    finally:
        _SIGNAL_RECORDER.reset(token)


def validate_utility(cfg: dict, *, legacy: bool = False) -> None:
    fields = {
        "enabled",
        "blocks",
        "grouping",
        "width",
        "loss_weight",
        "beta",
        "target_scale",
        "query_chunk",
    }
    if legacy:
        fields.add("measurement_probability")
    if not isinstance(cfg, dict) or set(cfg) != fields:
        raise ValueError(f"Expected exactly these utility fields: {sorted(fields)}")
    if type(cfg["enabled"]) is not bool or cfg["grouping"] not in ("split", "frame"):
        raise ValueError("Expected boolean enabled and split or frame grouping")
    indices = cfg["blocks"]
    if (
        not isinstance(indices, list)
        or (cfg["enabled"] and not indices)
        or any(type(i) is not int or i < 0 for i in indices)
        or indices != sorted(set(indices))
    ):
        raise ValueError("Expected strictly increasing utility block indices")
    for key in ("width", "query_chunk"):
        if type(cfg[key]) is not int or cfg[key] < 1:
            raise ValueError(f"utility.{key} must be a positive integer")
    numeric = (("measurement_probability",) if legacy else ()) + ("loss_weight", "beta", "target_scale")
    for key in numeric:
        value = cfg[key]
        if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Invalid utility.{key}")
    if legacy and cfg["measurement_probability"] > 1:
        raise ValueError("Expected measurement_probability in [0,1]")
    if cfg["target_scale"] == 0:
        raise ValueError("Expected positive target_scale")


def utility_bias(
    u: Tensor,
    valid: Tensor,
    *,
    mode: str,
    loss_weight: float,
    beta: float,
    target_scale: float = 1.0,
    count: int | Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Use the *draw-wide* count across selected blocks, once per query/group, irrespective of heads.

    At the applied revision bias, dFM/db = g. The combined first derivative w.r.t. u is
    2*lambda/N * (u + c*g). Predictor inputs are detached upstream so this
    auxiliary signal cannot create another gradient route into DiT/LoRA features.
    The returned penalty is not an estimate of the numerical utility MSE.
    """
    if valid.shape != u.shape or valid.dtype != torch.bool:
        raise ValueError("Utility and validity must have identical shape and a boolean mask")
    u = torch.where(valid, u if u.dtype == torch.float64 else u.float(), 0.0)
    if not torch.isfinite(u).all():
        raise FloatingPointError("Non-finite valid utility")
    revision = beta * u.tanh()
    if mode == "revision":
        return revision, u.new_zeros(())
    if mode != "joint":
        raise ValueError("Unknown utility mode")
    if isinstance(count, int) and count < 0:
        raise ValueError("Utility count cannot be negative")
    n = valid.sum() if count is None else count
    denominator = torch.as_tensor(n, dtype=u.dtype, device=u.device).clamp_min(1)
    weight = loss_weight / denominator
    supervised = (2 * target_scale * weight) * (u - u.detach())
    applied = revision.detach() + supervised
    recorder = _SIGNAL_RECORDER.get()
    if recorder is not None:
        recorder(u, applied, valid, target_scale)
    return applied, weight * u.square().sum()


@dataclass(frozen=True)
class UtilityLayout:
    ids: tuple[int, ...]
    kinds: tuple[str, ...]
    key_groups: Tensor
    valid: Tensor
    owner: Tensor
    source: Tensor
    neighbours: Tensor
    features: Tensor

    @classmethod
    def build(cls, plan: JointAttention, kernels: tuple[int, ...], grouping: str) -> UtilityLayout:
        mask, sigma = plan.generation_mask, plan.active_sigmas
        if mask is None or sigma is None or mask.shape != (1, plan.active_count):
            raise ValueError("Utility requires a single window with per-token generation mask and sigma")
        device = mask.device
        n = plan.active_count
        ids: list[int] = []
        kinds: list[str] = []
        owner: list[int] = []
        keys: list[Tensor] = []
        for i, (frame, (a, b)) in enumerate(plan.active_ranges.items()):
            owner.extend([i] * (b - a))
            group = len(ids)
            if grouping == "split":
                ids.extend([frame, frame])
                kinds.extend(["observed", "generated"])
                keys.append(mask[0, a:b].long() + group)
            else:
                ids.append(frame)
                kinds.append("frame")
                keys.append(torch.full((b - a,), group, device=device, dtype=torch.long))
        offset = len(ids)
        indices = {}
        for frame, span in plan.memory_ranges.items():
            indices[span] = len(ids)
            keys.append(torch.full((span[1] - span[0],), len(ids), device=device, dtype=torch.long))
            ids.append(frame)
            kinds.append("memory")
        if len(kernels) != len(indices):
            raise ValueError("Expected one compression level per memory group")
        key_groups = torch.cat(keys)
        # N_keys x groups, never N_queries x N_keys. One membership per legal key.
        source = F.one_hot(key_groups, len(ids)).T.float()
        sizes = source.sum(1)
        source = source / sizes[:, None].clamp_min(1)
        owners = torch.tensor(owner, device=device)
        refs = torch.zeros((len(plan.active_ranges), len(ids)), dtype=torch.bool)
        for i, frame in enumerate(plan.active_ranges):
            refs[i, [indices[r] for r in plan.reference_map[frame]]] = True
        refs = refs.to(device)
        allowed = refs.clone()
        allowed[:, :offset] = refs.any(-1, keepdim=True)
        valid = (allowed & (sizes > 0))[owners][None] & mask[..., None]
        # Equal weight per permitted frame, independent of its compression or token count.
        neighbours = refs.float() / refs.sum(-1, keepdim=True).clamp_min(1)
        times = torch.tensor(ids, device=device)
        dt = times[None] - torch.tensor(list(plan.active_ranges), device=device)[:, None]
        kind = F.one_hot(
            torch.tensor([("observed", "generated", "frame", "memory").index(k) for k in kinds], device=device), 4
        )
        compression = torch.tensor([1] * offset + list(kernels), device=device).float().log2()
        sigmas = sigma.float().reshape(n)
        query_sigma = sigmas[[a for a, _ in plan.active_ranges.values()]]
        source_sigma = source[:, :n] @ (sigmas * mask[0])
        features = torch.cat(
            (
                query_sigma[:, None, None].expand(-1, len(ids), -1),
                source_sigma[None, :, None].expand(len(refs), -1, -1),
                (dt.sign() * dt.abs().log1p())[..., None],
                kind[None].expand(len(refs), -1, -1),
                compression[None, :, None].expand(len(refs), -1, -1),
            ),
            -1,
        )
        return cls(tuple(ids), tuple(kinds), key_groups, valid, owners, source, neighbours, features)


class UtilityPredictor(nn.Module):
    """A shared per-query/source MLP. All inputs precede the current attention."""

    def __init__(self, dim: int, width: int):
        super().__init__()
        self.query = nn.Linear(dim, width, bias=False)
        self.key = nn.Linear(dim, width, bias=False)
        self.value = nn.Linear(dim, width, bias=False)
        self.memory = nn.Linear(width, width, bias=False)
        self.metadata = nn.Linear(8, width)
        self.output = nn.Linear(width, 1, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, q: Tensor, k: Tensor, v: Tensor, layout: UtilityLayout, summary: str) -> Tensor:
        with torch.autocast(q.device.type, enabled=False):
            dtype = self.output.weight.dtype
            pool = layout.source.to(dtype)
            kv = self.key(pool @ k[0].to(dtype)) + self.value(pool @ v[0].to(dtype))
            context = layout.neighbours.to(dtype) @ kv
            if summary == "earliest":
                # Diagnostic only. Replace the mean by the earliest permitted frame.
                # Single-reference owners have no alternative, so use a neutral summary.
                weights = layout.neighbours
                donor = weights.argmax(-1)
                context = torch.where((weights > 0).sum(-1, keepdim=True) > 1, kv[donor], 0.0)
            elif summary == "zero":
                context = torch.zeros_like(context)
            elif summary != "normal":
                raise ValueError("Unknown memory summary intervention")
            frame = self.metadata(layout.features.to(dtype)) + kv[None] + self.memory(context)[:, None]
            query = self.query(q[:, : layout.owner.numel()].to(dtype))
            hidden = F.silu(query[:, :, None] + frame[layout.owner][None])
            return self.output(hidden).squeeze(-1).masked_fill(~layout.valid, 0)


def install_utilities(net: nn.Module, cfg: dict) -> nn.ModuleDict:
    validate_utility(cfg, legacy="measurement_probability" in cfg)
    if getattr(net, "hicod_corrections", None):
        raise ValueError("Cannot combine legacy correction and utility on the same transformer")
    if hasattr(net, "hicod_utilities"):
        if net.hicod_utility_config != cfg:
            raise ValueError("A different utility configuration is already installed")
        return net.hicod_utilities
    modules = nn.ModuleDict()
    for index in cfg["blocks"] if cfg["enabled"] else ():
        if index >= net.num_blocks:
            raise ValueError(f"Invalid utility block {index}")
        projection = net.transformer_blocks[index].attn1.to_q
        modules[str(index)] = UtilityPredictor(projection.out_features, cfg["width"]).to(
            device=projection.weight.device, dtype=torch.float32
        )
    net.add_module("hicod_utilities", modules)
    net.hicod_utility_config = copy.deepcopy(cfg)
    return modules


@dataclass
class UtilityAux:
    u: Tensor
    valid: Tensor
    bias: Tensor
    weighted_u2: Tensor
    layout: UtilityLayout
    blocks: tuple[int, ...]
    mass: tuple[dict, ...]


@dataclass
class UtilityRuntime:
    predictor: UtilityPredictor
    layout: UtilityLayout
    cfg: dict
    mode: str
    count: int
    override: Tensor | None
    summary: str
    collect: bool
    profile: bool
    capture: tuple[Tensor, ...] | None = None
    mass: dict | None = None

    def apply(self, q: Tensor, k: Tensor, v: Tensor) -> Tensor:
        # Utility supervision owns the predictor path. The original q/k/v still
        # feed attention and retain the normal FM gradient into the DiT/LoRA.
        u = self.predictor(q.detach(), k.detach(), v.detach(), self.layout, self.summary)
        valid = self.layout.valid
        bias, penalty = utility_bias(
            u,
            valid,
            mode=self.mode,
            loss_weight=self.cfg["loss_weight"],
            beta=self.cfg["beta"],
            target_scale=self.cfg["target_scale"],
            count=self.count,
        )
        if self.override is not None:
            bias = self.override.masked_fill(~valid, 0)
        if self.collect:
            self.capture = (u, bias, penalty)
        return bias
