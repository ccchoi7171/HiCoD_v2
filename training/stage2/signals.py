"""Optional single-backward telemetry for the joint Utility learning signal."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
from torch import Tensor

from hicod.utility import utility_signal_recorder


def _distribution(values: Tensor) -> dict:
    values = values.float().reshape(-1)
    if not values.numel():
        return {
            "count": 0,
            "min": None,
            "max": None,
            "mean": None,
            "abs_mean": None,
            "rms": None,
            "p50": None,
            "p90": None,
            "p99": None,
        }
    if not torch.isfinite(values).all():
        raise FloatingPointError("Non-finite Utility telemetry")
    quantiles = torch.quantile(values, values.new_tensor([0.5, 0.9, 0.99]))
    return {
        "count": values.numel(),
        "min": values.min().item(),
        "max": values.max().item(),
        "mean": values.mean().item(),
        "abs_mean": values.abs().mean().item(),
        "rms": values.square().mean().sqrt().item(),
        "p50": quantiles[0].item(),
        "p90": quantiles[1].item(),
        "p99": quantiles[2].item(),
    }


@dataclass
class UtilitySignalCapture:
    """Collect detached values only when the normal backward reaches an applied Bias."""

    divisor: int
    _outputs: list[Tensor] = field(default_factory=list)
    _biases: list[Tensor] = field(default_factory=list)
    _targets: list[Tensor] = field(default_factory=list)
    _bf16_biases: list[Tensor] = field(default_factory=list)

    def __post_init__(self) -> None:
        if type(self.divisor) is not int or self.divisor < 1:
            raise ValueError("Utility telemetry divisor must be a positive integer")

    def record(self, output: Tensor, bias: Tensor, valid: Tensor, target_scale: float) -> None:
        if output.shape != bias.shape or valid.shape != output.shape or valid.dtype != torch.bool:
            raise ValueError("Utility telemetry tensors must align")
        # Backward is scaled by accumulated_step. Recover the per-draw FM
        # derivative before constructing the equivalent target -c*dFM/db.
        output = output.detach()
        bias_value = bias.detach()
        mask = valid.detach()

        def receive(gradient: Tensor) -> None:
            selected_output = output[mask].float().cpu()
            selected_bias = bias_value[mask].float().cpu()
            target = (-float(target_scale) * self.divisor * gradient.detach()[mask].float()).cpu()
            self._outputs.append(selected_output)
            self._biases.append(selected_bias)
            self._targets.append(target)
            self._bf16_biases.append(selected_bias.to(torch.bfloat16).float())

        bias.register_hook(receive)

    def result(self) -> dict:
        def joined(values: list[Tensor]) -> Tensor:
            return torch.cat(values) if values else torch.empty(0)

        output, bias, target, bf16 = map(joined, (self._outputs, self._biases, self._targets, self._bf16_biases))
        original_nonzero = bias != 0
        cast_nonzero = bf16 != 0
        preserved = cast_nonzero[original_nonzero].float().mean().item() if original_nonzero.any() else None
        informative = target != 0
        norm = output.norm() * target.norm()
        return {
            "utility_output": _distribution(output),
            "attention_bias": _distribution(bias),
            "attention_bias_bf16": _distribution(bf16),
            "supervision_abs_target": _distribution(target.abs()),
            "prediction_mse": (output - target).square().mean().item() if target.numel() else None,
            "zero_prediction_mse": target.square().mean().item() if target.numel() else None,
            "prediction_target_cosine": (output.dot(target) / norm).item() if norm > 0 else None,
            "sign_agreement": (
                (output[informative].sign() == target[informative].sign()).float().mean().item()
                if informative.any()
                else None
            ),
            "bf16_nonzero_fraction": cast_nonzero.float().mean().item() if cast_nonzero.numel() else None,
            "bf16_preserved_nonzero_fraction": preserved,
        }


@contextmanager
def capture_utility_signals(divisor: int) -> Iterator[UtilitySignalCapture]:
    """Capture one or more draws while preserving the existing forward/backward."""
    capture = UtilitySignalCapture(divisor)
    with utility_signal_recorder(capture.record):
        yield capture
