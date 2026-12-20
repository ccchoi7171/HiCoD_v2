"""Regression checks for optional Utility signal telemetry."""

from __future__ import annotations

import torch

from hicod.utility import utility_bias
from tests.test_utility_ltx import _fixture, _model, _predict
from training.objective import joint_loss
from training.stage2.signals import capture_utility_signals


def test_capture_recovers_unscaled_target_and_excludes_invalid_values() -> None:
    output = torch.tensor([[0.25, -0.5, 7.0]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    divisor, target_scale = 4, 1.0
    with capture_utility_signals(divisor) as capture:
        bias, penalty = utility_bias(
            output,
            valid,
            mode="joint",
            loss_weight=1.0,
            beta=1.0,
            target_scale=target_scale,
        )
        # accumulated_step divides the complete per-draw loss before backward.
        ((3.0 * bias[0, 0] - 2.0 * bias[0, 1] + penalty) / divisor).backward()
    result = capture.result()
    target = result["supervision_abs_target"]
    assert target["count"] == 2
    assert target["min"] == 2.0 and target["max"] == 3.0
    assert result["prediction_mse"] == (3.25**2 + 2.5**2) / 2
    assert result["zero_prediction_mse"] == 6.5
    assert result["sign_agreement"] == 0.0
    assert result["prediction_target_cosine"] < 0
    assert result["utility_output"]["min"] == -0.5
    torch.testing.assert_close(
        torch.tensor(result["attention_bias"]["max"]), torch.tensor(0.25).tanh(), rtol=0, atol=1e-7
    )
    assert result["bf16_nonzero_fraction"] == 1.0
    assert result["bf16_preserved_nonzero_fraction"] == 1.0


def test_capture_aggregates_calls_and_zero_initialization_is_explicit() -> None:
    with capture_utility_signals(1) as capture:
        for scale in (1.0, 2.0):
            output = torch.zeros((1, 3), requires_grad=True)
            valid = torch.tensor([[True, False, True]])
            bias, penalty = utility_bias(output, valid, mode="joint", loss_weight=1.0, beta=1.0, target_scale=1.0)
            (scale * bias[valid].sum() + penalty).backward()
    result = capture.result()
    assert result["utility_output"]["count"] == 4
    assert result["utility_output"]["rms"] == 0.0
    assert result["prediction_target_cosine"] is None
    assert result["prediction_mse"] == result["zero_prediction_mse"]
    assert result["attention_bias"]["rms"] == 0.0
    assert result["supervision_abs_target"]["min"] == 1.0
    assert result["supervision_abs_target"]["max"] == 2.0
    assert result["bf16_nonzero_fraction"] == 0.0
    assert result["bf16_preserved_nonzero_fraction"] is None


def test_checkpoint_recomputation_records_each_applied_value_once() -> None:
    output = torch.tensor([[0.1, -0.2, 0.3]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])

    def loss(value: torch.Tensor) -> torch.Tensor:
        bias, penalty = utility_bias(value, valid, mode="joint", loss_weight=1.0, beta=1.0, target_scale=1.0)
        return (bias * torch.tensor([[2.0, -4.0, 9.0]])).sum() + penalty

    with capture_utility_signals(1) as capture:
        torch.utils.checkpoint.checkpoint(loss, output, use_reentrant=False).backward()
    result = capture.result()
    assert result["utility_output"]["count"] == 2
    assert result["supervision_abs_target"]["min"] == 2.0
    assert result["supervision_abs_target"]["max"] == 4.0


def test_tiny_ltx_joint_path_reports_one_valid_population() -> None:
    model, utilities = _model()
    model.transformer.get_base_model().set_gradient_checkpointing(True)
    with torch.no_grad():
        for module in utilities.values():
            module.output.weight.normal_(std=0.02)
    fixture = _fixture(model)
    with capture_utility_signals(4) as capture:
        velocity, aux = _predict(model, fixture, utility_mode="joint", return_aux=True)
        ((joint_loss(fixture[0], velocity, fixture[1]) + aux.weighted_u2) / 4).backward()
    result = capture.result()
    expected = int(aux.valid.sum())
    assert result["utility_output"]["count"] == expected
    assert result["attention_bias"]["count"] == expected
    assert result["supervision_abs_target"]["count"] == expected
    assert result["supervision_abs_target"]["max"] > 0
    assert result["bf16_preserved_nonzero_fraction"] == 1.0


if __name__ == "__main__":
    tests = sorted((name, value) for name, value in globals().items() if name.startswith("test_") and callable(value))
    for name, test in tests:
        test()
        print("PASS", name)
    print(f"{len(tests)} passed")
