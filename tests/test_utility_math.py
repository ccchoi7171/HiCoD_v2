"""Independent mathematical checks for Stage 2 reference-utility learning.

This module deliberately does not use pytest helpers.  Every test is a plain
function, so it is both pytest-compatible and directly executable.  The dense
attention and explicit-MSE objectives below are test-only reference equations;
they never call the production implementation to manufacture expected values.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from ltx_core.model.transformer.rope import LTXRopeType

from hicod.attention import JointAttention, joint_attention
from hicod.utility import utility_bias

SEED = 0x51A6E2
FP64_ATOL = 1e-9
FP64_RTOL = 1e-7
RESULTS: dict[str, Any] = {"seed": SEED, "device": "cpu", "cases": {}}


def _close(actual: torch.Tensor, expected: torch.Tensor, *, atol: float, rtol: float) -> float:
    torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    return float((actual.detach().double() - expected.detach().double()).abs().max().item())


def _clones(values: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    return tuple(value.detach().clone().requires_grad_() for value in values)


def _grads(loss: torch.Tensor, values: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
    result = torch.autograd.grad(loss, values, allow_unused=True)
    return tuple(torch.zeros_like(value) if grad is None else grad for value, grad in zip(values, result))


def _toy_features(
    params: tuple[torch.Tensor, ...], x: torch.Tensor, source: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared nonlinear feature, explicit LoRA branch, and utility predictor."""
    base, lora_a, lora_b, q_proj, k_proj, v_proj, predictor, _ = params
    adapted = base + lora_a @ lora_b
    hidden = torch.tanh(x @ adapted)
    query = torch.sin(hidden @ q_proj)
    key = torch.tanh(source @ k_proj)
    value = torch.cos(source @ v_proj)
    pair = torch.tanh(query[:, None, :] + key[None, :, :])
    # Predictor features are observations of the DiT state, not an auxiliary
    # gradient route into the shared/LoRA feature producer.
    utility_per_key = pair.detach() @ predictor
    return hidden, query, value, utility_per_key.squeeze(-1)


def _toy_fm(
    params: tuple[torch.Tensor, ...],
    hidden: torch.Tensor,
    query: torch.Tensor,
    value: torch.Tensor,
    source: torch.Tensor,
    key_groups: torch.Tensor,
    allowed: torch.Tensor,
    bias: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    _, _, _, _, k_proj, _, _, downstream = params
    key = torch.tanh(source @ k_proj)
    scores = query @ key.T / math.sqrt(query.shape[-1])
    scores = scores + bias.gather(1, key_groups.expand(bias.shape[0], -1))
    weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
    attended = weights @ value
    velocity = torch.sin(attended @ downstream) + 0.17 * hidden
    return (velocity - target).square().mean()


def _case(seed: int, *, dtype: torch.dtype = torch.float64, force_empty: bool = False):
    generator = torch.Generator().manual_seed(seed)
    rows = 1 + seed % 4
    groups = 1 + (seed // 3) % 4
    width = 2 + (seed // 7) % 4
    keys = groups + (seed % 3)
    rank = 1 + seed % 2
    key_groups = torch.arange(keys) % groups
    key_groups = key_groups[torch.randperm(keys, generator=generator)]
    allowed = torch.rand((rows, keys), generator=generator) > 0.30
    for row in range(rows):
        if not bool(allowed[row].any()):
            allowed[row, row % keys] = True
    valid = torch.zeros((rows, groups), dtype=torch.bool)
    for group in range(groups):
        valid[:, group] = allowed[:, key_groups == group].any(-1)
    generation = torch.rand(rows, generator=generator) > 0.25
    valid &= generation[:, None]
    if force_empty:
        valid.zero_()
    x = torch.randn((rows, width), generator=generator, dtype=dtype)
    source = torch.randn((keys, width), generator=generator, dtype=dtype)
    target = torch.randn((rows, width), generator=generator, dtype=dtype)
    values = (
        torch.randn((width, width), generator=generator, dtype=dtype) / width,
        torch.randn((width, rank), generator=generator, dtype=dtype) / width,
        torch.randn((rank, width), generator=generator, dtype=dtype) / width,
        torch.randn((width, width), generator=generator, dtype=dtype) / width,
        torch.randn((width, width), generator=generator, dtype=dtype) / width,
        torch.randn((width, width), generator=generator, dtype=dtype) / width,
        torch.randn((width, 1), generator=generator, dtype=dtype) / width,
        torch.randn((width, width), generator=generator, dtype=dtype) / width,
    )
    return values, x, source, target, key_groups, allowed, valid


def _explicit_and_surrogate(seed: int, *, target_scale: float = 1.0, force_empty: bool = False):
    values, x, source, target, key_groups, allowed, valid = _case(seed, force_empty=force_empty)
    loss_weight = 0.15 + (seed % 11) * 0.07

    explicit_params = _clones(values)
    hidden, query, value, utility_keys = _toy_features(explicit_params, x, source)
    groups = valid.shape[1]
    utility = torch.zeros((valid.shape[0], groups), dtype=x.dtype)
    for group in range(groups):
        utility[:, group] = utility_keys[:, key_groups == group].mean(-1)
    if seed % 5 == 0:
        utility = utility * 0.0
    beta = 0.37
    b0 = torch.where(valid, beta * utility.detach().tanh(), 0.0).requires_grad_()
    fm = _toy_fm(explicit_params, hidden, query, value, source, key_groups, allowed, b0, target)
    g = torch.autograd.grad(fm, b0, retain_graph=True)[0].detach()
    count = valid.sum()
    if count.item():
        reference = fm + loss_weight * (
            torch.where(valid, utility + target_scale * g, torch.zeros_like(utility)).square().sum() / count
        )
    else:
        reference = fm
    reference_grad = _grads(reference, explicit_params)

    surrogate_params = _clones(values)
    hidden2, query2, value2, utility_keys2 = _toy_features(surrogate_params, x, source)
    utility2 = torch.zeros_like(utility)
    for group in range(groups):
        utility2[:, group] = utility_keys2[:, key_groups == group].mean(-1)
    if seed % 5 == 0:
        utility2 = utility2 * 0.0
    bias, weighted_u2 = utility_bias(
        utility2,
        valid,
        mode="joint",
        loss_weight=loss_weight,
        beta=beta,
        target_scale=target_scale,
    )
    fm2 = _toy_fm(surrogate_params, hidden2, query2, value2, source, key_groups, allowed, bias, target)
    surrogate_grad = _grads(fm2 + weighted_u2, surrogate_params)
    return fm, fm2, reference_grad, surrogate_grad, g, valid


def test_fixed_hand_example_matches_explicit_mse_gradient() -> None:
    utility = torch.tensor([[0.25, -0.50]], dtype=torch.float64, requires_grad=True)
    valid = torch.tensor([[True, True]])
    loss_weight, target_scale = 0.8, 1.3
    bias, penalty = utility_bias(
        utility, valid, mode="joint", loss_weight=loss_weight, beta=0.7, target_scale=target_scale
    )
    # Hand objective L_FM(b) = 2*b0 - 3*b1; therefore g = [2, -3].
    loss = 2.0 * bias[0, 0] - 3.0 * bias[0, 1] + penalty
    actual = torch.autograd.grad(loss, utility)[0]
    g = torch.tensor([[2.0, -3.0]], dtype=torch.float64)
    expected = (2.0 * loss_weight / 2.0) * (utility.detach() + target_scale * g)
    error = _close(actual, expected, atol=FP64_ATOL, rtol=FP64_RTOL)
    _close(bias, 0.7 * utility.detach().tanh(), atol=0, rtol=0)
    RESULTS["cases"]["fixed_hand"] = {"max_gradient_error": error, "gradient": actual.tolist()}


def test_fp64_surrogate_matches_explicit_reference_on_128_heterogeneous_cases() -> None:
    maximum = 0.0
    empty = 0
    one_group = 0
    for index in range(128):
        fm, fm2, reference_grad, surrogate_grad, _, valid = _explicit_and_surrogate(
            SEED + index, target_scale=1.0 + 0.25 * (index % 3), force_empty=index % 31 == 0
        )
        maximum = max(maximum, _close(fm2, fm, atol=0.0, rtol=0.0))
        for actual, expected in zip(surrogate_grad, reference_grad):
            maximum = max(maximum, _close(actual, expected, atol=FP64_ATOL, rtol=FP64_RTOL))
        empty += int(not bool(valid.any()))
        one_group += int(valid.shape[-1] == 1)
    assert empty >= 4 and one_group >= 20
    RESULTS["cases"]["fp64_random"] = {
        "count": 128,
        "empty": empty,
        "one_group": one_group,
        "max_error": maximum,
        "atol": FP64_ATOL,
        "rtol": FP64_RTOL,
    }


def test_intentional_surrogate_bugs_are_detected() -> None:
    utility = torch.tensor([[0.4, -0.2, 0.1]], dtype=torch.float64, requires_grad=True)
    valid = torch.ones_like(utility, dtype=torch.bool)
    g = torch.tensor([[0.7, -0.6, 0.3]], dtype=torch.float64)
    lam, count = 0.9, valid.sum()
    expected = 2 * lam * (utility.detach() + g) / count

    variants = {
        "wrong_sign": (-2 * lam / count) * (utility - utility.detach()),
        "missing_factor_two": (lam / count) * (utility - utility.detach()),
        "missing_count": (2 * lam) * (utility - utility.detach()),
        "wrong_detach": (2 * lam / count) * (utility.detach() - utility.detach()),
    }
    gaps = {}
    for name, bad_bias in variants.items():
        bad_loss = (bad_bias * g).sum() + lam * utility.square().sum() / count
        actual = torch.autograd.grad(bad_loss, utility, retain_graph=True)[0]
        gap = float((actual - expected).abs().max())
        assert gap > 1e-3, f"intentional {name} bug escaped the oracle"
        gaps[name] = gap
    RESULTS["cases"]["mutation_sensitivity"] = gaps


def test_bias_finite_difference_predicts_direction_and_linear_range() -> None:
    generator = torch.Generator().manual_seed(SEED + 911)
    errors: dict[str, list[float]] = {"1e-5": [], "1e-3": [], "5e-2": [], "1": []}
    direction_hits = 0
    trials = 120
    for _ in range(trials):
        logits = torch.randn(5, generator=generator, dtype=torch.float64)
        values = torch.randn(5, 3, generator=generator, dtype=torch.float64)
        target = torch.randn(3, generator=generator, dtype=torch.float64)
        b0 = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        groups = torch.tensor([0, 0, 1, 2, 2])

        def objective(
            bias: torch.Tensor,
            logits: torch.Tensor = logits,
            groups: torch.Tensor = groups,
            values: torch.Tensor = values,
            target: torch.Tensor = target,
        ) -> torch.Tensor:
            weights = (logits + bias[groups]).softmax(0)
            return torch.sin(weights @ values).sub(target).square().mean()

        base = objective(b0)
        g = torch.autograd.grad(base, b0)[0]
        direction = -g / g.norm().clamp_min(1e-12)
        for delta, name in ((1e-5, "1e-5"), (1e-3, "1e-3"), (5e-2, "5e-2"), (1.0, "1")):
            central = (objective(delta * direction) - objective(-delta * direction)) / (2 * delta)
            predicted = (g * direction).sum()
            errors[name].append(float((central - predicted).abs()))
        direction_hits += int(objective(1e-3 * direction) < base)
    assert max(errors["1e-5"]) < 1e-8
    assert direction_hits >= 118
    assert sum(errors["5e-2"]) / trials > sum(errors["1e-5"]) / trials
    assert sum(errors["1"]) / trials > sum(errors["5e-2"]) / trials
    RESULTS["cases"]["finite_difference"] = {
        "trials": trials,
        "direction_hits": direction_hits,
        "max_abs_error": {key: max(value) for key, value in errors.items()},
    }


def test_softmax_gauge_gradient_and_forbidden_keys_obey_invariants() -> None:
    logits = torch.tensor([[0.2, -0.1, 1.1, 0.7]], dtype=torch.float64)
    values = torch.tensor([[1.0], [2.0], [-3.0], [50.0]], dtype=torch.float64)
    groups = torch.tensor([0, 0, 1, 2])
    allowed = torch.tensor([[True, True, True, False]])
    bias = torch.tensor([[0.3, -0.4, 9.0]], dtype=torch.float64, requires_grad=True)

    def output(current: torch.Tensor, current_values: torch.Tensor = values) -> torch.Tensor:
        scores = logits + current.gather(1, groups[None])
        weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
        return weights @ current_values

    original = output(bias)
    shifted = output(bias + 7.25)
    gradient = torch.autograd.grad(original.sum(), bias)[0]
    changed_forbidden = values.clone()
    changed_forbidden[-1] = -9000.0
    assert _close(original, shifted, atol=1e-12, rtol=1e-12) < 1e-12
    assert abs(float(gradient.sum())) < 1e-12
    assert gradient[0, 2].item() == 0.0
    assert torch.equal(original, output(bias, changed_forbidden))
    RESULTS["cases"]["invariants"] = {"row_gradient_sum": float(gradient.sum())}


def test_utility_modes_masks_counts_dtypes_and_degenerate_controls() -> None:
    valid = torch.tensor([[True, False], [True, True]])
    u64 = torch.tensor([[0.3, 99.0], [-0.2, 0.7]], dtype=torch.float64, requires_grad=True)
    joint, penalty = utility_bias(u64, valid, mode="joint", loss_weight=0.6, beta=0.4, count=torch.tensor(6))
    assert joint.dtype == penalty.dtype == torch.float64
    _close(joint, torch.where(valid, 0.4 * u64.detach().tanh(), 0.0), atol=0, rtol=0)
    assert math.isclose(penalty.item(), 0.6 * (0.3**2 + (-0.2) ** 2 + 0.7**2) / 6, abs_tol=1e-15)
    assert joint[0, 1].item() == 0

    revision, no_penalty = utility_bias(u64, valid, mode="revision", loss_weight=123.0, beta=0.4)
    expected = torch.where(valid, 0.4 * torch.tanh(u64), torch.zeros_like(u64))
    _close(revision, expected, atol=1e-15, rtol=1e-15)
    assert no_penalty.item() == 0
    zero_beta, _ = utility_bias(u64, valid, mode="revision", loss_weight=1.0, beta=0.0)
    assert torch.equal(zero_beta, torch.zeros_like(zero_beta))

    empty, empty_penalty = utility_bias(u64, torch.zeros_like(valid), mode="joint", loss_weight=1.0, beta=1.0)
    assert torch.equal(empty, torch.zeros_like(empty)) and empty_penalty.item() == 0
    zero_lambda, zero_lambda_penalty = utility_bias(u64, valid, mode="joint", loss_weight=0.0, beta=1.0, count=3)
    _close(zero_lambda, torch.where(valid, u64.detach().tanh(), 0.0), atol=0, rtol=0)
    assert zero_lambda_penalty.item() == 0
    u16 = u64.detach().to(torch.bfloat16)
    b16, p16 = utility_bias(u16, valid, mode="revision", loss_weight=1.0, beta=0.4)
    assert b16.dtype == p16.dtype == torch.float32
    RESULTS["cases"]["utility_controls"] = {"fp64": str(joint.dtype), "bf16_output": str(b16.dtype)}


def test_count_override_normalizes_multiple_blocks_as_one_objective() -> None:
    first = torch.tensor([[0.2, -0.7]], dtype=torch.float64, requires_grad=True)
    second = torch.tensor([[0.4, 0.1, -0.3]], dtype=torch.float64, requires_grad=True)
    first_valid = torch.tensor([[True, False]])
    second_valid = torch.tensor([[True, True, True]])
    total_count = first_valid.sum() + second_valid.sum()
    b1, p1 = utility_bias(first, first_valid, mode="joint", loss_weight=0.9, beta=1.0, count=total_count)
    b2, p2 = utility_bias(second, second_valid, mode="joint", loss_weight=0.9, beta=1.0, count=total_count)
    g1 = torch.tensor([[0.8, 50.0]], dtype=torch.float64)
    g2 = torch.tensor([[-0.2, 0.5, -0.9]], dtype=torch.float64)
    actual = torch.autograd.grad((b1 * g1).sum() + (b2 * g2).sum() + p1 + p2, (first, second))
    expected1 = torch.where(first_valid, 2 * 0.9 * (first.detach() + g1) / total_count, 0.0)
    expected2 = torch.where(second_valid, 2 * 0.9 * (second.detach() + g2) / total_count, 0.0)
    _close(actual[0], expected1, atol=FP64_ATOL, rtol=FP64_RTOL)
    _close(actual[1], expected2, atol=FP64_ATOL, rtol=FP64_RTOL)
    RESULTS["cases"]["multi_block_count"] = {"count": int(total_count), "max_error": 0.0}


def _rope(tokens: int, heads: int, width: int, *, dtype: torch.dtype, offset: float):
    positions = torch.arange(tokens, dtype=dtype)[None, None, :, None]
    frequencies = torch.arange(width // 2, dtype=dtype)[None, None, None, :] + 1
    angles = (positions + offset) * frequencies * 0.071
    angles = angles.expand(1, heads, tokens, width // 2)
    return angles.cos(), angles.sin()


def _manual_rope(x: torch.Tensor, pe: tuple[torch.Tensor, torch.Tensor], heads: int) -> torch.Tensor:
    shaped = x.unflatten(-1, (heads, -1)).transpose(1, 2)
    half = shaped.shape[-1] // 2
    first, second = shaped[..., :half], shaped[..., half:]
    cosine, sine = pe
    return torch.cat((first * cosine - second * sine, second * cosine + first * sine), -1)


def _attention_fixture(dtype: torch.dtype = torch.float64, *, padded: int = 0, backend: str = "sdpa"):
    generator = torch.Generator().manual_seed(SEED + 101)
    heads, width, total, active = 2, 4, 8, 4
    shape = (1, total + padded, heads * width)
    # Draw once in FP64 before casting so precision comparisons use identical data.
    q = torch.randn(shape, generator=generator, dtype=torch.float64).to(dtype).requires_grad_()
    k = torch.randn(shape, generator=generator, dtype=torch.float64).to(dtype).requires_grad_()
    v = torch.randn(shape, generator=generator, dtype=torch.float64).to(dtype).requires_grad_()
    groups = torch.tensor([0, 1, 2, 3, 4, 4, 5, 5], dtype=torch.long)
    generation = torch.tensor([[True, False, True, True]])
    bias = (torch.randn((1, active, 6), generator=generator, dtype=torch.float64).to(dtype) * 0.3).requires_grad_()
    bias = bias * generation[..., None]
    plan = JointAttention(
        relative_pe=_rope(active, heads, width, dtype=dtype, offset=0.0),
        actual_pe=_rope(total, heads, width, dtype=dtype, offset=2.5),
        active_ranges={0: (0, 2), 2: (2, 4)},
        memory_ranges={1: (0, 2), 3: (2, 4)},
        reference_map={0: ((0, 2),), 2: ((2, 4),)},
        rope_type=LTXRopeType.SPLIT,
        backend=backend,
        generation_mask=generation,
        group_bias=bias,
        key_groups=groups,
        query_chunk=4,
    )
    return q, k, v, bias, plan, heads


def _dense_joint(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, heads: int, plan: JointAttention):
    active, total = plan.active_count, plan.valid_count
    qr = _manual_rope(q[:, :active], plan.relative_pe, heads)
    kr = _manual_rope(k[:, :active], plan.relative_pe, heads)
    qa = _manual_rope(q[:, :total], plan.actual_pe, heads)
    ka = _manual_rope(k[:, :total], plan.actual_pe, heads)
    values = v[:, :total].unflatten(-1, (heads, -1)).transpose(1, 2)
    compute_dtype = torch.float64 if q.dtype == torch.float64 else torch.float32
    scores = qa.to(compute_dtype) @ ka.to(compute_dtype).transpose(-2, -1)
    scores[..., :active, :active] = qr.to(compute_dtype) @ kr.to(compute_dtype).transpose(-2, -1)
    scores = scores * (qa.shape[-1] ** -0.5)
    group_bias, key_groups = plan.group_bias, plan.key_groups
    assert group_bias is not None and key_groups is not None
    expanded = group_bias.gather(2, key_groups[None, None].expand(q.shape[0], active, total))
    scores[..., :active, :] = scores[..., :active, :] + expanded[:, None]
    weights = scores.masked_fill(~plan.dense_mask, -torch.inf).softmax(-1)
    result = (weights @ values.to(compute_dtype)).to(v.dtype).transpose(1, 2).flatten(2)
    if total < q.shape[1]:
        result = torch.nn.functional.pad(result, (0, 0, 0, q.shape[1] - total))
    return result, weights


def test_real_sdpa_matches_independent_dense_dual_rope_output_and_gradients() -> None:
    q, k, v, bias, plan, heads = _attention_fixture()
    predictor = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    predicted_bias = bias.detach() * predictor
    actual = joint_attention(q, k, v, heads, replace(plan, group_bias=predicted_bias))
    actual_loss = actual.square().mean() + actual.sin().sum() * 0.017
    actual_grads = torch.autograd.grad(actual_loss, (q, k, v, predicted_bias, predictor))

    q2, k2, v2 = (item.detach().clone().requires_grad_() for item in (q, k, v))
    predictor2 = predictor.detach().clone().requires_grad_()
    predicted_bias2 = bias.detach().clone() * predictor2
    expected, weights = _dense_joint(q2, k2, v2, heads, replace(plan, group_bias=predicted_bias2, backend="reference"))
    expected_loss = expected.square().mean() + expected.sin().sum() * 0.017
    expected_grads = torch.autograd.grad(expected_loss, (q2, k2, v2, predicted_bias2, predictor2))
    output_error = _close(actual, expected, atol=FP64_ATOL, rtol=FP64_RTOL)
    gradient_error = 0.0
    for got, want in zip(actual_grads, expected_grads):
        gradient_error = max(gradient_error, _close(got, want, atol=FP64_ATOL, rtol=FP64_RTOL))
    assert torch.allclose(weights.sum(-1), torch.ones_like(weights.sum(-1)), atol=1e-12, rtol=0)
    bias_gradient = actual_grads[-2]
    for row in range(plan.active_count):
        permitted_groups = torch.unique(plan.key_groups[plan.dense_mask[row]])
        forbidden = torch.ones(bias_gradient.shape[-1], dtype=torch.bool)
        forbidden[permitted_groups] = False
        assert bias_gradient[0, row, forbidden].count_nonzero() == 0
        assert abs(float(bias_gradient[0, row, permitted_groups].sum())) < 2e-9
    assert predicted_bias.grad_fn is not None and actual_grads[-1].abs().item() > 0
    RESULTS["cases"]["sdpa_dense"] = {
        "output_max_error": output_error,
        "gradient_max_error": gradient_error,
        "output_tolerance": {"atol": FP64_ATOL, "rtol": FP64_RTOL},
        "gradient_tolerance": {"atol": FP64_ATOL, "rtol": FP64_RTOL},
    }


def test_revision_positive_group_bias_increases_relative_attention_mass() -> None:
    q, k, v, _, plan, heads = _attention_fixture(dtype=torch.float64)
    utility = torch.zeros((1, 4, 6), dtype=torch.float64)
    utility[:, :, 4] = 2.0
    valid = torch.ones_like(utility, dtype=torch.bool)
    revised, _ = utility_bias(utility, valid, mode="revision", loss_weight=0.0, beta=0.7)
    revised = revised * plan.generation_mask[..., None]
    zero = torch.zeros_like(revised)
    _, baseline_weights = _dense_joint(q, k, v, heads, replace(plan, group_bias=zero))
    _, revised_weights = _dense_joint(q, k, v, heads, replace(plan, group_bias=revised))
    target_keys = plan.key_groups == 4
    before = baseline_weights[..., :4, target_keys].sum(-1)
    after = revised_weights[..., :4, target_keys].sum(-1)
    relevant = plan.dense_mask[:4, target_keys].any(-1) & plan.generation_mask[0]
    assert torch.all(after[..., relevant] > before[..., relevant])
    RESULTS["cases"]["revision_mass"] = {
        "minimum_increase": float((after[..., relevant] - before[..., relevant]).min().detach())
    }


def test_joint_applies_revision_bias_and_retains_surrogate_utility_gradient() -> None:
    q, k, v, _, plan, heads = _attention_fixture(dtype=torch.float64)
    utility = torch.randn(
        (1, 4, 6), dtype=torch.float64, generator=torch.Generator().manual_seed(SEED), requires_grad=True
    )
    valid = torch.ones_like(utility, dtype=torch.bool) & plan.generation_mask[..., None]
    bias, penalty = utility_bias(utility, valid, mode="joint", loss_weight=0.4, beta=0.9)
    revised = joint_attention(q, k, v, heads, replace(plan, group_bias=bias))
    expected_bias = torch.where(valid, 0.9 * utility.detach().tanh(), 0.0)
    expected = joint_attention(q, k, v, heads, replace(plan, group_bias=expected_bias))
    forward_error = _close(revised, expected, atol=1e-12, rtol=1e-12)
    gradient = torch.autograd.grad(revised.square().mean() + penalty, utility)[0]
    assert gradient[valid].abs().max() > 0
    assert gradient[~valid].count_nonzero() == 0
    RESULTS["cases"]["joint_path"] = {
        "utility_gradient_norm": float(gradient.norm()),
        "revision_output_max_error": forward_error,
    }


def test_checkpointing_and_padding_match_direct_attention() -> None:
    from torch.utils.checkpoint import checkpoint

    q, k, v, bias, plan, heads = _attention_fixture(dtype=torch.float64, padded=3)
    direct = joint_attention(q, k, v, heads, plan)
    direct_loss = direct.square().sum()
    direct_grads = torch.autograd.grad(direct_loss, (q, k, v, bias))

    q2, k2, v2, b2 = (item.detach().clone().requires_grad_() for item in (q, k, v, bias))

    def checked(qi, ki, vi, bi):
        return joint_attention(qi, ki, vi, heads, replace(plan, group_bias=bi))

    recomputed = checkpoint(checked, q2, k2, v2, b2, use_reentrant=False)
    checkpoint_grads = torch.autograd.grad(recomputed.square().sum(), (q2, k2, v2, b2))
    assert torch.equal(direct, recomputed)
    assert torch.equal(direct[:, plan.valid_count :], torch.zeros_like(direct[:, plan.valid_count :]))
    for got, want in zip(checkpoint_grads, direct_grads):
        assert torch.equal(got, want)
    RESULTS["cases"]["checkpoint_padding"] = {"tail_tokens": 3, "max_error": 0.0}


def test_utility_off_and_no_memory_preserve_legacy_attention() -> None:
    generator = torch.Generator().manual_seed(SEED + 404)
    heads, width, tokens = 2, 4, 5
    q, k, v = (torch.randn((1, tokens, heads * width), generator=generator, dtype=torch.float64) for _ in range(3))
    pe = _rope(tokens, heads, width, dtype=torch.float64, offset=0.0)
    legacy = JointAttention(
        relative_pe=pe,
        actual_pe=pe,
        active_ranges={0: (0, tokens)},
        memory_ranges={},
        reference_map={0: ()},
        rope_type=LTXRopeType.SPLIT,
        backend="sdpa",
    )
    disabled = joint_attention(q, k, v, heads, legacy)
    explicit_zero = replace(
        legacy,
        group_bias=torch.zeros((1, tokens, 1), dtype=torch.float64),
        key_groups=torch.zeros(tokens, dtype=torch.long),
        generation_mask=torch.ones((1, tokens), dtype=torch.bool),
        query_chunk=2,
    )
    enabled_zero = joint_attention(q, k, v, heads, explicit_zero)
    assert torch.equal(disabled, enabled_zero)
    RESULTS["cases"]["off_no_memory"] = {"bitwise_equal": True}


def test_fp32_and_cpu_bfloat16_backend_are_robust_against_fp64() -> None:
    outputs = {}
    gradients = {}
    fixtures = {}
    for dtype in (torch.float64, torch.float32, torch.bfloat16):
        q, k, v, bias, plan, heads = _attention_fixture(dtype=dtype)
        output = joint_attention(q, k, v, heads, plan)
        grad = torch.autograd.grad(output.float().square().mean(), bias)[0]
        fixtures[dtype] = (output.detach().float(), grad.detach().float())
    reference_output, reference_gradient = fixtures[torch.float64]
    tolerances = {torch.float32: (3e-5, 3e-5), torch.bfloat16: (4e-2, 7e-2)}
    for dtype, (atol, rtol) in tolerances.items():
        output, gradient = fixtures[dtype]
        outputs[str(dtype)] = _close(output, reference_output, atol=atol, rtol=rtol)
        gradients[str(dtype)] = _close(gradient, reference_gradient, atol=atol, rtol=rtol)
    RESULTS["cases"]["mixed_precision"] = {
        "output_max_error": outputs,
        "bias_gradient_max_error": gradients,
        "tolerances": {str(key): value for key, value in tolerances.items()},
    }


def _run_standalone() -> int:
    tests: list[tuple[str, Callable[[], None]]] = [
        (name, value) for name, value in sorted(globals().items()) if name.startswith("test_") and callable(value)
    ]
    failures = []
    for name, test in tests:
        try:
            test()
        except (AssertionError, RuntimeError, TypeError, ValueError) as error:  # pragma: no cover
            failures.append({"test": name, "type": type(error).__name__, "message": str(error)})
    RESULTS["tests"] = {"passed": len(tests) - len(failures), "failed": len(failures), "failures": failures}
    if destination := os.environ.get("HICOD_UTILITY_MATH_REPORT"):
        report_dir = Path(destination)
        report_dir.mkdir(parents=True, exist_ok=True)
        (report_dir / "results.json").write_text(json.dumps(RESULTS, indent=2, sort_keys=True) + "\n")
    print(json.dumps(RESULTS, sort_keys=True, separators=(",", ":")))
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(_run_standalone())
