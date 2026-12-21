"""CPU integration checks for V2 independent Observation Memory fusion."""

from __future__ import annotations

import copy
from types import SimpleNamespace
from unittest.mock import patch

import torch

from hicod.attention import FusionAttention, fusion_attention
from hicod.dit import _fusion_context, predict_joint
from hicod.fusion import CooperationGate, install_fusion, validate_fusion
from hicod.memory import spatial_kernel
from tests.test_utility_ltx import _fixture, _model


def _config(**updates):
    config = {
        "enabled": True,
        "mode": "cafn",
        "blocks": [],
        "width": 16,
        "rank": 4,
        "gate_init": 0.5,
        "value_scale": 1.0,
    }
    config.update(updates)
    return config


def _v2_model(*, checkpoint: bool = False):
    model, _ = _model()
    base = model.transformer.get_base_model()
    modules = install_fusion(base, _config())
    model.requires_grad_(False)
    modules.requires_grad_(True)
    base._enable_gradient_checkpointing = checkpoint
    model.train()
    return model, base, modules


def _predict(model, fixture, **kwargs):
    window, _, context, mask = fixture
    return predict_joint(model, window, context, mask, prompt_sigma=0.5, **kwargs)


def test_config_gate_and_v2_compression_contract() -> None:
    validate_fusion(_config())
    for mode in ("cafn", "constant", "no_coverage", "no_noise"):
        validate_fusion(_config(mode=mode))
    try:
        validate_fusion({**_config(), "unknown": 1})
    except ValueError:
        pass
    else:
        raise AssertionError("Unknown fusion settings were accepted")
    assert [spatial_kernel(i, "v2") for i in range(1, 10)] == [
        1,
        1,
        1,
        2,
        2,
        2,
        4,
        4,
        4,
    ]
    assert spatial_kernel(1, "v1") == 2


def test_real_ltx_uses_active_q_only_and_reports_fusion() -> None:
    model, base, modules = _v2_model()
    fixture = _fixture(model)
    window = fixture[0]
    assert not window.memory_packed
    assert window.tokens.shape[1] == window.active_count
    q_lengths = []
    hook = base.transformer_blocks[0].attn1.to_q.register_forward_pre_hook(
        lambda _module, inputs: q_lengths.append(inputs[0].shape[1])
    )
    stats = {}
    try:
        output = _predict(model, fixture, fusion_stats=stats)
    finally:
        hook.remove()
    assert q_lengths == [window.active_count]
    assert set(stats[0]) == {
        "gate_mean",
        "gate_min",
        "gate_max",
        "active_rms",
        "memory_rms",
        "memory_active_ratio",
    }
    torch.testing.assert_close(stats[0]["gate_mean"], torch.tensor(0.5), rtol=0, atol=1e-6)
    output.square().mean().backward()
    assert modules["0"].value.up.weight.grad is not None
    assert modules["0"].gate.mlp[-1].bias.grad is not None
    assert all(parameter.grad is None for name, parameter in base.named_parameters() if "hicod_fusion" not in name)


def test_memory_off_is_bit_exact_active_only_stage1_path() -> None:
    model, _, _ = _v2_model()
    model.eval()
    with_memory = _fixture(model, with_memory=True)
    without_memory = _fixture(model, with_memory=False)
    with torch.no_grad():
        disabled = _predict(model, with_memory, disable_memory=True)
        native = _predict(model, without_memory)
    assert torch.equal(disabled, native)


def test_disabled_v2_never_falls_back_to_bidirectional_legacy_memory() -> None:
    model, _ = _model()
    base = model.transformer.get_base_model()
    modules = install_fusion(base, _config(enabled=False))
    assert not modules
    model.eval()
    fixture = _fixture(model, with_memory=True)
    assert not fixture[0].memory_packed
    with torch.no_grad():
        disabled_config = _predict(model, fixture)
        explicit_off = _predict(model, fixture, disable_memory=True)
    assert torch.equal(disabled_config, explicit_off)


def test_checkpoint_replay_matches_output_and_fusion_gradients() -> None:
    model, base, modules = _v2_model(checkpoint=False)
    fixture = _fixture(model)
    reference = _predict(model, fixture)
    reference.square().mean().backward()
    expected = {
        name: parameter.grad.clone() for name, parameter in modules.named_parameters() if parameter.grad is not None
    }
    model.zero_grad(set_to_none=True)
    base._enable_gradient_checkpointing = True
    replay = _predict(model, fixture)
    replay.square().mean().backward()
    torch.testing.assert_close(replay, reference, rtol=0, atol=0)
    for name, parameter in modules.named_parameters():
        if name in expected:
            torch.testing.assert_close(parameter.grad, expected[name], rtol=1e-5, atol=1e-7)


def test_installed_state_dict_contains_all_trainable_fusion_parameters() -> None:
    _model_instance, _, modules = _v2_model()
    state = modules.state_dict()
    assert state
    assert set(state) == {name for name, _ in modules.named_parameters()}
    clone = copy.deepcopy(state)
    modules.load_state_dict(clone, strict=True)


class _NumericalRuntime:
    def __init__(self, key, value, gates):
        self._key, self._value, self._gates = key, value, gates
        self.stats = None

    def key_value(self):
        return self._key, self._value

    def gates(self):
        return self._gates

    def record(self, *_args):
        raise AssertionError("Statistics were not requested")


def test_independent_softmax_matches_hand_result_and_reference_map() -> None:
    q = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]], dtype=torch.float64)
    k = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]]], dtype=torch.float64)
    value = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]], dtype=torch.float64)
    memory_k = torch.tensor([[[2.0, 0.0], [9.0, 9.0], [0.0, 2.0], [1.0, 1.0]]], dtype=torch.float64)
    memory_v = torch.tensor([[[10.0, 0.0], [99.0, 99.0], [0.0, 10.0], [4.0, 6.0]]], dtype=torch.float64)
    gates = torch.tensor([0.25, 0.75, 0.5])
    runtime = _NumericalRuntime(memory_k, memory_v, gates)
    identity_pe = (torch.empty(0), torch.empty(0))
    plan = FusionAttention(
        identity_pe,
        identity_pe,
        identity_pe,
        {10: (0, 1), 20: (1, 2), 30: (2, 3)},
        {1: (0, 1), 15: (1, 2), 40: (2, 4)},
        {10: ((0, 1), (2, 4)), 20: ((1, 2),), 30: ()},
        None,
        runtime,
        "reference",
    )
    scale = 2**-0.5
    active = torch.softmax((q @ k.transpose(-2, -1)) * scale, -1) @ value
    allowed = torch.tensor([0, 2, 3])
    memory0 = torch.softmax((q[:, :1] @ memory_k[:, allowed].transpose(-2, -1)) * scale, -1) @ memory_v[:, allowed]
    memory1 = torch.softmax((q[:, 1:2] @ memory_k[:, 1:2].transpose(-2, -1)) * scale, -1) @ memory_v[:, 1:2]
    expected = active.clone()
    expected[:, :1] += gates[0] * memory0
    expected[:, 1:2] += gates[1] * memory1
    with patch("hicod.attention.apply_rotary_emb", side_effect=lambda tensor, *_args: tensor):
        actual = fusion_attention(q, k, value, 1, plan)
        left_value = memory_v.clone()
        left_value[:, 0].add_(100)
        runtime._value = left_value
        left_changed = fusion_attention(q, k, value, 1, plan)
        right_value = memory_v.clone()
        right_value[:, 3].add_(100)
        runtime._value = right_value
        right_changed = fusion_attention(q, k, value, 1, plan)
        changed_key, changed_value = memory_k.clone(), memory_v.clone()
        changed_key[:, 1].mul_(100)
        changed_value[:, 1].add_(1000)
        runtime._key, runtime._value = changed_key, changed_value
        changed = fusion_attention(q, k, value, 1, plan)
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(changed[:, 0], actual[:, 0])
    assert not torch.equal(changed[:, 1], actual[:, 1])
    torch.testing.assert_close(changed[:, 2], active[:, 2])
    assert not torch.equal(left_changed[:, 0], actual[:, 0])
    assert not torch.equal(right_changed[:, 0], actual[:, 0])
    torch.testing.assert_close(left_changed[:, 1:], actual[:, 1:])
    torch.testing.assert_close(right_changed[:, 1:], actual[:, 1:])


def _deterministic_gate(mode):
    gate = CooperationGate(mode, 3, 0.5)
    with torch.no_grad():
        gate.mlp[0].weight.fill_(1.0)
        gate.mlp[0].bias.zero_()
        gate.mlp[2].weight.fill_(1.0)
        gate.mlp[2].bias.zero_()
    return gate


def test_cafn_ablation_masks_and_boundary_validity() -> None:
    context = torch.tensor([[1.0, 2.0, 0.0, 0.4, 0.8, 1.0, 1.0], [8.0, 9.0, 0.0, 0.4, 0.8, 1.0, 1.0]])
    no_coverage = _deterministic_gate("no_coverage")
    torch.testing.assert_close(no_coverage(context)[0], no_coverage(context)[1])
    no_noise = _deterministic_gate("no_noise")
    changed = context.clone()
    changed[1, 2:5] = torch.tensor([0.9, 0.1, 0.2])
    torch.testing.assert_close(no_noise(context)[1], no_noise(changed)[1])
    missing = context[0].clone()
    missing[5] = 0.0
    torch.testing.assert_close(no_noise(context[:1]), no_noise(missing[None]))
    assert not torch.equal(
        _deterministic_gate("cafn")(context[:1]),
        _deterministic_gate("cafn")(missing[None]),
    )


def test_irregular_context_uses_actual_span_and_nearest_active() -> None:
    ranges = {1: (0, 1), 4: (1, 2), 9: (2, 3), 49: (3, 4)}
    memory = SimpleNamespace(
        frame_token_ranges=ranges,
        reference_map={
            5: (ranges[1], ranges[4], ranges[9]),
            20: (ranges[9], ranges[49]),
            50: (ranges[49],),
        },
    )
    window = SimpleNamespace(
        memory=memory,
        active_ranges={5: (0, 1), 20: (1, 2), 50: (2, 3)},
        sigmas=torch.tensor([0.0, 0.4, 0.8]),
    )
    context = _fusion_context(window)
    torch.testing.assert_close(context[:, :2].expm1(), torch.tensor([[4.0, 4.0], [11.0, 29.0], [1.0, 0.0]]))
    torch.testing.assert_close(
        context[:, 2:],
        torch.tensor(
            [
                [0.0, 0.0, 0.4, 0.0, 1.0],
                [0.0, 0.4, 0.8, 1.0, 1.0],
                [0.4, 0.8, 0.0, 1.0, 0.0],
            ]
        ),
    )


def test_v2_memory_and_observed_tokens_ignore_gt_even_on_local_clock() -> None:
    from hicod.denoising import training_pair
    from hicod.memory import ObservationMemoryBank, build_observation_memory

    model, _, _ = _v2_model()
    model.eval()
    ids = (1, 9, 17)
    bank = ObservationMemoryBank(
        torch.randn(8, 18, 3, 5), 137, 24, (5, 7), (1, 1, 4, 6), original_ids=tuple(range(18)), total_frames=18
    )
    mem = build_observation_memory(bank, 3, ids, ids, "cpu", compression="v2")
    assert mem.token_count == 2 * (6 * 15 + 6)
    assert mem.reference_map[1][-1] == mem.reference_map[9][0]
    assert not set(ids).intersection(mem.frame_indices)
    gt = torch.randn(8, 3, 5, 7)
    eps = torch.randn(1, *gt.shape)
    levels = torch.tensor([0.4, 1.0, 0.6])

    def pair(clean):
        return training_pair(model, bank, clean, ids, levels, eps, memory=mem, active_only=True, local_time=True)

    w, target = pair(gt)
    changed = gt.clone()
    changed[:, :, 1:4, 1:6] += 100
    changed[:, 1] += 55
    other, other_target = pair(changed)
    assert w.tokens.shape[1] == 3 * 5 * 7
    assert torch.equal(w.tokens, other.tokens)
    assert torch.equal(w.memory.tokens, other.memory.tokens)
    assert not torch.equal(target, other_target)
    assert torch.equal(w.relative_positions, w.actual_positions)
    for frame, (a, b) in w.memory.frame_token_ranges.items():
        rank = (frame - 1) / 8
        lo, hi = int(rank), int(rank) + 1
        expected = torch.lerp(w.relative_positions[0, 0, lo * 35], w.relative_positions[0, 0, hi * 35], rank - lo)
        torch.testing.assert_close(w.memory.positions[0, 0, a:b], expected.expand(b - a, 2))
    text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)
    with torch.no_grad():
        pred = predict_joint(model, w, *text, prompt_sigma=0.5)
        other_pred = predict_joint(model, other, *text, prompt_sigma=0.5)
    assert torch.equal(pred, other_pred)


def test_v2_extreme_distance_clips_pool_and_spatial_grid_to_real_pixels() -> None:
    from hicod.memory import ObservationMemoryBank, build_observation_memory

    bank = ObservationMemoryBank(
        torch.arange(15.0).reshape(1, 1, 3, 5), 3201, 24, (5, 7), (1, 1, 4, 6), original_ids=(200,), total_frames=401
    )
    mem = build_observation_memory(
        bank, None, (0, 400), (0, 400), "cpu", references={0: (200,), 400: (200,)}, compression="v2"
    )
    assert mem.kernel_sizes == (1 << 66,)
    assert mem.token_count == 1 and mem.tokens.item() == 7
    assert mem.reference_map[0] == mem.reference_map[400]
    assert torch.all(mem.spatial_bounds[..., 1] > mem.spatial_bounds[..., 0])
