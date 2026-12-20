"""CPU tiny LTX tests for Stage 2 utility learning."""

from __future__ import annotations

from dataclasses import replace

import torch
from ltx_core.model.transformer.model import LTXModel, LTXModelType
from ltx_core.types import VIDEO_SCALE_FACTORS
from peft import LoraConfig, get_peft_model

from hicod.denoising import training_pair
from hicod.dit import predict_joint
from hicod.memory import ObservationMemoryBank, build_observation_memory
from hicod.utility import install_utilities, validate_utility
from models import ltx
from training.objective import joint_loss


def _tiny_backbone(blocks=1) -> LTXModel:
    model = LTXModel(
        model_type=LTXModelType.VideoOnly,
        num_attention_heads=2,
        attention_head_dim=32,
        in_channels=8,
        out_channels=8,
        num_layers=blocks,
        cross_attention_dim=64,
        apply_gated_attention=True,
        cross_attention_adaln=True,
        use_keyframes_abs_pos_embedding=True,
        double_precision_rope=True,
    )
    for name, parameter in model.named_parameters():
        if "scale_shift_table" in name or name == "keyframes_abs_pos_embedding":
            torch.nn.init.normal_(parameter, std=0.15)
    return model


def _model(*, seed: int = 6, beta: float = 1.0, dropout: float = 0.0, blocks: int = 1):
    torch.manual_seed(seed)
    model = ltx.LTXVideo(device="cpu", precision="fp32")
    model.scale_factors = VIDEO_SCALE_FACTORS
    base = _tiny_backbone(blocks)
    lora = model._strategy["lora"]
    model.transformer = get_peft_model(
        base,
        LoraConfig(r=32, lora_alpha=32, target_modules=lora["target_modules"], lora_dropout=dropout),
    )
    utilities = install_utilities(
        base,
        {
            "enabled": True,
            "blocks": list(range(blocks)),
            "grouping": "split",
            "width": 16,
            "loss_weight": 1.0,
            "beta": beta,
            "target_scale": 1.0,
            "query_chunk": 128,
        },
    )
    model.requires_grad_(False)
    utilities.requires_grad_(True)
    model.train()
    return model, utilities


def _fixture(model, *, with_memory: bool = True):
    torch.manual_seed(3127)
    bank = ObservationMemoryBank(torch.randn(8, 5, 4, 4) * 0.02, 33, 24, (5, 6), (1, 1, 5, 5))
    gt = torch.randn(8, 5, 5, 6) * 0.02
    ids = (0, 4)
    memory = build_observation_memory(bank, 2, ids, ids, "cpu") if with_memory else None
    window, target = training_pair(
        model,
        bank,
        gt,
        ids,
        torch.tensor([0.5, 1.0]),
        torch.randn(1, 8, 2, 5, 6),
        memory=memory,
    )
    return window, target, torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)


def _predict(model, fixture, **kwargs):
    window, _, context, mask = fixture
    return predict_joint(model, window, context, mask, prompt_sigma=0.5, **kwargs)


def _parameters(utilities):
    return tuple(parameter for parameter in utilities.parameters() if parameter.requires_grad)


def test_v3_config_rejects_alternating_mode_and_v2_remains_loadable() -> None:
    cfg = {
        "enabled": True,
        "blocks": [0],
        "grouping": "split",
        "width": 16,
        "loss_weight": 1.0,
        "beta": 1.0,
        "target_scale": 1.0,
        "query_chunk": 128,
    }
    validate_utility(cfg)
    legacy = {**cfg, "measurement_probability": 0.5}
    try:
        validate_utility(legacy)
    except ValueError:
        pass
    else:
        raise AssertionError("v3 accepted the removed alternating-mode probability")
    validate_utility(legacy, legacy=True)


def test_zero_initialization_beta_zero_and_d0_match_native_without_mutation() -> None:
    model, utilities = _model(dropout=0.25)
    fixture = _fixture(model)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.05)
    window, _, context, _ = fixture
    tokens, text = window.tokens.clone(), context.clone()
    start = torch.get_rng_state()
    revised, aux = _predict(model, fixture, utility_mode="joint", return_aux=True)
    end = torch.get_rng_state()
    torch.set_rng_state(start)
    native = _predict(model, fixture, disable_utility=True)
    # Supplying an all-zero additive SDPA mask can select a numerically
    # different CPU kernel, while remaining within one FP32 ULP.
    torch.testing.assert_close(revised, native, rtol=0, atol=2.5e-7)
    assert torch.equal(end, torch.get_rng_state())
    assert torch.equal(window.tokens, tokens) and torch.equal(context, text)
    assert aux.bias.count_nonzero().item() == 0
    assert all(module.output.weight.count_nonzero().item() == 0 for module in utilities.values())

    beta_zero, beta_utilities = _model(beta=0.0)
    beta_fixture = _fixture(beta_zero)
    with torch.no_grad():
        for module in beta_utilities.values():
            module.output.weight.normal_()
    assert torch.equal(
        _predict(beta_zero, beta_fixture, utility_mode="revision"),
        _predict(beta_zero, beta_fixture, disable_utility=True),
    )
    d0_model, d0_utilities = _model()
    with torch.no_grad():
        for module in d0_utilities.values():
            module.output.weight.normal_()
    d0 = _fixture(d0_model, with_memory=False)
    assert torch.equal(_predict(d0_model, d0), _predict(d0_model, d0, disable_utility=True))
    print({"zero_init_native_max_error": (revised - native).abs().max().item()})


def test_predictor_uses_permitted_memory_but_not_forbidden_memory() -> None:
    model, utilities = _model()
    fixture = _fixture(model)
    with torch.no_grad():
        for module in utilities.values():
            module.output.weight.normal_(std=0.05)
    _, baseline = _predict(model, fixture, utility_mode="revision", return_aux=True)
    _, no_summary = _predict(model, fixture, utility_mode="revision", utility_summary="zero", return_aux=True)
    window = fixture[0]
    assert window.memory is not None

    def changed(frame: int):
        start, stop = window.memory.frame_token_ranges[frame]
        tokens = window.tokens.clone()
        tokens[:, window.active_count + start : window.active_count + stop].add_(3.0)
        return (replace(window, tokens=tokens), *fixture[1:])

    _, permitted = _predict(model, changed(1), utility_mode="revision", return_aux=True)
    _, forbidden = _predict(model, changed(3), utility_mode="revision", return_aux=True)
    first = slice(0, 30)
    assert set(baseline.layout.kinds) == {"observed", "generated", "memory"}
    for kind in ("observed", "generated", "memory"):
        columns = torch.tensor([value == kind for value in baseline.layout.kinds])
        assert baseline.valid[..., columns].any(), kind
    valid = baseline.valid[:, :, first]
    assert torch.equal(baseline.valid, permitted.valid) and torch.equal(baseline.valid, forbidden.valid)
    assert not torch.equal(baseline.u[baseline.valid], no_summary.u[baseline.valid])
    assert not torch.equal(baseline.u[:, :, first][valid], permitted.u[:, :, first][valid])
    assert torch.equal(baseline.u[:, :, first][valid], forbidden.u[:, :, first][valid])


def test_checkpointing_preserves_joint_output_loss_and_utility_gradient() -> None:
    model, utilities = _model()
    fixture = _fixture(model)
    with torch.no_grad():
        for module in utilities.values():
            module.output.weight.normal_(std=0.02)
    state = {name: value.detach().clone() for name, value in model.state_dict().items()}
    results = []
    for enabled in (False, True):
        model.load_state_dict(state)
        model.transformer.get_base_model().set_gradient_checkpointing(enabled)
        model.zero_grad(set_to_none=True)
        velocity, aux = _predict(model, fixture, utility_mode="joint", return_aux=True)
        loss = joint_loss(fixture[0], velocity, fixture[1]) + aux.weighted_u2
        loss.backward()
        results.append(
            (velocity.detach(), loss.detach(), tuple(p.grad.detach().clone() for p in _parameters(utilities)))
        )
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    for actual, expected in zip(results[0][2], results[1][2], strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
    print(
        {
            "checkpoint_output_max_error": (results[0][0] - results[1][0]).abs().max().item(),
            "checkpoint_loss_error": (results[0][1] - results[1][1]).abs().item(),
            "checkpoint_grad_max_error": max(
                (a - b).abs().max().item() for a, b in zip(results[0][2], results[1][2], strict=True)
            ),
        }
    )


def test_joint_single_backward_matches_explicit_target_and_isolates_lora() -> None:
    model, utilities = _model()
    fixture = _fixture(model)
    window, target, _, _ = fixture
    with torch.no_grad():
        for module in utilities.values():
            module.output.weight.normal_(std=0.02)
    for name, parameter in model.named_parameters():
        if ".lora_" in name:
            parameter.requires_grad_(True)
    utility_params = _parameters(utilities)
    lora_params = tuple(p for name, p in model.named_parameters() if ".lora_" in name and p.requires_grad)

    _, initial = _predict(model, fixture, utility_mode="revision", return_aux=True)
    leaf = initial.bias.detach().clone().requires_grad_()
    velocity = _predict(model, fixture, utility_override=leaf)
    fm = joint_loss(window, velocity, target)
    (g,) = torch.autograd.grad(fm, leaf, retain_graph=True)
    expected_utility = torch.autograd.grad(
        ((initial.u + g.detach())[initial.valid].square().mean()), utility_params, allow_unused=True
    )
    expected_lora = torch.autograd.grad(fm, lora_params)

    model.zero_grad(set_to_none=True)
    joint, aux = _predict(model, fixture, utility_mode="joint", return_aux=True)
    actual_loss = joint_loss(window, joint, target) + aux.weighted_u2
    actual_loss.backward()
    torch.testing.assert_close(joint, velocity, rtol=0, atol=0)
    for parameter, expected in zip(utility_params, expected_utility, strict=True):
        actual = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
        want = torch.zeros_like(parameter) if expected is None else expected
        torch.testing.assert_close(actual, want, rtol=2e-5, atol=2e-7)
    for parameter, expected in zip(lora_params, expected_lora, strict=True):
        torch.testing.assert_close(parameter.grad, expected, rtol=2e-5, atol=2e-7)
    assert sum(p.grad.square().sum() for p in utility_params if p.grad is not None).sqrt() > 0
    print({"joint_fm": fm.item(), "valid_groups": int(aux.valid.sum()), "single_backward": True})


def test_multiblock_checkpoint_surrogate_matches_leaf_loss_for_shared_lora():
    model, utilities = _model(blocks=2)
    model.transformer.get_base_model().set_gradient_checkpointing(True)
    for name, parameter in model.named_parameters():
        if ".lora_" in name:
            parameter.requires_grad_(True)
    with torch.no_grad():
        for module in utilities.values():
            module.output.weight.normal_(std=0.01)
    fixture = _fixture(model)
    window, target = fixture[:2]
    with torch.no_grad():
        _, init = _predict(model, fixture, return_aux=True)
    params = tuple(p for p in model.parameters() if p.requires_grad)
    leaf = init.bias.detach().clone().requires_grad_()
    velocity, reference = _predict(model, fixture, return_aux=True, utility_override=leaf)
    fm = joint_loss(window, velocity, target)
    (g,) = torch.autograd.grad(fm, leaf, retain_graph=True)
    assert all(x.abs().sum() > 0 for x in g)
    explicit = fm + (reference.u + g.detach())[reference.valid].square().mean()
    expected = torch.autograd.grad(explicit, params)
    joint, aux = _predict(model, fixture, return_aux=True, utility_mode="joint")
    actual = torch.autograd.grad(joint_loss(window, joint, target) + aux.weighted_u2, params)
    # The leaf intervention selects the diagnostic checkpoint path. CPU SDPA can
    # differ by one FP32 ULP while using the identical group bias.
    torch.testing.assert_close(joint, velocity, atol=2.5e-7, rtol=0)
    assert len(aux.blocks) == 2
    torch.testing.assert_close(aux.bias, init.bias, atol=2e-8, rtol=0)
    for left, right in zip(expected, actual, strict=True):
        torch.testing.assert_close(left, right, atol=1e-7, rtol=1e-5)
    print({"multiblock_shared_max": max(float((a - b).abs().max()) for a, b in zip(expected, actual, strict=True))})


if __name__ == "__main__":
    tests = sorted((name, value) for name, value in globals().items() if name.startswith("test_") and callable(value))
    for name, test in tests:
        test()
        print("PASS", name)
    print(f"{len(tests)} passed")
