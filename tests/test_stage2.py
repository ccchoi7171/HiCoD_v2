"""One-block LTX integration checks for the Stage 2 correction path."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import torch
from ltx_core.model.transformer.model import LTXModel, LTXModelType
from ltx_core.model.transformer.rope import LTXRopeType, apply_rotary_emb
from ltx_core.types import VIDEO_SCALE_FACTORS
from peft import LoraConfig, get_peft_model

from hicod.attention import JointAttention, joint_attention
from hicod.correction import install_corrections, sparse_attention_scores
from hicod.denoising import training_pair
from hicod.dit import CorrectionAux, predict_joint
from hicod.memory import ObservationMemoryBank, build_observation_memory
from hicod.schedule import timeline_point
from models import ltx
from training.stage2.matching import AA, AM, MatchLabels
from training.stage2.objective import correction_losses, relation_loss

CFG = {"margin": 0.5, "max_improvement": 0.4, "keep_tolerance": 0.1, "lambda_am": 1.0, "lambda_aa": 1.0}


def _tiny_backbone():
    model = LTXModel(
        model_type=LTXModelType.VideoOnly,
        num_attention_heads=2,
        attention_head_dim=32,
        in_channels=8,
        out_channels=8,
        num_layers=1,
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


def _model(seed: int = 6, dropout: float = 0.0):
    torch.manual_seed(seed)
    model = ltx.LTXVideo(device="cpu", precision="fp32")
    model.scale_factors = VIDEO_SCALE_FACTORS
    cfg = model._strategy["lora"]
    base = _tiny_backbone()
    model.transformer = get_peft_model(
        base, LoraConfig(r=32, lora_alpha=32, target_modules=cfg["target_modules"], lora_dropout=dropout)
    )
    corrections = install_corrections(base, {"enabled": True, "blocks": [0], "rank": 4, "gate_bias": -2.0})
    model.requires_grad_(False)
    corrections.requires_grad_(True)
    model.train()
    return model, corrections


def _fixture(model):
    torch.manual_seed(3127)
    # A 4x4 observed box leaves four spatial cells after distance-1 kernel-2
    # compression. Positives and negatives can therefore share one Memory time.
    positive, negative = torch.zeros(8), torch.zeros(8)
    positive[0], negative[1] = 3, 3
    bank_latent = torch.randn(8, 5, 4, 4) * 0.02
    for frame in (1, 3):
        bank_latent[:, frame, :2, :2] = positive[:, None, None]
        bank_latent[:, frame, :2, 2:] = negative[:, None, None]
    bank = ObservationMemoryBank(bank_latent, 33, 24, (5, 6), (1, 1, 5, 5))
    gt = torch.randn(8, 5, 5, 6) * 0.02
    # One clean synthetic descriptor moves from A0 top-left to A4 bottom-right.
    # The other Active and observed Memory carry its fixed positive coordinate;
    # each adjacent coordinate is a distinct distractor.
    gt[:, 0, 0, 0] = positive
    gt[:, 0, 0, 1] = negative
    gt[:, 4, 0, 0] = positive
    gt[:, 4, 0, 1] = negative
    gt[:, 4, 4, 5] = positive
    ids = (0, 4)
    memory = build_observation_memory(bank, 2, ids, ids, "cpu")
    window, _ = training_pair(model, bank, gt, ids, torch.tensor([0.5, 1.0]), torch.randn(1, 8, 2, 5, 6), memory=memory)
    n = window.active_count
    mem1 = n + memory.frame_token_ranges[1][0]
    pairs = torch.tensor([[0, mem1, mem1 + 1], [0, 30, 31]])
    relations = torch.tensor([AM, AA])
    labels = MatchLabels(pairs, relations, torch.ones(2), torch.tensor([2, 2]), {})
    context = torch.randn(1, 4, 64)
    context_mask = torch.ones(1, 4, dtype=torch.long)
    return window, pairs, relations, labels, context, context_mask


def _forward(model, fixture):
    window, pairs, relations, _, context, context_mask = fixture
    return predict_joint(
        model,
        window,
        context,
        context_mask,
        prompt_sigma=0.5,
        score_pairs=pairs,
        score_relations=relations,
        return_aux=True,
    )


def test_one_dit_forward_exposes_both_relation_scores() -> None:
    model, _ = _model()
    calls = []
    hook = model.register_forward_pre_hook(lambda *_args: calls.append(1))
    velocity, aux = _forward(model, _fixture(model))
    hook.remove()
    assert len(calls) == 1
    assert velocity.shape == (1, 60, 8)
    assert aux.before.shape == aux.after.shape == (1, 2, 2)
    assert aux.valid.shape == (1, 2, 2) and aux.valid.all()
    assert aux.block_indices.tolist() == [0]
    assert aux.valid_queries.item() > 0


def test_zero_correction_matches_disabled_correction_exactly() -> None:
    model, _ = _model()
    fixture = _fixture(model)
    corrected, _ = _forward(model, fixture)
    window, _, _, _, context, context_mask = fixture
    disabled = predict_joint(model, window, context, context_mask, prompt_sigma=0.5, disable_correction=True)
    assert torch.equal(corrected, disabled)


def test_score_labels_cannot_change_velocity_gate_or_correction() -> None:
    model, corrections = _model()
    with torch.no_grad():
        corrections["0"].up.weight.normal_(std=0.05)
    fixture = _fixture(model)
    first_velocity, first_aux = _forward(model, fixture)
    window, pairs, relations, _, context, context_mask = fixture
    changed_pairs = pairs.clone()
    changed_pairs[:, 1:] = changed_pairs[:, 1:].flip(1)
    second_velocity, second_aux = predict_joint(
        model,
        window,
        context,
        context_mask,
        prompt_sigma=0.5,
        score_pairs=changed_pairs,
        score_relations=relations,
        return_aux=True,
    )
    assert isinstance(second_aux, CorrectionAux)
    assert torch.equal(first_velocity, second_velocity)
    assert torch.equal(first_aux.gate_mean, second_aux.gate_mean)
    assert torch.equal(first_aux.correction_norm, second_aux.correction_norm)
    assert not torch.equal(first_aux.before, second_aux.before)


def test_nonzero_correction_changes_sparse_qk_scores_and_real_output() -> None:
    model, corrections = _model()
    fixture = _fixture(model)
    with torch.no_grad():
        corrections["0"].up.weight.normal_(std=0.05)
    corrected, aux = _forward(model, fixture)
    window, _, _, _, context, context_mask = fixture
    disabled = predict_joint(model, window, context, context_mask, prompt_sigma=0.5, disable_correction=True)
    assert aux.correction_norm.item() > 0
    assert not torch.equal(aux.before, aux.after)
    assert not torch.equal(corrected, disabled)


def test_am_only_and_aa_only_backward_reach_correction_up_projection() -> None:
    for relation in (AM, AA):
        model, corrections = _model()
        fixture = _fixture(model)
        _, aux = _forward(model, fixture)
        labels = fixture[3]
        keep = labels.relation == relation
        selected = MatchLabels(
            labels.pairs[keep], labels.relation[keep], labels.confidence[keep], labels.directions[keep], {}
        )
        selected_aux = {"before": aux.before[:, keep], "after": aux.after[:, keep], "valid": aux.valid[:, keep]}
        result = correction_losses(selected_aux, selected, CFG)
        (result.am if relation == AM else result.aa).backward()
        up = corrections["0"].up.weight.grad
        assert up is not None and torch.isfinite(up).all() and up.count_nonzero().item() > 0
        assert all(
            parameter.grad is None for name, parameter in model.named_parameters() if "hicod_corrections" not in name
        )
        print({"relation": "AM" if relation == AM else "AA", "up_gradient_norm": up.norm().item()})


def test_checkpointing_on_and_off_match_output_loss_and_gradient() -> None:
    model, corrections = _model()
    fixture = _fixture(model)
    state = {key: value.detach().clone() for key, value in model.state_dict().items()}
    results = []
    for checkpointing in (False, True):
        model.load_state_dict(state)
        model.transformer.get_base_model().set_gradient_checkpointing(checkpointing)
        model.train()
        velocity, aux = _forward(model, fixture)
        loss = correction_losses(aux, fixture[3], CFG).total
        loss.backward()
        results.append((velocity.detach(), loss.detach(), corrections["0"].up.weight.grad.detach().clone()))
        model.zero_grad(set_to_none=True)
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)
    torch.testing.assert_close(results[0][2], results[1][2], rtol=2e-5, atol=2e-6)
    print(
        {
            "checkpoint_output_max_error": (results[0][0] - results[1][0]).abs().max().item(),
            "checkpoint_loss_error": (results[0][1] - results[1][1]).abs().item(),
            "checkpoint_gradient_max_error": (results[0][2] - results[1][2]).abs().max().item(),
        }
    )


def test_frozen_tiny_ltx_correction_only_updates_flip_wrong_pairs_and_preserve_good_pairs() -> None:
    model, corrections = _model()
    window, _, _, _, context, context_mask = _fixture(model)
    memory = window.memory
    assert memory is not None
    memory_1 = window.active_count + memory.frame_token_ranges[1][0]
    memory_3 = window.active_count + memory.frame_token_ranges[3][0]
    assert memory.frame_token_ranges[1][1] - memory.frame_token_ranges[1][0] >= 2
    assert memory.frame_token_ranges[3][1] - memory.frame_token_ranges[3][0] >= 2
    # Predesignated same-time spatial pairs. AM candidates come from one Memory
    # frame. AA candidates come from one other Active frame, never the query frame.
    pairs = torch.tensor(
        [
            [0, memory_1, memory_1 + 1],
            [59, memory_3, memory_3 + 1],
            [0, 30, 31],
            [59, 0, 1],
        ]
    )
    relations = torch.tensor([AM, AM, AA, AA])
    labels = MatchLabels(pairs, relations, torch.ones(4), torch.full((4,), 2), {})
    frozen = {
        name: parameter.detach().clone()
        for name, parameter in model.named_parameters()
        if "hicod_corrections" not in name
    }
    assert any("lora_" in name for name in frozen)
    initial_before = None
    gradient_after_first_update = None
    for update in range(10):
        _, aux = predict_joint(
            model,
            window,
            context,
            context_mask,
            prompt_sigma=0.5,
            score_pairs=pairs,
            score_relations=relations,
            return_aux=True,
        )
        assert isinstance(aux, CorrectionAux)
        before = aux.before[0, :, 0] - aux.before[0, :, 1]
        after = aux.after[0, :, 0] - aux.after[0, :, 1]
        initial_before = aux.before.detach().clone() if initial_before is None else initial_before
        if after[0] > 0 and after[2] > 0:
            break
        result = correction_losses(aux, labels, CFG)
        model.zero_grad(set_to_none=True)
        result.total.backward()
        if update == 1:
            gradient_after_first_update = {
                "down": corrections["0"].down.weight.grad.norm().item(),
                "gate": corrections["0"].gate.weight.grad.norm().item(),
            }
        with torch.no_grad():
            for parameter in corrections.parameters():
                parameter.add_(parameter.grad, alpha=-5.0)
    assert update < 10
    assert before[[0, 2]].lt(0).all() and after[[0, 2]].gt(0).all()
    assert before[[1, 3]].gt(0).all() and after[[1, 3]].gt(0).all()
    assert isinstance(aux, CorrectionAux)
    assert torch.equal(aux.before, initial_before)
    assert gradient_after_first_update is not None
    assert gradient_after_first_update["down"] > 0 and gradient_after_first_update["gate"] > 0
    for name, parameter in model.named_parameters():
        if name in frozen:
            assert torch.equal(parameter, frozen[name]), name
            assert parameter.grad is None
    print(
        {
            "updates": update,
            "before_margins": before.tolist(),
            "after_margins": after.tolist(),
            "wrong_to_right": int(((before < 0) & (after > 0)).sum()),
            "right_to_wrong": int(((before > 0) & (after <= 0)).sum()),
            "gradient_after_first_update": gradient_after_first_update,
            "frozen_tensors": len(frozen),
            "frozen_lora_tensors": sum("lora_" in name for name in frozen),
        }
    )


def test_global_schedule_and_sparse_ownership():
    from hicod.memory import select_memory

    def point(step):
        return timeline_point(350, step, max_active=16, insertion_interval=8, denoising_steps=30)

    p = point(0)
    assert p.ids[:8] == tuple(range(0, 225, 32))
    assert len(p.ids) == 11
    refs = select_memory(p.ids, p.ids[:8], num_frames=350, sparse=True)
    assert set(refs[32]) & set(refs[64]) == {48}
    nearest, left, midpoint, right, last = sorted(i for i in set(refs[32] + refs[64]) if 32 < i < 64)
    assert (nearest, midpoint, last) == (33, 48, 63) and 33 < left < 48 < right < 63
    assert 240 in refs[224]
    assert point(8).sigmas[:2] == (62 / 70, 1)
    assert point(40).sigmas[:2] == (30 / 70, 1)
    assert point(69).sigmas[1] == 1 / 30


def test_dense_dual_rope_oracle():
    torch.manual_seed(641)

    def pe(n):
        angle = torch.randn(1, 2, n, 2)
        return angle.cos(), angle.sin()

    plan = JointAttention(
        relative_pe=pe(4),
        actual_pe=pe(7),
        active_ranges={0: (0, 2), 2: (2, 4)},
        memory_ranges={1: (0, 1), 3: (1, 3)},
        reference_map={0: ((0, 1),), 2: ((1, 3),)},
        rope_type=LTXRopeType.SPLIT,
        backend="sdpa",
    )
    pairs = torch.tensor([[2, 5, 6, 4], [0, 2, 3, -1]])
    for _ in range(2):
        q, k = (torch.randn(1, 7, 8, requires_grad=True) for _ in range(2))

        def dense(x, n, positions):
            return apply_rotary_emb(x[:, :n], positions, plan.rope_type).view(1, n, 2, 4).transpose(1, 2)

        grids = []
        for n, positions in ((7, plan.actual_pe), (4, plan.relative_pe)):
            logits = dense(q, n, positions) @ dense(k, n, positions).transpose(-1, -2)
            grids.append(logits.mean(1)[0] / 2)
        expected = torch.stack((grids[0][2, 5:7], grids[1][0, 2:4]))
        result, valid = sparse_attention_scores(q, k, 2, plan, pairs, torch.tensor([AM, AA]))
        assert valid.tolist() == [[True, True, False], [True, True, False]]
        assert torch.equal(result[:, 2], torch.zeros(2))
        torch.testing.assert_close(result[:, :2], expected, rtol=2e-6, atol=2e-6)
        actual_grads = torch.autograd.grad(result.sum(), (q, k))
        expected_grads = torch.autograd.grad(expected.sum(), (q, k))
        torch.testing.assert_close(actual_grads, expected_grads, rtol=2e-6, atol=2e-6)


def test_lora_dropout_reuses_mask_and_rng():
    model, _ = _model(dropout=0.25)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_B" in name:
                parameter.normal_(std=0.05)
    fixture = _fixture(model)
    window, _, _, _, context, mask = fixture
    start = torch.get_rng_state()
    velocity, aux = _forward(model, fixture)
    end = torch.get_rng_state()
    torch.set_rng_state(start)
    disabled = predict_joint(model, window, context, mask, prompt_sigma=0.5, disable_correction=True)
    assert torch.equal(aux.before, aux.after)
    assert torch.equal(velocity, disabled)
    assert torch.equal(end, torch.get_rng_state())


def test_invalid_pairs_do_not_poison_valid_margins():
    before = torch.tensor([[[0.0, 0.0], [float("nan"), 0.0]]])
    after = before.detach().clone().requires_grad_()
    valid = torch.tensor([[[True, True], [False, False]]])
    value = relation_loss(before, after, torch.ones(2), valid, CFG).loss
    torch.testing.assert_close(value, torch.tensor(0.16))
    value.backward()
    torch.testing.assert_close(after.grad, torch.tensor([[[-0.8, 0.8], [0.0, 0.0]]]))
    assert relation_loss(before, after, torch.ones(2), valid & False, CFG).loss.item() == 0


def test_real_joint_inputs_use_corrected_qkv_and_ignore_labels():
    """Capture only this test's tiny actual attention call, including its positional maps."""
    model, corrections = _model()
    window, pairs, relations, _, context, mask = _fixture(model)
    with torch.no_grad():
        corrections["0"].up.weight.normal_(std=0.05)

    def probe(source, labels, disable=False):
        with patch("hicod.dit.joint_attention", wraps=joint_attention) as spy:
            result = predict_joint(
                model,
                source,
                context,
                mask,
                prompt_sigma=0.5,
                score_pairs=None if disable else labels,
                score_relations=None if disable else relations,
                return_aux=not disable,
                disable_correction=disable,
            )
            assert spy.call_count == 1
            q, k, v, heads, plan = spy.call_args.args
        velocity, aux = (result, None) if disable else result
        # Construct both dense score matrices independently from the real, normalized Q/K.
        logits = []
        for pe, n in ((plan.actual_pe, plan.valid_count), (plan.relative_pe, plan.active_count)):
            qh, kh = (
                apply_rotary_emb(x[:, :n], pe, plan.rope_type).unflatten(-1, (heads, -1)).transpose(1, 2)
                for x in (q, k)
            )
            logits.append((qh @ kh.transpose(-2, -1)).mean(1)[0] / qh.shape[-1] ** 0.5)
        return (q, k, v), velocity, aux, torch.stack([logits[i][r[0], r[1:]] for i, r in enumerate(labels)])

    base, _, _, raw = probe(window, pairs, True)
    corrected, output, aux, post = probe(window, pairs)
    torch.testing.assert_close(aux.before[0], raw, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(aux.after[0], post, rtol=2e-6, atol=2e-6)
    swapped = pairs.clone()
    swapped[:, 1:] = swapped[:, 1:].flip(1)
    alternate, same, _, _ = probe(window, swapped)
    assert torch.equal(output, same)
    changed = window.tokens.clone()
    start, stop = window.memory.frame_token_ranges[1]
    changed[:, window.active_count + start : window.active_count + stop].neg_()
    other, other_output, other_aux, _ = probe(replace(window, tokens=changed), pairs)
    assert not torch.equal(output, other_output)
    assert not torch.equal(aux.correction_norm, other_aux.correction_norm)
    for old, actual, reordered, perturbed in zip(base, corrected, alternate, other, strict=True):
        assert torch.equal(actual, reordered)
        assert not torch.equal(actual[:, 0], old[:, 0])
        assert not torch.equal(actual[:, 0], perturbed[:, 0])
        assert torch.equal(actual[:, window.active_count :], old[:, window.active_count :])
        assert torch.equal(actual[:, 30:60], perturbed[:, 30:60])
    print(
        {
            "native_pre_error": (aux.before[0] - raw).abs().max().item(),
            "native_post_error": (aux.after[0] - post).abs().max().item(),
            "memory_delta": (output - other_output).abs().max().item(),
        }
    )


def test_corrected_sdpa_matches_dense_output_and_gradient():
    model, corrections = _model()
    window, pairs, relations, labels, context, mask = _fixture(model)
    with torch.no_grad():
        corrections["0"].up.weight.normal_(std=0.05)
    results = []
    for backend in ("sdpa", "reference"):
        velocity, aux = predict_joint(
            model,
            window,
            context,
            mask,
            prompt_sigma=0.5,
            backend=backend,
            score_pairs=pairs,
            score_relations=relations,
            return_aux=True,
            profile=True,
        )
        loss = velocity.square().mean() + correction_losses(aux, labels, CFG).total
        grad = torch.autograd.grad(loss, tuple(corrections.parameters()))
        assert isinstance(aux, CorrectionAux)
        assert aux.gate_histogram is not None
        assert torch.equal(aux.gate_histogram.sum(-1), aux.valid_queries.long())
        results.append((velocity, grad))
    (output, grad), (reference, expected) = results
    torch.testing.assert_close(output, reference, rtol=2e-6, atol=2e-6)
    torch.testing.assert_close(grad, expected, rtol=2e-5, atol=2e-5)
    print(
        {
            "corrected_dense_output_max_error": (output - reference).abs().max().item(),
            "corrected_dense_grad_max_error": max(
                (g - e).abs().max().item() for g, e in zip(grad, expected, strict=True)
            ),
        }
    )


if __name__ == "__main__":
    tests = sorted((name, value) for name, value in globals().items() if name.startswith("test_") and callable(value))
    for name, test in tests:
        test()
        print("PASS", name)
    print(f"{len(tests)} passed")
