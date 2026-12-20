"""Original IDs govern selection. Fractional local ranks govern v3 RoPE."""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_utility_ltx import _model

from hicod.denoising import training_pair
from hicod.dit import predict_joint, prepare_joint_input
from hicod.memory import ObservationMemoryBank, build_observation_memory
from hicod.utility import UtilityAux
from inference import hierarchical


class CoordinatesTest(unittest.TestCase):
    def setUp(self):
        self.model, self.utilities = _model()
        self.ids = tuple(range(7, 248, 16))
        self.bank = ObservationMemoryBank(
            torch.randn(8, 248, 2, 2), 1977, 24, (3, 4), (0, 1, 2, 3), original_ids=tuple(range(248)), total_frames=248
        )
        self.eps = torch.randn(1, 8, 16, 3, 4)
        self.gt = torch.randn_like(self.eps[0])
        self.sigmas = torch.tensor([0.3, 1.0] * 8)
        self.text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)

    def pair(self, gt):
        refs: dict[int, tuple[int, ...]] = {i: () for i in self.ids}
        refs[7] = (8, 11, 15)
        refs[23] = (15, 22)
        memory = build_observation_memory(self.bank, None, self.ids, self.ids, "cpu", references=refs)
        return training_pair(
            self.model,
            self.bank,
            gt,
            self.ids,
            self.sigmas,
            self.eps,
            memory=memory,
            active_only=True,
            local_time=True,
        )

    def test_fractional_time_and_no_target_leakage(self):
        w, target = self.pair(self.gt)
        m = w.memory
        self.assertEqual(m.kernel_sizes, (2, 8, 16, 2))
        self.assertEqual(m.frame_indices, (8, 11, 15, 22))
        active, flags = self.model.positions(self.eps, 24, frame_ids=torch.arange(16))
        torch.testing.assert_close(w.relative_positions, active, rtol=0, atol=0)
        torch.testing.assert_close(w.actual_positions[:, :, :192], active, rtol=0, atol=0)
        self.assertTrue(torch.equal(w.keyframes_mask[:, :192], flags))
        self.assertFalse(w.keyframes_mask[:, 192:].any())
        for j, (a, b) in m.frame_token_ranges.items():
            fraction = (j - 7) / 16
            expected = torch.tensor([fraction, 1 + 8 * fraction]) / 24
            torch.testing.assert_close(m.positions[0, 0, a:b], expected.expand(b - a, 2))
        torch.testing.assert_close(w.actual_positions[:, :, 192:], m.positions)
        sigma = w.timesteps.values.gather(1, w.timesteps.indices)
        self.assertTrue((sigma[~w.generation_mask] == 0).all())
        other = self.gt.clone()
        other[:, :, :2, 1:3] += 100
        changed, target2 = self.pair(other)
        self.assertTrue(torch.equal(w.tokens, changed.tokens) and torch.equal(target, target2))
        other[:, 1::2] += 55
        changed, target2 = self.pair(other)
        self.assertTrue(torch.equal(w.tokens, changed.tokens))
        self.assertFalse(torch.equal(target, target2))

    def test_shared_rotation_matches_dense_attention_and_gradients(self):
        with torch.no_grad():
            self.utilities["0"].output.weight.normal_(std=0.15)
        window, target = self.pair(self.gt)
        window.tokens.requires_grad_()
        params = (window.tokens, *self.utilities.parameters())
        results = []
        for backend in ("sdpa", "reference"):
            out, aux = predict_joint(
                self.model,
                window,
                *self.text,
                prompt_sigma=0.5,
                backend=backend,
                return_aux=True,
                utility_mode="joint",
            )
            assert isinstance(aux, UtilityAux)
            loss = (out - target).square().mean() + aux.weighted_u2
            gradients = torch.autograd.grad(loss, params)
            self.assertTrue(aux.bias[aux.valid].abs().max() > 0)
            self.assertTrue(gradients[0][:, 192:].abs().max() > 0)
            results.append((out, *gradients))
        for a, b in zip(*results, strict=True):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-5)

    def test_inference_keeps_full_memory_and_legacy_clocks(self):
        bank = ObservationMemoryBank(torch.randn(8, 18, 2, 2), 137, 24, (3, 4), (0, 1, 2, 3))
        cfg = hierarchical.JointConfig(4, 4, 0, 1, 2, "linear", "linear_velocity", 0.5)
        guider = SimpleNamespace(do_unconditional_generation=lambda: False, calculate=lambda x, *args: x)

        def run(version):
            windows = []
            self.model.stage2_spec = {"version": version}

            def predict(model, window, *args, **kwargs):
                windows.append(window)
                return torch.zeros_like(window.tokens[:, : window.active_count])

            with patch.object(hierarchical, "predict_joint", predict), contextlib.redirect_stdout(io.StringIO()):
                out = hierarchical.denoise_joint(
                    self.model, bank, *self.text, guider, torch.Generator().manual_seed(11), cfg
                )
            self.assertTrue(torch.equal(out[0, :, :, :2, 1:3], bank.latent))
            return windows

        modern, legacy = run(3), run(2)
        self.assertEqual(modern[0].memory.frame_indices, tuple(i for i in range(17) if i % 8))
        for new, old in zip(modern, legacy, strict=True):
            self.assertTrue(new.local_time and not old.local_time)
            self.assertEqual(new.active_ranges, old.active_ranges)
            self.assertTrue(torch.equal(new.sigmas, old.sigmas))
            if new.memory:
                self.assertEqual(new.memory.reference_map, old.memory.reference_map)
                bounds = new.memory.positions[0, 0]
                self.assertTrue((bounds[:, 1] > bounds[:, 0]).all())
            self.assertEqual(new.relative_positions[0, 0, 0, 0].item(), 0)
            if 0 not in new.active_ranges:
                self.assertGreater(old.relative_positions[0, 0, 0, 0].item(), 0)
        # A single-active tail with an external half interval is a legal inference window.
        memory = build_observation_memory(bank, 2, (0, 4, 8, 12, 16), (16,), "cpu")
        tail = prepare_joint_input(
            self.model, bank, self.eps[:, :, :1], (16,), self.sigmas[:1], memory, local_time=True, time_stride=4
        )
        assert tail.memory is not None
        self.assertTrue((tail.memory.positions[0, 0, :, 0] < 0).all())


if __name__ == "__main__":
    unittest.main()
