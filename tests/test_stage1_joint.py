"""CPU checks with a real LTX video block and sixteen packed Stage 1 crops."""

import random
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch
from ltx_core.types import VIDEO_SCALE_FACTORS
from test_utility_ltx import _tiny_backbone

from hicod.denoising import training_pair
from hicod.dit import predict_joint
from hicod.memory import ObservationMemoryBank
from models.ltx import LTXVideo
from training.objective import joint_loss
from training.stage1 import validation
from training.stage1.active import Example


class JointTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(73)
        self.model = LTXVideo(device="cpu", precision="fp32")
        self.model.scale_factors = VIDEO_SCALE_FACTORS
        self.model.transformer = _tiny_backbone()
        self.gt = torch.randn(8, 16, 3, 4)
        self.eps = torch.randn_like(self.gt[None])
        self.bank = ObservationMemoryBank(torch.randn(8, 16, 2, 2), 121, 24, (3, 4), (0, 1, 2, 3))
        self.levels = torch.linspace(0.03, 1, 16)
        self.text = torch.randn(1, 4, 64), torch.ones(1, 4, dtype=torch.long)

    def pair(self, start=0, stride=1, bank=None):
        ids = tuple(start + stride * i for i in range(16))
        return training_pair(self.model, bank or self.bank, self.gt, ids, self.levels, self.eps, active_only=True)

    def test_rope_keyframes_and_joint_velocity_ignore_source_gaps(self):
        expected = (torch.arange(17) * 8 - 7).clamp_min(0).float().unfold(0, 2, 1) / 24
        outputs = []
        for start, stride in ((0, 1), (7, 2), (20, 16)):
            window, _ = self.pair(start, stride)
            self.assertIsNone(window.memory)
            self.assertEqual(tuple(window.active_ranges), tuple(start + stride * i for i in range(16)))
            bounds = window.relative_positions[0, 0].view(16, 12, 2)
            torch.testing.assert_close(bounds, expected[:, None].expand_as(bounds))
            flags = window.keyframes_mask.view(16, -1)
            self.assertTrue(flags[0].all() and not flags[1:].any())
            outputs.append(predict_joint(self.model, window, *self.text, prompt_sigma=0.5))
        for result in outputs[1:]:
            self.assertTrue(torch.equal(result, outputs[0]))

        # Indexed Stage 2 banks continue to reserve zero for the true first frame.
        ids = tuple(range(7, 38, 2))
        indexed = replace(self.bank, original_ids=ids, rgb_frames=2880, total_frames=360)
        window, _ = self.pair(7, 2, indexed)
        self.assertFalse(window.keyframes_mask.any())
        relative, _ = self.model.positions(self.eps, 24, frame_ids=torch.arange(1, 17))
        actual, _ = self.model.positions(self.eps, 24, frame_ids=torch.tensor(ids))
        self.assertTrue(
            torch.equal(window.relative_positions, relative) and torch.equal(window.actual_positions, actual)
        )

    def test_both_attention_directions_and_masked_flow_gradients(self):
        w, target = self.pair(20, 16)
        g = w.generation_mask
        self.assertTrue(torch.equal(g.view(16, 12), g[:, :12].expand(16, 12)))
        indices = w.timesteps.indices
        self.assertTrue(torch.equal(indices.view(16, 12), g.view(16, 12) * torch.arange(1, 17)[:, None]))
        levels = w.timesteps.values.gather(1, indices)
        self.assertTrue(torch.equal(levels.view(16, 12), g.view(16, 12) * self.levels[:, None]))
        sigma = self.levels[None, None, :, None, None]
        mixed = self.gt[None] * (1 - sigma) + self.eps * sigma
        self.assertTrue(torch.equal(w.tokens[g], self.model.patchify(mixed)[g]))
        self.assertTrue(torch.equal(w.tokens[~g], self.model.patchify(self.bank.latent[None])[0]))
        self.assertTrue(torch.equal(target[g], self.model.patchify(self.eps - self.gt[None])[g]))
        self.assertFalse(target[~g].any())
        w.tokens.requires_grad_()
        v = predict_joint(self.model, w, *self.text, prompt_sigma=0.5)
        for source, dest in ((0, 15), (15, 0)):
            dv = torch.autograd.grad(v.view(16, 12, 8)[dest, -1].sum(), w.tokens, retain_graph=True)[0]
            self.assertGreater(dv.view(16, 12, 8)[source, -1].abs().max().item(), 0)
        loss = joint_loss(w, v, target)
        torch.testing.assert_close(loss, (v[g] - target[g]).square().mean())
        grad = torch.autograd.grad(loss, v)[0]
        self.assertFalse(grad[~g].any())
        self.assertTrue(grad.view(16, -1).abs().sum(-1).gt(0).all())

        # Waiting Active frames remain available to attention but do not own
        # an FM target. Only their loss/gradient rows are removed.
        active_mask = torch.tensor([True] * 8 + [False] * 8)
        masked = joint_loss(w, v, target, active_mask)
        selected = g.view(16, -1)[:8]
        expected = (
            (v.view(16, -1, v.shape[-1])[:8][selected] - target.view(16, -1, target.shape[-1])[:8][selected])
            .square()
            .mean()
        )
        torch.testing.assert_close(masked, expected)
        masked_grad = torch.autograd.grad(masked, v)[0].view(16, -1)
        self.assertTrue(masked_grad[:8].abs().sum(-1).gt(0).all())
        self.assertFalse(masked_grad[8:].any())
        with self.assertRaisesRegex(ValueError, "generated active token"):
            joint_loss(w, v, target, torch.zeros(16, dtype=torch.bool))

    def test_validation_uses_fixed_pairs_weighted_modes_and_frame_bins(self):
        cfg = {
            "seed": 1729,
            "schedule": {
                "cycle_steps": 30,
                "insertion_intervals": [3, 6, 8, 9, 12, 15, 18, 21, 24, 27, 30],
                "waiting_steps": [12, 15, 18, 21, 24, 27, 30],
                "mode_probabilities": {"scheduled": 0.5, "uniform": 0.3, "independent": 0.2},
                "waiting_loss": "exclude",
            },
            "prompt_sigma": 0.5,
        }
        samples = [SimpleNamespace(split="validation", subset=name, id=name) for name in ("121f", "longvideos")]

        def fixed(sample, _, *, epoch, repeat):
            self.assertEqual((epoch, repeat), (-1, 0))
            stride = 1 if sample.subset == "121f" else 2
            info = {
                "subset": sample.subset,
                "source": "tiny",
                "stride": stride,
                "mask_type": "test",
                "bbox": [1, 0, 3, 2],
            }
            ids = tuple(stride * i for i in range(16))
            return Example(self.bank, ids, self.gt, self.eps, self.text, sample.id, info)

        state = random.getstate(), torch.get_rng_state()
        with patch.object(validation, "read_draw", fixed), patch.object(validation, "prepare", lambda m, x, **kw: x):
            first = validation.evaluate(self.model, samples, cfg)
            self.assertEqual(first, validation.evaluate(self.model, samples, cfg))
        self.assertTrue(
            self.model.training and state[0] == random.getstate() and torch.equal(state[1], torch.get_rng_state())
        )
        self.assertEqual([row["id"] for row in first["samples"]], [s.id for s in samples])
        groups = first["groups"]
        self.assertEqual(set(groups["subset"]), {"121f", "longvideos"})
        scored_frames = sum(r["count"] for r in groups["sigma"].values())
        self.assertGreaterEqual(scored_frames, 64)
        self.assertLessEqual(scored_frames, 96)
        self.assertAlmostEqual(
            first["loss"],
            0.5 * groups["mode"]["scheduled"]["loss"]
            + 0.3 * groups["mode"]["uniform"]["loss"]
            + 0.2 * groups["mode"]["independent"]["loss"],
        )
        self.assertGreater(groups["motion"]["moving"]["count"], 0)
        self.assertNotIn("waiting", groups["motion"])
        self.assertEqual(sum(row["count"] for row in groups["phase"].values()), 6)
        self.assertFalse(first["inference"])

    def test_waiting_loss_policy_never_scores_clean_frames(self):
        state = SimpleNamespace(
            mode="scheduled",
            sigmas=(0.0,) + (0.5,) * 15,
            moving=(False,) + (True,) * 7 + (False,) * 8,
            new=(False,) * 16,
            q=0.5,
            insertion_interval=8,
            waiting_step=24,
            phase="waiting",
        )
        example = Example(
            self.bank,
            tuple(range(16)),
            self.gt,
            self.eps,
            self.text,
            "waiting",
            {},
        )
        schedule = {
            "cycle_steps": 30,
            "insertion_intervals": [8],
            "waiting_steps": [24],
            "mode_probabilities": {"scheduled": 1.0, "uniform": 0.0, "independent": 0.0},
            "waiting_loss": "include",
        }
        with (
            patch("training.stage1.active.sample_training_state", return_value=state),
            patch("training.stage1.active.training_pair", return_value=("window", "target")),
        ):
            self.assertEqual(example.pair(self.model, {"schedule": schedule}), ("window", "target"))
        self.assertFalse(example.info["loss_frames"][0])
        self.assertTrue(all(example.info["loss_frames"][1:]))
        self.assertEqual(example.info["moving_count"], 7)
        self.assertEqual(example.info["loss_frame_count"], 15)


if __name__ == "__main__":
    unittest.main()
