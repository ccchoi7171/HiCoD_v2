"""CPU regression tests for the final Stage 1 sampling contract."""

from __future__ import annotations

import random
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from hicod.schedule import TRAINING_MODES
from training.stage1.active import Example
from training.stage1.sampling import (
    MODES,
    mask_geometry,
    sample_active,
    sample_draw_mask,
    sample_sigmas,
    simulate,
)

CONFIG = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/stage1.yaml").read_text())
MASK = CONFIG["spatial_mask"]
PROBABILITIES = {"mixed": 0.8, "pure": 0.2}


class Stage1SamplingTest(unittest.TestCase):
    def test_short_is_all_sixteen_latents_at_stride_one(self):
        expected = tuple(range(16))
        for seed in range(20):
            self.assertEqual(sample_active(random.Random(seed), 16, 16, long=False), expected)
        with self.assertRaisesRegex(ValueError, "exactly 16"):
            sample_active(random.Random(0), 17, 16, long=False)

    def test_long_is_valid_stratified_and_never_falls_back(self):
        starts = set()
        for seed in range(200):
            rows = [
                sample_active(
                    random.Random(seed),
                    360,
                    16,
                    long=True,
                    minimum=2,
                    repeat=r,
                    repeats=3,
                )
                for r in range(3)
            ]
            for ids in rows:
                stride = ids[1] - ids[0]
                self.assertGreaterEqual(stride, 2)
                self.assertEqual(ids, tuple(ids[0] + i * stride for i in range(16)))
                self.assertLess(ids[-1], 360)
                starts.add(ids[0])
        self.assertGreater(len(starts), 1)
        with self.assertRaisesRegex(ValueError, "no valid stride"):
            sample_active(random.Random(0), 16, 16, long=True, minimum=2, repeat=0, repeats=3)

    def test_mixed_formula_is_exact_and_fp32(self):
        rng = random.Random(842)
        expected_rng = random.Random(842)
        seed = expected_rng.getrandbits(63)
        generator = torch.Generator(device="cpu").manual_seed(seed)
        tau = 2.0 * torch.rand((), device="cpu", dtype=torch.float32, generator=generator)
        low = (1.0 - tau).clamp_min(0.0)
        high = (2.0 - tau).clamp_max(1.0)
        expected = low + (high - low) * torch.rand(16, device="cpu", dtype=torch.float32, generator=generator)
        mode, actual = sample_sigmas(rng, 16, PROBABILITIES, mode="mixed")
        self.assertEqual(mode, "mixed")
        self.assertEqual(actual.dtype, torch.float32)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(((actual >= low) & (actual <= high)).all())

    def test_modes_and_pure_count_distribution(self):
        modes = Counter()
        counts = Counter()
        positions = Counter()
        rng = random.Random(914)
        for _ in range(20_000):
            mode, levels = sample_sigmas(rng, 16, PROBABILITIES)
            modes[mode] += 1
            if mode == "pure":
                pure = (levels == 1).nonzero().flatten().tolist()
                counts[len(pure)] += 1
                positions.update(pure)
                self.assertEqual(len(pure), len(set(pure)))
        self.assertEqual(MODES, ("mixed", "pure"))
        self.assertLess(abs(modes["mixed"] / sum(modes.values()) - 0.8), 0.015)
        self.assertEqual(set(counts), set(range(1, 17)))
        self.assertLess(max(counts.values()) / min(counts.values()), 1.6)
        self.assertEqual(set(positions), set(range(16)))

    def test_pure_reuses_the_paired_mixed_draw_before_replacement(self):
        _, mixed = sample_sigmas(random.Random(72), 16, PROBABILITIES, mode="mixed")
        _, pure = sample_sigmas(random.Random(72), 16, PROBABILITIES, mode="pure")
        replaced = pure == 1
        self.assertTrue(replaced.any())
        self.assertTrue(torch.equal(pure[~replaced], mixed[~replaced]))

    def test_long_repeat_masks_are_distinct_and_replayable(self):
        for seed in range(100):
            key = f"draw/{seed}"
            first = [sample_draw_mask(key, i, MASK, distinct_repeats=True) for i in range(3)]
            replay = [sample_draw_mask(key, i, MASK, distinct_repeats=True) for i in range(3)]
            self.assertEqual([mask_geometry(m) for m in first], [mask_geometry(m) for m in replay])
            self.assertEqual(len({mask_geometry(m) for m in first}), 3)

    def test_pair_passes_source_ids_and_all_active_sigmas(self):
        ids = tuple(range(20, 261, 16))
        example = Example(
            bank=object(),
            ids=ids,
            gt=torch.zeros(128, 16, 1, 1),
            noise=torch.ones(1, 128, 16, 1, 1),
            text=(torch.empty(0), torch.empty(0)),
            seed="pair",
            info={},
        )
        captured = {}

        def fake_pair(model, bank, gt, actual_ids, levels, noise, *, active_only):
            captured.update(ids=actual_ids, levels=levels, active_only=active_only)
            return "window", "target"

        with patch("training.stage1.active.training_pair", fake_pair):
            self.assertEqual(
                example.pair(object(), CONFIG, mode="scheduled")[:],
                ("window", "target"),
            )
        self.assertEqual(captured["ids"], ids)
        self.assertEqual(captured["levels"].shape, (16,))
        self.assertTrue(captured["active_only"])

    def test_simulation_reports_final_contract(self):
        report = simulate(CONFIG, 2900)
        self.assertEqual(report["temporal"]["short_16"]["strides"], {1: 2000})
        self.assertEqual(report["long_repeat_duplicate_masks"], 0)
        self.assertEqual(report["active_count"], 16)
        self.assertEqual(report["long_min_stride"], 2)
        self.assertEqual(set(report["modes"]), set(TRAINING_MODES))
        self.assertEqual(report["schedule"], CONFIG["schedule"])
        self.assertEqual(set(report["phases"]), {"uniform", "independent", "insertion", "waiting", "final"})
        self.assertGreater(report["moving_fraction"], 0)
        self.assertLessEqual(report["moving_fraction"], 1)
        self.assertTrue(
            all(min(map(int, row["strides"])) >= 2 for key, row in report["temporal"].items() if key.startswith("long"))
        )
        self.assertTrue(
            all(set(row["strides"]) == {1} for key, row in report["temporal"].items() if key.startswith("short"))
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
