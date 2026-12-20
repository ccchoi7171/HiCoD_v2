"""CPU regression tests for the final Stage 2 sampling policy."""

from __future__ import annotations

import dataclasses
import unittest

from training.stage2.sampling import SamplerConfig, epoch_counts, epoch_plans, plan_sample, simulate

CFG = SamplerConfig.from_dict({"active_count": 16, "short_per_long": 0.25, "insertion_probability": 0.2})


class Stage2SamplingTest(unittest.TestCase):
    def test_config_and_round_half_up_epoch_counts(self) -> None:
        self.assertEqual(epoch_counts(2970, 19800, CFG), (2970, 743))
        self.assertEqual(epoch_counts(3, 9, CFG), (3, 1))
        self.assertEqual(epoch_counts(20, 2, CFG), (20, 2))
        with self.assertRaises(ValueError):
            SamplerConfig.from_dict({"active_count": 15, "short_per_long": 0.25, "insertion_probability": 0.2})
        with self.assertRaises(ValueError):
            SamplerConfig.from_dict({"active_count": 8, "short_per_long": 0.25, "insertion_probability": 0.2})
        with self.assertRaises(ValueError):
            SamplerConfig.from_dict({"active_count": 12, "short_per_long": 0.25, "insertion_probability": 0.2})
        with self.assertRaises(ValueError):
            SamplerConfig.from_dict(
                {"active_count": 16, "short_per_long": 0.25, "insertion_probability": 0.2, "depth": 1}
            )

    def test_short_is_dense_fixed_size_and_schedule_independent(self) -> None:
        plan = plan_sample("short/a", 16, "short", CFG, seed=9, epoch=2)
        self.assertEqual(plan.ids, tuple(range(16)))
        self.assertEqual(plan.stride, 1)
        self.assertEqual(plan.global_ids, plan.ids)
        self.assertEqual(len(plan.ids), 16)
        fields = {field.name for field in dataclasses.fields(plan)}
        self.assertNotIn("depth", fields)
        self.assertNotIn("step", fields)

    def test_long_stride_and_start_span_use_the_capped_valid_domain(self) -> None:
        plans = [plan_sample("long/a", 481, "long", CFG, seed=seed, epoch=0) for seed in range(5000)]
        self.assertEqual({plan.stride for plan in plans}, set(range(2, 17, 2)))
        self.assertTrue(all(len(plan.ids) == 16 and plan.stride % 2 == 0 for plan in plans))
        self.assertTrue(all(plan.stride <= 16 for plan in plans))
        self.assertTrue(all(0 <= plan.ids[0] and plan.ids[-1] < plan.total for plan in plans))
        self.assertGreater(len({plan.ids[0] for plan in plans}), 100)
        self.assertTrue(any(plan.ids[0] > 0 for plan in plans))
        with self.assertRaisesRegex(ValueError, "stride 16"):
            dataclasses.replace(plans[0], stride=18, ids=tuple(range(0, 288, 18)))
        narrow = [plan_sample("long/b", 90, "long", CFG, seed=i, epoch=0) for i in range(100)]
        self.assertEqual({plan.stride for plan in narrow}, {2, 4})

    def test_old_new_parity_and_fp32_noise_invariants(self) -> None:
        plans = [plan_sample(f"long/{seed}", 361, "long", CFG, seed=seed, epoch=1) for seed in range(20000)]
        for plan in plans:
            self.assertEqual(sum(plan.new), 8)
            self.assertTrue(all(a != b for a, b in zip(plan.new, plan.new[1:])))
            self.assertTrue(all(sigma == plan.q for sigma, new in zip(plan.sigmas, plan.new) if new))
            self.assertTrue(all(0 < sigma < plan.q for sigma, new in zip(plan.sigmas, plan.new) if not new))
        q_one = sum(plan.q == 1 for plan in plans) / len(plans)
        self.assertGreater(q_one, 0.185)
        self.assertLess(q_one, 0.215)
        self.assertEqual({plan.new[0] for plan in plans}, {False, True})

    def test_each_long_once_and_short_pool_rotates_without_replacement(self) -> None:
        samples = [(f"long/{i}", 361, "long") for i in range(12)] + [(f"short/{i}", 16, "short") for i in range(20)]
        epochs = [epoch_plans(samples, CFG, seed=77, epoch=epoch) for epoch in range(5)]
        for plans in epochs:
            long_keys = [plan.sample_key for plan in plans if plan.source == "long"]
            short_keys = [plan.sample_key for plan in plans if plan.source == "short"]
            self.assertEqual(len(long_keys), 12)
            self.assertEqual(len(set(long_keys)), 12)
            self.assertEqual(len(short_keys), 3)
            self.assertEqual(len(set(short_keys)), 3)
        first_five_short = [plan.sample_key for plans in epochs for plan in plans if plan.source == "short"]
        self.assertEqual(len(first_five_short), len(set(first_five_short)))
        self.assertEqual(epochs[2], epoch_plans(samples, CFG, seed=77, epoch=2))
        self.assertNotEqual(epochs[2], epoch_plans(samples, CFG, seed=78, epoch=2))

    def test_validation_epoch_is_stable_and_distinct_from_training(self) -> None:
        validation = plan_sample("long/v", 350, "long", CFG, seed=1729, epoch=-1)
        self.assertEqual(validation, plan_sample("long/v", 350, "long", CFG, seed=1729, epoch=-1))
        self.assertNotEqual(validation, plan_sample("long/v", 350, "long", CFG, seed=1729, epoch=0))

    def test_simulation_exercises_dense_short_and_long_boundaries(self) -> None:
        report = simulate(CFG, 3000, seed=19)
        self.assertEqual(report["count"], 3000)
        self.assertEqual(report["sources"], {"short": 600, "long": 2400})
        self.assertLess(report["max_old_ratio"], 1)
        self.assertGreater(report["min_old_sigma"], 0)
        self.assertIn(1, report["strides"])
        self.assertIn(2, report["strides"])
        self.assertTrue(any(stride > 2 for stride in report["strides"]))


if __name__ == "__main__":
    unittest.main()
