"""V1/V2 ablations and end-to-end token accounting without model weights."""

import unittest
from dataclasses import asdict, replace

import yaml

from inference.budget import token_budget
from inference.hierarchical import JointConfig
from inference.pipeline import resolve_joint
from models.ltx import project_path


class V2InferenceTest(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load(project_path("configs/inference.yaml").read_text())
        self.config["pipeline"] = "hierarchical"
        self.joint = JointConfig(**self.config["hierarchical"])
        self.spec = {"version": 4, "hierarchical": asdict(self.joint)}
        self.legacy = {
            "version": 3,
            "hierarchical": {
                k: v
                for k, v in asdict(self.joint).items()
                if k not in ("schedule_version", "waiting_step", "memory_compression")
            },
        }

    def test_compression_only_changes_no_other_v1_setting(self):
        v1 = resolve_joint(self.config, self.legacy)
        alt = resolve_joint({**self.config, "memory_policy": "compression_only"}, self.legacy)
        self.assertEqual(v1, resolve_joint({**self.config, "memory_policy": "v1"}, self.legacy))
        self.assertEqual(v1.schedule_version, "legacy")
        self.assertEqual(v1.memory_compression, "v1")
        self.assertEqual(alt, replace(v1, memory_compression="v2"))
        self.assertEqual(self.legacy["hierarchical"]["insertion_interval"], 8)

    def test_v2_memory_off_keeps_identical_clock_and_stage1_bypasses_memory(self):
        self.assertEqual(resolve_joint(self.config, self.spec), self.joint)
        no_mem = replace(self.joint, memory_compression="off")
        self.assertEqual(resolve_joint(self.config, None), no_mem)
        self.assertEqual(resolve_joint({**self.config, "memory_policy": "off"}, self.spec), no_mem)
        config = {
            **self.config,
            "waiting_override": 27,
            "hierarchical": {**self.config["hierarchical"], "insertion_interval": 0},
        }
        self.assertEqual(resolve_joint(config, self.spec), replace(self.joint, insertion_interval=0, waiting_step=27))

    def test_incompatible_ablations_fail_before_loading_the_model(self):
        for policy, spec in (("v1", self.spec), ("v2", self.legacy), ("compression_only", None), ("v2", None)):
            with self.subTest(policy=policy), self.assertRaises(ValueError):
                resolve_joint({**self.config, "memory_policy": policy}, spec)
        with self.assertRaises(ValueError):
            resolve_joint({**self.config, "waiting_override": 22}, self.legacy)
        with self.assertRaises(ValueError):
            resolve_joint({**self.config, "pipeline": "baseline"}, self.spec)

    def test_budget_uses_observed_crop_and_real_window_membership(self):
        result = token_budget(self.joint)
        self.assertEqual((result["padded_frames"], result["latents"]), (2881, 361))
        self.assertEqual((result["canvas_tokens"], result["observation_tokens"]), (576, 324))
        self.assertEqual(result["forwards"], 2280)
        self.assertEqual(result["pairs_per_head_per_block"], 193020143616)
        rows = result["depths"]
        self.assertEqual([row["windows"] for row in rows], [1, 2, 4, 8, 15, 30])
        self.assertEqual([row["memory_tokens"] for row in rows], [29249, 55110, 91125, 87480, 58320, 0])
        peak = rows[1]["peak_window"]
        self.assertEqual((peak["memory"], peak["references"]), (38840, 39215))
        self.assertEqual(peak["pairs"], 9216**2 + 576 * 39215)
        self.assertEqual(rows[0]["peak_window"]["max_per_active"], 2660)

    def test_short_input_and_zero_interval_skip_memory(self):
        for frames, interval, calls in ((121, 8, 30), (129, 0, 60)):
            budget = token_budget(replace(self.joint, insertion_interval=interval), frames=frames, prompts=1)
            self.assertEqual(budget["forwards"], calls)
            self.assertTrue(all(row["memory_tokens"] == 0 or row["steps"] == 0 for row in budget["depths"]))
