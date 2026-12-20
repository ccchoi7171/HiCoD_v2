"""CLI override contracts for Stage 1 and Stage 2 training."""

from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from unittest.mock import patch

import yaml

import train
from models.ltx import project_path


def _run(stage: str, *arguments: str) -> tuple[dict, dict]:
    captured = {}

    def run(config, **flags):
        captured["config"] = deepcopy(config)
        captured["flags"] = flags

    target = f"training.{stage}.runner.run"
    with patch(target, side_effect=run), patch.object(sys, "argv", ["train.py", "--stage", stage, *arguments]):
        train.main()
    return captured["config"], captured["flags"]


class TrainingCliTest(unittest.TestCase):
    def test_stage1_defaults_remain_in_yaml(self) -> None:
        expected = yaml.safe_load(project_path("configs/stage1.yaml").read_text())
        actual, _ = _run("stage1", "--simulate", "10")
        self.assertEqual(actual, expected)

    def test_stage1_shared_and_lora_overrides_are_nested_correctly(self) -> None:
        cfg, flags = _run(
            "stage1",
            "--dry-run",
            "--epochs",
            "20",
            "--learning-rate",
            "2e-4",
            "--min-learning-rate",
            "2e-5",
            "--batch-size",
            "1",
            "--gradient-accumulation-steps",
            "8",
            "--no-gradient-checkpointing",
            "--save-every-samples",
            "250",
            "--validate-every-epochs",
            "2",
            "--validation-limit",
            "3",
            "--short-limit",
            "75",
            "--long-limit",
            "25",
            "--long-repeats",
            "4",
            "--seed",
            "99",
            "--output-dir",
            "outputs/custom",
            "--lora-rank",
            "48",
            "--lora-alpha",
            "24",
            "--self-rank",
            "32",
            "--self-alpha",
            "16",
            "--cross-rank",
            "40",
            "--cross-alpha",
            "20",
            "--adaln-rank",
            "24",
            "--adaln-alpha",
            "12",
            "--ffn-rank",
            "16",
            "--ffn-alpha",
            "8",
            "--lora-dropout",
            "0.1",
        )
        self.assertTrue(flags["dry_run"])
        self.assertEqual(
            {
                key: cfg[key]
                for key in (
                    "epochs",
                    "learning_rate",
                    "final_learning_rate",
                    "batch_size",
                    "gradient_accumulation_steps",
                )
            },
            {
                "epochs": 20,
                "learning_rate": 2e-4,
                "final_learning_rate": 2e-5,
                "batch_size": 1,
                "gradient_accumulation_steps": 8,
            },
        )
        self.assertEqual((cfg["short_limit"], cfg["long_limit"], cfg["validation_limit"]), (75, 25, 3))
        self.assertFalse(cfg["gradient_checkpointing"])
        self.assertEqual(cfg["lora"]["self_rank"], 32)
        self.assertEqual(cfg["lora"]["ffn_alpha"], 8)

    def test_stage2_ratio_utility_and_adapter_overrides(self) -> None:
        cfg, _ = _run(
            "stage2",
            "--simulate",
            "10",
            "--short-per-long",
            "3",
            "--utility-learning-rate",
            "3e-4",
            "--stage1-adapter",
            "outputs/start/best.safetensors",
            "--min-learning-rate",
            "1e-6",
        )
        self.assertEqual(cfg["sampling"]["short_per_long"], 3)
        self.assertEqual(cfg["utility_learning_rate"], 3e-4)
        self.assertEqual(cfg["stage1_adapter"], "outputs/start/best.safetensors")
        self.assertEqual(cfg["final_learning_rate"], 1e-6)

    def test_stage2_resume_replaces_configured_initial_adapter(self) -> None:
        cfg, _ = _run(
            "stage2",
            "--config",
            "outputs/overfit100/configs/stage2.yaml",
            "--resume",
            "outputs/overfit100/stage2/last.safetensors",
            "--simulate",
            "10",
        )
        self.assertIsNone(cfg["stage1_adapter"])
        self.assertEqual(cfg["resume"], "outputs/overfit100/stage2/last.safetensors")

        with self.assertRaises(SystemExit):
            _run(
                "stage2",
                "--resume",
                "outputs/stage2/last.safetensors",
                "--stage1-adapter",
                "outputs/stage1/best.safetensors",
            )


if __name__ == "__main__":
    unittest.main()
