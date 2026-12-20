"""CPU-only contracts for the final Stage 1 optimizer and sample cursor."""

from __future__ import annotations

import copy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import yaml

from training.stage1 import runner


def config() -> dict:
    cfg = yaml.safe_load((Path(__file__).resolve().parents[1] / "configs/stage1.yaml").read_text())
    cfg.update(
        device="cpu",
        precision="fp32",
        gradient_accumulation_steps=3,
        save_every_samples=5,
        log_every=100,
        cpu_prefetch=False,
    )
    return cfg


class ScheduleTest(unittest.TestCase):
    def test_final_config_contract(self):
        cfg = config()
        runner._check_config(cfg)
        for key, bad in (
            ("active_count", 2),
            ("long_repeats", 1),
            ("long_min_stride", 1),
            ("epochs", 6),
        ):
            changed = {**cfg, key: bad}
            with self.assertRaises(ValueError):
                runner._check_config(changed)
        with self.assertRaises(ValueError):
            runner._check_config({**cfg, "save_every": 1250})
        with self.assertRaises(ValueError):
            runner._check_config({**cfg, "lora": {"rank": 128, "alpha": 128, "dropout": 0.1}})

    def test_linear_lr_uses_optimizer_updates(self):
        cfg = config()
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        optimizer, scheduler = runner._optimizer([parameter], cfg, 15)
        applied = []
        boundary_next = []
        for update in range(15):
            applied.append(optimizer.param_groups[0]["lr"])
            parameter.grad = torch.ones_like(parameter)
            optimizer.step()
            scheduler.step()
            if (update + 1) % 3 == 0:
                boundary_next.append(optimizer.param_groups[0]["lr"])
        self.assertEqual(scheduler.last_epoch, 15)
        self.assertAlmostEqual(applied[0], 1e-4)
        self.assertEqual(
            [round(x, 8) for x in boundary_next],
            [0.000082, 0.000064, 0.000046, 0.000028, 0.00001],
        )

    def test_sample_threshold_and_atomic_alias_pair(self):
        self.assertFalse(runner._checkpoint_due(4996, 4999, 5000))
        self.assertTrue(runner._checkpoint_due(4999, 5003, 5000))
        with tempfile.TemporaryDirectory(prefix="hicod-stage1-alias-") as directory:
            root = Path(directory)
            source, alias = (
                root / "sample_000005003.safetensors",
                root / "last.safetensors",
            )
            source.write_bytes(b"adapter-one")
            source.with_suffix(".pt").write_bytes(b"state-one")
            runner._publish_checkpoint_alias(source, alias)
            self.assertEqual(alias.read_bytes(), b"adapter-one")
            self.assertEqual(alias.with_suffix(".pt").read_bytes(), b"state-one")
            other = root / "sample_000010003.safetensors"
            other.write_bytes(b"adapter-two")
            other.with_suffix(".pt").write_bytes(b"state-two")
            runner._publish_checkpoint_alias(other, alias)
            self.assertEqual(alias.read_bytes(), b"adapter-two")
            self.assertEqual(source.read_bytes(), b"adapter-one")

    def test_five_epochs_validate_once_and_save_actual_sample_cursor(self):
        cfg = config()
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        model = SimpleNamespace(device=torch.device("cpu"))
        training = [
            SimpleNamespace(subset="121f"),
            SimpleNamespace(subset="longvideos"),
        ]
        losses = iter((5.0, 4.0, 4.5, 3.0, 3.5))
        applied_lrs, saved, events = [], [], []

        def step(_model, _params, optimizer, _inputs, count, _cfg, _empty, _profile):
            applied_lrs.append(optimizer.param_groups[0]["lr"])
            optimizer.zero_grad(set_to_none=True)
            parameter.square().backward()
            optimizer.step()
            return {
                "loss": 1.0,
                "grad_norm": 2.0,
                "samples": [],
                "effective_batch": count,
                "seconds": 0.0,
                "peak_gib": 0.0,
            }

        def save(path, _model, _optimizer, step_number, _device, _spec, *, stage_state):
            path.write_bytes(b"adapter")
            path.with_suffix(".pt").write_bytes(b"state")
            saved.append((path.name, step_number, copy.deepcopy(stage_state)))

        with (
            tempfile.TemporaryDirectory(prefix="hicod-stage1-train-") as directory,
            patch.object(runner, "_step", side_effect=step),
            patch.object(runner, "_inputs", return_value=iter(())),
            patch.object(runner, "evaluate", side_effect=lambda *_: {"loss": next(losses)}),
            patch.object(runner, "validation_spec", return_value={"policy": "fixed"}),
            patch.object(runner, "save_checkpoint", side_effect=save),
            patch.object(runner, "_record", side_effect=lambda _path, **row: events.append(row)),
        ):
            runner._train(
                cfg,
                model,
                [parameter],
                None,
                training,
                [SimpleNamespace()],
                {"fingerprint": "fixed", "members": []},
                Path(directory),
            )
            root = Path(directory)
            self.assertTrue((root / "last.safetensors").is_file())
            self.assertTrue((root / "best.safetensors").is_file())

        validations = [row for row in events if row["event"] == "validation"]
        self.assertEqual([row["completed_samples"] for row in validations], [4, 8, 12, 16, 20])
        self.assertEqual([row["loss"] for row in validations], [5.0, 4.0, 4.5, 3.0, 3.5])
        self.assertEqual(saved[-1][0], "sample_000000020.safetensors")
        self.assertEqual(saved[-1][1], 10)
        final = saved[-1][2]
        self.assertEqual(
            (final["epoch"], final["next_sample"], final["completed_samples"]),
            (5, 0, 20),
        )
        self.assertEqual(final["history"], [[4, 5.0], [8, 4.0], [12, 4.5], [16, 3.0], [20, 3.5]])
        self.assertEqual(final["best"], 3.0)
        self.assertEqual(final["scheduler"]["last_epoch"], 10)
        self.assertAlmostEqual(applied_lrs[0], 1e-4)
        self.assertAlmostEqual(applied_lrs[-1], 1.9e-5)


if __name__ == "__main__":
    unittest.main()
