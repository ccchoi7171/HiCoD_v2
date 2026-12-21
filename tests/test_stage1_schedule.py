"""CPU-only contracts for the final Stage 1 optimizer and sample cursor."""

from __future__ import annotations

import copy
import random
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
    def test_epoch_horizon_and_fixed_train_pool_are_resume_contracts(self):
        cfg = config()
        longer = {**cfg, "epochs": 10}
        self.assertNotEqual(runner._signature(cfg, "same"), runner._signature(longer, "same"))

        samples = [
            SimpleNamespace(subset=subset, split="train", id=f"{subset}-{index}")
            for subset, count in (("121f", 8), ("longvideos", 5))
            for index in range(count)
        ]
        limited = {**cfg, "short_limit": 3, "long_limit": 2}
        first = runner._training_subset(samples, limited)
        second = runner._training_subset(list(reversed(samples)), limited)
        self.assertEqual([(s.subset, s.id) for s in first], [(s.subset, s.id) for s in second])
        self.assertEqual(runner._training_subset(samples, cfg), samples)
        self.assertEqual(sum(s.subset == "121f" for s in first), 3)
        self.assertEqual(sum(s.subset == "longvideos" for s in first), 2)
        self.assertEqual(len(runner._epoch(first, limited, 0)), 3 + 2 * limited["long_repeats"])

    def test_final_config_contract(self):
        cfg = config()
        runner._check_config(cfg)
        for key, bad in (
            ("active_count", 2),
            ("long_min_stride", 1),
            ("epochs", 0),
            ("batch_size", 0),
            ("validate_every_epochs", 0),
        ):
            changed = {**cfg, key: bad}
            with self.assertRaises(ValueError):
                runner._check_config(changed)
        runner._check_config({**cfg, "epochs": 20, "long_repeats": 1})
        with self.assertRaises(ValueError):
            runner._check_config({**cfg, "save_every": 1250})
        invalid_wait = copy.deepcopy(cfg)
        invalid_wait["schedule"]["waiting_loss"] = "score-clean"
        with self.assertRaises(ValueError):
            runner._check_config(invalid_wait)
        invalid_modes = copy.deepcopy(cfg)
        invalid_modes["schedule"]["mode_probabilities"] = {"scheduled": 1.0}
        with self.assertRaises(ValueError):
            runner._check_config(invalid_modes)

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

    def test_validation_cadence_and_save_actual_sample_cursor(self):
        cfg = config()
        cfg["validate_every_epochs"] = 2
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        model = SimpleNamespace(device=torch.device("cpu"))
        training = [
            SimpleNamespace(subset="121f"),
            SimpleNamespace(subset="longvideos"),
        ]
        losses = iter((4.0, 3.0, 2.0))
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
        self.assertEqual([row["completed_samples"] for row in validations], [8, 16, 20])
        self.assertEqual([row["loss"] for row in validations], [4.0, 3.0, 2.0])
        self.assertEqual(saved[-1][0], "sample_000000020.safetensors")
        self.assertEqual(saved[-1][1], 10)
        final = saved[-1][2]
        self.assertEqual(
            (final["epoch"], final["next_sample"], final["completed_samples"]),
            (5, 0, 20),
        )
        self.assertTrue(final["pending_validation"])
        self.assertEqual(final["history"], [[8, 4.0], [16, 3.0]])
        self.assertEqual(final["best"], 3.0)
        self.assertEqual(validations[-1]["history"], [[8, 4.0], [16, 3.0], [20, 2.0]])
        self.assertEqual(validations[-1]["best"], 2.0)
        self.assertEqual(final["scheduler"]["last_epoch"], 10)
        self.assertAlmostEqual(applied_lrs[0], 1e-4)
        self.assertAlmostEqual(applied_lrs[-1], 1.9e-5)

    def test_overfit_baseline_render_and_numbered_epoch_checkpoint(self):
        cfg = config()
        cfg.update(
            epochs=10,
            batch_size=1,
            gradient_accumulation_steps=1,
            overfit_manifest="outputs/overfit75_25/manifest-fixed.jsonl",
            render_validation=True,
        )
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        model = SimpleNamespace(device=torch.device("cpu"))
        events, saved = [], []

        def step(_model, _params, optimizer, _inputs, count, _cfg, _empty, _profile):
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

        def save(path, _model, _optimizer, _step, _device, _spec, *, stage_state):
            path.write_bytes(b"adapter")
            path.with_suffix(".pt").write_bytes(b"state")
            saved.append((path.name, copy.deepcopy(stage_state)))

        def render(_model, _held_out, _cfg, _output, epoch):
            return {"epoch": epoch, "samples": [], "seconds": 0.0}

        with (
            tempfile.TemporaryDirectory(prefix="hicod-stage1-overfit-") as directory,
            patch.object(runner, "_step", side_effect=step),
            patch.object(runner, "_inputs", return_value=iter(())),
            patch.object(
                runner,
                "evaluate",
                side_effect=[{"loss": value} for value in (11.0, 10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0)],
            ),
            patch.object(runner, "validation_spec", return_value={"policy": "fixed"}),
            patch.object(runner, "save_checkpoint", side_effect=save),
            patch.object(runner, "_record", side_effect=lambda _path, **row: events.append(row)),
            patch("training.render.render_validation", side_effect=render),
        ):
            runner._train(
                cfg,
                model,
                [parameter],
                None,
                [SimpleNamespace(subset="121f")],
                [SimpleNamespace()],
                {"fingerprint": "fixed", "members": []},
                Path(directory),
            )
            root = Path(directory)
            self.assertTrue((root / "epoch_001.safetensors").is_file())
            self.assertTrue((root / "epoch_010.safetensors").is_file())
            self.assertTrue((root / "last.safetensors").is_file())
            self.assertTrue((root / "best.safetensors").is_file())

        validations = [row for row in events if row["event"] == "validation"]
        self.assertEqual([row["epoch"] for row in validations], list(range(11)))
        self.assertTrue(validations[0]["baseline"])
        self.assertTrue(all("baseline" not in row for row in validations[1:]))
        self.assertEqual([row["epoch"] for row in events if row["event"] == "render"], list(range(11)))
        self.assertEqual([name for name, _state in saved], [f"epoch_{epoch:03d}.safetensors" for epoch in range(1, 11)])
        self.assertTrue(saved[-1][1]["pending_validation"])
        self.assertEqual(saved[-1][1]["history"], validations[-2]["history"])
        self.assertEqual(validations[-1]["history"], [[epoch, 11.0 - epoch] for epoch in range(1, 11)])
        self.assertEqual(validations[-1]["best"], 1.0)
        for epoch in range(1, 11):
            self.assertEqual(
                [row["event"] for row in events if row.get("epoch") == epoch and row["event"] != "train"],
                ["checkpoint", "validation", "render"],
            )

    def test_overfit_resume_skips_baseline_and_finishes_exact_epoch_budget(self):
        cfg = config()
        cfg.update(
            epochs=10,
            batch_size=1,
            gradient_accumulation_steps=1,
            resume="outputs/overfit75_25/stage1/last.safetensors",
            overfit_manifest="outputs/overfit75_25/manifest-fixed.jsonl",
            render_validation=True,
        )
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        model = SimpleNamespace(device=torch.device("cpu"))
        events, saved = [], []

        def restore(_path, optimizer, _device, _spec, *, stage_state):
            scheduler = runner._linear_scheduler(
                optimizer,
                total_updates=10,
                initial=cfg["learning_rate"],
                final=cfg["final_learning_rate"],
            )
            for _ in range(9):
                parameter.grad = torch.ones_like(parameter)
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            stage_state.update(
                epoch=9,
                next_sample=0,
                completed_samples=9,
                best=2.0,
                history=[[epoch, 11.0 - epoch] for epoch in range(1, 10)],
                scheduler=scheduler.state_dict(),
                python_rng=random.getstate(),
            )
            return 9

        def step(_model, _params, optimizer, _inputs, count, _cfg, _empty, _profile):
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
            tempfile.TemporaryDirectory(prefix="hicod-stage1-resume-") as directory,
            patch.object(runner, "resume", side_effect=restore),
            patch.object(runner, "_step", side_effect=step),
            patch.object(runner, "_inputs", return_value=iter(())),
            patch.object(runner, "evaluate", return_value={"loss": 1.0}),
            patch.object(runner, "validation_spec", return_value={"policy": "fixed"}),
            patch.object(runner, "save_checkpoint", side_effect=save),
            patch.object(runner, "_record", side_effect=lambda _path, **row: events.append(row)),
            patch("training.render.render_validation", return_value={"epoch": 10, "samples": [], "seconds": 0.0}),
        ):
            runner._train(
                cfg,
                model,
                [parameter],
                None,
                [SimpleNamespace(subset="121f")],
                [SimpleNamespace()],
                {"fingerprint": "fixed", "members": []},
                Path(directory),
            )

        validations = [row for row in events if row["event"] == "validation"]
        self.assertEqual([(row["epoch"], row.get("baseline")) for row in validations], [(10, None)])
        self.assertEqual([row["epoch"] for row in events if row["event"] == "render"], [10])
        self.assertEqual([(name, step_number) for name, step_number, _state in saved], [("epoch_010.safetensors", 10)])
        self.assertTrue(saved[0][2]["pending_validation"])
        self.assertEqual(saved[0][2]["history"][-1], [9, 2.0])
        self.assertEqual(validations[-1]["history"][-1], [10, 1.0])
        self.assertEqual(validations[-1]["best"], 1.0)


if __name__ == "__main__":
    unittest.main()
