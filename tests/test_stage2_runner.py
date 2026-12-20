"""CPU contracts for the final Stage 2 runner."""

from __future__ import annotations

import copy
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from training.stage2 import runner
from training.stage2.sampling import SamplerConfig


class RunnerTest(unittest.TestCase):
    def test_joint_group_uses_plan_seed_and_disables_utility_without_memory(self) -> None:
        parameter = torch.nn.Parameter(torch.tensor(1.0))
        groups = {"lora": [parameter], "utility": [torch.nn.Parameter(torch.tensor(0.0))]}
        cfg = {
            "cpu_prefetch": False,
            "utility": {"enabled": True},
            "max_grad_norm": 1.0,
        }
        model = SimpleNamespace(device=torch.device("cpu"))
        seen = []
        decoded = object()

        def accumulated(_params, _optimizer, losses, count, _clip):
            values = list(losses)
            self.assertEqual(count, 1)
            return values[0].detach().item(), 0.0, None

        def read(_sample, _config, _plan, seed):
            seen.append(seed)
            return decoded

        def predict(*args, utility_mode, **kwargs):
            seen.append(utility_mode)
            return torch.tensor(2.0, requires_grad=True), None

        for memory, expected in ((SimpleNamespace(token_count=3), "joint"), (None, "off")):
            example = SimpleNamespace(
                window=SimpleNamespace(memory=memory),
                info={"losses": {"valid_groups": int(memory is not None)}},
            )
            with (
                patch.object(runner, "read_draw", side_effect=read),
                patch.object(runner, "prepare", return_value=example),
                patch.object(runner, "predict_loss", side_effect=predict),
                patch.object(runner, "accumulated_step", side_effect=accumulated),
                patch.object(runner, "peak", return_value={}),
            ):
                plan = SimpleNamespace(seed=9182, sample_key="long/a")
                result = runner._group(model, groups, cfg, [(object(), plan)], None, None, profile=False)
            self.assertEqual(result["effective_batch"], 1)
            self.assertEqual(seen[-2:], [9182, expected])

    def test_training_validates_once_per_epoch_and_saves_at_sample_boundaries(self) -> None:
        sampler = SamplerConfig(active_count=16, short_per_long=0.2, insertion_probability=0.2)
        cfg = {
            "sampling": {
                "active_count": sampler.active_count,
                "short_per_long": sampler.short_per_long,
                "insertion_probability": sampler.insertion_probability,
            },
            "gradient_accumulation_steps": 4,
            "seed": 7,
            "learning_rate": 1e-5,
            "utility_learning_rate": 1e-4,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "resume": None,
            "epochs": 2,
            "log_every": 99,
            "save_every_samples": 5,
        }
        training = {(f"long/{index}", 100, "long"): object() for index in range(5)}
        training[("short/0", 16, "short")] = object()
        groups = {
            "lora": [torch.nn.Parameter(torch.tensor(0.0))],
            "utility": [torch.nn.Parameter(torch.tensor(0.0))],
        }
        model = SimpleNamespace(device=torch.device("cpu"))
        report = {"fingerprint": "fingerprint", "members": {"train": ["ids"]}}
        saved = []
        aliases = []
        # The overall mean deteriorates while the Long-weighted score improves.
        metrics = iter(({"fm": 0.5, "score": 2.0}, {"fm": 1.5, "score": 1.0}))

        def save(path, _model, optimizer, step, _device, signature, *, stage_state):
            saved.append(
                {
                    "name": path.name,
                    "step": step,
                    "state": copy.deepcopy(stage_state),
                    "lrs": [group["lr"] for group in optimizer.param_groups],
                    "signature": signature,
                }
            )

        def group(_model, _groups, _cfg, _draws, _empty, optimizer, *, profile):
            optimizer.step()
            return {
                "loss": 1.0,
                "grad_norm": 1.0,
                "group_grad_norms": {"lora": 1.0, "utility": 1.0},
                "effective_batch": 4,
                "samples": [],
                "seconds": 0.0,
                "peak_gib": 0.0,
            }

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with (
                patch.object(runner, "_signature", return_value={"stage": "stage2", "version": 3}),
                patch.object(runner, "validation_spec", return_value={"policy": "fixed"}),
                patch.object(runner, "_group", side_effect=group),
                patch.object(runner, "evaluate", side_effect=lambda *_args, **_kwargs: next(metrics)) as evaluate,
                patch.object(runner, "save_checkpoint", side_effect=save),
                patch.object(
                    runner,
                    "_publish_checkpoint_alias",
                    side_effect=lambda source, alias: aliases.append((source.name, alias.name)),
                ),
                patch.object(runner, "_record"),
            ):
                runner._train(model, groups, cfg, training, [object()], report, None, output)

        self.assertEqual(evaluate.call_count, 2)
        self.assertEqual(
            [row["name"] for row in saved],
            ["sample_000000006.safetensors", "sample_000000010.safetensors", "last.safetensors"],
        )
        self.assertEqual([row["state"]["completed_samples"] for row in saved], [6, 10, 12])
        self.assertEqual(saved[-1]["state"]["history"], [[6, 2.0], [12, 1.0]])
        self.assertEqual(saved[-1]["state"]["best"], 1.0)
        self.assertEqual(saved[-1]["lrs"], [1e-5, 1e-4])
        self.assertTrue(all(row["signature"]["version"] == 3 for row in saved))
        self.assertIn(("sample_000000006.safetensors", "last.safetensors"), aliases)
        self.assertEqual(aliases.count(("last.safetensors", "best.safetensors")), 2)

    def test_adapter_validation_runs_once_before_validation(self) -> None:
        sample = SimpleNamespace(split="validation", subset="121f")
        cfg: dict = {
            "resume": None,
            "stage1_adapter": None,
            "sampling": {},
            "seed": 1,
            "gradient_accumulation_steps": 4,
            "output_dir": "outputs/stage2",
        }
        model = SimpleNamespace()
        model.zero_grad = lambda **_kwargs: None
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with (
                patch.object(runner, "checked_config", side_effect=lambda value: value),
                patch.object(runner, "SamplerConfig", return_value=object()),
                patch.object(runner, "_adapter") as adapter,
                patch.object(
                    runner,
                    "build_index",
                    return_value=([sample], {"fingerprint": "x", "members": {"validation": ["x"]}}),
                ),
                patch.object(runner, "epoch_counts", return_value=(0, 0)),
                patch.object(runner, "_check_stage1_validation_members"),
                patch.object(runner, "cases_for", return_value=[]),
                patch.object(runner, "validation_spec", return_value={"policy": "fixed"}),
                patch.object(runner, "project_path", side_effect=lambda value: root / value),
                patch.object(runner, "_model", return_value=(model, {}, None)),
                patch.object(runner, "evaluate", return_value={"score": 1.0}),
                patch.object(runner, "_record"),
            ):
                runner.run(cfg, validate=True)
        adapter.assert_called_once()
        self.assertEqual(adapter.call_args.kwargs, {"verify": True})
        self.assertEqual(adapter.call_args.args[0]["stage1_adapter"], runner.DEFAULT_STAGE1_ADAPTER)

    def test_stage1_adapter_binds_exact_validation_members(self) -> None:
        sample = SimpleNamespace(
            subset="121f",
            id="held-out",
            group="source-video",
            source="catalog",
            frames=121,
            snapshot=lambda: (("dataset/videos/121f/x.mp4", 3, 4),),
        )
        digest = hashlib.sha256(
            json.dumps((sample.group, sample.source, sample.frames, sample.snapshot())).encode()
        ).hexdigest()
        stream = MagicMock()
        stream.metadata.return_value = {
            "hicod_validation": json.dumps({"policy": "stage1", "members": {"121f/held-out": digest}})
        }
        opened = MagicMock()
        opened.__enter__.return_value = stream
        with (
            patch.object(runner, "project_path", side_effect=Path),
            patch.object(runner, "safe_open", return_value=opened),
        ):
            runner._check_stage1_validation_members({"stage1_adapter": "adapter.safetensors"}, [sample])
            stream.metadata.return_value = {
                "hicod_validation": json.dumps({"members": {"121f/held-out": digest, "121f/other": "other"}})
            }
            runner._check_stage1_validation_members({"stage1_adapter": "adapter.safetensors"}, [sample], partial=True)
            with self.assertRaisesRegex(ValueError, "different validation originals"):
                runner._check_stage1_validation_members({"stage1_adapter": "adapter.safetensors"}, [sample])
            stream.metadata.return_value = {
                "hicod_validation": json.dumps({"policy": "stage1", "members": {"121f/held-out": "changed"}})
            }
            with self.assertRaisesRegex(ValueError, "different validation originals"):
                runner._check_stage1_validation_members({"stage1_adapter": "adapter.safetensors"}, [sample])
            stream.metadata.return_value = {"hicod_validation": json.dumps({"members": {"121f/held-out": digest}})}
            with tempfile.TemporaryDirectory() as directory:
                cfg = {"stage1_adapter": str(Path(directory) / "best.safetensors")}
                members = [["121f", "held-out", "source-video", "validation"], ["121f", "reserved", "other", "test"]]
                with self.assertRaisesRegex(ValueError, "Cannot verify"):
                    runner._check_stage1_validation_members(cfg, [sample], training_members=members)
                split = Path(directory) / "split.json"
                split.write_text(json.dumps(members))
                runner._check_stage1_validation_members(cfg, [sample], training_members=members)
                reassigned = [members[0], [*members[1][:-1], "train"]]
                with self.assertRaisesRegex(ValueError, "splits differ"):
                    runner._check_stage1_validation_members(cfg, [sample], training_members=reassigned)
            stream.metadata.return_value = {}
            runner._check_stage1_validation_members({"stage1_adapter": "legacy.safetensors"}, [sample])
            with tempfile.TemporaryDirectory() as directory:
                cfg = {"stage1_adapter": str(Path(directory) / "legacy.safetensors")}
                members = [["121f", "held-out", "source-video", "validation"]]
                with self.assertRaisesRegex(ValueError, "Cannot verify"):
                    runner._check_stage1_validation_members(cfg, [sample], training_members=members)
                split = Path(directory) / "split.json"
                split.write_text(json.dumps(members))
                runner._check_stage1_validation_members(cfg, [sample], training_members=members)
                split.write_text("[]")
                with self.assertRaisesRegex(ValueError, "splits differ"):
                    runner._check_stage1_validation_members(cfg, [sample], training_members=members)

    def test_resume_continues_at_exact_sample_cursor(self) -> None:
        cfg = {
            "sampling": {"active_count": 16, "short_per_long": 0.2, "insertion_probability": 0.2},
            "gradient_accumulation_steps": 4,
            "seed": 7,
            "learning_rate": 1e-5,
            "utility_learning_rate": 1e-4,
            "weight_decay": 0.01,
            "max_grad_norm": 1.0,
            "resume": "outputs/stage2/last.safetensors",
            "epochs": 2,
            "log_every": 99,
            "save_every_samples": 5,
        }
        training = {(f"long/{index}", 100, "long"): object() for index in range(5)}
        training[("short/0", 16, "short")] = object()
        groups = {
            "lora": [torch.nn.Parameter(torch.tensor(0.0))],
            "utility": [torch.nn.Parameter(torch.tensor(0.0))],
        }
        model = SimpleNamespace(device=torch.device("cpu"))
        consumed: list[str] = []
        saved = []
        random_state = random.getstate()

        class Scheduler:
            def __init__(self, *_args, **_kwargs):
                self.last_epoch = 0

            def load_state_dict(self, value):
                self.last_epoch = value["last_epoch"]

            def state_dict(self):
                return {"last_epoch": self.last_epoch}

            def step(self):
                self.last_epoch += 1

            def get_last_lr(self):
                return [1e-5, 1e-4]

        def restore(_path, _optimizer, _device, _signature, *, stage_state):
            stage_state.update(
                epoch=1,
                next_sample=4,
                completed_samples=10,
                best=2.0,
                history=[[6, 2.0]],
                scheduler={"last_epoch": 3},
                python_rng=random_state,
            )
            return 3

        def group(_model, _groups, _cfg, draws, _empty, optimizer, *, profile):
            consumed.extend(plan.sample_key for _, plan in draws)
            optimizer.step()
            return {"loss": 1.0, "grad_norm": 1.0, "samples": [], "effective_batch": len(draws)}

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            (output / "split.json").write_text(json.dumps({"train": ["x"]}))
            with (
                patch.object(runner, "_signature", return_value={"stage": "stage2", "version": 3}),
                patch.object(runner, "validation_spec", return_value={"policy": "fixed"}),
                patch.object(runner, "resume", side_effect=restore),
                patch.object(runner.torch.optim.lr_scheduler, "LambdaLR", Scheduler),
                patch.object(runner, "project_path", side_effect=lambda value: output / value),
                patch.object(runner, "_group", side_effect=group),
                patch.object(runner, "evaluate", return_value={"score": 1.0}),
                patch.object(
                    runner,
                    "save_checkpoint",
                    side_effect=lambda path, *args, stage_state, **kwargs: saved.append(
                        (path.name, copy.deepcopy(stage_state))
                    ),
                ),
                patch.object(runner, "_publish_checkpoint_alias"),
                patch.object(runner, "_record"),
            ):
                runner._train(
                    model,
                    groups,
                    cfg,
                    training,
                    [object()],
                    {"fingerprint": "x", "members": {"train": ["x"]}},
                    None,
                    output,
                )
        self.assertEqual(len(consumed), 2)
        self.assertEqual(saved[-1][1]["completed_samples"], 12)
        self.assertEqual(saved[-1][1]["history"], [[6, 2.0], [12, 1.0]])
        self.assertEqual(saved[-1][1]["scheduler"]["last_epoch"], 4)

    def test_fm_validation_value_is_strict(self) -> None:
        self.assertEqual(runner._validation_value({"score": 1.25, "fm": 9.0}), 1.25)
        for metrics in ({}, {"fm": 1.0}, {"score": None}, {"score": float("nan")}, {"score": "1.0"}):
            with self.assertRaises(FloatingPointError):
                runner._validation_value(metrics)


if __name__ == "__main__":
    unittest.main()
