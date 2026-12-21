"""CPU contracts for the Stage 2 V2 FM-only validation path."""

from __future__ import annotations

import json
import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from training.stage2.validation import (
    _active_mask,
    _metrics,
    _prediction,
    cases_for,
    evaluate,
    validation_spec,
)


class ValidationTest(unittest.TestCase):
    def test_cases_for_uses_one_fixed_validation_draw(self) -> None:
        cfg = {
            "seed": 1729,
            "sampling": {"active_count": 16, "short_per_long": 0.25, "insertion_probability": 0.2},
        }
        sentinel = object()
        with (
            patch("training.stage2.validation.descriptor", return_value=("longvideos/x", 200, "long")),
            patch("training.stage2.validation.plan_sample", return_value=sentinel) as planned,
        ):
            self.assertEqual(cases_for(object(), cfg, validation=True), [sentinel])
        self.assertEqual(planned.call_args.kwargs, {"seed": 1729, "epoch": -1})

    def test_validation_policy_binds_fusion_but_allows_diagnostic_controls(self) -> None:
        class Sample:
            subset = "121f"
            group = "g"
            source = "s"
            frames = 121

            def __init__(self, identifier: str):
                self.id = identifier

            def snapshot(self):
                return {"sha256": self.id}

        cfg = {
            "seed": 7,
            "precision": "bf16",
            "spatial_mask": {},
            "hierarchical": {"prompt_sigma": 0.5},
            "memory": "full",
            "compression": "v2",
            "sampling": {},
            "fusion": {"enabled": True},
            "training": {"train_lora": True, "waiting_loss": "exclude"},
            "validation": {"memory_ablation": True},
            "resume": None,
        }
        samples = [Sample("a"), Sample("b")]
        complete = validation_spec(cfg, samples)

        class Open:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def metadata(self):
                return {"hicod_validation": json.dumps(complete)}

        cfg["resume"] = "outputs/v2/stage2/last.safetensors"
        with (
            patch("training.stage2.validation.project_path", return_value=SimpleNamespace()),
            patch("training.stage2.validation.safe_open", return_value=Open()),
        ):
            validation_spec(cfg, samples[:1], partial=True)
            cfg["validation"]["memory_ablation"] = False
            validation_spec(cfg, samples)
            with self.assertRaisesRegex(ValueError, "Different validation"):
                validation_spec({**cfg, "fusion": {"enabled": False}}, samples)
            with self.assertRaisesRegex(ValueError, "Different validation"):
                validation_spec(cfg, samples[:1])

    def test_waiting_loss_never_supervises_zero_sigma(self) -> None:
        plan = SimpleNamespace(sigmas=(0.0, 0.2, 0.3), moving=(False, False, True), ids=(0, 1, 2))
        example = SimpleNamespace(plan=plan, target=torch.empty(1))
        included = _active_mask(example, {"training": {"waiting_loss": "include"}})
        excluded = _active_mask(example, {"training": {"waiting_loss": "exclude"}})
        self.assertEqual(included.tolist(), [False, True, True])
        self.assertEqual(excluded.tolist(), [False, False, True])

    def test_prediction_is_fm_only_and_exports_fusion_stats(self) -> None:
        window = SimpleNamespace(
            memory=SimpleNamespace(token_count=2), generation_mask=torch.ones(1, 2, dtype=torch.bool)
        )
        plan = SimpleNamespace(ids=(0, 1), sigmas=(0.5, 1.0), moving=(True, True), new=(False, True))
        example = SimpleNamespace(
            window=window,
            target=torch.zeros(1, 2, 1),
            context=torch.empty(0),
            context_mask=torch.empty(0),
            plan=plan,
            info={},
        )
        cfg = {"hierarchical": {"prompt_sigma": 0.5}, "training": {"waiting_loss": "exclude"}}

        def predict(*_args, **kwargs):
            self.assertFalse(kwargs["disable_memory"])
            kwargs["fusion_stats"][0] = {"gate_mean": 0.5, "memory_rms": 0.1}
            return torch.ones(1, 2, 1)

        with (
            patch("training.stage2.validation.predict_joint", side_effect=predict),
            patch("training.stage2.validation.joint_loss", return_value=torch.tensor(1.0)),
        ):
            loss, _ = _prediction(SimpleNamespace(device=torch.device("cpu")), example, cfg, profile=True)
        self.assertEqual(loss.item(), 1.0)
        self.assertEqual(example.info["losses"], {"loss_fm": 1.0, "loss_train": 1.0})
        self.assertEqual(example.info["fusion"]["blocks"][0]["gate_mean"], 0.5)

    def test_metrics_split_new_and_existing_frames(self) -> None:
        plan = SimpleNamespace(ids=tuple(range(16)), new=tuple(i % 2 == 0 for i in range(16)))
        example = SimpleNamespace(
            window=SimpleNamespace(generation_mask=torch.ones(1, 32, dtype=torch.bool)),
            target=torch.zeros(1, 32, 1),
            plan=plan,
        )
        result = _metrics(example, torch.arange(32, dtype=torch.float32).reshape(1, 32, 1))
        self.assertEqual(result["new_frames"], 8)
        self.assertEqual(result["existing_frames"], 8)
        self.assertNotEqual(result["new_fm"], result["existing_fm"])

    def test_evaluate_records_identical_input_memory_on_off_delta(self) -> None:
        samples = [SimpleNamespace(id="short"), SimpleNamespace(id="long")]
        plans = [SimpleNamespace(seed=11, source="short"), SimpleNamespace(seed=22, source="long")]
        model = SimpleNamespace(device=torch.device("cpu"), training=True)
        model.eval = lambda: setattr(model, "training", False)
        model.train = lambda mode=True: setattr(model, "training", mode)
        cfg = {"seed": 7, "validation": {"memory_ablation": True}}

        def cases(sample, _cfg, *, validation):
            return [plans[0 if sample.id == "short" else 1]]

        def prepare(_model, draw, _cfg, _empty, *, profile):
            source = draw.plan.source
            memory = None if source == "short" else SimpleNamespace(token_count=2)
            return SimpleNamespace(
                window=SimpleNamespace(memory=memory),
                info={"source": source, "stride": 1 if source == "short" else 4, "sigmas": (0.1,) * 16},
                plan=draw.plan,
            )

        def prediction(_model, ex, _cfg, *, profile, disable_memory=False):
            base = 1.0 if ex.info["source"] == "short" else (3.5 if disable_memory else 3.0)
            ex.info.update(
                losses={"loss_train": base, "loss_fm": base},
                frame_fm=[base] * 16,
                new_frames=8,
                existing_frames=8,
                new_fm=base,
                existing_fm=base,
            )
            return torch.tensor(base), torch.full((1, 2, 1), base)

        state = random.getstate()
        with (
            patch("training.stage2.validation.cases_for", side_effect=cases),
            patch(
                "training.stage2.validation.read_draw",
                side_effect=lambda sample, _cfg, plan, *_a, **_k: SimpleNamespace(sample=sample, plan=plan),
            ),
            patch("training.stage2.validation.prepare", side_effect=prepare),
            patch("training.stage2.validation._prediction", side_effect=prediction),
        ):
            result = evaluate(model, samples, cfg)
        self.assertEqual(state, random.getstate())
        self.assertTrue(model.training)
        self.assertAlmostEqual(result["score"], 2.6)
        self.assertEqual(result["memory_ablation"]["samples"], 1)
        self.assertAlmostEqual(result["memory_ablation"]["fm_delta"], -0.5)


if __name__ == "__main__":
    unittest.main()
