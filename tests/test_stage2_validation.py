"""CPU regressions for fixed Stage 2 validation and metric aggregation."""

from __future__ import annotations

import json
import random
import unittest
from types import SimpleNamespace
from typing import cast
from unittest.mock import patch

import torch

from hicod.dit import JointInput
from hicod.utility import UtilityAux, UtilityLayout
from training.stage2.active import Example
from training.stage2.diagnostics import contrast
from training.stage2.sampling import Stage2Plan
from training.stage2.validation import (
    _add_utility,
    _Distribution,
    _metrics,
    _prediction,
    cases_for,
    evaluate,
    validation_spec,
)


def _aux() -> UtilityAux:
    layout = SimpleNamespace(
        ids=(0, 0, 1),
        kinds=("observed", "generated", "memory"),
        owner=torch.tensor([0, 1]),
    )
    u = torch.tensor([[[[1.0, -2.0, 3.0], [4.0, 5.0, 6.0]]]])
    valid = torch.tensor([[[[True, True, False], [False, True, True]]]])
    bias = u / 2
    return UtilityAux(u, valid, bias, torch.tensor(7.0), cast(UtilityLayout, layout), (23,), ())


class ValidationTest(unittest.TestCase):
    def test_cases_for_is_one_schedule_independent_fixed_draw(self) -> None:
        cfg = {
            "seed": 1729,
            "sampling": {
                "active_count": 16,
                "short_per_long": 0.25,
                "insertion_probability": 0.2,
            },
        }
        sample = SimpleNamespace()
        sentinel = object()
        with (
            patch(
                "training.stage2.validation.descriptor",
                return_value=("longvideos/x", 200, "long"),
            ),
            patch("training.stage2.validation.plan_sample", return_value=sentinel) as planned,
        ):
            self.assertEqual(cases_for(sample, cfg, validation=True), [sentinel])
        args, kwargs = planned.call_args
        self.assertEqual(args[:3], ("longvideos/x", 200, "long"))
        self.assertEqual(kwargs, {"seed": 1729, "epoch": -1})

    def test_resume_validation_membership_is_exact_unless_explicitly_partial(
        self,
    ) -> None:
        class Sample:
            def __init__(self, identifier):
                self.subset = "121f"
                self.id = identifier
                self.group = identifier
                self.source = "source"
                self.frames = 121

            def snapshot(self):
                return {"sha256": self.id}

        cfg = {
            "seed": 7,
            "precision": "bf16",
            "spatial_mask": {},
            "hierarchical": {"prompt_sigma": 0.5},
            "memory": "sparse",
            "sampling": {},
            "utility": {},
            "validation": {},
            "resume": None,
        }
        samples = [Sample("a"), Sample("b")]
        complete = validation_spec(cfg, samples)
        self.assertEqual(complete["policy"], validation_spec(cfg, samples)["policy"])

        class Open:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return None

            def metadata(self):
                return {"hicod_validation": json.dumps(complete)}

        cfg["resume"] = "outputs/stage2/last.safetensors"
        with (
            patch(
                "training.stage2.validation.project_path",
                return_value=SimpleNamespace(),
            ),
            patch("training.stage2.validation.safe_open", return_value=Open()),
        ):
            validation_spec(cfg, samples[:1], partial=True)
            with self.assertRaisesRegex(ValueError, "Different validation"):
                validation_spec(cfg, samples[:1])
            with (
                patch.dict(
                    "training.stage2.validation.SCORE_WEIGHTS",
                    {"short": 0.5, "long": 0.5},
                    clear=True,
                ),
                self.assertRaisesRegex(ValueError, "Different validation"),
            ):
                validation_spec(cfg, samples[:1], partial=True)

    def test_frame_metrics_separate_new_and_existing(self) -> None:
        plan = SimpleNamespace(ids=tuple(range(16)), new=tuple(i % 2 == 0 for i in range(16)))
        mask = torch.ones(1, 32, dtype=torch.bool)
        window = SimpleNamespace(generation_mask=mask)
        target = torch.zeros(1, 32, 1)
        velocity = torch.arange(32, dtype=torch.float32).reshape(1, 32, 1)
        example = Example(
            cast(JointInput, window),
            target,
            torch.empty(0),
            torch.empty(0),
            cast(Stage2Plan, plan),
            {},
        )
        result = _metrics(example, velocity)
        self.assertEqual(result["new_frames"], 8)
        self.assertEqual(result["existing_frames"], 8)
        self.assertEqual(len(result["frame_fm"]), 16)
        self.assertNotEqual(result["new_fm"], result["existing_fm"])

    def test_valid_utility_aggregation_is_grouped_and_constant_memory(self) -> None:
        accumulators = {
            kind: {quantity: _Distribution() for quantity in ("u", "bias")}
            for kind in ("all", "observed", "generated", "memory")
        }
        _add_utility(accumulators, _aux())
        self.assertEqual(accumulators["all"]["u"].result()["count"], 4)
        self.assertEqual(accumulators["observed"]["u"].result()["count"], 1)
        self.assertEqual(accumulators["generated"]["u"].result()["count"], 2)
        self.assertEqual(accumulators["memory"]["u"].result()["count"], 1)
        self.assertEqual(accumulators["memory"]["u"].result()["mean"], 6.0)

    def test_prediction_uses_joint_surrogate_only_during_training(self) -> None:
        memory = SimpleNamespace(token_count=2)
        window = SimpleNamespace(memory=memory, generation_mask=torch.ones(1, 2, dtype=torch.bool))
        plan = SimpleNamespace(ids=(0, 1), new=(False, True))
        example = Example(
            cast(JointInput, window),
            torch.zeros(1, 2, 1),
            torch.empty(0),
            torch.empty(0),
            cast(Stage2Plan, plan),
            {},
        )
        model = SimpleNamespace(device=torch.device("cpu"))
        cfg = {
            "utility": {"enabled": True, "loss_weight": 1.0},
            "hierarchical": {"prompt_sigma": 0.5},
        }
        aux = _aux()
        seen = []

        def predict(*_args, **kwargs):
            seen.append(kwargs["utility_mode"])
            return torch.ones(1, 2, 1), aux

        with (
            patch("training.stage2.validation.predict_joint", side_effect=predict),
            patch("training.stage2.validation.joint_loss", return_value=torch.tensor(2.0)),
        ):
            joint, _, _ = _prediction(model, example, cfg, profile=False, utility_mode="joint")
            self.assertEqual(joint.item(), 9.0)
            self.assertEqual(example.info["losses"]["surrogate_weighted_u2"], 7.0)
            revision, _, _ = _prediction(model, example, cfg, profile=False, utility_mode="revision")
            self.assertEqual(revision.item(), 2.0)
            self.assertEqual(example.info["losses"]["surrogate_weighted_u2"], 16.5)
            self.assertIsNone(example.info["losses"]["utility_target_mse"])
        self.assertEqual(seen, ["joint", "revision"])

    def test_evaluate_runs_one_revision_draw_per_original_and_restores_rng(
        self,
    ) -> None:
        samples = [SimpleNamespace(id="short"), SimpleNamespace(id="long")]
        plans = [
            SimpleNamespace(seed=11, source="short"),
            SimpleNamespace(seed=22, source="long"),
        ]
        model = SimpleNamespace(device=torch.device("cpu"), training=True)
        model.eval = lambda: setattr(model, "training", False)
        model.train = lambda mode=True: setattr(model, "training", mode)
        cfg = {"seed": 7}
        calls = []
        aux = _aux()

        def cases(sample, _cfg, *, validation):
            self.assertTrue(validation)
            return [plans[0 if sample.id == "short" else 1]]

        def read(sample, _cfg, plan, seed, *, validation):
            calls.append((sample.id, seed, validation))
            return SimpleNamespace(sample=sample, plan=plan)

        def prepare(_model, draw, _cfg, _empty, *, profile):
            source = draw.plan.source
            info = {
                "source": source,
                "stride": 1 if source == "short" else 4,
                "sigmas": (0.1, 0.4, 0.6, 1.0),
            }
            return SimpleNamespace(info=info, plan=draw.plan)

        def prediction(_model, ex, _cfg, *, profile, utility_mode):
            self.assertEqual(utility_mode, "revision")
            base = 1.0 if ex.info["source"] == "short" else 3.0
            ex.info.update(
                losses={
                    "loss_train": base,
                    "loss_fm": base,
                    "surrogate_weighted_u2": 0.0,
                    "valid_groups": 4,
                    "utility_target_mse": None,
                },
                frame_fm=[1.0, 2.0, 3.0, 4.0],
                new_frames=2,
                existing_frames=2,
                new_fm=3.0,
                existing_fm=2.0,
            )
            return torch.tensor(base), torch.empty(0), aux

        state = random.getstate()
        with (
            patch("training.stage2.validation.cases_for", side_effect=cases),
            patch("training.stage2.validation.read_draw", side_effect=read),
            patch("training.stage2.validation.prepare", side_effect=prepare),
            patch("training.stage2.validation._prediction", side_effect=prediction),
        ):
            result = evaluate(model, samples, cfg)
        self.assertEqual(calls, [("short", 11, True), ("long", 22, True)])
        self.assertTrue(model.training)
        self.assertEqual(state, random.getstate())
        self.assertEqual(result["fm"], 2.0)
        self.assertAlmostEqual(result["score"], 2.6)
        self.assertEqual(result["score_weights"], {"short": 0.2, "long": 0.8})
        self.assertEqual(result["by_source"]["short"], {"samples": 1, "fm": 1.0})
        self.assertEqual(result["by_source"]["long"], {"samples": 1, "fm": 3.0})
        self.assertEqual(result["valid_utility_groups"], 8)
        self.assertFalse(result["utility_target_mse_measured"])
        self.assertIsNone(result["utility_target_mse"])
        self.assertEqual(sum(value["frames"] for value in result["by_noise"].values()), 8)
        self.assertEqual([row["losses"]["loss_fm"] for row in result["samples"]], [1.0, 3.0])

    def test_partial_validation_keeps_video_metrics_without_a_weighted_score(
        self,
    ) -> None:
        model = SimpleNamespace(device=torch.device("cpu"), training=False)
        model.eval = lambda: None
        model.train = lambda mode=True: None
        sample = SimpleNamespace(id="short")
        plan = SimpleNamespace(seed=11, source="short")

        def prepare(*_args, **_kwargs):
            info = {
                "source": "short",
                "stride": 1,
                "sigmas": (0.1,) * 16,
                "id": "short",
            }
            return SimpleNamespace(info=info, plan=plan)

        def prediction(_model, ex, _cfg, **_kwargs):
            ex.info.update(
                losses={
                    "loss_train": 1.5,
                    "loss_fm": 1.5,
                    "surrogate_weighted_u2": 0.0,
                },
                frame_fm=[1.5] * 16,
                new_frames=8,
                existing_frames=8,
                new_fm=1.5,
                existing_fm=1.5,
            )
            return torch.tensor(1.5), torch.empty(0), None

        with (
            patch("training.stage2.validation.cases_for", return_value=[plan]),
            patch("training.stage2.validation.read_draw", return_value=object()),
            patch("training.stage2.validation.prepare", side_effect=prepare),
            patch("training.stage2.validation._prediction", side_effect=prediction),
        ):
            result = evaluate(model, [sample], {"seed": 7})
        self.assertIsNone(result["score"])
        self.assertEqual(result["fm"], 1.5)
        self.assertEqual(result["samples"][0]["id"], "short")

    def test_overfit_validation_uses_short_mean_as_its_complete_score(self) -> None:
        model = SimpleNamespace(device=torch.device("cpu"), training=False)
        model.eval = lambda: None
        model.train = lambda mode=True: None
        samples = [SimpleNamespace(id=str(index)) for index in range(3)]
        plan = SimpleNamespace(seed=11, source="short")

        def prepare(*_args, **_kwargs):
            info = {
                "source": "short",
                "stride": 1,
                "sigmas": (0.1,) * 16,
                "id": "short",
            }
            return SimpleNamespace(info=info, plan=plan)

        values = iter((1.0, 2.0, 3.0))

        def prediction(_model, ex, _cfg, **_kwargs):
            value = next(values)
            ex.info.update(
                losses={
                    "loss_train": value,
                    "loss_fm": value,
                    "surrogate_weighted_u2": 0.0,
                },
                frame_fm=[value] * 16,
                new_frames=8,
                existing_frames=8,
                new_fm=value,
                existing_fm=value,
            )
            return torch.tensor(value), torch.empty(0), None

        with (
            patch("training.stage2.validation.cases_for", return_value=[plan]),
            patch("training.stage2.validation.read_draw", return_value=object()),
            patch("training.stage2.validation.prepare", side_effect=prepare),
            patch("training.stage2.validation._prediction", side_effect=prediction),
        ):
            result = evaluate(
                model,
                samples,
                {"seed": 7, "overfit_manifest": "outputs/x/manifest.json"},
            )
        self.assertEqual(result["score"], 2.0)
        self.assertEqual(result["score_weights"], {"short": 1.0, "long": 0.0})

    def test_gradient_diagnostic_measures_at_revision_bias(self) -> None:
        aux = _aux()
        window = SimpleNamespace(memory=SimpleNamespace(token_count=1), active_count=2)
        plan = SimpleNamespace(ids=(0, 1), new=(False, True))
        example = SimpleNamespace(
            window=window,
            plan=plan,
            context=torch.empty(0),
            context_mask=torch.empty(0),
            target=torch.zeros(1, 1),
        )

        class Frozen(torch.nn.Module):
            device = torch.device("cpu")

        cfg = {
            "hierarchical": {"prompt_sigma": 0.5},
            "utility": {"target_scale": 2.0},
            "validation": {"contrast": "gradient", "delta": 0.05, "probes": 2},
        }
        seen = []

        def predict(*_args, **kwargs):
            override = kwargs["utility_override"]
            seen.append(override.detach().clone())
            velocity = override.sum().reshape(1, 1)
            return (velocity, aux) if kwargs.get("return_aux") else velocity

        def loss(_window, prediction, target):
            return (prediction - target).square().mean()

        with (
            patch("training.stage2.diagnostics.predict_joint", side_effect=predict),
            patch("training.stage2.diagnostics.joint_loss", side_effect=loss),
        ):
            result = contrast(Frozen(), example, torch.zeros(1, 1), aux, None, cfg)
        self.assertTrue(torch.equal(seen[0], aux.bias))
        self.assertEqual(result["mode"], "gradient")
        self.assertGreater(result["utility_target_mse"], 0)
        self.assertIn("g", result)


if __name__ == "__main__":
    unittest.main()
