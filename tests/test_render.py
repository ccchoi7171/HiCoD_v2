"""CPU contracts for fixed memorization-validation video rendering."""

from __future__ import annotations

import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from training.render import _pixel_mask, render_validation


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.device = torch.device("cpu")
        self.scale_factors = SimpleNamespace(time=8, height=32, width=32)

    def decode_video(self, latent, *, generator):
        del latent, generator
        return torch.zeros((1, 3, 121, 768, 768))


class RenderValidationTest(unittest.TestCase):
    def test_pixel_mask_expands_exact_latent_cells(self):
        mask = torch.zeros((24, 24), dtype=torch.bool)
        mask[1, 2] = True
        expanded = _pixel_mask(mask, (32, 32), (768, 768))
        self.assertEqual(expanded.sum().item(), 32 * 32)
        self.assertTrue(expanded[32:64, 64:96].all())
        with self.assertRaisesRegex(ValueError, "align"):
            _pixel_mask(mask, (32, 32), (512, 768))

    def test_render_uses_fixed_draw_local_noise_and_restores_state(self):
        model = _Model().train()
        sample = SimpleNamespace(subset="121f", split="validation", id="video-a", video=Path("source.mp4"))
        metadata = {
            "generation_mask": torch.ones((24, 24), dtype=torch.bool),
            "mask_type": "All Directions",
            "actual_generation_ratio": 1.0,
            "bbox_pixel": [0, 0, 32, 32],
        }
        bank = SimpleNamespace(
            box=(0, 0, 1, 1),
            latent=torch.zeros((128, 16, 1, 1)),
        )
        example = SimpleNamespace(
            bank=bank,
            text=(torch.empty(1), torch.empty(1)),
        )
        source = torch.ones((121, 3, 768, 768))
        seen = []

        def read(_sample, config, *, epoch, repeat):
            seen.append((config["active_count"], epoch, repeat))
            return SimpleNamespace(metadata=metadata)

        def denoise(_model, _bank, *_args, **_kwargs):
            generator = _args[-2]
            seen.append(generator.initial_seed())
            return torch.zeros((1, 128, 16, 24, 24))

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            before = random.getstate()
            with (
                patch("training.render.read_draw", side_effect=read),
                patch("training.render.prepare", return_value=example),
                patch("training.render.denoise_joint", side_effect=denoise),
                patch("training.render.read_video", return_value=(source, 24.0)),
                patch("training.render.save_video") as save,
                patch("training.render.project_path", side_effect=lambda value: root if value == "." else Path(value)),
            ):
                one = render_validation(
                    model,
                    [sample],
                    {"seed": 7, "sampling": {"active_count": 16}, "hierarchical": _hierarchy()},
                    root,
                    0,
                )
                two = render_validation(
                    model,
                    [sample],
                    {"seed": 7, "sampling": {"active_count": 16}, "hierarchical": _hierarchy()},
                    root,
                    1,
                )
            self.assertEqual(random.getstate(), before)
            self.assertTrue(model.training)
            self.assertEqual(one["samples"][0]["seed"], two["samples"][0]["seed"])
            self.assertEqual(one["mean_generated_rgb_mse"], 0.25)
            self.assertEqual(seen[:2], [(16, -1, 0), one["samples"][0]["seed"]])
            self.assertEqual(seen[2:], [(16, -1, 0), one["samples"][0]["seed"]])
            self.assertEqual(save.call_count, 2)
            self.assertEqual(json.loads((root / "validation/epoch_000/summary.json").read_text())["epoch"], 0)

    def test_rejects_non_short_or_empty_validation(self):
        model = _Model()
        cfg = {"seed": 7, "hierarchical": _hierarchy()}
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Short"):
                render_validation(model, [], cfg, Path(temporary), 0)
            sample = SimpleNamespace(subset="longvideos", split="validation")
            with self.assertRaisesRegex(ValueError, "Short"):
                render_validation(model, [sample], cfg, Path(temporary), 0)


def _hierarchy():
    return {
        "max_active_frames": 16,
        "window_size": 16,
        "window_overlap": 4,
        "insertion_interval": 8,
        "denoising_steps": 30,
        "noise_schedule": "linear",
        "blending": "linear_velocity",
        "prompt_sigma": 0.5,
    }


if __name__ == "__main__":
    unittest.main()
