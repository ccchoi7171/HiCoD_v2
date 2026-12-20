"""Fixed full-video reconstructions for the isolated memorization experiment."""

from __future__ import annotations

import json
import math
import random
import time
from pathlib import Path

import torch
from ltx_core.components.guiders import MultiModalGuider, MultiModalGuiderParams
from ltx_core.devices import cleanup_accelerator_memory
from ltx_trainer.media_utils import read_video, save_video

from inference.hierarchical import JointConfig, denoise_joint
from models.ltx import LTXVideo, project_path
from training.stage1.active import prepare, read_draw
from training.stage1.index import Sample


def _render_config(cfg: dict) -> dict:
    """Supply the Stage 1 keys needed to replay the shared fixed Short draw."""
    sampling = cfg.get("sampling", {})
    return {
        **cfg,
        "active_count": cfg.get("active_count", sampling.get("active_count", 16)),
        "long_min_stride": cfg.get("long_min_stride", 2),
        "long_repeats": cfg.get("long_repeats", 1),
        "caption_dropout": 0.0,
    }


def _pixel_mask(mask: torch.Tensor, scale: tuple[int, int], expected: tuple[int, int]) -> torch.Tensor:
    if mask.dtype != torch.bool or mask.ndim != 2:
        raise ValueError("Expected a two-dimensional boolean generation mask")
    result = mask.repeat_interleave(scale[0], 0).repeat_interleave(scale[1], 1)
    if result.shape != expected:
        raise ValueError("Generation mask and decoded RGB canvas do not align")
    return result


@torch.inference_mode()
def render_validation(
    model: LTXVideo,
    held_out: list[Sample],
    cfg: dict,
    output: Path,
    epoch: int,
) -> dict:
    """Denoise and decode every fixed Short validation original.

    The same epoch=-1 draw supplies the observation mask and cached text at
    baseline and after every epoch. A local generator supplies identical
    starting noise without changing the training RNG streams.
    """
    if type(epoch) is not int or epoch < 0:
        raise ValueError("Validation render epoch must be a nonnegative integer")
    if not held_out or any(sample.subset != "121f" or sample.split != "validation" for sample in held_out):
        raise ValueError("Validation rendering requires fixed Short validation originals")
    render_cfg = _render_config(cfg)
    inference_cfg = json.loads(json.dumps(cfg.get("hierarchical", {})))
    if not inference_cfg:
        import yaml

        inference_cfg = yaml.safe_load(project_path("configs/inference.yaml").read_text())["hierarchical"]
    joint = JointConfig(**inference_cfg)
    directory = output / "validation" / f"epoch_{epoch:03d}"
    directory.mkdir(parents=True, exist_ok=True)
    mode = model.training
    python_rng = random.getstate()
    rows = []
    devices = [model.device] if model.device.type == "cuda" else []
    started = time.perf_counter()
    try:
        model.eval()
        with torch.random.fork_rng(devices=devices):
            for sample in held_out:
                tick = time.perf_counter()
                draw = read_draw(sample, render_cfg, epoch=-1, repeat=0)
                metadata = draw.metadata
                example = prepare(model, draw, empty_prompt=None, profile=True)
                seed = random.Random(f"render/{cfg['seed']}/{sample.subset}/{sample.id}").getrandbits(63)
                generator = torch.Generator(device=model.device).manual_seed(seed)
                generated = denoise_joint(
                    model,
                    example.bank,
                    *example.text,
                    MultiModalGuider(MultiModalGuiderParams(cfg_scale=1.0)),
                    generator,
                    joint,
                )
                y1, x1, y2, x2 = example.bank.box
                latent_drift = (
                    (generated[0, :, :, y1:y2, x1:x2] - example.bank.latent[:, : generated.size(2)]).abs().amax().item()
                )
                decoded = model.decode_video(generated, generator=generator)[0].float().cpu().add(1).div(2).clamp(0, 1)
                source, source_fps = read_video(sample.video, max_frames=121)
                if source.shape != (121, 3, 768, 768) or decoded.shape != (3, 121, 768, 768):
                    raise ValueError(f"{sample.id}: expected source and decoded RGB at 121x768x768")
                target = source.permute(1, 0, 2, 3)
                mask = _pixel_mask(
                    metadata["generation_mask"],
                    (model.scale_factors.height, model.scale_factors.width),
                    tuple(decoded.shape[-2:]),
                )
                error = (decoded[:, :, mask] - target[:, :, mask]).float()
                mse = error.square().mean().item()
                if not (math.isfinite(mse) and math.isfinite(latent_drift)) or latent_drift != 0:
                    raise FloatingPointError(f"{sample.id}: non-finite reconstruction or observed latent drift")
                x, y, right, bottom = metadata["bbox_pixel"]
                decoded[:, :, y:bottom, x:right] = target[:, :, y:bottom, x:right]
                observed_error = (
                    (decoded[:, :, y:bottom, x:right] - target[:, :, y:bottom, x:right]).abs().amax().item()
                )
                path = directory / f"{sample.id}.mp4"
                save_video(decoded, path, fps=float(source_fps), video_format="CFHW")
                row = {
                    "subset": sample.subset,
                    "id": sample.id,
                    "epoch": epoch,
                    "seed": seed,
                    "output": path.relative_to(project_path(".")).as_posix(),
                    "frames": int(decoded.size(1)),
                    "fps": float(source_fps),
                    "mask_type": metadata["mask_type"],
                    "generation_ratio": metadata["actual_generation_ratio"],
                    "generated_pixels_per_frame": int(mask.sum()),
                    "bbox_pixel": metadata["bbox_pixel"],
                    "generated_rgb_mse": mse,
                    "generated_rgb_psnr": None if mse == 0 else -10.0 * math.log10(mse),
                    "max_observed_rgb_error": observed_error,
                    "max_observed_latent_drift": latent_drift,
                    "elapsed_seconds": time.perf_counter() - tick,
                }
                path.with_suffix(".json").write_text(json.dumps(row, indent=2))
                rows.append(row)
                del decoded, generated, source, target, error, example, draw
    finally:
        # The optimizer and DiT stay resident. The decoder is only needed for
        # these MP4s and otherwise needlessly raises the following train peak.
        model._decoder = None
        cleanup_accelerator_memory(model.device)
        model.train(mode)
        random.setstate(python_rng)
    report = {
        "epoch": epoch,
        "samples": rows,
        "mean_generated_rgb_mse": sum(row["generated_rgb_mse"] for row in rows) / len(rows),
        "seconds": time.perf_counter() - started,
    }
    (directory / "summary.json").write_text(json.dumps(report, indent=2))
    return report
