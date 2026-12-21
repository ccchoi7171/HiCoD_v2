"""Count V2 joint self-attention and Memory SDPA pairs using the production packer."""

from __future__ import annotations

import argparse
import json

import torch
import yaml
from ltx_core.types import VIDEO_SCALE_FACTORS

from hicod.memory import ObservationMemoryBank, build_observation_memory
from hicod.schedule import V2Schedule, active_ids, initial_depth, window_ranges
from inference.hierarchical import JointConfig
from models.ltx import align_frames, project_path


def token_budget(
    config: JointConfig,
    *,
    frames: int = 2880,
    canvas: tuple[int, int] = (1024, 576),
    observation: tuple[int, int] = (576, 576),
    prompts: int = 2,
) -> dict:
    """Count one head of one block. Width precedes height in the public interface."""
    if config.schedule_version != "v2" or config.memory_compression != "v2":
        raise ValueError("The budget describes the V2 clock and split attention")
    if frames < 1 or prompts not in (1, 2):
        raise ValueError("Provide a positive RGB length and one or two prompts")
    scale = VIDEO_SCALE_FACTORS
    for full, crop, unit in zip(canvas, observation, (scale.width, scale.height), strict=True):
        if not 0 < crop <= full or crop % unit or (full - crop) % (2 * unit):
            raise ValueError("The centered observation and canvas must align to the VAE grid")
    w, h = canvas[0] // scale.width, canvas[1] // scale.height
    ow, oh = observation[0] // scale.width, observation[1] // scale.height
    x, y = (w - ow) // 2, (h - oh) // 2
    padded, _ = align_frames(torch.empty(frames, 1, 1, 1), scale.time, "pad")
    n = 1 + (len(padded) - 1) // scale.time
    # One dummy channel is sufficient to run the real pooling, packing and reference map.
    bank = ObservationMemoryBank(torch.zeros(1, n, oh, ow), frames, 24.0, (h, w), (y, x, y + oh, x + ow))
    first = initial_depth(n, config.max_active_frames)
    schedule = V2Schedule(config.denoising_steps, config.insertion_interval, config.waiting_step)
    rows = []
    for depth in range(first, -1, -1):
        ids = active_ids(n, depth)
        start, stop = schedule.depth_bounds(first, depth)
        steps = sum(schedule.sigmas(t, ids, first) != schedule.sigmas(t + 1, ids, first) for t in range(start, stop))
        if not steps:
            continue
        unique = {}
        windows = []
        for left, right in window_ranges(len(ids), config.window_size, config.window_overlap):
            owners = ids[left:right]
            mem = build_observation_memory(bank, depth, ids, owners, "cpu", compression="v2")
            sizes = {idx: b - a for idx, (a, b) in mem.frame_token_ranges.items()}
            unique.update(sizes)
            refs = [sum(b - a for a, b in spans) for spans in mem.reference_map.values()]
            active = len(owners) * w * h
            windows.append(
                {
                    "start": left,
                    "stop": right,
                    "active": active,
                    "memory": mem.token_count,
                    "memory_frames": len(sizes),
                    "references": sum(refs),
                    "max_per_active": max(refs),
                    "pairs": active**2 + w * h * sum(refs),
                }
            )
        rows.append(
            {
                "depth": depth,
                "stride": 1 << depth,
                "active_frames": len(ids),
                "active_tokens": len(ids) * w * h,
                "memory_frames": len(unique),
                "memory_tokens": sum(unique.values()),
                "steps": steps,
                "windows": len(windows),
                "peak_window": max(windows, key=lambda v: v["pairs"]),
                "packed_memory": sum(win["memory"] for win in windows),
                "forwards": prompts * steps * len(windows),
                "pairs": prompts * steps * sum(win["pairs"] for win in windows),
            }
        )
    return {
        "frames": frames,
        "padded_frames": len(padded),
        "latents": n,
        "canvas_tokens": w * h,
        "observation_tokens": ow * oh,
        "prompts": prompts,
        "depths": rows,
        "forwards": sum(row["forwards"] for row in rows),
        "pairs_per_head_per_block": sum(row["pairs"] for row in rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=2880)
    parser.add_argument("--canvas", nargs=2, type=int, default=(1024, 576), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--observation", nargs=2, type=int, default=(576, 576), metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--config", default="configs/inference.yaml")
    parser.add_argument("--prompts", type=int, choices=(1, 2), default=2)
    args = parser.parse_args()
    config = JointConfig(**yaml.safe_load(project_path(args.config).read_text())["hierarchical"])
    print(
        json.dumps(
            token_budget(
                config,
                frames=args.frames,
                canvas=tuple(args.canvas),
                observation=tuple(args.observation),
                prompts=args.prompts,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
