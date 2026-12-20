"""Hierarchical inference on a single global timeline, with windowed velocity prediction."""

from dataclasses import dataclass

import torch
from ltx_core.components.guiders import MultiModalGuider
from torch import Tensor

from hicod.denoising import step_active
from hicod.dit import predict_joint, prepare_joint_input
from hicod.memory import ObservationMemoryBank, build_observation_memory
from hicod.schedule import (
    active_ids,
    birth_depth,
    depth_bounds,
    initial_depth,
    linear_sigma_values,
    schedule_end,
    window_ranges,
)
from models.ltx import LTXVideo


@dataclass(frozen=True)
class JointConfig:
    max_active_frames: int
    window_size: int
    window_overlap: int
    insertion_interval: int
    denoising_steps: int
    noise_schedule: str
    blending: str
    prompt_sigma: float

    def __post_init__(self) -> None:
        for key in ("max_active_frames", "window_size", "insertion_interval", "denoising_steps"):
            value = getattr(self, key)
            if type(value) is not int or value < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self.window_size != self.max_active_frames:
            raise ValueError("window_size must equal max_active_frames")
        if type(self.window_overlap) is not int or not 0 <= 2 * self.window_overlap <= self.window_size:
            raise ValueError("Pairwise blending requires integer window_overlap between 0 and half the window size")
        if self.noise_schedule != "linear" or self.blending != "linear_velocity":
            raise ValueError("Expected noise_schedule=linear and blending=linear_velocity")
        if type(self.prompt_sigma) not in (float, int) or not 0 <= self.prompt_sigma <= 1:
            raise ValueError("prompt_sigma must be in [0, 1]")


def linear_sigmas(
    step: int, end_step: int, birth_depths: Tensor, insertion_interval: int, denoising_steps: int
) -> Tensor:
    """Remaining fraction of each active's lifetime. No scheduler shift."""
    values = linear_sigma_values(
        step, end_step, tuple(int(value) for value in birth_depths.tolist()), insertion_interval, denoising_steps
    )
    return torch.tensor(values, device=birth_depths.device, dtype=torch.float32)


def window_weights(start: int, end: int, count: int, overlap: int) -> Tensor:
    """Unnormalized velocity weights. Outer video edges have no fade."""
    weights = torch.ones(end - start, dtype=torch.float32)
    if overlap:
        ramp = torch.arange(1, overlap + 1, dtype=torch.float32) / (overlap + 1)
        if start:
            weights[:overlap] *= ramp
        if end < count:
            weights[-overlap:] *= ramp.flip(0)
    return weights


@torch.inference_mode()
def denoise_joint(
    model: LTXVideo,
    bank: ObservationMemoryBank,
    contexts: Tensor,
    masks: Tensor,
    guider: MultiModalGuider,
    generator: torch.Generator,
    config: JointConfig,
    *,
    stats: dict[str, int] | None = None,
) -> Tensor:
    """Return a chronological [1,C,N,H,W] canvas. Only the DiT is windowed."""
    prompts = list(zip(contexts.split(1), masks.split(1), strict=True))
    if len(prompts) != 1 + int(guider.do_unconditional_generation()):
        raise ValueError("Expected one positive context and a negative context only for CFG")
    count = bank.num_frames
    # Older adapters were fitted with separate clocks for Memory and Active edges.
    spec = getattr(model, "stage2_spec", None)
    local_time = spec is None or spec["version"] >= 3
    device = generator.device
    first = initial_depth(count, config.max_active_frames)
    interval, steps = config.insertion_interval, config.denoising_steps
    end_step = schedule_end(first, interval, steps)
    window_calls = 0
    channels = bank.latent.shape[0]
    cells = bank.canvas_size[0] * bank.canvas_size[1]
    # Keep integration and blending in FP32. LTX casts model inputs to its configured precision.
    state = torch.empty((1, channels, count, *bank.canvas_size), device=device, dtype=torch.float32)
    births = torch.full((count,), -1, dtype=torch.long)
    y1, x1, y2, x2 = bank.box
    for depth in range(first, -1, -1):
        stride = 1 << depth
        ids = active_ids(count, depth)
        # The odd multiples are exactly the newly activated frames, including any tail.
        new = slice(0, count, stride) if depth == first else slice(stride, count, 2 * stride)
        births[new] = depth
        state[:, :, new].normal_(generator=generator)
        state[0, :, new, y1:y2, x1:x2] = bank.latent[:, new]
        active = state[:, :, ::stride]
        birth_depths = torch.tensor([birth_depth(i, first) for i in ids], dtype=torch.long)
        k = len(ids)
        # The global active set and all references are immutable until the next insertion.
        windows = []
        weight_sum = torch.zeros(k, dtype=torch.float32)
        for start, stop in window_ranges(k, config.window_size, config.window_overlap):
            weights = window_weights(start, stop, k, config.window_overlap)
            weight_sum[start:stop] += weights
            memory = build_observation_memory(bank, depth, ids, ids[start:stop], device) if depth else None
            windows.append((start, stop, weights.to(device).view(-1, 1, 1), memory))
        if not (weight_sum > 0).all():
            raise RuntimeError("Incomplete active window coverage")
        divisor = weight_sum.to(device).view(-1, 1, 1)
        start_step, stop_step = depth_bounds(first, depth, interval, steps)
        sigmas = linear_sigmas(start_step, end_step, birth_depths, interval, steps)
        for step in range(start_step, stop_step):
            next_sigmas = linear_sigmas(step + 1, end_step, birth_depths, interval, steps)
            full = prepare_joint_input(model, bank, active, ids, sigmas, local_time=local_time)
            accumulated = state.new_zeros((k, cells, channels))
            for start, stop, weight, memory in windows:
                window = (
                    full
                    if memory is None and stop - start == k
                    else prepare_joint_input(
                        model,
                        bank,
                        active[:, :, start:stop],
                        ids[start:stop],
                        sigmas[start:stop],
                        memory,
                        local_time=local_time,
                        time_stride=stride,
                    )
                )
                predictions = [
                    predict_joint(model, window, context, mask, prompt_sigma=config.prompt_sigma).float()
                    for context, mask in prompts
                ]
                window_calls += 1
                velocity = guider.calculate(predictions[0], predictions[1] if len(predictions) == 2 else 0.0, 0.0, 0.0)
                if not torch.isfinite(velocity).all():
                    raise FloatingPointError(
                        f"Non-finite velocity at step {step}, depth {depth}, window {start}:{stop}"
                    )
                accumulated[start:stop].addcmul_(velocity.view(stop - start, cells, channels), weight)
            # Every window has read the same snapshot. Integrate each frame only once.
            blended = accumulated.div_(divisor).view(1, k * cells, channels)
            active.copy_(step_active(model, full, blended, next_sigmas))
            if not torch.isfinite(active).all():
                raise FloatingPointError(f"Non-finite Euler result at step {step}, depth {depth}")
            if not torch.equal(active[0, :, :, y1:y2, x1:x2], bank.latent[:, :count:stride].to(device)):
                raise RuntimeError(f"Observation drift at step {step}, depth {depth}")
            sigmas = next_sigmas
            print(f"Joint step {step + 1}/{end_step}, depth {depth}, active {k}, windows {len(windows)}", flush=True)
    if (births < 0).any() or sigmas.count_nonzero():
        raise RuntimeError("Incomplete joint convergence")
    if stats is not None:
        stats.update(
            initial_depth=first,
            depth_zero_denoising_steps=steps,
            global_denoising_steps=end_step,
            window_prediction_calls=window_calls,
            dit_forward_calls=window_calls * len(prompts),
        )
    return state
