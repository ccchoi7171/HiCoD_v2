"""Pure temporal schedule shared by hierarchical inference and Stage 2 training."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from itertools import pairwise


def initial_depth(num_frames: int, max_active: int) -> int:
    """Smallest depth whose active set has at most ``max_active`` entries."""
    if type(num_frames) is not int or type(max_active) is not int or num_frames < 1 or max_active < 1:
        raise ValueError("Frame counts must be positive integers")
    return ((num_frames - 1) // max_active).bit_length()


def window_ranges(count: int, size: int, overlap: int) -> list[tuple[int, int]]:
    """Half-open offsets in the ordered active set, including a short tail."""
    if (
        type(count) is not int
        or type(size) is not int
        or type(overlap) is not int
        or count < 1
        or size < 1
        or not 0 <= 2 * overlap <= size
        or size == overlap
    ):
        raise ValueError("Expected positive integer count/size and 0 <= 2*overlap <= size")
    windows: list[tuple[int, int]] = []
    for start in range(0, count, size - overlap):
        end = min(start + size, count)
        windows.append((start, end))
        if end == count:
            break
    return windows


def birth_depth(frame_id: int, first_depth: int) -> int:
    """Depth at which a global latent ID first appears in the inference loop."""
    if type(frame_id) is not int or frame_id < 0 or type(first_depth) is not int or first_depth < 0:
        raise ValueError("frame_id and first_depth must be nonnegative integers")
    if frame_id == 0:
        return first_depth
    return min(first_depth, (frame_id & -frame_id).bit_length() - 1)


def active_ids(num_frames: int, depth: int) -> tuple[int, ...]:
    if type(num_frames) is not int or num_frames < 1 or type(depth) is not int or depth < 0:
        raise ValueError("num_frames must be positive and depth nonnegative")
    return tuple(range(0, num_frames, 1 << depth))


def sigma_at(step: int, end_step: int, birth: int, insertion_interval: int, denoising_steps: int) -> float:
    """Remaining fraction of one active's lifetime at an existing global step."""
    if any(type(value) is not int for value in (step, end_step, birth, insertion_interval, denoising_steps)):
        raise TypeError("Schedule values must be integers")
    if not 0 <= step <= end_step or birth < 0 or insertion_interval < 1 or denoising_steps < 1:
        raise ValueError("Invalid sigma schedule values")
    return (end_step - step) / (birth * insertion_interval + denoising_steps)


def schedule_end(first_depth: int, insertion_interval: int, denoising_steps: int) -> int:
    if any(type(value) is not int for value in (first_depth, insertion_interval, denoising_steps)):
        raise TypeError("Schedule values must be integers")
    if first_depth < 0 or insertion_interval < 1 or denoising_steps < 1:
        raise ValueError("Invalid schedule values")
    return first_depth * insertion_interval + denoising_steps


def depth_bounds(first_depth: int, depth: int, insertion_interval: int, denoising_steps: int) -> tuple[int, int]:
    """Global step bounds for a depth, matching the inference loop."""
    end = schedule_end(first_depth, insertion_interval, denoising_steps)
    if type(depth) is not int or not 0 <= depth <= first_depth:
        raise ValueError("depth must be between zero and first_depth")
    start = (first_depth - depth) * insertion_interval
    return start, start + insertion_interval if depth else end


def linear_sigma_values(
    step: int,
    end_step: int,
    births: tuple[int, ...],
    insertion_interval: int,
    denoising_steps: int,
) -> tuple[float, ...]:
    return tuple(sigma_at(step, end_step, birth, insertion_interval, denoising_steps) for birth in births)


@dataclass(frozen=True)
class TimelinePoint:
    """The complete global inference state before one Euler update."""

    total: int
    depth: int
    step: int
    end_step: int
    ids: tuple[int, ...]
    birth: tuple[int, ...]
    sigmas: tuple[float, ...]
    entry: bool


def timeline_point(
    total: int,
    step: int,
    *,
    max_active: int,
    insertion_interval: int,
    denoising_steps: int,
) -> TimelinePoint:
    """Reconstruct exactly the active set used by hierarchical inference."""
    first = initial_depth(total, max_active)
    end_step = schedule_end(first, insertion_interval, denoising_steps)
    if type(step) is not int or not 0 <= step < end_step:
        raise ValueError(f"step must be in [0, {end_step})")
    depth = max(0, first - step // insertion_interval)
    start, _ = depth_bounds(first, depth, insertion_interval, denoising_steps)
    ids = active_ids(total, depth)
    births = tuple(birth_depth(i, first) for i in ids)
    sigmas = linear_sigma_values(step, end_step, births, insertion_interval, denoising_steps)
    if not all(0 < sigma <= 1 for sigma in sigmas):
        raise RuntimeError("Timeline produced a nonexistent or converged active")
    return TimelinePoint(total, depth, step, end_step, ids, births, sigmas, step == start)


@dataclass(frozen=True)
class V2Schedule:
    """Equal per-latent cycle with a low-noise wait and final joint refinement."""

    cycle_steps: int = 30
    insertion_interval: int = 8
    waiting_step: int = 24

    def __post_init__(self) -> None:
        if type(self.cycle_steps) is not int or self.cycle_steps < 1:
            raise ValueError("cycle_steps must be a positive integer")
        if type(self.insertion_interval) is not int or not 0 <= self.insertion_interval <= self.cycle_steps:
            raise ValueError("insertion_interval must lie in [0, cycle_steps]")
        if type(self.waiting_step) is not int or not 1 <= self.waiting_step <= self.cycle_steps:
            raise ValueError("waiting_step must lie in [1, cycle_steps]")

    @property
    def wait_sigma(self) -> float:
        return (self.cycle_steps - self.waiting_step) / self.cycle_steps

    @property
    def final_steps(self) -> int:
        return self.cycle_steps - self.waiting_step

    def last_birth_step(self, first_depth: int) -> int:
        if type(first_depth) is not int or first_depth < 0:
            raise ValueError("first_depth must be a nonnegative integer")
        return first_depth * self.insertion_interval

    def final_start(self, first_depth: int) -> int:
        return self.last_birth_step(first_depth) + self.waiting_step

    def end_step(self, first_depth: int) -> int:
        return self.last_birth_step(first_depth) + self.cycle_steps

    def birth_step(self, frame_id: int, first_depth: int) -> int:
        depth = birth_depth(frame_id, first_depth)
        return (first_depth - depth) * self.insertion_interval

    def active_depth(self, step: int, first_depth: int) -> int:
        if type(step) is not int or not 0 <= step < self.end_step(first_depth):
            raise ValueError("step lies outside the V2 schedule")
        if self.insertion_interval == 0:
            return 0
        return max(0, first_depth - step // self.insertion_interval)

    def sigma(self, step: int, birth_step: int, first_depth: int) -> float:
        """Return a frame sigma. Waiting preserves state until final refinement."""
        return self.sigma_units(step, birth_step, first_depth) / self.cycle_steps

    def sigma_units(self, step: int, birth_step: int, first_depth: int) -> int:
        """Return the exact integer numerator used by the linear cycle."""
        if type(step) is not int or type(birth_step) is not int or birth_step < 0:
            raise TypeError("step and birth_step must be nonnegative integers")
        if step < birth_step or step > self.end_step(first_depth):
            raise ValueError("A frame only has a sigma after birth and before schedule end")
        final = self.final_start(first_depth)
        if step < final:
            return max(self.cycle_steps - self.waiting_step, self.cycle_steps - (step - birth_step))
        return max(0, self.cycle_steps - self.waiting_step - (step - final))

    def moving(self, step: int, birth_step: int, first_depth: int) -> bool:
        """Use exact schedule units so waiting never depends on float equality."""
        return self.sigma_units(step + 1, birth_step, first_depth) < self.sigma_units(step, birth_step, first_depth)

    def sigmas(self, step: int, ids: tuple[int, ...], first_depth: int) -> tuple[float, ...]:
        return tuple(self.sigma(step, self.birth_step(frame, first_depth), first_depth) for frame in ids)

    def depth_bounds(self, first_depth: int, depth: int) -> tuple[int, int]:
        if type(depth) is not int or not 0 <= depth <= first_depth:
            raise ValueError("depth must lie between zero and first_depth")
        start = (first_depth - depth) * self.insertion_interval
        stop = start + self.insertion_interval if depth else self.end_step(first_depth)
        return start, stop


@dataclass(frozen=True)
class V2TimelinePoint:
    total: int
    depth: int
    step: int
    end_step: int
    final_refinement: bool
    ids: tuple[int, ...]
    birth_steps: tuple[int, ...]
    sigmas: tuple[float, ...]
    next_sigmas: tuple[float, ...]
    moving: tuple[bool, ...]
    entry: bool


def v2_timeline_point(
    total: int,
    step: int,
    *,
    max_active: int,
    schedule: V2Schedule,
) -> V2TimelinePoint:
    """Reconstruct one exact V2 inference update, including waiting frames."""
    first = initial_depth(total, max_active)
    depth = schedule.active_depth(step, first)
    ids = active_ids(total, depth)
    births = tuple(schedule.birth_step(frame, first) for frame in ids)
    sigmas = tuple(schedule.sigma(step, birth, first) for birth in births)
    following = tuple(schedule.sigma(step + 1, birth, first) for birth in births)
    moving = tuple(schedule.moving(step, birth, first) for birth in births)
    start, _ = schedule.depth_bounds(first, depth)
    return V2TimelinePoint(
        total,
        depth,
        step,
        schedule.end_step(first),
        step >= schedule.final_start(first),
        ids,
        births,
        sigmas,
        following,
        moving,
        step == start,
    )


TRAINING_MODES = ("scheduled", "uniform", "independent")


@dataclass(frozen=True)
class TrainingScheduleConfig:
    cycle_steps: int
    insertion_intervals: tuple[int, ...]
    waiting_steps: tuple[int, ...]
    mode_probabilities: dict[str, float]

    @classmethod
    def from_dict(cls, values: dict) -> TrainingScheduleConfig:
        expected = {"cycle_steps", "insertion_intervals", "waiting_steps", "mode_probabilities"}
        if type(values) is not dict or set(values) != expected:
            keys = set(values) if isinstance(values, dict) else set()
            raise ValueError(f"Training schedule keys mismatch; missing={expected - keys}, extra={keys - expected}")
        cycle = values["cycle_steps"]
        intervals = tuple(values["insertion_intervals"])
        waiting = tuple(values["waiting_steps"])
        probabilities = dict(values["mode_probabilities"])
        if type(cycle) is not int or cycle != 30:
            raise ValueError("HiCoD V2 uses a 30-step linear cycle")
        if not intervals or any(type(value) is not int or not 1 <= value <= cycle for value in intervals):
            raise ValueError("Training insertion intervals must be integers in [1, cycle_steps]")
        if not waiting or any(type(value) is not int or not 1 <= value <= cycle for value in waiting):
            raise ValueError("Training waiting steps must be integers in [1, cycle_steps]")
        if (
            set(probabilities) != set(TRAINING_MODES)
            or any(
                type(value) not in (float, int) or not math.isfinite(value) or value < 0
                for value in probabilities.values()
            )
            or not math.isclose(math.fsum(probabilities.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9)
        ):
            raise ValueError(f"Expected nonnegative probabilities for {TRAINING_MODES} summing to one")
        return cls(cycle, intervals, waiting, {key: float(probabilities[key]) for key in TRAINING_MODES})


@dataclass(frozen=True)
class TrainingState:
    ids: tuple[int, ...]
    mode: str
    sigmas: tuple[float, ...]
    moving: tuple[bool, ...]
    new: tuple[bool, ...]
    q: float
    insertion_interval: int
    waiting_step: int
    phase: str
    timeline_total: int = 0
    timeline_ids: tuple[int, ...] = ()
    timeline_first_depth: int = 0
    timeline_depth: int = 0
    timeline_step: int = 0


def sample_training_state(
    rng: random.Random,
    count: int | tuple[int, ...],
    config: TrainingScheduleConfig | dict,
    *,
    ids: tuple[int, ...] | None = None,
    mode: str | None = None,
    memory_phase: bool = False,
) -> TrainingState:
    """Sample one valid 16-Active state; hierarchy is positional within the window."""
    config = TrainingScheduleConfig.from_dict(config) if isinstance(config, dict) else config
    if isinstance(count, tuple):
        if ids is not None:
            raise ValueError("Pass Active IDs positionally or by keyword, not both")
        ids = count
        count = len(ids)
    if ids is None:
        ids = tuple(range(count))
    if (
        not isinstance(rng, random.Random)
        or type(memory_phase) is not bool
        or count != 16
        or len(ids) != count
        or ids != tuple(sorted(set(ids)))
    ):
        raise ValueError("V2 training requires random.Random and 16 chronological Active IDs")
    if any(type(value) is not int or value < 0 for value in ids):
        raise ValueError("Active IDs must be nonnegative integers")
    if any(right - left != ids[1] - ids[0] for left, right in pairwise(ids)):
        raise ValueError("Active IDs must use a constant temporal stride")
    if mode is None:
        mode = rng.choices(TRAINING_MODES, weights=[config.mode_probabilities[key] for key in TRAINING_MODES])[0]
    if mode not in TRAINING_MODES:
        raise ValueError(f"Unknown training schedule mode {mode!r}")
    parity = rng.randrange(2)
    new = tuple(index % 2 == parity for index in range(16))
    if mode == "uniform":
        q = rng.randrange(1, config.cycle_steps + 1) / config.cycle_steps
        return TrainingState(ids, mode, (q,) * 16, (True,) * 16, new, q, 0, config.cycle_steps, "uniform")
    if mode == "independent":
        levels = tuple(rng.randrange(1, config.cycle_steps + 1) / config.cycle_steps for _ in range(16))
        return TrainingState(ids, mode, levels, (True,) * 16, new, max(levels), 0, config.cycle_steps, "independent")

    interval = rng.choice(config.insertion_intervals)
    waiting = rng.choice(config.waiting_steps)
    schedule = V2Schedule(config.cycle_steps, interval, waiting)
    # The D1 clock represents an internal window with Memory. Real source
    # strides change coverage and positions, never the local denoising age.
    # D0 additionally covers the final synchronized cleanup. The first
    # (all-new) cohort and short clips are covered by the uniform mode.
    depth = int(memory_phase)
    first = rng.randrange(1 + depth, 5 + depth)
    total = rng.randrange(16 * (1 << (first - 1)) + 1, 16 * (1 << first) + 1)
    timeline = active_ids(total, depth)
    windows = [(a, b) for a, b in window_ranges(len(timeline), 16, 4) if b - a == 16]
    start, stop = rng.choice(windows)
    virtual_ids = timeline[start:stop]
    newest_birth, end = schedule.depth_bounds(first, depth)
    # If K exceeds W the entire internal window can be paused. Inference
    # omits those calls, so they must have zero sampling probability.
    if memory_phase:
        end = min(end, newest_birth + waiting)
    step = rng.randrange(newest_birth, end)
    births = tuple(schedule.birth_step(frame, first) for frame in virtual_ids)
    sigmas = tuple(schedule.sigma(step, birth, first) for birth in births)
    moving = tuple(schedule.moving(step, birth, first) for birth in births)
    newest = tuple(birth == newest_birth for birth in births)
    if not any(moving) or sum(newest) != 8:
        raise RuntimeError("A scheduled full window must have eight insertions and at least one moving Active")
    q = schedule.sigma(step, newest_birth, first)
    if memory_phase:
        phase = "memory"
    elif step >= schedule.final_start(first):
        phase = "final"
    else:
        phase = "insertion" if all(moving) else "waiting"
    return TrainingState(
        ids, mode, sigmas, moving, newest, q, interval, waiting, phase, total, virtual_ids, first, depth, step
    )
