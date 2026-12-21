"""Original-video sampling with replayable V2 schedules and legacy plan support."""

from __future__ import annotations

import hashlib
import math
import random
import struct
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

from hicod.schedule import TrainingScheduleConfig, sample_training_state

_FP32_UNITS = 1 << 24
MAX_LONG_STRIDE = 16


def _seed(seed: int, *parts: object) -> int:
    payload = "/".join((str(seed), *(str(part) for part in parts))).encode()
    return int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), "big")


@dataclass(frozen=True)
class Stage2Plan:
    """One fixed-size Active layout and its independent mixed-noise state."""

    sample_key: str
    source: str
    total: int
    ids: tuple[int, ...]
    sigmas: tuple[float, ...]
    new: tuple[bool, ...]
    q: float
    stride: int
    seed: int
    epoch: int = 0
    mode: str = "independent"
    moving: tuple[bool, ...] = ()
    insertion_interval: int = 0
    waiting_step: int = 30
    phase: str = "independent"
    timeline_total: int = 0
    timeline_ids: tuple[int, ...] = ()
    timeline_first_depth: int = 0
    timeline_depth: int = 0
    timeline_step: int = 0

    def __post_init__(self) -> None:
        size = len(self.ids)
        if not self.sample_key or self.source not in ("short", "long"):
            raise ValueError("A Stage 2 plan requires a key and short/long source")
        if type(self.total) is not int or self.total < 16 or size != 16:
            raise ValueError("A Stage 2 plan must contain 16 valid Active latents")
        if len(self.sigmas) != size or len(self.new) != size:
            raise ValueError("Plan IDs, sigmas and old/new flags must align")
        if self.moving and len(self.moving) != size:
            raise ValueError("Moving flags must align with Active IDs")
        if self.ids != tuple(sorted(set(self.ids))) or self.ids[0] < 0 or self.ids[-1] >= self.total:
            raise ValueError("Active IDs must be unique, chronological and in range")
        if (
            type(self.stride) is not int
            or self.stride < 1
            or (
                (self.total != 16 or self.stride != 1)
                if self.source == "short"
                else self.stride % 2 or self.stride > MAX_LONG_STRIDE
            )
        ):
            raise ValueError("Expected a dense 16-latent Short clip or even-stride Long clip up to stride 16")
        if size > 1 and any(right - left != self.stride for left, right in zip(self.ids, self.ids[1:])):
            raise ValueError("Active IDs must use the declared constant stride")
        if sum(self.new) * 2 != size or any(left == right for left, right in zip(self.new, self.new[1:])):
            raise ValueError("Old and new Active positions must alternate equally")
        if not 0 < self.q <= 1 or not math.isfinite(self.q):
            raise ValueError("Plan q must be finite and in (0, 1]")
        for sigma, is_new in zip(self.sigmas, self.new, strict=True):
            if not math.isfinite(sigma) or not 0 <= sigma <= 1:
                raise ValueError("Every Active sigma must be finite and in [0, 1]")
            if (
                self.mode == "independent"
                and not self.moving
                and (not 0 < sigma <= self.q or is_new != (sigma == self.q))
            ):
                raise ValueError("Independent new sigma must equal q and every old sigma must lie in (0, q)")
        if self.mode not in ("scheduled", "uniform", "independent"):
            raise ValueError("Unknown Stage 2 schedule mode")
        if self.moving and not any(self.moving):
            raise ValueError("A Stage 2 plan must train at least one moving Active")

    @property
    def global_ids(self) -> tuple[int, ...]:
        """Compatibility alias for consumers that used an inference-wide set."""
        return self.ids

    @property
    def inserted(self) -> tuple[bool, ...]:
        return self.new


@dataclass(frozen=True)
class SamplerConfig:
    """Strict settings for fixed-size Stage 2 sampling and legacy plan replay."""

    active_count: int
    short_per_long: float
    insertion_probability: float | None
    schedule: TrainingScheduleConfig | None = None

    @classmethod
    def from_dict(cls, values: dict) -> SamplerConfig:
        required = {"active_count", "short_per_long"}
        expected = required | {"insertion_probability", "schedule"}
        if type(values) is not dict or not required.issubset(values) or not set(values).issubset(expected):
            keys = set(values) if isinstance(values, dict) else set()
            raise ValueError(
                f"Stage 2 sampling keys mismatch; missing={sorted(required - keys)}, extra={sorted(keys - expected)}"
            )
        active = values["active_count"]
        ratio = values["short_per_long"]
        insertion = values.get("insertion_probability")
        if type(active) is not int or active != 16:
            raise ValueError("Stage 2 active_count must be exactly 16")
        if type(ratio) not in (int, float) or not math.isfinite(ratio) or ratio < 0:
            raise ValueError("short_per_long must be finite and nonnegative")
        raw_schedule = values.get("schedule")
        if raw_schedule is not None and type(raw_schedule) is not dict:
            raise ValueError("Stage 2 schedule must be a mapping or null")
        if raw_schedule is None:
            if (
                insertion is None
                or type(insertion) not in (int, float)
                or not math.isfinite(insertion)
                or not 0 <= insertion <= 1
            ):
                raise ValueError("Legacy insertion_probability must be in [0, 1]")
        elif "insertion_probability" in values:
            raise ValueError("V2 schedule and legacy insertion_probability are mutually exclusive")
        schedule = TrainingScheduleConfig.from_dict(raw_schedule) if raw_schedule is not None else None
        return cls(active, float(ratio), None if insertion is None else float(insertion), schedule)


def epoch_counts(n_long: int, n_short: int, cfg: SamplerConfig) -> tuple[int, int]:
    """Return all Long originals and round-half-up the requested Short count."""
    if type(n_long) is not int or type(n_short) is not int or min(n_long, n_short) < 0:
        raise ValueError("Population counts must be nonnegative integers")
    requested = Fraction(n_long) * Fraction(str(cfg.short_per_long))
    rounded = (2 * requested.numerator + requested.denominator) // (2 * requested.denominator)
    return n_long, min(n_short, rounded)


def _noise(rng: random.Random, cfg: SamplerConfig) -> tuple[tuple[float, ...], tuple[bool, ...], float]:
    if cfg.insertion_probability is None:
        raise ValueError("Legacy noise sampling requires insertion_probability")
    parity = rng.randrange(2)
    new = tuple(index % 2 == parity for index in range(cfg.active_count))
    q_units = _FP32_UNITS if rng.random() < cfg.insertion_probability else rng.randrange(2, _FP32_UNITS)
    q = q_units / _FP32_UNITS
    sigmas = []
    for is_new in new:
        if is_new:
            sigmas.append(q)
            continue
        # Each old Active receives an independent open-uniform r_i. Round the
        # product exactly as its FP32 training tensor will be rounded, then
        # guard the upper endpoint against the rare round-to-q case.
        ratio = rng.randrange(1, _FP32_UNITS) / _FP32_UNITS
        sigma = struct.unpack("!f", struct.pack("!f", ratio * q))[0]
        if sigma >= q:
            bits = struct.unpack("!I", struct.pack("!f", q))[0]
            sigma = struct.unpack("!f", struct.pack("!I", bits - 1))[0]
        sigmas.append(sigma)
    return tuple(sigmas), new, q


def plan_sample(
    sample_key: str,
    total: int,
    source: str,
    cfg: SamplerConfig,
    *,
    seed: int,
    epoch: int,
) -> Stage2Plan:
    """Sample source stride and start, then draw an aligned mixed-noise state."""
    if type(sample_key) is not str or not sample_key or source not in ("short", "long"):
        raise ValueError("Invalid Stage 2 sample descriptor")
    if type(total) is not int or type(seed) is not int or type(epoch) is not int or epoch < -1:
        raise ValueError("total, seed and epoch must be integers, with epoch >= -1")
    plan_seed = _seed(seed, "stage2", epoch, source, sample_key, total)
    rng = random.Random(plan_seed)
    if source == "short":
        if total != cfg.active_count:
            raise ValueError(f"Short sample {sample_key!r} must have exactly {cfg.active_count} valid latents")
        stride = 1
        max_start = total - cfg.active_count
    else:
        max_stride = min(MAX_LONG_STRIDE, (total - 1) // (cfg.active_count - 1))
        even_strides = tuple(range(2, max_stride + 1, 2))
        if not even_strides:
            raise ValueError(f"Long sample {sample_key!r} cannot fit {cfg.active_count} Active latents at stride >= 2")
        stride = rng.choice(even_strides)
        max_start = total - 1 - (cfg.active_count - 1) * stride
    start = rng.randrange(max_start + 1)
    ids = tuple(start + stride * index for index in range(cfg.active_count))
    if cfg.schedule is None:
        sigmas, new, q = _noise(rng, cfg)
        return Stage2Plan(sample_key, source, total, ids, sigmas, new, q, stride, plan_seed, epoch)
    state = sample_training_state(rng, ids, cfg.schedule, memory_phase=source == "long")
    return Stage2Plan(
        sample_key,
        source,
        total,
        ids,
        state.sigmas,
        state.new,
        state.q,
        stride,
        plan_seed,
        epoch,
        state.mode,
        state.moving,
        state.insertion_interval,
        state.waiting_step,
        state.phase,
        state.timeline_total,
        state.timeline_ids,
        state.timeline_first_depth,
        state.timeline_depth,
        state.timeline_step,
    )


def _population(
    samples: Sequence[tuple[str, int, str]],
) -> tuple[list[tuple[str, int, str]], list[tuple[str, int, str]]]:
    if not samples:
        raise ValueError("Expected nonempty Stage 2 samples")
    seen: set[str] = set()
    short: list[tuple[str, int, str]] = []
    long: list[tuple[str, int, str]] = []
    for row in samples:
        if len(row) != 3:
            raise ValueError(f"Invalid Stage 2 sample descriptor {row!r}")
        key, total, source = row
        if (
            type(key) is not str
            or not key
            or key in seen
            or type(total) is not int
            or total < 1
            or source not in ("short", "long")
        ):
            raise ValueError(f"Invalid or duplicate Stage 2 sample descriptor {row!r}")
        seen.add(key)
        (short if source == "short" else long).append(row)
    return sorted(short), sorted(long)


def epoch_plans(
    samples: Sequence[tuple[str, int, str]],
    cfg: SamplerConfig,
    *,
    seed: int,
    epoch: int,
    stats: dict | None = None,
) -> tuple[Stage2Plan, ...]:
    """Use every Long once and the next non-repeating slice of a fixed Short pool."""
    if type(seed) is not int or type(epoch) is not int or epoch < 0:
        raise ValueError("seed and epoch must be nonnegative integers")
    short, long = _population(samples)
    long_count, short_count = epoch_counts(len(long), len(short), cfg)
    if not long_count:
        raise ValueError("Stage 2 requires at least one Long training original")
    pool = list(short)
    random.Random(_seed(seed, "short-pool")).shuffle(pool)
    selected_short = (
        tuple(pool[(epoch * short_count + index) % len(pool)] for index in range(short_count)) if pool else ()
    )
    plans = [plan_sample(*row, cfg, seed=seed, epoch=epoch) for row in [*long, *selected_short]]
    random.Random(_seed(seed, "epoch-order", epoch)).shuffle(plans)
    result = tuple(plans)
    if stats is not None:
        stats.update(
            seed=seed,
            epoch=epoch,
            long=long_count,
            short=short_count,
            samples=len(result),
            source_counts=dict(Counter(plan.source for plan in result)),
            stride_counts=dict(Counter(plan.stride for plan in result)),
            q_one=sum(plan.q == 1 for plan in result),
        )
    return result


def simulate(cfg: SamplerConfig, count: int, *, seed: int) -> dict:
    """Exercise the production planner on dense and two valid Long boundaries."""
    if type(count) is not int or count < 1 or type(seed) is not int:
        raise ValueError("Simulation count must be a positive integer and seed must be an integer")
    short_count = count - round(count / (1 + cfg.short_per_long))
    boundaries = (31, 189, 360, 366, 481)
    plans = tuple(
        plan_sample(
            f"synthetic/{index}",
            16 if index < short_count else boundaries[index % len(boundaries)],
            "short" if index < short_count else "long",
            cfg,
            seed=seed,
            epoch=0,
        )
        for index in range(count)
    )
    report = {
        "count": count,
        "sources": dict(Counter(plan.source for plan in plans)),
        "strides": dict(Counter(plan.stride for plan in plans)),
        "starts": dict(Counter(plan.ids[0] for plan in plans)),
        "q_one": sum(plan.q == 1 for plan in plans),
        "parities": dict(Counter(plan.new[0] for plan in plans)),
        "modes": dict(Counter(plan.mode for plan in plans)),
        "phases": dict(Counter(plan.phase for plan in plans)),
        "moving_fraction": sum(sum(plan.moving) for plan in plans) / (16 * len(plans)) if cfg.schedule else 1.0,
    }
    if cfg.schedule is None:
        report.update(
            min_old_sigma=min(
                sigma for plan in plans for sigma, is_new in zip(plan.sigmas, plan.new, strict=True) if not is_new
            ),
            max_old_ratio=max(
                sigma / plan.q
                for plan in plans
                for sigma, is_new in zip(plan.sigmas, plan.new, strict=True)
                if not is_new
            ),
        )
    else:
        report.update(
            insertion_intervals=dict(Counter(plan.insertion_interval for plan in plans)),
            waiting_steps=dict(Counter(plan.waiting_step for plan in plans)),
        )
    return report


@dataclass(frozen=True)
class Stage2Layout:
    """A real latent-time layout retained for legacy CachedDataset callers."""

    indices: tuple[int, ...]

    def __post_init__(self) -> None:
        if len(self.indices) < 2 or any(type(i) is not int or i < 0 for i in self.indices):
            raise ValueError("Expected at least two nonnegative latent indices")
        if (
            self.interval < 2
            or self.interval % 2
            or any(i != self.first_index + j * self.interval for j, i in enumerate(self.indices))
        ):
            raise ValueError("Stage 2 indices must increase by a constant even interval")

    @property
    def interval(self) -> int:
        return self.indices[1] - self.indices[0]

    @property
    def clip_start(self) -> bool:
        return self.first_index == 0

    @property
    def radius(self) -> int:
        return self.interval // 2

    @property
    def active_count(self) -> int:
        return len(self.indices)

    @property
    def first_index(self) -> int:
        return self.indices[0]


def valid_stage2_layouts(
    num_frames: int,
    *,
    clip_start: bool | None = None,
    active_count: int | None = None,
    interval: int | None = None,
    first_index: int | None = None,
) -> tuple[Stage2Layout, ...]:
    """Enumerate legacy layouts without affecting the production sampler."""
    if type(num_frames) is not int or num_frames < 2:
        raise ValueError("num_frames must be an integer of at least two")
    if clip_start is not None and type(clip_start) is not bool:
        raise ValueError("clip_start must be true, false or None")
    if active_count is not None and (type(active_count) is not int or active_count < 2):
        raise ValueError("active_count must be an integer of at least two")
    if interval is not None and (type(interval) is not int or interval < 2 or interval % 2):
        raise ValueError("interval must be a positive even integer")
    if first_index is not None and (type(first_index) is not int or first_index < 0):
        raise ValueError("first_index must be a nonnegative integer")
    last_index = num_frames - 1
    counts = range(2, num_frames + 1) if active_count is None else (active_count,)
    policies = (False, True) if clip_start is None else (clip_start,)
    layouts: list[Stage2Layout] = []
    for starts_at_zero in policies:
        for count in counts:
            intervals = range(2, 2 * num_frames, 2) if interval is None else (interval,)
            for stride in intervals:
                radius = stride // 2
                if starts_at_zero:
                    starts: range | tuple[int, ...] = (0,) if (count - 1) * stride + radius <= last_index else ()
                else:
                    low = 1 + radius
                    high = last_index - radius - (count - 1) * stride
                    starts = range(low, high + 1) if low <= high else ()
                for start in starts:
                    if first_index is not None and start != first_index:
                        continue
                    layouts.append(Stage2Layout(tuple(start + j * stride for j in range(count))))
    return tuple(layouts)


def sample_stage2(
    num_frames: int,
    rng: random.Random,
    *,
    clip_start: bool | None = None,
    active_count: int | None = None,
    interval: int | None = None,
    first_index: int | None = None,
) -> Stage2Layout:
    """Legacy prefix sampler for CachedDataset callers."""
    if not isinstance(rng, random.Random):
        raise TypeError("rng must be random.Random")
    candidates = valid_stage2_layouts(
        num_frames,
        clip_start=clip_start,
        active_count=active_count,
        interval=interval,
        first_index=first_index,
    )
    if not candidates:
        raise ValueError("No Stage 2 layout satisfies the requested constraints")
    policies = sorted({layout.clip_start for layout in candidates})
    policy = rng.choice(policies)
    candidates = tuple(layout for layout in candidates if layout.clip_start == policy)
    counts = sorted({layout.active_count for layout in candidates})
    count = rng.choice(counts)
    candidates = tuple(layout for layout in candidates if layout.active_count == count)
    intervals = sorted({layout.interval for layout in candidates})
    stride = rng.choice(intervals)
    candidates = tuple(layout for layout in candidates if layout.interval == stride)
    return rng.choice(candidates)
