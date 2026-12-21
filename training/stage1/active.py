"""Pack a Stage 1 example in original time order without external memory."""

from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import av
import torch
from torch import Tensor

from hicod.denoising import training_pair
from hicod.dit import JointInput, predict_joint
from hicod.memory import ObservationMemoryBank
from hicod.schedule import sample_training_state
from models.ltx import LTXVideo
from training.data import read_conditions
from training.masking import sample_mask
from training.objective import joint_loss, training_context
from training.observation import (
    STRIDE,
    ActiveCrop,
    encode_active_crops,
    read_active_crops,
)
from training.stage1.index import Sample
from training.stage1.sampling import (
    sample_active,
    sample_draw_mask,
    sample_noise,
)


def timestamp(device: torch.device, profile: bool) -> float:
    if profile and device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def _frame_count(sample: Sample) -> int:
    if sample.frames is not None:
        return sample.frames
    with av.open(str(sample.video)) as container:
        frames = container.streams.video[0].frames
    if frames < 1:
        raise ValueError(f"{sample.subset}/{sample.id}: missing RGB frame count")
    return frames


def _read_gt(sample: Sample) -> tuple[Tensor, int, int]:
    record = torch.load(sample.latent, mmap=True, weights_only=True, map_location="cpu")
    gt = record.get("latents") if isinstance(record, dict) else None
    frames = _frame_count(sample)
    valid = 1 + (frames - 1) // STRIDE
    if (
        not isinstance(gt, Tensor)
        or gt.dtype != torch.bfloat16
        or gt.shape != (128, record.get("num_frames"), 24, 24)
        or (record.get("height"), record.get("width"), record.get("fps")) != (24, 24, 24)
        or gt.shape[1] not in (valid, 1 + (frames - 1 + STRIDE - 1) // STRIDE)
    ):
        raise ValueError(f"{sample.latent}: expected BF16 [128,T,24,24] for {frames} RGB frames at 24 fps")
    return gt, frames, valid


def _read_text(sample: Sample) -> dict[str, Tensor]:
    caption = json.loads(sample.caption.read_text()).get("combined_caption_english")
    if not isinstance(caption, str) or not caption.strip():
        raise ValueError(f"{sample.caption}: missing combined_caption_english")
    features = read_conditions(sample.condition, sample.id)
    mask = features["prompt_attention_mask"]
    if (
        mask.shape != (1024,)
        or mask.dtype != torch.int64
        or mask[-1] != 1
        or mask[0] < 0
        or (mask[1:] < mask[:-1]).any()
    ):
        raise ValueError(f"{sample.condition}: expected a nonempty left-padded binary mask")
    for name, width in (("video_prompt_embeds", 4096), ("audio_prompt_embeds", 2048)):
        x = features.get(name)
        if x is None or x.shape != (1024, width) or x.dtype != torch.bfloat16 or not torch.isfinite(x).all():
            raise ValueError(f"{sample.condition}: expected finite BF16 {name} [1024,{width}]")
    return features


def inspect_contents(samples: list[Sample], cfg: dict, *, selected: bool) -> list[dict]:
    """Bound the payload audit independently of the full metadata inventory."""
    probes = []
    for subset in ("121f", "longvideos"):
        rows = [s for s in samples if s.subset == subset and s.split != "test"]
        random.Random(f"audit/{cfg['seed']}/{subset}").shuffle(rows)
        if selected:
            probes.extend(rows)
            continue
        probes.extend(rows[:5])
        if subset == "longvideos" and len(rows) > 5:
            # Without a catalog, only MP4 headers are needed to find the length boundaries.
            with ThreadPoolExecutor(max_workers=4) as readers:
                lengths = dict(zip(rows, readers.map(_frame_count, rows), strict=True))
            rows.sort(key=lengths.__getitem__)
            probes.extend((rows[0], rows[-1]))
            for candidate in (
                next((s for s in rows if lengths[s] == 2880), None),
                next((s for s in rows if (lengths[s] - 1) % STRIDE == 0), None),
            ):
                if candidate is not None:
                    probes.append(candidate)
    result = []
    for sample in dict.fromkeys(probes):
        sample.assert_unchanged()
        gt, frames, valid = _read_gt(sample)
        if not torch.isfinite(gt[:, :valid]).all():
            raise ValueError(f"{sample.latent}: nonfinite valid GT")
        text = _read_text(sample)
        meta = sample_mask(random.Random(sample.id), cfg["spatial_mask"])
        meta["sample_id"] = sample.id
        read_active_crops(sample.video, meta, (0,), gt.shape[1], fixed_length=sample.subset == "121f")
        if meta["frames"] != frames:
            raise ValueError(f"{sample.video}: expected {frames} RGB frames, got {meta['frames']}")
        result.append(
            {
                "key": f"{sample.subset}/{sample.id}",
                "frames": frames,
                "fps": meta["fps"],
                "gt": list(gt.shape),
                "valid": valid,
                "rgb_tail": (frames - 1) % STRIDE,
                "text_tokens": int(text["prompt_attention_mask"].sum()),
            }
        )
    return result


@dataclass
class Example:
    bank: ObservationMemoryBank
    ids: tuple[int, ...]
    gt: Tensor
    noise: Tensor
    text: tuple[Tensor, Tensor]
    seed: str
    info: dict

    def pair(self, model: LTXVideo, cfg: dict, mode: str | None = None) -> tuple[JointInput, Tensor]:
        settings = {key: value for key, value in cfg["schedule"].items() if key != "waiting_loss"}
        state = sample_training_state(
            random.Random(f"schedule/{self.seed}"),
            len(self.ids),
            settings,
            ids=self.ids,
            mode=mode,
        )
        levels = torch.tensor(state.sigmas, dtype=torch.float32)
        moving = torch.tensor(state.moving, dtype=torch.bool)
        # A clean frame has no forward-flow target even when the diagnostic
        # policy asks to score paused, positive-sigma frames.
        loss_frames = moving.clone()
        if cfg["schedule"]["waiting_loss"] == "include":
            loss_frames |= ~moving & levels.gt(0)
        loss_frames &= levels.gt(0)
        if not loss_frames.any():
            raise ValueError("Schedule state has no Active frame with a valid FM target")
        sigmas = levels.tolist()
        self.info.update(
            mode=state.mode,
            sigmas=sigmas,
            sigma_gap=max(sigmas) - min(sigmas),
            moving=list(state.moving),
            new=list(state.new),
            q=state.q,
            insertion_interval=state.insertion_interval,
            waiting_step=state.waiting_step,
            phase=state.phase,
            loss_frames=loss_frames.tolist(),
            moving_count=int(moving.sum()),
            new_count=sum(state.new),
            loss_frame_count=int(loss_frames.sum()),
        )
        return training_pair(model, self.bank, self.gt, self.ids, levels, self.noise, active_only=True)


@dataclass
class Decoded:
    """CPU inputs for a single draw. Never submit model operations to the reader."""

    gt: Tensor
    features: dict[str, Tensor]
    crops: list[ActiveCrop]
    metadata: dict
    seed: str
    info: dict


@torch.no_grad()
def read_draw(sample: Sample, cfg: dict, *, epoch: int, repeat: int) -> Decoded:
    """Use epoch -1 for validation. Each random stream is local to a replayable draw."""
    tick = time.perf_counter()
    sample.assert_unchanged()
    base_seed = f"{cfg['seed']}/{epoch}/{sample.subset}/{sample.id}"
    seed = f"{base_seed}/{repeat}"
    long = sample.subset == "longvideos"
    if cfg.get("overfit_manifest") and epoch >= 0:
        from training.overfit import training_mask

        meta = training_mask(sample, cfg, epoch=epoch, repeat=repeat)
    else:
        meta = sample_draw_mask(base_seed, repeat, cfg["spatial_mask"], distinct_repeats=long and epoch >= 0)
    meta["sample_id"] = sample.id
    gt, frames, valid = _read_gt(sample)
    k, minimum = cfg["active_count"], cfg["long_min_stride"]
    ids = sample_active(
        random.Random(f"time/{seed}"),
        valid,
        k,
        long=long,
        minimum=minimum,
        repeat=repeat,
        repeats=cfg["long_repeats"] if long and epoch >= 0 else 1,
    )
    selected = gt.index_select(1, torch.tensor(ids))
    if not torch.isfinite(selected).all():
        raise ValueError(f"{sample.latent}: nonfinite GT at {ids}")
    features = _read_text(sample)
    read = time.perf_counter()
    crops = read_active_crops(sample.video, meta, ids, gt.shape[1], fixed_length=not long)
    if meta["frames"] != frames:
        raise ValueError(f"{sample.video}: expected {frames} RGB frames, got {meta['frames']}")
    decoded = time.perf_counter()
    drop = epoch >= 0 and random.Random("drop/" + seed).random() < cfg["caption_dropout"]
    info = {
        "subset": sample.subset,
        "id": sample.id,
        "source": sample.source,
        "repeat": repeat,
        "frames": frames,
        "valid": valid,
        "ids": ids,
        "stride": ids[1] - ids[0],
        "mask_type": meta["mask_type"],
        "bbox": meta["bbox_latent"],
        "area": meta["actual_generation_ratio"],
        "target_area": meta["target_generation_ratio"],
        "dropped": drop,
        "decoded_rgb_frames": meta.get("decoded_frames", 0),
    }
    info.update(read_s=read - tick, decode_s=decoded - read, rgb_ranges=meta["rgb_ranges"])
    return Decoded(selected, features, crops, meta, seed, info)


@torch.no_grad()
def prepare(
    model: LTXVideo,
    draw: Decoded,
    *,
    empty_prompt: tuple[Tensor, Tensor] | None,
    profile: bool = False,
) -> Example:
    """Encode only after CPU selection, keeping the frozen modules on the model thread."""
    meta, info = draw.metadata, draw.info
    tick = timestamp(model.device, profile)
    observed = encode_active_crops(model, draw.crops, meta)
    encoded = timestamp(model.device, profile)
    x, y, right, bottom = meta["bbox_latent"]
    bank = ObservationMemoryBank(
        observed,
        1 + (len(info["ids"]) - 1) * STRIDE,
        meta["fps"],
        (24, 24),
        (y, x, bottom, right),
        model.scale_factors,
        storage_device=model.device,
    )
    if info["dropped"] and empty_prompt is None:
        raise ValueError("Missing precomputed empty prompt for caption dropout")
    text = training_context(model, draw.features, drop_caption=info["dropped"], empty_prompt=empty_prompt)
    generator = torch.Generator(device=model.device).manual_seed(random.Random("epsilon/" + draw.seed).getrandbits(63))
    noise = sample_noise((1, *draw.gt.shape), generator)
    gt = draw.gt.to(model.device)
    if profile:
        info.update(
            vae_s=encoded - tick,
            conditioning_s=timestamp(model.device, profile) - encoded,
            vae_input_frames=meta["vae_input_frames"],
        )
    return Example(bank, info["ids"], gt, noise, text, draw.seed, info)


def forward_loss(model: LTXVideo, example: Example, cfg: dict) -> Tensor:
    window, target = example.pair(model, cfg)
    prediction = predict_joint(model, window, *example.text, prompt_sigma=cfg["prompt_sigma"])
    return joint_loss(window, prediction, target, torch.tensor(example.info["loss_frames"], device=model.device))
