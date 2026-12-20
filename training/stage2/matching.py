"""Legacy v1 correction test support. Joint Utility training never imports this matcher."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

AM, AA = 0, 1
EXISTING_TO_NEW, NEW_TO_EXISTING, OTHER_DIRECTION = 0, 1, 2
_KEYS = {
    "enabled",
    "max_queries",
    "max_pairs",
    "negatives",
    "min_similarity",
    "min_margin",
    "cycle_tolerance",
    "negative_exclusion_radius",
    "negative_similarity_max",
    "boundary_width",
    "max_temporal_distance",
    "generated_key_confidence",
}


@dataclass(frozen=True)
class MatchLabels:
    """Loss-only joint indices: query, positive, then fixed negative candidates."""

    pairs: Tensor
    relation: Tensor
    confidence: Tensor
    directions: Tensor
    stats: dict[str, int | float]

    def __post_init__(self) -> None:
        n = self.pairs.shape[0]
        if self.pairs.dtype != torch.long or self.pairs.ndim != 2 or self.pairs.shape[1] < 3:
            raise ValueError("Match pairs must be int64 [N, query+positive+negative]")
        if self.relation.shape != (n,) or self.relation.dtype != torch.long:
            raise ValueError("Expected one int64 relation per match")
        if self.directions.shape != (n,) or self.directions.dtype != torch.long:
            raise ValueError("Expected one int64 direction per match")
        if self.confidence.shape != (n,) or not self.confidence.is_floating_point() or self.confidence.requires_grad:
            raise ValueError("Expected one detached floating confidence per match")
        if n and (
            (self.pairs[:, :2] < 0).any() or not torch.isin(self.relation, self.relation.new_tensor([AM, AA])).all()
        ):
            raise ValueError("Invalid positive index or relation")

    @classmethod
    def empty(cls, negatives: int, *, device: torch.device | str = "cpu", reason: str = "no_candidates") -> MatchLabels:
        if type(negatives) is not int or negatives < 1:
            raise ValueError("negatives must be positive")
        return cls(
            torch.empty((0, 2 + negatives), dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
            torch.empty(0, dtype=torch.long, device=device),
            {"selected": 0, "am": 0, "aa": 0, "boundary_am": 0, "interior_am": 0, reason: 1},
        )

    def to(self, device: torch.device | str) -> MatchLabels:
        return MatchLabels(
            self.pairs.to(device),
            self.relation.to(device),
            self.confidence.to(device),
            self.directions.to(device),
            self.stats,
        )


def validate_matching(cfg: dict[str, Any]) -> None:
    if not isinstance(cfg, dict) or set(cfg) != _KEYS:
        unknown = sorted(set(cfg) - _KEYS) if isinstance(cfg, dict) else []
        missing = sorted(_KEYS - set(cfg)) if isinstance(cfg, dict) else sorted(_KEYS)
        raise ValueError(f"Invalid matching keys; missing={missing}, unknown={unknown}")
    if type(cfg["enabled"]) is not bool:
        raise ValueError("matching.enabled must be boolean")
    for key in ("max_queries", "max_pairs", "negatives", "negative_exclusion_radius", "boundary_width"):
        if type(cfg[key]) is not int or cfg[key] < (1 if key in ("max_queries", "max_pairs", "negatives") else 0):
            raise ValueError(f"matching.{key} must be a valid integer")
    for key in (
        "min_similarity",
        "min_margin",
        "cycle_tolerance",
        "negative_similarity_max",
        "generated_key_confidence",
    ):
        value = cfg[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"matching.{key} must be finite")
    if not -1 <= cfg["min_similarity"] <= 1 or not -1 <= cfg["negative_similarity_max"] <= 1:
        raise ValueError("Matcher similarities must lie in [-1,1]")
    if cfg["min_margin"] < 0 or cfg["cycle_tolerance"] < 0:
        raise ValueError("Matcher margin and cycle tolerance must be nonnegative")
    if not 0 <= cfg["generated_key_confidence"] <= 1:
        raise ValueError("generated_key_confidence must be in [0,1]")
    distance = cfg["max_temporal_distance"]
    if distance is not None and (type(distance) is not int or distance < 1):
        raise ValueError("max_temporal_distance must be null or a positive integer")


def _descriptors(frame: Tensor, box: tuple[int, int, int, int] | None = None) -> tuple[Tensor, Tensor]:
    if frame.ndim != 3 or not frame.is_floating_point():
        raise ValueError("Expected clean latent frame [C,H,W]")
    center = frame.float()
    h, w = center.shape[-2:]
    if box is None:
        y1, x1, y2, x2 = 0, 0, h, w
    else:
        y1, x1, y2, x2 = box
        if not (0 <= y1 < y2 <= h and 0 <= x1 < x2 <= w):
            raise ValueError("Observation box is outside clean GT")
    crop = center[:, y1:y2, x1:x2]
    local = F.avg_pool2d(crop[None], 3, stride=1, padding=1, count_include_pad=False)[0]
    values = F.normalize(torch.cat((crop, local), dim=0).flatten(1).t(), dim=-1, eps=1e-8)
    yy, xx = torch.meshgrid(torch.arange(y1, y2), torch.arange(x1, x2), indexing="ij")
    return values, (yy * w + xx).flatten()


def _gt_frame(example: Any, original_id: int) -> Tensor:
    gt = example.gt
    if gt.ndim != 4 or not gt.is_floating_point():
        raise ValueError("example.gt must be clean floating [C,T,H,W]")
    ids = example.info.get("gt_ids") if hasattr(example, "info") else None
    if ids is None:
        index = original_id
    else:
        try:
            index = tuple(ids).index(original_id)
        except ValueError as error:
            raise ValueError(f"Clean GT lacks original id {original_id}") from error
    if not 0 <= index < gt.shape[1]:
        raise ValueError(f"Clean GT original id {original_id} is out of range")
    return gt[:, index]


def _token_centers(window: Any, indices: Tensor) -> Tensor:
    return window.actual_positions[0, 1:].index_select(1, indices).float().mean(dim=-1).t().contiguous()


def _sample_queries(indices: Tensor, limit: int) -> Tensor:
    if indices.numel() <= limit:
        return indices
    select = torch.linspace(0, indices.numel() - 1, limit, device=indices.device).round().long()
    return indices.index_select(0, select).unique(sorted=True)


def _coordinate_units(centers: Tensor) -> Tensor:
    units = []
    for axis in range(2):
        values = centers[:, axis].unique(sorted=True)
        gaps = values.diff()
        units.append(gaps[gaps > 0].min() if (gaps > 0).any() else values.new_tensor(1.0))
    return centers / torch.stack(units).clamp_min(torch.finfo(centers.dtype).eps)


def _boundary_mask(mask: Tensor, width: int) -> Tensor:
    if width == 0:
        return torch.zeros_like(mask)
    observed = (~mask).float()[None, None]
    near_observation = F.max_pool2d(observed, 2 * width + 1, stride=1, padding=width)[0, 0].bool()
    return mask & near_observation


def _negative_indices(
    scores: Tensor,
    positive: int,
    centers: Tensor,
    count: int,
    exclusion: int,
    maximum_similarity: float,
    *,
    other_positive: int | None = None,
    other_scores: Tensor | None = None,
) -> list[int]:
    distance = (centers - centers[positive]).square().sum(-1).sqrt()
    valid = (distance > exclusion) & (scores <= maximum_similarity)
    if other_positive is not None:
        valid &= (centers - centers[other_positive]).square().sum(-1).sqrt() > exclusion
    if other_scores is not None:
        valid &= other_scores <= maximum_similarity
    valid[positive] = False
    candidates = torch.where(valid)[0]
    if not candidates.numel():
        return []
    order = scores.index_select(0, candidates).argsort(descending=True)
    return candidates.index_select(0, order[:count]).tolist()


def _packed_negative_cells(
    scores: Tensor,
    positive: int,
    coordinates: Tensor,
    packed: Tensor,
    cell_count: int,
    count: int,
    exclusion: int,
    maximum_similarity: float,
) -> list[int]:
    """A compressed cell is negative only when every raw member is unambiguous."""
    max_similarity = scores.new_full((cell_count,), -torch.inf)
    max_similarity.scatter_reduce_(0, packed, scores, reduce="amax", include_self=True)
    raw_distance = (coordinates - coordinates[positive]).square().sum(-1).sqrt()
    min_distance = raw_distance.new_full((cell_count,), torch.inf)
    min_distance.scatter_reduce_(0, packed, raw_distance, reduce="amin", include_self=True)
    positive_cell = int(packed[positive])
    valid = (max_similarity <= maximum_similarity) & (min_distance > exclusion)
    valid[positive_cell] = False
    cells = torch.where(valid)[0]
    if not cells.numel():
        return []
    return cells.index_select(0, max_similarity.index_select(0, cells).argsort(descending=True)[:count]).tolist()


@torch.no_grad()
def build_matches(example: Any, cfg: dict[str, Any]) -> MatchLabels:
    """Build CPU MNN labels through raw observed points, then map them to packed cells."""
    settings = cfg.get("matching", cfg)
    validate_matching(settings)
    negatives = settings["negatives"]
    window, memory = example.window, example.window.memory
    if not settings["enabled"]:
        return MatchLabels.empty(negatives, reason="disabled")
    if memory is None or not memory.token_count:
        return MatchLabels.empty(negatives, reason="no_memory")
    if not window.active_ranges or memory.reference_map.keys() != window.active_ranges.keys():
        raise ValueError("Active and Memory reference maps disagree")
    active_count = window.active_count
    first = next(iter(window.active_ranges.values()))
    tokens_per_frame = first[1] - first[0]
    if any(b - a != tokens_per_frame for a, b in window.active_ranges.values()):
        raise ValueError("Matcher requires equal-size complete Active grids")
    h, w = example.gt.shape[-2:]
    if tokens_per_frame != h * w:
        raise ValueError("Clean GT and Active token grids do not match")
    positions = window.actual_positions.detach().float().cpu()
    generated = window.generation_mask[0, :active_count].detach().bool().cpu()
    grid_indices = torch.arange(first[0], first[1])
    grid_centers = positions[0, 1:].index_select(1, grid_indices).mean(-1).t().contiguous()
    grid_coordinates = _coordinate_units(grid_centers)
    box = tuple(example.info.get("bank_box", ()))
    if len(box) != 4:
        observed = ~generated[first[0] : first[1]].reshape(h, w)
        yy, xx = torch.where(observed)
        if not yy.numel():
            return MatchLabels.empty(negatives, reason="no_observed_box")
        box = (int(yy.min()), int(xx.min()), int(yy.max()) + 1, int(xx.max()) + 1)
    descriptor_cache: dict[int, Tensor] = {}
    observed_cache: dict[int, tuple[Tensor, Tensor]] = {}

    def descriptor(original_id: int) -> Tensor:
        if original_id not in descriptor_cache:
            values, indices = _descriptors(_gt_frame(example, original_id))
            if not torch.equal(indices, torch.arange(h * w)):
                raise AssertionError("Full descriptor grid changed order")
            descriptor_cache[original_id] = values
        return descriptor_cache[original_id]

    def observed_descriptor(original_id: int) -> tuple[Tensor, Tensor]:
        if original_id not in observed_cache:
            observed_cache[original_id] = _descriptors(_gt_frame(example, original_id), box)
        return observed_cache[original_id]

    by_range = {span: original for original, span in memory.frame_token_ranges.items()}
    distances = dict(zip(memory.frame_indices, getattr(memory, "distances", ()), strict=False))
    kernels = dict(zip(memory.frame_indices, getattr(memory, "kernel_sizes", ()), strict=False))
    memory_cache: dict[int, dict[str, Any]] = {}

    def memory_info(original_id: int, span: tuple[int, int]) -> dict[str, Any]:
        if original_id in memory_cache:
            return memory_cache[original_id]
        ma, mb = span
        raw_desc, raw_grid = observed_descriptor(original_id)
        raw_centers = grid_centers.index_select(0, raw_grid)
        bounds = positions[0, 1:, active_count + ma : active_count + mb]
        low, high = bounds[:, :, 0].t(), bounds[:, :, 1].t()
        belongs = ((raw_centers[:, None, :] >= low[None]) & (raw_centers[:, None, :] < high[None])).all(-1)
        if not belongs.any(1).all() or (belongs.sum(1) != 1).any():
            raise ValueError("Each raw observation point must map to exactly one packed Memory cell")
        info = {
            "raw_desc": raw_desc,
            "raw_grid": raw_grid,
            "raw_coordinates": grid_coordinates.index_select(0, raw_grid),
            "packed": belongs.long().argmax(1),
            "span": span,
            "distance": int(distances.get(original_id, 0)),
            "kernel": int(kernels.get(original_id, 0)),
        }
        memory_cache[original_id] = info
        return info

    birth = dict(zip(example.plan.ids, example.plan.birth, strict=True))
    sigma = dict(zip(example.plan.ids, example.plan.sigmas, strict=True))
    current_depth = int(example.plan.depth)
    rows: list[list[int]] = []
    relations: list[int] = []
    confidences: list[float] = []
    directions: list[int] = []
    metadata: list[dict[str, Any]] = []
    rejected = {
        "not_mutual": 0,
        "low_similarity": 0,
        "low_margin": 0,
        "no_negative": 0,
        "cycle": 0,
        "temporal": 0,
        "packed_collision": 0,
    }
    attempts: Counter[str] = Counter()
    am_attempts = 0
    aa_attempts = 0
    am_records: list[dict[str, Any]] = []
    temporal = settings["max_temporal_distance"]
    for active_id, (a, b) in window.active_ranges.items():
        query_local = _sample_queries(torch.where(generated[a:b])[0], settings["max_queries"])
        boundary = _boundary_mask(generated[a:b].reshape(h, w), settings["boundary_width"]).flatten()
        qdesc = descriptor(active_id).index_select(0, query_local)
        for span in memory.reference_map[active_id]:
            memory_id = by_range.get(span)
            if memory_id is None:
                raise ValueError("Reference map contains an unpacked Memory span")
            if temporal is not None and abs(memory_id - active_id) > temporal:
                rejected["temporal"] += len(query_local)
                continue
            info = memory_info(memory_id, span)
            raw_desc, raw_coordinates = info["raw_desc"], info["raw_coordinates"]
            scores = qdesc @ raw_desc.t()
            reverse = (descriptor(active_id) @ raw_desc.t()).argmax(0)
            am_attempts += len(query_local)
            attempts[f"am_attempts_distance_{info['distance']}"] += len(query_local)
            attempts[f"am_attempts_kernel_{info['kernel']}"] += len(query_local)
            for qi, query_grid in enumerate(query_local.tolist()):
                row = scores[qi]
                positive = int(row.argmax())
                best = float(row[positive])
                if int(reverse[positive]) != query_grid:
                    rejected["not_mutual"] += 1
                    continue
                if best < settings["min_similarity"]:
                    rejected["low_similarity"] += 1
                    continue
                separation = (raw_coordinates - raw_coordinates[positive]).square().sum(-1).sqrt()
                runner = row.masked_fill(separation <= settings["negative_exclusion_radius"], -torch.inf).max()
                margin = best - float(runner) if torch.isfinite(runner) else best + 1.0
                if margin < settings["min_margin"]:
                    rejected["low_margin"] += 1
                    continue
                positive_cell = int(info["packed"][positive])
                negative_cells = _packed_negative_cells(
                    row,
                    positive,
                    raw_coordinates,
                    info["packed"],
                    span[1] - span[0],
                    negatives,
                    settings["negative_exclusion_radius"],
                    settings["negative_similarity_max"],
                )
                if not negative_cells:
                    rejected["packed_collision"] += 1
                    continue
                negative_global = [active_count + span[0] + cell for cell in negative_cells]
                negative_global += [-1] * (negatives - len(negative_global))
                confidence = max(0.0, min(1.0, (best + margin) / 2))
                query_global = a + query_grid
                rows.append([query_global, active_count + span[0] + positive_cell, *negative_global])
                relations.append(AM)
                confidences.append(confidence)
                directions.append(OTHER_DIRECTION)
                record = {
                    "query_global": query_global,
                    "query_grid": query_grid,
                    "source_id": active_id,
                    "memory_id": memory_id,
                    "raw_positive": positive,
                    "memory_desc": raw_desc[positive],
                    "confidence": confidence,
                    "distance": info["distance"],
                    "kernel": info["kernel"],
                    "boundary": bool(boundary[query_grid]),
                }
                am_records.append(record)
                metadata.append({**record, "key_generated": False, "relation": AM})

    am_rejected = rejected.copy()
    for record in am_records:
        source_id = record["source_id"]
        qdesc = descriptor(source_id)[record["query_grid"]]
        memory_id = record["memory_id"]
        memory_info_row = memory_info(memory_id, memory.frame_token_ranges[memory_id])
        for target_id, (ta, _tb) in window.active_ranges.items():
            if target_id == source_id:
                continue
            aa_attempts += 1
            source_new = birth.get(source_id, current_depth) == current_depth
            target_new = birth.get(target_id, current_depth) == current_depth
            direction = (
                NEW_TO_EXISTING
                if source_new and not target_new
                else EXISTING_TO_NEW
                if not source_new and target_new
                else OTHER_DIRECTION
            )
            distance = abs(target_id - source_id)
            attempts[f"aa_attempts_distance_{distance}"] += 1
            attempts[f"aa_attempts_kernel_{record['kernel']}"] += 1
            if direction == EXISTING_TO_NEW:
                attempts["existing_to_new_attempts"] += 1
            elif direction == NEW_TO_EXISTING:
                attempts["new_to_existing_attempts"] += 1
            if temporal is not None and abs(target_id - source_id) > temporal:
                rejected["temporal"] += 1
                continue
            target_desc = descriptor(target_id)
            query_scores = target_desc @ qdesc
            memory_scores = target_desc @ record["memory_desc"]
            query_positive = int(query_scores.argmax())
            memory_positive = int(memory_scores.argmax())
            if int((descriptor(source_id) @ target_desc[query_positive]).argmax()) != record["query_grid"]:
                rejected["not_mutual"] += 1
                continue
            if int((memory_info_row["raw_desc"] @ target_desc[memory_positive]).argmax()) != record["raw_positive"]:
                rejected["not_mutual"] += 1
                continue
            cycle = float((grid_coordinates[query_positive] - grid_coordinates[memory_positive]).square().sum().sqrt())
            if cycle > settings["cycle_tolerance"]:
                rejected["cycle"] += 1
                continue
            best = min(float(query_scores[query_positive]), float(memory_scores[memory_positive]))
            if best < settings["min_similarity"]:
                rejected["low_similarity"] += 1
                continue
            query_separation = (grid_coordinates - grid_coordinates[query_positive]).square().sum(-1).sqrt()
            memory_separation = (grid_coordinates - grid_coordinates[memory_positive]).square().sum(-1).sqrt()
            q_runner = query_scores.masked_fill(
                query_separation <= settings["negative_exclusion_radius"], -torch.inf
            ).max()
            m_runner = memory_scores.masked_fill(
                memory_separation <= settings["negative_exclusion_radius"], -torch.inf
            ).max()
            q_margin = (
                float(query_scores[query_positive] - q_runner)
                if torch.isfinite(q_runner)
                else float(query_scores[query_positive]) + 1.0
            )
            m_margin = (
                float(memory_scores[memory_positive] - m_runner)
                if torch.isfinite(m_runner)
                else float(memory_scores[memory_positive]) + 1.0
            )
            margin = min(q_margin, m_margin)
            if margin < settings["min_margin"]:
                rejected["low_margin"] += 1
                continue
            neg = _negative_indices(
                query_scores,
                query_positive,
                grid_coordinates,
                negatives,
                settings["negative_exclusion_radius"],
                settings["negative_similarity_max"],
                other_positive=memory_positive,
                other_scores=memory_scores,
            )
            if not neg:
                rejected["no_negative"] += 1
                continue
            key_generated = bool(generated[ta + query_positive])
            confidence = min(record["confidence"], max(0.0, min(1.0, (best + margin) / 2)))
            if key_generated:
                confidence *= settings["generated_key_confidence"]
            negative_global = [ta + index for index in neg] + [-1] * (negatives - len(neg))
            rows.append([record["query_global"], ta + query_positive, *negative_global])
            relations.append(AA)
            confidences.append(confidence)
            directions.append(direction)
            metadata.append(
                {
                    **record,
                    "target_id": target_id,
                    "distance": distance,
                    "key_generated": key_generated,
                    "relation": AA,
                    "direction": direction,
                }
            )

    original_pair_count = len(rows)
    selected_indices = list(range(original_pair_count))
    if len(selected_indices) > settings["max_pairs"]:
        am_indices = [index for index in selected_indices if relations[index] == AM]
        aa_indices = [index for index in selected_indices if relations[index] == AA]
        half = settings["max_pairs"] // 2
        chosen = am_indices[:half] + aa_indices[: settings["max_pairs"] - min(half, len(am_indices))]
        if len(chosen) < settings["max_pairs"]:
            chosen += [index for index in selected_indices if index not in chosen][
                : settings["max_pairs"] - len(chosen)
            ]
        selected_indices = sorted(chosen)
    rows = [rows[index] for index in selected_indices]
    relations = [relations[index] for index in selected_indices]
    confidences = [confidences[index] for index in selected_indices]
    directions = [directions[index] for index in selected_indices]
    metadata = [metadata[index] for index in selected_indices]
    stats: dict[str, int | float] = {
        "selected": len(rows),
        "am": relations.count(AM),
        "aa": relations.count(AA),
        "am_attempts": am_attempts,
        "aa_attempts": aa_attempts,
        "am_coverage": relations.count(AM) / max(1, am_attempts),
        "aa_coverage": relations.count(AA) / max(1, aa_attempts),
        "boundary_am": sum(item["relation"] == AM and item["boundary"] for item in metadata),
        "interior_am": sum(item["relation"] == AM and not item["boundary"] for item in metadata),
        "aa_generated_key": sum(item["relation"] == AA and item["key_generated"] for item in metadata),
        "aa_observed_key": sum(item["relation"] == AA and not item["key_generated"] for item in metadata),
        "query_new": sum(birth.get(item["source_id"], current_depth) == current_depth for item in metadata),
        "query_existing": sum(birth.get(item["source_id"], current_depth) != current_depth for item in metadata),
        "existing_to_new": directions.count(EXISTING_TO_NEW),
        "new_to_existing": directions.count(NEW_TO_EXISTING),
        "other_direction": directions.count(OTHER_DIRECTION),
        "capped": original_pair_count - len(selected_indices),
        **attempts,
        **rejected,
        **{f"am_rejected_{key}": value for key, value in am_rejected.items()},
        **{f"aa_rejected_{key}": value - am_rejected[key] for key, value in rejected.items()},
    }
    for relation_name, code in (("am", AM), ("aa", AA)):
        for item in metadata:
            if item["relation"] != code:
                continue
            distance, kernel = item["distance"], item["kernel"]
            stats[f"{relation_name}_depth_{current_depth}"] = stats.get(f"{relation_name}_depth_{current_depth}", 0) + 1
            stats[f"{relation_name}_distance_{distance}"] = stats.get(f"{relation_name}_distance_{distance}", 0) + 1
            stats[f"{relation_name}_kernel_{kernel}"] = stats.get(f"{relation_name}_kernel_{kernel}", 0) + 1
            source_sigma = float(sigma[item["source_id"]])
            sigma_bin = min(3, int(source_sigma * 4))
            stats[f"{relation_name}_query_sigma_bin_{sigma_bin}"] = (
                stats.get(f"{relation_name}_query_sigma_bin_{sigma_bin}", 0) + 1
            )
            if code == AA:
                target_sigma = float(sigma[item["target_id"]])
                target_bin = min(3, int(target_sigma * 4))
                stats[f"aa_key_sigma_bin_{target_bin}"] = stats.get(f"aa_key_sigma_bin_{target_bin}", 0) + 1
    if not rows:
        empty = MatchLabels.empty(negatives, reason="no_valid_pairs")
        return MatchLabels(empty.pairs, empty.relation, empty.confidence, empty.directions, stats)
    confidence = torch.tensor(confidences, dtype=torch.float32).detach()
    stats["mean_confidence"] = float(confidence.mean())
    return MatchLabels(
        torch.tensor(rows, dtype=torch.long),
        torch.tensor(relations, dtype=torch.long),
        confidence,
        torch.tensor(directions, dtype=torch.long),
        stats,
    )
