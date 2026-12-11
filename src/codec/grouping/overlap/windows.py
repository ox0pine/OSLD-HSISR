from __future__ import annotations

from typing import Any

from src.codec.grouping.metadata.group import GroupLevelMetadata, SpectralGroup

DEFAULT_GROUP_CONFIGS: dict[str, dict[str, Any]] = {
    "houston2018": {
        "bands": 50,
        "fine": {"width": 10, "overlap": 2},
    },
    "pavia_centre": {
        "bands": 102,
        "fine": {"width": 16, "overlap": 4},
    },
    "chikusei": {
        "bands": 128,
        "fine": {"width": 16, "overlap": 4},
    },
}


def normalize_dataset_name(name: str) -> str:
    return name.strip().lower().replace("-", "_")


def build_overlapping_groups(
    num_bands: int,
    width: int | str,
    overlap: int = 0,
    global_token: bool = False,
) -> list[SpectralGroup]:
    if num_bands <= 0:
        raise ValueError("num_bands must be positive")
    if width == "full":
        groups = [SpectralGroup(index=0, start=0, end=num_bands, is_global=global_token)]
        return groups
    width = int(width)
    overlap = int(overlap)
    if width <= 0:
        raise ValueError("group width must be positive")
    if overlap < 0 or overlap >= width:
        raise ValueError("overlap must satisfy 0 <= overlap < width")
    stride = width - overlap
    starts: list[int] = []
    start = 0
    while start < num_bands:
        starts.append(start)
        if start + width >= num_bands:
            break
        start += stride
    last_start = max(0, num_bands - width)
    if starts[-1] != last_start and starts[-1] + width < num_bands:
        starts.append(last_start)
    groups = [SpectralGroup(index=i, start=s, end=min(s + width, num_bands)) for i, s in enumerate(dict.fromkeys(starts))]
    if global_token and not (len(groups) == 1 and groups[0].start == 0 and groups[0].end == num_bands):
        groups.append(SpectralGroup(index=len(groups), start=0, end=num_bands, is_global=True))
    return groups


def build_level_metadata(
    level: int,
    name: str,
    bands: int,
    cfg: dict[str, Any],
) -> GroupLevelMetadata:
    width = cfg.get("width", "full")
    overlap = int(cfg.get("overlap", 0))
    groups = tuple(build_overlapping_groups(bands, width, overlap, bool(cfg.get("global_token", False))))
    return GroupLevelMetadata(level=level, name=name, bands=bands, groups=groups, width=width, overlap=overlap)  # type: ignore[arg-type]
