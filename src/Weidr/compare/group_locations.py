"""
Locations of compare group members under the compare's base directory, used to
narrow group results to groups whose files sit in more than one location.

A file's location is a range of its directory levels under the base directory,
counted from 1 (the base directory's immediate subfolders). For
<base>/A/B/C/f.jpg: levels 1-1 give "A", 2-2 "B", 1-2 "A/B", 1-all "A/B/C".
A file shallower than the range gets a shorter key, down to the empty key.
A file outside the base directory has its folder as its location, whatever
the levels: so in a file-list compare, whose base directory is a cache
directory, each folder is a location. Keys compare case-insensitively
wherever the OS does (os.path.normcase).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Tuple

from Weidr.utils.translations import _


LOCATION_FILTER_CACHE_KEY = "group_location_filter"


@dataclass(frozen=True)
class LocationFilter:
    """Whether group results are narrowed to spanning groups, and the level
    range that defines a location. end_level None means the deepest level."""
    enabled: bool = False
    start_level: int = 1
    end_level: Optional[int] = 1

    def __post_init__(self):
        if self.start_level < 1:
            raise ValueError(f"start_level must be at least 1, got {self.start_level}")
        if self.end_level is not None and self.end_level < self.start_level:
            raise ValueError(
                f"end_level {self.end_level} is below start_level {self.start_level}")

    def to_dict(self) -> dict:
        return {"enabled": self.enabled, "start_level": self.start_level,
                "end_level": self.end_level}

    @staticmethod
    def from_dict(data) -> "LocationFilter":
        """Build from a stored dict; anything unreadable gives the default."""
        if not isinstance(data, dict):
            return LocationFilter()
        try:
            end_level = data.get("end_level", 1)
            return LocationFilter(
                enabled=bool(data.get("enabled", False)),
                start_level=int(data.get("start_level", 1)),
                end_level=None if end_level is None else int(end_level),
            )
        except (TypeError, ValueError):
            return LocationFilter()

    def describe_levels(self) -> str:
        if self.end_level is None:
            return _("levels {0}–all").format(self.start_level)
        return _("levels {0}–{1}").format(self.start_level, self.end_level)


def _folder_parts(path: str, base_dir: str) -> Optional[Tuple[str, ...]]:
    """The file's folder as path parts relative to base_dir; None for a file
    outside base_dir (or on another drive)."""
    folder = os.path.dirname(os.path.abspath(path))
    base = os.path.abspath(base_dir)
    try:
        rel = os.path.relpath(folder, base)
    except ValueError:
        return None
    if rel == os.curdir:
        return ()
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return None
    return tuple(part for part in rel.split(os.sep) if part and part != os.curdir)


def location_of(path: str, base_dir: str, location_filter: LocationFilter) -> str:
    """Display form of the file's location: the selected levels joined by
    '/', or the absolute folder of a file outside base_dir."""
    parts = _folder_parts(path, base_dir)
    if parts is None:
        return os.path.normpath(os.path.dirname(os.path.abspath(path)))
    start = location_filter.start_level - 1
    end = location_filter.end_level
    return "/".join(parts[start:end])


def location_key(path: str, base_dir: str, location_filter: LocationFilter) -> str:
    """Comparison form of location_of (case-folded where the OS ignores case)."""
    return os.path.normcase(location_of(path, base_dir, location_filter))


def location_label(location: str, location_filter: LocationFilter) -> str:
    """Display text for a location; names the empty location."""
    if location:
        return location
    if location_filter.start_level == 1:
        return _("(base)")
    return _("(no level {0} folder)").format(location_filter.start_level)


def location_counts(paths: Iterable[str], base_dir: str,
                    location_filter: LocationFilter) -> List[Tuple[str, int]]:
    """(location, file count) pairs, most files first, then by name. Paths
    whose keys differ only by case on a case-insensitive OS share one entry,
    shown as first seen."""
    counts: Dict[str, int] = {}
    shown: Dict[str, str] = {}
    for path in paths:
        location = location_of(path, base_dir, location_filter)
        key = os.path.normcase(location)
        shown.setdefault(key, location)
        counts[key] = counts.get(key, 0) + 1
    return sorted(((shown[k], n) for k, n in counts.items()),
                  key=lambda item: (-item[1], item[0].casefold()))


def spans_locations(paths: Iterable[str], base_dir: str,
                    location_filter: LocationFilter) -> bool:
    """True when the paths sit in two or more distinct locations."""
    keys = set()
    for path in paths:
        keys.add(location_key(path, base_dir, location_filter))
        if len(keys) > 1:
            return True
    return False


def format_location_counts(counts: List[Tuple[str, int]],
                           location_filter: LocationFilter) -> str:
    """e.g. "A ×2 · D ×1"."""
    return " · ".join(f"{location_label(location, location_filter)} ×{n}"
                      for location, n in counts)


@dataclass(frozen=True)
class LocationPreview:
    """What a level range finds across a set of groups, before applying it."""
    locations: List[Tuple[str, int]]
    spanning_groups: int
    total_groups: int


def preview_locations(groups: Iterable[Iterable[str]], base_dir: str,
                      location_filter: LocationFilter) -> LocationPreview:
    """Locations of every file in the groups (with counts), and how many of
    the groups span two or more of them."""
    groups = [list(group) for group in groups]
    return LocationPreview(
        locations=location_counts((f for group in groups for f in group),
                                  base_dir, location_filter),
        spanning_groups=sum(1 for group in groups
                            if spans_locations(group, base_dir, location_filter)),
        total_groups=len(groups),
    )


def load_location_filter(base_dir: Optional[str]) -> LocationFilter:
    if not base_dir:
        return LocationFilter()
    from Weidr.utils.app_info_cache import app_info_cache
    return LocationFilter.from_dict(
        app_info_cache.get(base_dir, LOCATION_FILTER_CACHE_KEY, default_val=None))


def save_location_filter(base_dir: Optional[str], location_filter: LocationFilter) -> None:
    if not base_dir:
        return
    from Weidr.utils.app_info_cache import app_info_cache
    app_info_cache.set(base_dir, LOCATION_FILTER_CACHE_KEY, location_filter.to_dict())
