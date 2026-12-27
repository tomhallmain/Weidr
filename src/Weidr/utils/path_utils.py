"""Directory comparison helpers for directory groupings (e.g. a directory
profile's directory list), and PathRename for paths stored across the app.

Overlap means one directory equals or contains the other: batch scans are
recursive, so a run on a parent also covers every subdirectory.
"""

import os
from typing import Any, Dict, Iterable, List, Optional, Tuple


def canonical_path(path: str) -> str:
    """Absolute, normalized, case-folded (on Windows) form of *path*.

    Symlinks are not resolved: resolving can block on unreachable network
    drives, so two aliases of one directory compare as different.
    """
    return os.path.normcase(os.path.normpath(os.path.abspath(os.path.expanduser(path))))


def is_rooted_path(path: str) -> bool:
    """True when *path* does not depend on the working directory: absolute,
    or on Windows starting at a drive or a root separator. os.path.isabs
    alone is False for "/x" on Windows from Python 3.13."""
    return (os.path.isabs(path) or path.startswith(("/", "\\"))
            or bool(os.path.splitdrive(path)[0]))


class PathRename:
    """One renamed file, applied to paths stored elsewhere.

    Stored paths are compared canonically, but a match keeps its own spelling
    of the directory and only gets the new file name: the app also compares
    stored paths as plain strings with the ones a directory scan returns.
    """

    def __init__(self, old_path: str, new_path: str) -> None:
        self.old_path = old_path
        self.new_path = new_path
        self._key = canonical_path(old_path)
        # Cheap test before canonicalizing, for lists of many thousand paths.
        self._ending = os.path.basename(old_path).lower()

    def matches(self, path: Any) -> bool:
        return (
            isinstance(path, str)
            and path.lower().endswith(self._ending)
            and canonical_path(path) == self._key
        )

    def with_new_name(self, path: str) -> str:
        """*path* with its file name replaced by the new one."""
        return path[:len(path) - len(os.path.basename(path))] + os.path.basename(self.new_path)

    def apply(self, path: Optional[str]) -> Optional[str]:
        return self.with_new_name(path) if self.matches(path) else path

    def in_list(self, paths: List[str]) -> bool:
        """Rename the entry in place, at its position. Whether there was one."""
        found = False
        for i, path in enumerate(paths):
            if self.matches(path):
                paths[i] = self.with_new_name(path)
                found = True
        return found

    def in_dict(self, mapping: Dict[Any, Any]) -> bool:
        """Rename the key in place, keeping its position and value. An entry
        left under the new name by an earlier file is replaced."""
        old_key = next((key for key in mapping if self.matches(key)), None)
        if old_key is None:
            return False
        new_key = self.with_new_name(old_key)
        items = [
            (new_key if key == old_key else key, value)
            for key, value in mapping.items()
            if key == old_key or key != new_key
        ]
        mapping.clear()
        mapping.update(items)
        return True


def contains_path(directory: str, path: str) -> bool:
    """True if *path* is *directory* or lies somewhere below it."""
    container = canonical_path(directory)
    try:
        return os.path.commonpath([container, canonical_path(path)]) == container
    except ValueError:
        # Different drives, or a mix of absolute and relative paths.
        return False


def paths_overlap(a: str, b: str) -> bool:
    """True if *a* and *b* are the same directory or one contains the other."""
    return contains_path(a, b) or contains_path(b, a)


def overlapping_pairs(dirs_a: Iterable[str], dirs_b: Iterable[str]) -> List[Tuple[str, str]]:
    """Every ``(a, b)`` pair, as given, where the two directories overlap."""
    dirs_b = list(dirs_b)
    return [(a, b) for a in dirs_a for b in dirs_b if paths_overlap(a, b)]


def groupings_overlap(dirs_a: Iterable[str], dirs_b: Iterable[str]) -> bool:
    dirs_b = list(dirs_b)
    return any(paths_overlap(a, b) for a in dirs_a for b in dirs_b)


def same_directory_set(dirs_a: Iterable[str], dirs_b: Iterable[str]) -> bool:
    return {canonical_path(d) for d in dirs_a} == {canonical_path(d) for d in dirs_b}
