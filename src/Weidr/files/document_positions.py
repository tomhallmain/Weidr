"""
Last viewed page of paged documents (PDF/ePub), kept across restarts.

Stored in app_info_cache as ``[path, page_index]`` pairs, most recently turned
first. A document on its first page has no entry, since that is where an
unknown document opens.
"""

from __future__ import annotations

from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.path_utils import canonical_path

POSITIONS_KEY = "document_page_positions"
MAX_POSITIONS = 500


def _entries() -> list[list]:
    """The stored pairs, without any that are malformed."""
    stored = app_info_cache.get_meta(POSITIONS_KEY, default_val=[])
    if not isinstance(stored, list):
        return []
    return [
        [entry[0], entry[1]] for entry in stored
        if isinstance(entry, (list, tuple)) and len(entry) == 2
        and isinstance(entry[0], str) and type(entry[1]) is int and entry[1] > 0
    ]


def get_page(path: str) -> int:
    """0-based page *path* was last left on, 0 if none is stored. The document
    can have fewer pages by now; the caller clamps."""
    key = canonical_path(path)
    return next((page for stored_path, page in _entries() if stored_path == key), 0)


def set_page(path: str, page_index: int) -> None:
    """Store the 0-based *page_index* for *path*, dropping the oldest entries
    past MAX_POSITIONS."""
    key = canonical_path(path)
    entries = _entries()
    updated = [entry for entry in entries if entry[0] != key]
    if page_index > 0:
        updated.insert(0, [key, page_index])
    updated = updated[:MAX_POSITIONS]
    if updated != entries:
        app_info_cache.set_meta(POSITIONS_KEY, updated)


def move_page(old_path: str, new_path: str) -> None:
    """Take the stored page of a renamed document over to its new path."""
    if canonical_path(old_path) == canonical_path(new_path):
        return
    page = get_page(old_path)
    set_page(old_path, 0)
    set_page(new_path, page)
