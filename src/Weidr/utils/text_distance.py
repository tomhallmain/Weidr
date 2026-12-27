"""Searching for a text that may be misspelled, e.g. by text recognition."""

from __future__ import annotations


def closest_substring_distance(pattern: str, text: str) -> int:
    """The smallest edit distance (inserted, deleted or replaced characters)
    between *pattern* and any part of *text*; 0 when *text* contains it, at
    most len(pattern)."""
    if pattern in text:
        return 0
    # Edit distance with a first row of zeros, so a match can start anywhere;
    # the minimum of the last row lets it end anywhere.
    previous = [0] * (len(text) + 1)
    for i, p in enumerate(pattern, start=1):
        current = [i]
        for j, t in enumerate(text):
            current.append(min(previous[j + 1] + 1, current[j] + 1, previous[j] + (p != t)))
        previous = current
    return min(previous)
