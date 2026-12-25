"""Values from the record of a file in a file list, as pipeline conditions
read them: RecordColumnCondition and the {column} placeholders of LLM
questions.

A result that read a record must not be cached under the file path alone:
the same file can come out differently in another list or without one.
track_record_use() lets a caller (prevalidation) find out whether an
evaluation read one.
"""

from __future__ import annotations

import math
import re
import threading
from contextlib import contextmanager
from typing import Iterator, List, Mapping, Optional, Tuple

from Weidr.compare.classifier_pipeline_conditions import (
    RECORD_NUMBER_OPERATORS,
    RECORD_PRESENCE_OPERATORS,
    RecordColumnCondition,
)


class RecordUseTracker:
    """Set when an evaluation on this thread, while the tracker is active,
    read (or looked for) a list record."""

    def __init__(self) -> None:
        self.used = False


_local = threading.local()


@contextmanager
def track_record_use() -> Iterator[RecordUseTracker]:
    trackers: List[RecordUseTracker] = getattr(_local, "trackers", None)
    if trackers is None:
        trackers = _local.trackers = []
    tracker = RecordUseTracker()
    trackers.append(tracker)
    try:
        yield tracker
    finally:
        trackers.remove(tracker)


def note_record_use() -> None:
    for tracker in getattr(_local, "trackers", ()):
        tracker.used = True


def parse_number(text) -> Optional[float]:
    """*text* as a number, with a dot or a comma as the decimal separator;
    None when it isn't one."""
    value = str(text if text is not None else "").strip().replace(" ", "")
    if not value:
        return None
    if "," in value and "." not in value:
        value = value.replace(",", ".")
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


# What evaluate_record_column returns besides a match: the record had no such
# column (or there was no record), or the cell was not a number.
MISSING = "missing"
NOT_A_NUMBER = "not_a_number"


def evaluate_record_column(
    condition: RecordColumnCondition, record: Optional[Mapping[str, str]],
) -> Tuple[Optional[bool], object, Optional[str]]:
    """``(matched, score, problem)``. *matched* is None when *problem* is
    MISSING (the caller applies when_missing). The score is the number read
    for number operators, else the trimmed cell text."""
    if record is None or condition.column not in record:
        return None, None, MISSING
    cell = str(record.get(condition.column) or "").strip()
    operator = condition.operator
    if operator in RECORD_PRESENCE_OPERATORS:
        return (cell == "") == (operator == "empty"), cell, None
    if operator in RECORD_NUMBER_OPERATORS:
        number = parse_number(cell)
        limit = parse_number(condition.value)
        if number is None or limit is None:
            return False, cell, NOT_A_NUMBER
        matched = {
            "less": number < limit,
            "less_equal": number <= limit,
            "greater": number > limit,
            "greater_equal": number >= limit,
        }[operator]
        return matched, number, None

    def fold(text: str) -> str:
        return text if condition.case_sensitive else text.casefold()

    if operator == "one_of":
        options = {fold(str(v).strip()) for v in condition.value}
        return fold(cell) in options, cell, None
    value = str(condition.value).strip()
    if operator == "equals":
        return fold(cell) == fold(value), cell, None
    if operator == "not_equals":
        return fold(cell) != fold(value), cell, None
    if operator == "contains":
        return fold(value) in fold(cell), cell, None
    if operator == "matches":
        flags = 0 if condition.case_sensitive else re.IGNORECASE
        return re.search(str(condition.value), cell, flags) is not None, cell, None
    raise ValueError(f"Unknown column operator: {operator}")
