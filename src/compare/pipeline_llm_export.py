"""
Export of the files whose LLM question a pipeline run could not read -- the
model declined, or the reply was neither yes nor no -- from the run's dump,
as a CSV that loads as a file list (path is the first column), e.g. to run
those files again with another model or question.

The rows come from the decision records' ``llm`` entries, so a run of a
pipeline without record_node_verdicts has nothing to export.
"""

from __future__ import annotations

import csv
import json
from typing import Iterable, List, Optional

LLM_EXPORT_COLUMNS = ("path", "node", "kind", "model", "reply", "attempts")
EXPORTED_KINDS = ("refusal", "unclear")


class LLMExportUnavailable(Exception):
    """The run's dump cannot be read or holds no decision records."""


def load_run_dump(dump_path: Optional[str]) -> dict:
    if not dump_path:
        raise LLMExportUnavailable("no run data")
    try:
        with open(dump_path, "r", encoding="utf-8") as f:
            dump = json.load(f)
    except (OSError, ValueError) as e:
        raise LLMExportUnavailable(str(e)) from e
    if not isinstance(dump, dict):
        raise LLMExportUnavailable("not a run dump")
    return dump


def records_verdicts(dump: dict) -> bool:
    """Whether the run's pipeline recorded decision records."""
    pipeline = dump.get("pipeline")
    return bool(dump.get("decisions")) or (isinstance(pipeline, dict) and bool(pipeline.get("record_node_verdicts")))


def llm_export_rows(dump: dict, kinds: Iterable[str] = EXPORTED_KINDS) -> List[dict]:
    """One row per file and LLM question node whose final reply is one of
    *kinds*, in the order the files were evaluated."""
    wanted = set(kinds)
    rows: List[dict] = []
    for decision in dump.get("decisions") or ():
        if not isinstance(decision, dict):
            continue
        for answer in decision.get("llm") or ():
            if not isinstance(answer, dict) or answer.get("kind") not in wanted:
                continue
            rows.append({
                "path": decision.get("path", ""),
                "node": answer.get("node", ""),
                "kind": answer.get("kind", ""),
                "model": answer.get("model", ""),
                "reply": answer.get("reply", ""),
                "attempts": answer.get("attempts", 1),
            })
    return rows


def write_llm_export(rows: List[dict], out_path: str) -> int:
    """Write *rows* to *out_path* as UTF-8 CSV; returns the row count."""
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LLM_EXPORT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({c: row.get(c, "") for c in LLM_EXPORT_COLUMNS})
    return len(rows)


def export_unreadable_llm_answers(dump_path: Optional[str], out_path: str) -> int:
    """Export the refused and unclear LLM answers of the run whose dump is
    *dump_path*. Raises LLMExportUnavailable when the dump cannot be read or
    the run recorded no decisions."""
    dump = load_run_dump(dump_path)
    if not records_verdicts(dump):
        raise LLMExportUnavailable("no decision records")
    return write_llm_export(llm_export_rows(dump), out_path)
