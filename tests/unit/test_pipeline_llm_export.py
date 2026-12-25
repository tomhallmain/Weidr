"""Tests for compare/pipeline_llm_export.py: the refused and unclear LLM
answers of a run's dump, written as a CSV that loads as a file list."""

import json

import pytest

from Weidr.compare.pipeline_llm_export import (
    LLM_EXPORT_COLUMNS,
    LLMExportUnavailable,
    export_unreadable_llm_answers,
    llm_export_rows,
)
from Weidr.files.file_list_source import default_path_column, read_table


def _dump(tmp_path, decisions, record=True):
    path = tmp_path / "pipeline_run.json"
    path.write_text(json.dumps({
        "pipeline": {"name": "p", "record_node_verdicts": record},
        "decisions": decisions,
    }), encoding="utf-8")
    return str(path)


def _decision(path, *answers):
    return {"path": path, "action": None, "node_verdicts": {},
            "llm": [dict(node=n, kind=k, model="m", reply=r, cached=False, attempts=a)
                    for n, k, r, a in answers]}


def test_rows_keep_only_refused_and_unclear_answers():
    dump = {"decisions": [
        _decision("/a.png", ("n1", "yes", "Yes", 1), ("n2", "refusal", "I can't", 2)),
        _decision("/b.png", ("n1", "unclear", "maybe", 1)),
        {"path": "/c.png", "node_verdicts": {}},
    ]}
    rows = llm_export_rows(dump)
    assert [(r["path"], r["node"], r["kind"], r["attempts"]) for r in rows] == [
        ("/a.png", "n2", "refusal", 2), ("/b.png", "n1", "unclear", 1)]


def test_csv_loads_as_a_file_list_with_path_first(tmp_path):
    media = tmp_path / "a.png"
    media.write_bytes(b"x")
    dump = _dump(tmp_path, [_decision(str(media), ("n1", "refusal", "No, I won't, sorry", 1))])
    out = tmp_path / "out.csv"
    assert export_unreadable_llm_answers(dump, str(out)) == 1
    table = read_table(str(out))
    assert tuple(table.columns) == LLM_EXPORT_COLUMNS
    assert table.rows[0]["reply"] == "No, I won't, sorry"
    assert default_path_column(table, str(tmp_path)) == "path"


@pytest.mark.parametrize("dump_path", [None, "missing.json"])
def test_missing_dump_is_unavailable(tmp_path, dump_path):
    with pytest.raises(LLMExportUnavailable):
        export_unreadable_llm_answers(dump_path and str(tmp_path / dump_path), str(tmp_path / "o.csv"))


def test_run_without_decision_records_is_unavailable(tmp_path):
    with pytest.raises(LLMExportUnavailable):
        export_unreadable_llm_answers(_dump(tmp_path, [], record=False), str(tmp_path / "o.csv"))
