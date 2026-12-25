"""Tests for compare/pipeline_file_list_run.py and the file list parts of
the run history and run service."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from Weidr.compare import pipeline_run_service as svc
from Weidr.compare.pipeline_file_list_run import FileListSnapshot, fingerprint_of, resume_problem
from Weidr.compare.pipeline_run_control import RunCheckpoint
from Weidr.compare.pipeline_run_history import (
    SOURCE_FILE_LIST,
    PipelineRunRecord,
    RunSource,
    RunStatus,
    pipeline_run_history,
)
from Weidr.compare.pipeline_run_report import PipelineRunStats
from Weidr.files.file_list_source import FileList, path_key


class _Pipeline:
    name = "Sorter"
    nodes = 1

    def to_dict(self):
        return {"name": self.name, "nodes": self.nodes}


def _snapshot(paths=("/d/a.png", "/d/b.png", "/e/c.png"), **kw):
    kw.setdefault("list_path", "/lists/l.csv")
    return FileListSnapshot(paths=tuple(paths), **kw)


# -- Snapshot ------------------------------------------------------------------

def test_fingerprint_ignores_order_and_spelling():
    assert fingerprint_of(["/d/a.png", "/d/b.png"]) == fingerprint_of(["/d/./b.png", "/d/a.png"])
    assert fingerprint_of(["/d/a.png"]) != fingerprint_of(["/d/b.png"])


def test_snapshot_of_a_file_list_keeps_listed_origins():
    file_list = FileList(list_path="/lists/l.csv", path_column="file", paths=["/d/a.png", "/new/b.png"],
                         missing=["/d/gone.png"], moved_from={path_key("/new/b.png"): "/d/b.png"},
                         filter_column="label", filter_value="cat")
    snapshot = FileListSnapshot.of(file_list, paths=["/new/b.png", "/d/a.png"])
    assert snapshot.paths == ("/new/b.png", "/d/a.png")
    assert snapshot.origins == ("/d/b.png", "/d/a.png")
    assert snapshot.missing_at_start == 1
    source = snapshot.run_source()
    assert (source.kind, source.path_column, source.filter_value, source.file_count) == (
        SOURCE_FILE_LIST, "file", "cat", 2)
    assert source.fingerprint == fingerprint_of(["/d/a.png", "/d/b.png"])


def test_parent_directories_in_first_seen_order():
    import os
    assert _snapshot().parent_directories() == [os.path.abspath("/d"), os.path.abspath("/e")]


# -- Resume rules ----------------------------------------------------------------

def test_same_files_resume():
    assert resume_problem(_snapshot().run_source(), _snapshot(paths=("/e/c.png", "/d/a.png", "/d/b.png")), []) is None


def test_only_processed_files_gone_resume():
    recorded = _snapshot().run_source()
    assert resume_problem(recorded, _snapshot(paths=("/e/c.png",)), ["/d/a.png", "/d/b.png"]) is None


def test_new_or_unprocessed_lost_files_refuse():
    recorded = _snapshot().run_source()
    assert resume_problem(recorded, _snapshot(paths=(*_snapshot().paths, "/d/new.png")), []) is not None
    assert resume_problem(recorded, _snapshot(paths=("/e/c.png",)), ["/d/a.png"]) is not None


def test_another_filter_refuses():
    recorded = _snapshot().run_source()
    assert resume_problem(recorded, _snapshot(filter_column="label", filter_value="dog"), []) is not None


# -- History ---------------------------------------------------------------------

def test_record_round_trips_its_source_and_old_records_are_directory_runs():
    record = PipelineRunRecord.new("P", ["/d"], profile_name=None, source="gui",
                                   owner=pipeline_run_history.owner, run_source=_snapshot().run_source())
    again = PipelineRunRecord.from_json(record.to_json())
    assert again.is_file_list_run and again.run_source == record.run_source
    data = record.to_json()
    del data["run_source"]
    assert not PipelineRunRecord.from_json(data).is_file_list_run
    assert record.to_public_dict()["file_list"]["file_count"] == 3


def test_latest_resumable_matches_the_list_not_its_folders():
    record = PipelineRunRecord.new("P", ["/d", "/e"], profile_name=None, source="gui",
                                   owner=pipeline_run_history.owner, run_source=_snapshot().run_source())
    pipeline_run_history.add_run(record)
    pipeline_run_history.write_checkpoint(record.run_id, RunCheckpoint())
    pipeline_run_history.finish_run(record.run_id, RunStatus.CANCELLED, counters=RunCheckpoint())
    assert pipeline_run_history.latest_resumable("P", run_source=_snapshot().run_source()).run_id == record.run_id
    assert pipeline_run_history.latest_resumable("P", run_source=_snapshot(list_path="/other.csv").run_source()) is None
    assert pipeline_run_history.latest_resumable("P", ["/d", "/e"]) is None


# -- Service ---------------------------------------------------------------------

@pytest.fixture
def fake_list_batch(monkeypatch):
    calls = []

    def run(pipeline, snapshot, **kwargs):
        calls.append((snapshot, kwargs))
        stats = PipelineRunStats(pipeline_name=pipeline.name, files_evaluated=3)
        return SimpleNamespace(stats=stats, summary="s", cancelled=kwargs.get("cancel", False),
                               dump_path=None)

    monkeypatch.setattr(svc.pipeline_batch, "run_pipeline_over_file_list", run)
    monkeypatch.setattr(svc.pipeline_batch, "run_pipeline_over_directories",
                        lambda *a, **k: pytest.fail("directory batch called"))
    return calls


def test_begin_file_list_run_records_the_source_and_folders(fake_list_batch):
    import os
    active = svc.begin_file_list_run(_Pipeline(), _snapshot(), source="gui", sort_by_pipeline=True)
    record = pipeline_run_history.get(active.run_id)
    assert record.is_file_list_run and record.profile_name is None
    assert record.directories == [os.path.abspath("/d"), os.path.abspath("/e")]
    svc.execute_run(active)
    snapshot, kwargs = fake_list_batch[0]
    assert snapshot.list_path == "/lists/l.csv" and kwargs["sort_by_pipeline"] is True


def test_list_run_overlapping_a_running_directory_run_is_refused():
    svc.begin_run(_Pipeline(), ["/d"], profile_name=None, source="gui")
    with pytest.raises(svc.RunRefused):
        svc.begin_file_list_run(_Pipeline(), _snapshot(), source="gui")


def test_resume_a_list_run_needs_the_same_files(fake_list_batch):
    active = svc.begin_file_list_run(_Pipeline(), _snapshot(), source="gui")
    pipeline_run_history.write_checkpoint(active.run_id, RunCheckpoint(processed_files=["/d/a.png"]))
    pipeline_run_history.finish_run(active.run_id, RunStatus.CANCELLED,
                                    counters=RunCheckpoint(processed_files=["/d/a.png"]))
    svc.reset()
    with pytest.raises(svc.RunRefused):
        svc.begin_file_list_run(_Pipeline(), _snapshot(paths=("/e/c.png",)), source="gui",
                                resume_from=active.run_id)
    with pytest.raises(svc.RunRefused):
        svc.begin_run(_Pipeline(), ["/d", "/e"], profile_name=None, source="gui", resume_from=active.run_id)
    resumed = svc.begin_file_list_run(_Pipeline(), _snapshot(paths=("/d/b.png", "/e/c.png")), source="gui",
                                      resume_from=active.run_id)
    assert resumed.control.resumed_from == active.run_id
