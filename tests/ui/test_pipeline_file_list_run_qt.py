"""Running a pipeline over a file list from the Pipelines tab: confirmation,
resume offer, the run's registration, following moves in the open list, and
resuming a list run from the history."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import Weidr.ui.compare.classifier_pipelines_tab_qt as _mod
from Weidr.compare.classifier_pipeline import ClassifierPipeline, ClassifierPipelines, NodeOutcome, OutcomeType, PipelineNode
from Weidr.compare.classifier_pipeline_conditions import EmbeddingCondition
from Weidr.compare.pipeline_file_list_run import FileListSnapshot
from Weidr.compare.pipeline_run_control import RunCheckpoint
from Weidr.compare.pipeline_run_history import PipelineRunRecord, RunStatus, pipeline_run_history
from Weidr.files.file_list_source import FileList
from Weidr.ui.compare.classifier_pipelines_tab_qt import ClassifierPipelinesTab
from Weidr.utils.constants import ImageGenerationType

LIST = FileList(list_path="/lists/l.csv", path_column="file", paths=["/d/b.png", "/d/a.png"])


class _Actions:
    def __init__(self, file_list=None, paths=()):
        self._open = (file_list, list(paths))
        self.followed = []

    def get_open_file_list(self):
        return self._open

    def follow_file_list_moves(self, list_path, moves):
        self.followed.append((list_path, moves))

    def title_notify(self, *a, **kw):
        pass

    hide_media = request_media_blur = title_notify


def _pipeline(name="ListPipe"):
    p = ClassifierPipeline(name=name, is_active=True)
    p.nodes = [PipelineNode(name="n1", condition=EmbeddingCondition(positives=["cat"], negatives=[], threshold=0.3),
                            on_match=NodeOutcome(OutcomeType.ACCEPT),
                            on_no_match=NodeOutcome(OutcomeType.REJECT))]
    p.generation_type = ImageGenerationType.IMG2IMG
    return p


@pytest.fixture
def alerts(monkeypatch):
    calls = []

    def fake(_parent, _title, msg, kind="info", **kw):
        calls.append({"msg": msg, "kind": kind, **kw})
        return True

    monkeypatch.setattr(_mod, "qt_alert", fake)
    return calls


@pytest.fixture
def started(monkeypatch):
    runs = []
    monkeypatch.setattr(ClassifierPipelinesTab, "start_batch_run",
                        staticmethod(lambda *a, **kw: runs.append((a, kw))))
    return runs


def _seed_list_run(name, status=RunStatus.INTERRUPTED, file_list=LIST):
    record = PipelineRunRecord.new(name, ["/d"], profile_name=None, source="gui",
                                   owner=pipeline_run_history.owner,
                                   run_source=FileListSnapshot.of(file_list).run_source())
    pipeline_run_history.add_run(record)
    pipeline_run_history.finish_run(record.run_id, status, counters=RunCheckpoint(files_evaluated=1))
    return record


def test_run_on_list_confirms_and_starts_in_browsing_order(qtbot, alerts, started):
    from Weidr.utils.translations import _
    pipeline = _pipeline()
    ClassifierPipelinesTab.run_on_file_list(None, _Actions(), pipeline, LIST, ["/d/a.png", "/d/b.png"],
                                            follow_moves=True)
    assert alerts[0]["kind"] == "askokcancel"
    assert _("{0} file(s) in list order.").format(2) in alerts[0]["msg"]
    (args, kwargs), = started
    assert args[2] is pipeline
    assert kwargs["file_list"].paths == ("/d/a.png", "/d/b.png")
    assert kwargs["follow_moves"] is True and kwargs["resume_from"] is None


def test_unfinished_run_on_the_same_list_offers_resume(qtbot, monkeypatch, started):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(_mod, "qt_alert", lambda *a, **kw: QMessageBox.StandardButton.Yes)
    record = _seed_list_run("ListPipe")
    ClassifierPipelinesTab.run_on_file_list(None, _Actions(), _pipeline(), LIST)
    (_args, kwargs), = started
    assert kwargs["resume_from"] == record.run_id


def test_start_registers_a_list_run_and_follows_moves(qtbot, monkeypatch):
    from Weidr.compare import pipeline_run_service
    monkeypatch.setattr("Weidr.utils.running_tasks_registry.start_thread", lambda fn, **kw: fn())
    moves = [("/d/a.png", "/d/sorted/a.png")]
    monkeypatch.setattr(pipeline_run_service, "execute_run",
                        lambda active, **kw: SimpleNamespace(summary="done", moves=moves))
    actions = _Actions()
    ClassifierPipelinesTab.start_batch_run(None, actions, _pipeline(), [], None,
                                           file_list=FileListSnapshot.of(LIST), follow_moves=True)
    (record,) = pipeline_run_history.records()
    assert record.is_file_list_run and record.run_source.list_path == "/lists/l.csv"
    assert actions.followed == [("/lists/l.csv", moves)]


def test_resume_of_a_list_run_uses_the_open_list(qtbot, tmp_path, alerts, started):
    list_file = tmp_path / "l.csv"
    list_file.write_text("file\n/d/b.png\n/d/a.png\n", encoding="utf-8")
    file_list = FileList(list_path=str(list_file), path_column="file", paths=["/d/b.png", "/d/a.png"])
    pipeline = _pipeline()
    ClassifierPipelines.add_pipeline(pipeline)
    record = _seed_list_run(pipeline.name, file_list=file_list)
    assert ClassifierPipelinesTab.resume_run(None, _Actions(file_list, ["/d/a.png", "/d/b.png"]), record.run_id)
    (_args, kwargs), = started
    assert kwargs["resume_from"] == record.run_id and kwargs["follow_moves"] is True
    assert kwargs["file_list"].paths == ("/d/a.png", "/d/b.png")


def test_run_on_list_button_uses_the_open_list(qtbot, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    monkeypatch.setattr(_mod, "qt_alert", lambda *a, **kw: QMessageBox.StandardButton.Yes)
    runs = []
    monkeypatch.setattr(ClassifierPipelinesTab, "run_on_file_list",
                        staticmethod(lambda *a, **kw: runs.append((a, kw))))
    tab = ClassifierPipelinesTab(None, _Actions(LIST, ["/d/b.png", "/d/a.png"]))
    qtbot.addWidget(tab)
    tab._run_on_list(_pipeline())
    (args, kwargs), = runs
    assert args[3] is LIST and args[4] == ["/d/b.png", "/d/a.png"] and kwargs == {"follow_moves": True}
