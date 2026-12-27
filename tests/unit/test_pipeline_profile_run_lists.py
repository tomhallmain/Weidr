"""Pipeline runs over a file list through compare/pipeline_profile_run.py, as
MCP's run_pipeline and resume_pipeline start them: a list file, or the
list the session browses; refusals; resuming a list run; following moves.

The batch is replaced by recorders, so no media is classified."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace

import pytest
from PIL import Image

from Weidr.compare import pipeline_profile_run as ppr
from Weidr.compare.classifier_pipeline import ClassifierPipelines
from Weidr.compare.pipeline_file_list_run import FileListSnapshot
from Weidr.compare.pipeline_run_report import PipelineRunStats
from Weidr.files.directory_profile import DirectoryProfile


class _Pipeline:
    def __init__(self, name="Sorter"):
        self.name = name
        self.is_active = True
        self.generation_type = None

    def has_generate_action(self):
        return False

    def run_errors(self):
        return []

    def to_dict(self):
        return {"name": self.name}


def _png(path):
    Image.new("RGB", (4, 4), (128, 128, 128)).save(path, format="PNG")
    return str(path)


@pytest.fixture
def listed(tmp_path):
    folder = tmp_path / "listed"
    folder.mkdir()
    files = [_png(folder / "a.png"), _png(folder / "b.png")]
    list_path = tmp_path / "list.json"
    list_path.write_text(json.dumps(files), encoding="utf-8")
    return SimpleNamespace(folder=str(folder), files=files, list_path=str(list_path))


@pytest.fixture(autouse=True)
def installed(monkeypatch):
    monkeypatch.setattr(ClassifierPipelines, "pipelines", [_Pipeline()])
    monkeypatch.setattr(DirectoryProfile, "directory_profiles", [DirectoryProfile("Photos", ["/p"])])


@pytest.fixture
def list_calls(monkeypatch):
    calls = []

    def fake_run(pipeline, file_list, **kwargs):
        calls.append({"file_list": file_list, **kwargs})
        stats = PipelineRunStats(pipeline_name=pipeline.name, files_evaluated=len(file_list.paths))
        moves = [(file_list.paths[0], file_list.paths[0] + ".moved")]
        return SimpleNamespace(stats=stats, summary="done", moves=moves)

    monkeypatch.setattr(ppr.pipeline_batch, "run_pipeline_over_file_list", fake_run)
    monkeypatch.setattr(ppr.pipeline_batch, "run_pipeline_over_directories",
                        lambda *a, **k: pytest.fail("a list run went over directories"))
    return calls


def _kwargs(**overrides):
    kwargs = dict(continue_without_teikr=False, fallback_generation_type=None,
                  hide_callback=None, notify_callback=None, blur_callback=None)
    kwargs.update(overrides)
    return kwargs


def _start(runs, **overrides):
    result = runs.start("Sorter", None, **_kwargs(**overrides))
    assert runs._runner.wait(5)
    return result


def test_run_over_a_list_file(listed, list_calls):
    followed = []
    started = _start(ppr.PipelineProfileRuns(), list_path=listed.list_path,
                     follow_moves=lambda path, moves: followed.append((path, moves)))
    assert started["file_list"] == listed.list_path and started["files"] == 2
    assert started["profile"] is None
    (call,) = list_calls
    assert list(call["file_list"].paths) == listed.files
    assert followed == [(listed.list_path, [(listed.files[0], listed.files[0] + ".moved")])]


def test_run_over_the_open_list_in_its_browsing_order(listed, list_calls):
    from Weidr.files.file_list_source import build_file_list
    from Weidr.utils.config import config

    file_list = build_file_list(listed.list_path, config.file_types)
    browsed = FileListSnapshot.of(file_list, list(reversed(file_list.paths)))
    _start(ppr.PipelineProfileRuns(), use_open_list=True, open_list=lambda: browsed)
    assert list(list_calls[0]["file_list"].paths) == list(reversed(listed.files))


@pytest.mark.parametrize("overrides, message", [
    (dict(use_open_list=True, open_list=lambda: None), "no file list is open"),
    (dict(use_open_list=True), "no file list is open"),
    (dict(list_path="/no/such/list.json"), "cannot read file list"),
    (dict(path_column="file"), "need a list_path"),
])
def test_refusals(list_calls, overrides, message):
    with pytest.raises(ValueError, match=message):
        ppr.PipelineProfileRuns().start("Sorter", None, **_kwargs(**overrides))
    assert list_calls == []


def test_profile_and_list_exclude_each_other(listed, list_calls):
    with pytest.raises(ValueError, match="either profile_name or a file list"):
        ppr.PipelineProfileRuns().start("Sorter", "Photos", **_kwargs(list_path=listed.list_path))


def test_open_list_with_list_settings_is_refused(listed, list_calls):
    with pytest.raises(ValueError, match="open_list"):
        ppr.PipelineProfileRuns().start("Sorter", None, **_kwargs(
            use_open_list=True, open_list=lambda: None, filter_column="label"))


def test_empty_list_is_refused(tmp_path, list_calls):
    list_path = tmp_path / "empty.json"
    list_path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        ppr.PipelineProfileRuns().start("Sorter", None, **_kwargs(list_path=str(list_path)))
    assert list_calls == []


def test_stopped_list_run_resumes_over_the_list(listed, monkeypatch):
    from Weidr.compare.pipeline_run_history import RunStatus, pipeline_run_history

    calls = []
    entered = threading.Event()

    def blocking_run(pipeline, file_list, *, run_control=None, **kwargs):
        calls.append({"file_list": file_list, "run_control": run_control})
        entered.set()
        while not run_control.is_cancelled():
            time.sleep(0.01)
        stats = PipelineRunStats(pipeline_name=pipeline.name, cancelled=True)
        return SimpleNamespace(stats=stats, summary="cancelled", cancelled=True)

    monkeypatch.setattr(ppr.pipeline_batch, "run_pipeline_over_file_list", blocking_run)
    monkeypatch.setattr(ppr.pipeline_batch, "run_pipeline_over_directories",
                        lambda *a, **k: pytest.fail("a list run resumed over directories"))
    runs = ppr.PipelineProfileRuns()
    started = runs.start("Sorter", None, **_kwargs(list_path=listed.list_path))
    assert entered.wait(5)
    runs.stop()
    assert runs._runner.wait(5)
    assert pipeline_run_history.get(started["run_id"]).status is RunStatus.CANCELLED

    entered.clear()
    resumed = runs.resume(started["run_id"], **_kwargs(open_list=lambda: None))
    assert entered.wait(5)
    assert resumed["resumed_from"] == started["run_id"]
    assert resumed["file_list"] == listed.list_path
    assert calls[-1]["run_control"].resumed_from == started["run_id"]
    runs.stop(resumed["run_id"])
    assert runs._runner.wait(5)


def test_list_run_warns_about_missing_listed_files(tmp_path, listed, list_calls):
    with open(listed.list_path, "w", encoding="utf-8") as f:
        json.dump(listed.files + [str(tmp_path / "listed" / "gone.png")], f)
    started = _start(ppr.PipelineProfileRuns(), list_path=listed.list_path)
    assert any("do not exist" in w for w in started["warnings"])
