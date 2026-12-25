"""A run on a profile with file lists, through pipeline_run_service: the
profile's lists are read when the run starts and recorded; unreadable ones
are skipped; their folders count for overlap; a resumed run reads its
recorded lists and refuses when the list it stopped in no longer fits.
Also the Actions tab's rule runs over a profile's lists."""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import pytest
from PIL import Image

from Weidr.compare import pipeline_run_service as svc
from Weidr.compare.pipeline_run_control import RunCheckpoint
from Weidr.compare.pipeline_run_history import PipelineRunRecord, RunStatus, pipeline_run_history
from Weidr.compare.pipeline_run_report import PipelineRunStats
from Weidr.files.directory_profile import DirectoryProfile
from Weidr.utils.path_utils import canonical_path


class _Pipeline:
    name = "Sorter"
    nodes = 1

    def to_dict(self):
        return {"name": self.name, "nodes": self.nodes}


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


@pytest.fixture
def profile(tmp_path, listed):
    directory = tmp_path / "dir"
    directory.mkdir()
    p = DirectoryProfile("Mixed", [str(directory)], [listed.list_path])
    assert DirectoryProfile.add_profile(p)
    return p


@pytest.fixture
def fake_batch(monkeypatch):
    calls = []

    def run(pipeline, directories, **kwargs):
        calls.append({"directories": list(directories), **kwargs})
        stats = PipelineRunStats(pipeline_name=pipeline.name, files_evaluated=1)
        return SimpleNamespace(stats=stats, summary="s", cancelled=False, dump_path=None)

    monkeypatch.setattr(svc.pipeline_batch, "run_pipeline_over_directories", run)
    return calls


def _begin(profile, **kw):
    return svc.begin_run(_Pipeline(), list(profile.directories), profile_name=profile.name,
                         source="gui", **kw)


def test_profile_lists_are_read_recorded_and_run(profile, listed, fake_batch):
    active = _begin(profile)
    assert [s.list_path for s in active.profile_lists] == [listed.list_path]
    assert list(active.profile_lists[0].paths) == listed.files
    record = pipeline_run_history.get(active.run_id)
    assert [s.list_path for s in record.list_sources] == [listed.list_path]
    assert record.list_directories == [listed.folder]
    assert record.sections_total == 2
    assert record.to_public_dict()["profile_file_lists"] == [listed.list_path]
    svc.execute_run(active)
    assert fake_batch[0]["file_lists"] == active.profile_lists


def test_record_round_trips_its_lists(profile, listed):
    record = pipeline_run_history.get(_begin(profile).run_id)
    again = PipelineRunRecord.from_json(record.to_json())
    assert again.list_sources == record.list_sources
    assert again.list_directories == record.list_directories


def test_unreadable_list_is_skipped(profile, tmp_path, fake_batch):
    profile.file_lists.append(str(tmp_path / "gone.json"))
    active = _begin(profile)
    assert len(active.profile_lists) == 1
    assert [path for path, _reason in active.unreadable_lists] == [str(tmp_path / "gone.json")]
    svc.execute_run(active)
    assert fake_batch[0]["unreadable_lists"] == active.unreadable_lists


def test_list_folders_count_for_overlap(profile, listed):
    _begin(profile)
    with pytest.raises(svc.RunRefused):
        svc.begin_run(_Pipeline(), [listed.folder], profile_name=None, source="gui")


def test_profile_without_lists_runs_as_before(tmp_path, fake_batch):
    p = DirectoryProfile("Plain", [str(tmp_path)])
    assert DirectoryProfile.add_profile(p)
    active = _begin(p)
    assert active.profile_lists == [] and active.unreadable_lists == []
    assert pipeline_run_history.get(active.run_id).list_sources == []


def _stop_inside_the_list(active, listed):
    checkpoint = RunCheckpoint(
        completed_directories=[canonical_path(d) for d in active.directories],
        current_directory=canonical_path(listed.list_path),
        processed_files=[canonical_path(listed.files[0])],
    )
    pipeline_run_history.write_checkpoint(active.run_id, checkpoint)
    pipeline_run_history.finish_run(active.run_id, RunStatus.CANCELLED, counters=checkpoint)
    svc.reset()


def test_resume_reads_the_recorded_lists(profile, listed, tmp_path):
    active = _begin(profile)
    _stop_inside_the_list(active, listed)
    profile.file_lists[:] = [str(tmp_path / "another.json")]  # the record's lists count
    # Only the processed file left the list (e.g. moved by the run).
    with open(listed.list_path, "w", encoding="utf-8") as f:
        json.dump(listed.files[1:], f)
    resumed = _begin(profile, resume_from=active.run_id)
    assert [s.list_path for s in resumed.profile_lists] == [listed.list_path]
    assert [s.list_path for s in pipeline_run_history.get(resumed.run_id).list_sources] == [listed.list_path]


def test_resume_refuses_when_the_stopped_list_changed(profile, listed, tmp_path):
    active = _begin(profile)
    _stop_inside_the_list(active, listed)
    extra = _png(tmp_path / "listed" / "c.png")
    with open(listed.list_path, "w", encoding="utf-8") as f:
        json.dump([*listed.files, extra], f)
    with pytest.raises(svc.RunRefused):
        _begin(profile, resume_from=active.run_id)


def test_check_resume_names_missing_lists(profile, listed, monkeypatch):
    from Weidr.compare.classifier_pipeline import ClassifierPipelines
    monkeypatch.setattr(ClassifierPipelines, "get_pipeline_by_name", staticmethod(lambda name: _Pipeline()))
    active = _begin(profile)
    _stop_inside_the_list(active, listed)
    os.remove(listed.list_path)
    assert svc.check_resume(active.run_id).missing_lists == [listed.list_path]


# -- Rule runs ---------------------------------------------------------------------

def test_rule_run_adds_the_files_of_the_profile_lists(listed, monkeypatch):
    from Weidr.compare.action_callbacks import ActionCallbacks
    from Weidr.compare.classifier_action import ClassifierAction
    from Weidr.ui.compare.classifier_actions_tab_qt import ClassifierActionsTab
    from Weidr.utils.constants import ClassifierActionType

    monkeypatch.setattr(
        "Weidr.ui.compare.classifier_actions_tab_qt.ClassifierActionsManager.gather_sorted_media_paths",
        lambda dirs: [("/dir/d.png", "/dir")],
    )
    ca = ClassifierAction(name="proto", action=ClassifierActionType.NOTIFY, use_prototype=True,
                          use_embedding=False, use_image_classifier=False, use_prompts=False)
    runs = []
    monkeypatch.setattr(ca, "run", lambda *a, **kw: runs.append(kw))
    ClassifierActionsTab.run_classifier_action(
        ca, ["/dir"], ActionCallbacks(), file_list_paths=[listed.list_path, "/gone.json"])
    assert runs[0]["media_paths"] == [("/dir/d.png", "/dir"),
                                      *[(p, listed.folder) for p in listed.files]]
