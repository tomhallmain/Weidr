"""A profile run's file lists (run_pipeline_over_directories with file_lists)
on small PNGs: the lists run after the directories, each as a section; a
list taken out of the profile is not scanned further; unreadable lists are
reported; a run stopped inside a list resumes there.

The per-file evaluation is replaced by a recorder, as in
test_pipeline_file_list_run."""

import os
from types import SimpleNamespace

import pytest
from PIL import Image

from Weidr.compare import classifier_pipeline_batch as pipeline_batch
from Weidr.compare import classifier_pipeline_runner as runner
from Weidr.compare.classifier_pipeline import ClassifierPipeline
from Weidr.compare.pipeline_file_list_run import FileListSnapshot
from Weidr.compare.pipeline_run_control import PipelineRunControl
from Weidr.files.directory_profile import DirectoryProfile
from Weidr.utils.translations import _


def _png(path):
    Image.new("RGB", (4, 4), (128, 128, 128)).save(path, format="PNG")
    return str(path)


@pytest.fixture
def layout(tmp_path):
    """A profile directory with one file, and a list of two files elsewhere."""
    directory, listed = tmp_path / "dir", tmp_path / "listed"
    directory.mkdir()
    listed.mkdir()
    in_dir = _png(directory / "d.png")
    list_files = [_png(listed / "y.png"), _png(listed / "x.png")]
    list_path = str(tmp_path / "list.json")
    snapshot = FileListSnapshot(list_path=list_path, paths=tuple(list_files))
    return SimpleNamespace(directory=str(directory), in_dir=in_dir, list_files=list_files,
                           list_path=list_path, snapshot=snapshot)


@pytest.fixture
def evaluated(monkeypatch):
    seen = []
    hooks = {}

    def record(pipeline, image_path, callbacks, *, base_directory=None, **kwargs):
        seen.append((image_path, base_directory))
        hook = hooks.get(image_path)
        if hook is not None:
            hook()
        return SimpleNamespace(action=None, unanswered=False, evaluated=True, context=None)

    monkeypatch.setattr(runner, "run_pipeline_with_context", record)
    seen_obj = SimpleNamespace(seen=seen, hooks=hooks)
    return seen_obj


def _pipeline():
    p = ClassifierPipeline(name="ProfileLists", is_active=False)
    p.nodes = []
    return p


def test_lists_run_after_the_directories(layout, evaluated):
    outcome = pipeline_batch.run_pipeline_over_directories(
        _pipeline(), [layout.directory], file_lists=[layout.snapshot], write_dump=False)
    assert evaluated.seen == [
        (layout.in_dir, layout.directory),
        *[(p, os.path.dirname(p)) for p in layout.list_files],
    ]
    stats = outcome.stats
    assert stats.directories == [layout.directory]
    assert stats.file_lists == [layout.list_path]
    assert stats.files_by_directory[layout.list_path] == 2
    assert stats.source is None
    assert _("File lists scanned:") in outcome.summary


def test_unreadable_lists_are_reported(layout, evaluated):
    outcome = pipeline_batch.run_pipeline_over_directories(
        _pipeline(), [layout.directory], unreadable_lists=[("/gone.csv", "no such file")],
        write_dump=False)
    assert outcome.stats.file_lists_unreadable == [["/gone.csv", "no such file"]]
    assert _("File lists skipped (could not be read):") in outcome.summary
    assert _("  {0}: {1}").format("/gone.csv", "no such file") in outcome.summary


def test_list_taken_out_of_the_profile_is_not_scanned(layout, evaluated):
    profile = DirectoryProfile("Mixed", [layout.directory], [layout.list_path])
    assert DirectoryProfile.add_profile(profile)
    evaluated.hooks[layout.in_dir] = lambda: profile.file_lists.clear()
    pipeline_batch.run_pipeline_over_directories(
        _pipeline(), [layout.directory], file_lists=[layout.snapshot], profile_name="Mixed",
        write_dump=False)
    assert [p for p, _base in evaluated.seen] == [layout.in_dir]


def test_stop_inside_a_list_resumes_there(layout, evaluated):
    keys = [layout.directory, layout.list_path]
    checkpoints = []
    holder = {}

    def progress(p):
        if p.files_evaluated >= 2:
            holder["control"].request_cancel()

    control = PipelineRunControl("r1", keys, checkpoint_sink=checkpoints.append, progress_sink=progress)
    holder["control"] = control
    outcome = pipeline_batch.run_pipeline_over_directories(
        _pipeline(), [layout.directory], file_lists=[layout.snapshot], write_dump=False,
        run_control=control)
    assert outcome.cancelled
    assert [p for p, _base in evaluated.seen] == [layout.in_dir, layout.list_files[0]]

    evaluated.seen.clear()
    resumed = PipelineRunControl("r2", keys, seed=checkpoints[-1], resumed_from="r1")
    outcome = pipeline_batch.run_pipeline_over_directories(
        _pipeline(), [layout.directory], file_lists=[layout.snapshot], write_dump=False,
        run_control=resumed)
    assert [p for p, _base in evaluated.seen] == [layout.list_files[1]]
    assert outcome.stats.files_evaluated == 3 and outcome.stats.files_skipped == 1
