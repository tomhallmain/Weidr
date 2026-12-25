"""A batch run over a file list (run_pipeline_over_file_list) on small PNGs.

The per-file evaluation is replaced by a recorder, so these exercise the file
loop: order, missing and excluded files, base directories, moves, and
stopping and resuming."""

from types import SimpleNamespace

import pytest
from PIL import Image

from Weidr.compare import classifier_pipeline_batch as pipeline_batch
from Weidr.compare import classifier_pipeline_runner as runner
from Weidr.compare.classifier_pipeline import ClassifierPipeline
from Weidr.compare.pipeline_file_list_run import FileListSnapshot
from Weidr.compare.pipeline_run_control import PipelineRunControl


def _png(path):
    Image.new("RGB", (4, 4), (128, 128, 128)).save(path, format="PNG")
    return str(path)


@pytest.fixture
def files(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    return [_png(b / "z.png"), _png(a / "y.png"), _png(a / "x.png"), _png(b / "w.png")]


class _Seen(list):
    """A list that also carries per-path hooks."""


@pytest.fixture
def evaluated(monkeypatch):
    """Paths handed to the runner, with their base directory; *before*
    runs first for a path when set."""
    seen = _Seen()
    hooks = {}

    def record(pipeline, image_path, callbacks, *, base_directory=None, **kwargs):
        seen.append((image_path, base_directory))
        hook = hooks.get(image_path)
        if hook is not None:
            hook(callbacks)
        return SimpleNamespace(action=None, unanswered=False, evaluated=True, context=None)

    monkeypatch.setattr(runner, "run_pipeline_with_context", record)
    seen.hooks = hooks
    return seen


def _pipeline():
    p = ClassifierPipeline(name="ListBatch", is_active=False)
    p.nodes = []
    return p


def _snapshot(paths, list_path="/lists/l.csv"):
    return FileListSnapshot(list_path=list_path, paths=tuple(paths))


def test_files_run_in_list_order_with_their_own_folder(files, evaluated):
    outcome = pipeline_batch.run_pipeline_over_file_list(_pipeline(), _snapshot(files), write_dump=False)
    import os
    assert [p for p, _ in evaluated] == files
    assert all(base == os.path.dirname(p) for p, base in evaluated)
    assert outcome.stats.files_evaluated == 4
    assert outcome.stats.files_by_directory == {"/lists/l.csv": 4}
    assert outcome.stats.source["kind"] == "file_list"


def test_pipeline_order_only_on_request(files, evaluated):
    pipeline = _pipeline()
    pipeline.sort_files_for_run = lambda paths: sorted(paths)
    pipeline_batch.run_pipeline_over_file_list(pipeline, _snapshot(files), write_dump=False)
    assert [p for p, _ in evaluated] == files
    evaluated.clear()
    pipeline_batch.run_pipeline_over_file_list(pipeline, _snapshot(files), sort_by_pipeline=True,
                                               write_dump=False)
    assert [p for p, _ in evaluated] == sorted(files)


def test_missing_and_other_types_are_counted_not_evaluated(files, evaluated, tmp_path):
    text = tmp_path / "notes.txt"
    text.write_text("x")
    snapshot = FileListSnapshot(list_path="/l.csv", paths=(files[0], str(tmp_path / "gone.png"), str(text)),
                                missing_at_start=2)
    outcome = pipeline_batch.run_pipeline_over_file_list(_pipeline(), snapshot, write_dump=False)
    assert [p for p, _ in evaluated] == [files[0]]
    assert (outcome.stats.files_missing, outcome.stats.files_excluded) == (3, 1)


def test_file_gone_during_the_run_is_counted(files, evaluated):
    import os
    evaluated.hooks[files[0]] = lambda callbacks: os.remove(files[1])
    outcome = pipeline_batch.run_pipeline_over_file_list(_pipeline(), _snapshot(files), write_dump=False)
    assert files[1] not in [p for p, _ in evaluated]
    assert outcome.stats.files_missing == 1
    assert outcome.stats.files_evaluated == 3


def test_moves_are_reported(files, evaluated):
    evaluated.hooks[files[0]] = lambda callbacks: callbacks.moved_callback(files[0], "/new/z.png")
    outcome = pipeline_batch.run_pipeline_over_file_list(_pipeline(), _snapshot(files), write_dump=False)
    assert outcome.moves == [(files[0], "/new/z.png")]


def test_stop_and_resume_evaluates_the_rest(files, evaluated):
    checkpoints = []
    holder = {}

    def progress(p):
        if p.files_evaluated >= 2:
            holder["control"].request_cancel()

    control = PipelineRunControl("r1", ["/lists/l.csv"], checkpoint_sink=checkpoints.append,
                                 progress_sink=progress)
    holder["control"] = control
    outcome = pipeline_batch.run_pipeline_over_file_list(_pipeline(), _snapshot(files),
                                                         write_dump=False, run_control=control)
    assert outcome.cancelled and len(checkpoints[-1].processed_files) == 2

    evaluated.clear()
    resumed = PipelineRunControl("r2", ["/lists/l.csv"], seed=checkpoints[-1], resumed_from="r1")
    outcome = pipeline_batch.run_pipeline_over_file_list(_pipeline(), _snapshot(files),
                                                         write_dump=False, run_control=resumed)
    assert [p for p, _ in evaluated] == files[2:]
    assert outcome.stats.files_evaluated == 4 and outcome.stats.files_skipped == 2
