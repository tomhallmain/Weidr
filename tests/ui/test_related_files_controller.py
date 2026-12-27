"""Coverage reports, marking files by their reference and changing references,
run from the window with real files."""

from __future__ import annotations

import os

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from Weidr.compare import pipeline_run_service
from Weidr.compare.classifier_pipeline import (
    ClassifierPipeline, ClassifierPipelines, NodeOutcome, OutcomeType, PipelineNode,
    RelatedImageCondition,
)
from Weidr.files.file_action import FileAction
from Weidr.files.marked_files import MarkedFiles
from Weidr.image.image_data_extractor import image_data_extractor
from Weidr.ui.app_window import related_files_controller
from Weidr.ui.app_window.file_task import FileTask
from Weidr.utils.config import config
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _

ROSE = "rose_17820172251234"


def _image(directory, name, reference=None):
    path = os.path.join(str(directory), name)
    info = PngInfo()
    if reference is not None:
        info.add_text("related_image", reference)
    Image.new("RGB", (4, 4)).save(path, pnginfo=info)
    return path


@pytest.fixture(autouse=True)
def _saved_state(monkeypatch):
    history, marks = FileAction.action_history[:], MarkedFiles.file_marks[:]
    FileAction.action_history.clear()
    MarkedFiles.file_marks.clear()
    monkeypatch.setattr(config, "directories_to_search_for_related_images", [])
    yield
    FileAction.action_history[:] = history
    MarkedFiles.file_marks = marks


@pytest.fixture
def reports(window_with_dir):
    """(message, data) of every result reported to the related images window."""
    win, _media_dir = window_with_dir
    received = []

    def _receive(message, _label, data):
        received.append((message, data or {}))
    win.app_actions.related_images_signals().result.connect(_receive)
    yield received
    win.app_actions.related_images_signals().result.disconnect(_receive)


@pytest.fixture
def asked(window_with_dir, monkeypatch):
    """Answer questions with yes, or with what is assigned to asked.answer."""
    win, _media_dir = window_with_dir

    class _Asked(list):
        answer = True
    questions = _Asked()

    def _alert(_title, message, *_args, **_kwargs):
        questions.append(message)
        return questions.answer
    monkeypatch.setattr(win.notification_ctrl, "alert", _alert)
    return questions


def _wait(qtbot):
    qtbot.waitUntil(lambda: not FileTask.is_running(), timeout=5000)


class TestCoverage:
    @pytest.fixture
    def pipeline(self, monkeypatch):
        node = PipelineNode(
            name="Generate apple",
            condition=RelatedImageCondition(
                edit_suffix="_apple", use_configured_search_directories=False),
            on_match=NodeOutcome(OutcomeType.EXECUTE_AND_CONTINUE,
                                 action_type=ClassifierActionType.GENERATE, action_modifier="_apple"),
            on_no_match=NodeOutcome.continue_())
        pipeline = ClassifierPipeline(name="fill", category_map={"Apple": "_apple"}, nodes=[node])
        monkeypatch.setattr(ClassifierPipelines, "pipelines", [pipeline, ClassifierPipeline(name="plain")])
        return pipeline

    def test_only_generating_pipelines_are_offered(self, window_with_dir, pipeline):
        win, _media_dir = window_with_dir
        assert win.related_files_ctrl.coverage_pipeline_names() == ["fill"]

    def test_all_groups(self, window_with_dir, pipeline, reports, qtbot):
        win, media_dir = window_with_dir
        _image(media_dir, f"{ROSE}.png")
        before = sorted(os.listdir(media_dir))
        win.related_files_ctrl.report_coverage_of_directory("fill")
        _wait(qtbot)
        assert reports[-1][1]["base_dir"] == media_dir
        window = win.related_files_ctrl._report_window
        assert ROSE in window.text_edit.toPlainText()
        window.close()
        assert sorted(os.listdir(media_dir)) == before
        assert MarkedFiles.file_marks == []

    def test_current_group(self, window_with_dir, pipeline, reports, qtbot, monkeypatch):
        win, media_dir = window_with_dir
        path = _image(media_dir, f"{ROSE}.png")
        monkeypatch.setattr(win.media_navigator, "get_active_media_filepath", lambda: path)
        win.related_files_ctrl.report_coverage_of_current("fill")
        _wait(qtbot)
        assert reports[-1][0] == _("Missing for {0}: {1}").format(ROSE, "Apple")
        win.related_files_ctrl._report_window.close()

    def test_refused_while_a_pipeline_runs(self, window_with_dir, pipeline, reports, monkeypatch):
        win, _media_dir = window_with_dir
        monkeypatch.setattr(pipeline_run_service, "active_run_ids", lambda: ["run"])
        win.related_files_ctrl.report_coverage_of_directory("fill")
        assert not FileTask.is_running()
        assert reports[-1][1]["outcome"] == "blocked"


class TestMoveReferences:
    @pytest.fixture
    def stale(self, window_with_dir, tmp_path):
        _win, media_dir = window_with_dir
        return _image(media_dir, "derived.png", str(tmp_path / "formerly" / "img01.png"))

    def test_confirmed(self, window_with_dir, stale, asked, reports, qtbot):
        win, media_dir = window_with_dir
        win.related_files_ctrl.move_references_here()
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert len(asked) == 1
        assert reports[-1][1]["files"] == [stale]
        assert image_data_extractor.get_related_image_path(stale) == os.path.join(media_dir, "img01.png")

    def test_declined(self, window_with_dir, stale, asked, reports, qtbot):
        win, _media_dir = window_with_dir
        asked.answer = False
        before = open(stale, "rb").read()
        win.related_files_ctrl.move_references_here()
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert reports[-1][1]["outcome"] == "blocked"
        assert open(stale, "rb").read() == before

    def test_marks_stay(self, window_with_dir, stale, asked, reports, qtbot):
        win, media_dir = window_with_dir
        marked = os.path.join(media_dir, "img02.png")
        MarkedFiles.file_marks = [marked]
        win.related_files_ctrl.move_references_here()
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert MarkedFiles.file_marks == [marked]

    def test_mark_only(self, window_with_dir, stale, asked, reports, qtbot):
        win, _media_dir = window_with_dir
        before = open(stale, "rb").read()
        win.refresh()
        win.related_files_ctrl.mark_moved_references()
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert MarkedFiles.file_marks == [stale]
        assert asked == []
        assert open(stale, "rb").read() == before

    def test_refused_while_marks_are_processed(self, window_with_dir, stale, asked, reports):
        win, _media_dir = window_with_dir
        with MarkedFiles.processing_marks():
            win.related_files_ctrl.move_references_here()
        assert not FileTask.is_running()
        assert asked == []


class TestReferredDirectory:
    @pytest.fixture
    def generated(self, window_with_dir):
        """A file at the top whose source is in a subdirectory."""
        win, media_dir = window_with_dir
        subdirectory = os.path.join(media_dir, "sub")
        os.mkdir(subdirectory)
        source = _image(subdirectory, "source.png")
        path = _image(media_dir, "source_edit.png", source)
        win.refresh()
        qt_files = win.file_browser.get_files()
        assert path in qt_files
        return path, subdirectory

    def test_mark(self, window_with_dir, generated, reports, qtbot):
        win, _media_dir = window_with_dir
        path, subdirectory = generated
        win.related_files_ctrl.mark_files_referring_into(subdirectory)
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert MarkedFiles.file_marks == [path]

    def test_mark_dead_references(self, window_with_dir, generated, reports, qtbot, tmp_path):
        win, media_dir = window_with_dir
        dead = _image(media_dir, "dead.png", str(tmp_path / "gone" / "x.png"))
        win.refresh()
        win.related_files_ctrl.mark_files_with_dead_reference()
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert MarkedFiles.file_marks == [dead]

    def test_relative_directory_is_refused(self, window_with_dir, reports):
        win, _media_dir = window_with_dir
        win.related_files_ctrl.mark_files_referring_into("sub")
        assert not FileTask.is_running()
        assert reports[-1][1]["outcome"] == "blocked"


class TestReplaceReferences:
    @pytest.fixture
    def marked(self, window_with_dir, tmp_path):
        _win, media_dir = window_with_dir
        path = _image(media_dir, "derived.png", str(tmp_path / "formerly" / "img01.png"))
        MarkedFiles.file_marks = [path]
        return path

    @pytest.fixture
    def dialogs(self, monkeypatch, window_with_dir, tmp_path):
        """Fill in the two dialogs: *answers* holds the replacement per round,
        *previews* what to do with each preview."""
        _win, media_dir = window_with_dir

        class _Dialogs:
            answers = [(str(tmp_path / "formerly"), media_dir)]
            previews = ["accept"]
            offered = []
            shown = []
        script = _Dialogs()

        class _Ask(related_files_controller.ReplaceReferencesDialog):
            def exec(self):
                script.offered.append((self.find_entry.text(), self.replace_entry.text()))
                find, replace = script.answers.pop(0)
                self.find_entry.setText(find)
                self.replace_entry.setText(replace)
                return True

        class _Preview(related_files_controller.ReplacementPreviewDialog):
            def exec(self):
                script.shown.append((self.text_edit.toPlainText(), self.change_button.isEnabled()))
                step = script.previews.pop(0)
                self.go_back = step == "back"
                return step == "accept"
        monkeypatch.setattr(related_files_controller, "ReplaceReferencesDialog", _Ask)
        monkeypatch.setattr(related_files_controller, "ReplacementPreviewDialog", _Preview)
        return script

    def test_changes_the_marked_files(self, window_with_dir, marked, dialogs, reports, qtbot, tmp_path):
        win, media_dir = window_with_dir
        win.related_files_ctrl.replace_references_in_marked()
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert dialogs.offered == [(str(tmp_path / "formerly"), "")]
        assert reports[-1][1]["files"] == [marked]
        assert image_data_extractor.get_related_image_path(marked) == os.path.join(media_dir, "img01.png")
        assert MarkedFiles.file_marks == [marked]

    def test_back_offers_the_same_texts(self, window_with_dir, marked, dialogs, reports, qtbot):
        win, media_dir = window_with_dir
        dialogs.answers.insert(0, ("nowhere", "x"))
        dialogs.previews.insert(0, "back")
        win.related_files_ctrl.replace_references_in_marked()
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert dialogs.offered[1] == ("nowhere", "x")
        assert [enabled for _text, enabled in dialogs.shown] == [False, True]
        assert image_data_extractor.get_related_image_path(marked) == os.path.join(media_dir, "img01.png")

    def test_cancelled_preview(self, window_with_dir, marked, dialogs, reports, qtbot):
        win, _media_dir = window_with_dir
        dialogs.previews[:] = ["cancel"]
        before = open(marked, "rb").read()
        win.related_files_ctrl.replace_references_in_marked()
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert reports[-1][1]["outcome"] == "blocked"
        assert open(marked, "rb").read() == before

    def test_preview_lists_unusual_matches(self, window_with_dir, marked, dialogs, reports, qtbot, tmp_path):
        win, media_dir = window_with_dir
        dialogs.answers[:] = [("formerl", "x"), (str(tmp_path / "formerly") + os.sep + "im", media_dir + os.sep + "im")]
        dialogs.previews[:] = ["back", "cancel"]
        win.related_files_ctrl.replace_references_in_marked()
        qtbot.waitUntil(lambda: bool(reports), timeout=5000)
        assert _("Not changed, no other file at the new path: {0}").format(1) in dialogs.shown[0][0]
        assert _("Please check, unusual matches: {0}").format(1) in dialogs.shown[1][0]

    def test_without_marks(self, window_with_dir, reports):
        win, _media_dir = window_with_dir
        win.related_files_ctrl.replace_references_in_marked()
        assert not FileTask.is_running()
        assert reports[-1][1]["outcome"] == "no_files"
