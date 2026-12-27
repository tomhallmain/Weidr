"""Renaming the displayed file from the window, and undoing it from the history."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from Weidr.compare import pipeline_run_service
from Weidr.files import file_rename
from Weidr.files.file_action import FileAction
from Weidr.files.file_action_set import FileActionSets
from Weidr.files.marked_files import MarkedFiles
from Weidr.ui.app_window.rename_controller import RenameController
from Weidr.ui.files.file_actions_window_qt import FileActionsWindow
from Weidr.ui.files.marked_file_mover_qt import MarkedFileMover
from Weidr.ui.files.rename_file_dialog_qt import RenameFileDialog
from Weidr.utils.config import config
from Weidr.utils.constants import Sort, SortBy
from tests.ui.app_window_fixtures import make_png


@pytest.fixture(autouse=True)
def _clean_history():
    saved = FileAction.action_history[:]
    FileAction.action_history.clear()
    yield
    FileAction.action_history[:] = saved


@pytest.fixture
def answer(monkeypatch):
    """Answer the rename dialog with a name; before() runs while it is open."""
    opened = []

    def _answer(stem, references=None, before=None):
        def _exec(dialog):
            opened.append(dialog)
            if before is not None:
                before()
            if references is not None:
                dialog.references_checkbox.setChecked(references)
            dialog.name_entry.setText(stem)
            dialog.accept()
            dialog.error_shown = dialog.error_label.text()
        monkeypatch.setattr(RenameFileDialog, "exec", _exec)
        return opened
    return _answer


@pytest.fixture
def shown(window_with_dir):
    win, media_dir = window_with_dir
    first = os.path.join(media_dir, "img01.png")
    win.file_browser.go_to_file(first)
    win.media_navigator.create_media(first)
    return win, media_dir, first


def _wait_for_references(qtbot):
    qtbot.waitUntil(lambda: RenameController._worker is None, timeout=5000)


class TestRename:
    def test_file_stays_displayed_and_current(self, shown, answer):
        win, media_dir, first = shown
        # The initial order comes from the config.
        win.file_browser.sort_by = SortBy.NAME
        win.file_browser.sort = Sort.ASC
        answer("zzz", references=False)
        win.rename_ctrl.rename_current_media()
        new = os.path.join(media_dir, "zzz.png")
        assert os.path.isfile(new) and not os.path.exists(first)
        assert win.media_path == new
        assert win.file_browser.current_file() == new
        assert win.file_browser.get_files()[-1] == new

    def test_unchanged_name_does_nothing(self, shown, answer):
        win, _media_dir, first = shown
        answer("img01")
        win.rename_ctrl.rename_current_media()
        assert os.path.isfile(first)
        assert FileAction.action_history == []

    @pytest.mark.parametrize("stem", ["a:b", ""])
    def test_error_is_shown_in_the_dialog(self, shown, answer, stem):
        win, _media_dir, first = shown
        opened = answer(stem)
        win.rename_ctrl.rename_current_media()
        assert opened[0].error_shown
        assert win.media_path == first
        assert os.path.isfile(first)

    def test_target_is_the_file_shown_when_the_dialog_opened(self, shown, answer):
        win, media_dir, first = shown
        second = os.path.join(media_dir, "img02.png")

        def _move_on():
            win.file_browser.go_to_file(second)
            win.media_navigator.create_media(second)
        answer("zzz", references=False, before=_move_on)
        win.rename_ctrl.rename_current_media()
        assert not os.path.exists(first)
        assert os.path.isfile(second)
        assert win.media_path == second
        assert win.file_browser.current_file() == second

    def test_mark_follows(self, shown, answer):
        win, media_dir, first = shown
        MarkedFiles.file_marks = [first]
        answer("zzz", references=False)
        win.rename_ctrl.rename_current_media()
        assert MarkedFiles.file_marks == [os.path.join(media_dir, "zzz.png")]


class TestReplacingAnExistingFile:
    @pytest.fixture(autouse=True)
    def _setup(self, shown, monkeypatch):
        self.win, media_dir, self.first = shown
        self.second = os.path.join(media_dir, "img02.png")
        self.contents = {p: open(p, "rb").read() for p in (self.first, self.second)}
        monkeypatch.setattr(config, "delete_instantly", True)
        self.asked = []

    def _confirm(self, monkeypatch, result):
        def _alert(title, message, **_kwargs):
            self.asked.append(message)
            return result
        monkeypatch.setattr(self.win.notification_ctrl, "alert", _alert)

    def _assert_nothing_changed(self):
        assert {p: open(p, "rb").read() for p in self.contents} == self.contents
        assert self.win.media_path == self.first
        assert FileAction.action_history == []

    def test_confirmed(self, answer, monkeypatch):
        self._confirm(monkeypatch, True)
        answer("img02", references=False)
        self.win.rename_ctrl.rename_current_media()
        assert len(self.asked) == 1
        assert not os.path.exists(self.first)
        assert open(self.second, "rb").read() == self.contents[self.first]
        assert self.win.media_path == self.second
        assert self.win.file_browser.current_file() == self.second
        assert self.win.file_browser.get_files().count(self.second) == 1
        rename, delete = FileAction.action_history[:2]
        assert rename.is_rename_action()
        assert delete.is_delete_action()

    def test_declined(self, answer, monkeypatch):
        self._confirm(monkeypatch, False)
        opened = answer("img02")
        self.win.rename_ctrl.rename_current_media()
        assert opened[0].error_shown
        self._assert_nothing_changed()

    def test_nothing_is_deleted_when_the_file_cannot_be_renamed(self, answer, monkeypatch):
        self._confirm(monkeypatch, True)

        def _refuse(*_args):
            raise PermissionError("in use")
        monkeypatch.setattr(file_rename.os, "rename", _refuse)
        opened = answer("img02")
        self.win.rename_ctrl.rename_current_media()
        assert opened[0].error_shown
        self._assert_nothing_changed()

    def test_a_directory_is_never_replaced(self, answer, monkeypatch):
        self._confirm(monkeypatch, True)
        directory = os.path.join(os.path.dirname(self.first), "folder.png")
        os.mkdir(directory)
        opened = answer("folder")
        self.win.rename_ctrl.rename_current_media()
        assert opened[0].error_shown
        assert self.asked == []
        assert os.path.isdir(directory)
        self._assert_nothing_changed()


class TestRefusal:
    def _assert_refused(self, win, answer, first):
        opened = answer("zzz")
        win.rename_ctrl.rename_current_media()
        assert opened == []
        assert os.path.isfile(first)

    def test_while_marks_are_transferred(self, shown, answer, monkeypatch):
        win, _media_dir, first = shown
        monkeypatch.setattr(MarkedFiles, "is_performing_action", True)
        self._assert_refused(win, answer, first)

    def test_while_marks_are_processed(self, shown, answer):
        win, _media_dir, first = shown
        with MarkedFiles.processing_marks():
            self._assert_refused(win, answer, first)
        assert not MarkedFiles.is_processing_marks

    def test_marks_deletion_counts_as_processing(self, shown, monkeypatch):
        win, _media_dir, first = shown
        MarkedFiles.file_marks = [first]
        states = []

        def _delete(*_args, **_kwargs):
            states.append(MarkedFiles.is_processing_marks)
        dialog = SimpleNamespace(
            _app_mode=win.mode, close_windows=lambda: None,
            _app_actions=SimpleNamespace(
                is_compare_running=lambda: False, alert=lambda *a, **k: True,
                get_active_media_filepath=lambda: None, delete=_delete,
                warn=lambda *a, **k: None, refresh=lambda *a, **k: None))
        MarkedFileMover._delete_marked_files(dialog)
        assert states == [True]
        assert not MarkedFiles.is_processing_marks

    def test_action_set_counts_as_processing(self, shown, monkeypatch):
        win, _media_dir, first = shown
        MarkedFiles.file_marks = [first]
        step = SimpleNamespace(target="/out", is_move=lambda: False)
        monkeypatch.setattr(FileActionSets, "get_selected_actions", lambda: [step])
        states = []
        monkeypatch.setattr(
            MarkedFiles, "move_marks_to_dir_static",
            lambda *a, **k: states.append(MarkedFiles.is_processing_marks))
        win.file_marks_ctrl.run_file_action_set()
        assert states == [True]
        assert not MarkedFiles.is_processing_marks

    def test_while_a_pipeline_runs(self, shown, answer, monkeypatch):
        win, _media_dir, first = shown
        monkeypatch.setattr(pipeline_run_service, "active_run_ids", lambda: ["run"])
        self._assert_refused(win, answer, first)

    def test_while_a_compare_runs(self, shown, answer, monkeypatch):
        win, _media_dir, first = shown
        monkeypatch.setattr(win, "is_compare_running", lambda: True)
        self._assert_refused(win, answer, first)

    def test_while_the_directory_loads(self, shown, answer, monkeypatch):
        win, _media_dir, first = shown
        monkeypatch.setattr(win.file_browser, "is_incremental_loading", True)
        self._assert_refused(win, answer, first)


class TestReferences:
    @pytest.fixture
    def derived(self, shown):
        _win, media_dir, _first = shown
        info = PngInfo()
        info.add_text("related_image", "img01.png")
        path = os.path.join(media_dir, "derived.png")
        Image.new("RGB", (4, 4)).save(path, pnginfo=info)
        return path

    def _reference(self, path):
        with Image.open(path) as image:
            return image.info["related_image"]

    def test_checked_changes_and_undo_restores(self, shown, derived, answer, qtbot):
        win, _media_dir, first = shown
        answer("zzz", references=True)
        win.rename_ctrl.rename_current_media()
        _wait_for_references(qtbot)
        assert self._reference(derived) == "zzz.png"
        action = FileAction.action_history[0]
        assert action.reference_files == [derived]

        assert win.rename_ctrl.undo_rename(action) is None
        _wait_for_references(qtbot)
        assert os.path.isfile(first)
        assert self._reference(derived) == "img01.png"

    def test_unchecked_changes_no_image(self, shown, derived, answer):
        win, _media_dir, _first = shown
        answer("zzz", references=False)
        win.rename_ctrl.rename_current_media()
        assert RenameController._worker is None
        assert self._reference(derived) == "img01.png"


@pytest.mark.parametrize("count, checked", [(200, True), (201, False)])
def test_checkbox_default(qtbot, count, checked):
    dialog = RenameFileDialog(None, "/x/a.b.png", count, lambda *_args: None)
    qtbot.addWidget(dialog)
    assert dialog.references_checkbox.isChecked() is checked
    assert str(count) in dialog.references_checkbox.text()
    assert dialog.name_entry.text() == dialog.name_entry.selectedText() == "a.b"


def test_undo_in_the_file_actions_window_deletes_nothing(shown, answer, qtbot):
    win, media_dir, first = shown
    answer("zzz", references=False)
    win.rename_ctrl.rename_current_media()
    make_png(first)  # the old name is taken again
    action = FileAction.action_history[0]

    win.window_launcher.open_file_actions_window()
    actions_window = FileActionsWindow._instance
    qtbot.addWidget(actions_window)
    try:
        actions_window._undo(action)
        assert os.path.isfile(os.path.join(media_dir, "zzz.png"))
        assert os.path.isfile(first)

        os.remove(first)
        actions_window._undo(action)
        assert os.path.isfile(first)
        assert not os.path.exists(os.path.join(media_dir, "zzz.png"))
        assert win.media_path == first
    finally:
        actions_window.close()
        FileActionsWindow._instance = None
