"""UI tests for the File List dialog (ui/files/file_list_dialog_qt.py), its
button in the Recent Directories window, and AppWindow.open_file_list() /
close_file_list()."""
from __future__ import annotations

import os

import pytest
from PySide6.QtWidgets import QDialog, QLabel, QPushButton

from Weidr.files.file_action import FileAction
from Weidr.files.file_list_settings import describe_setup, list_state, save_setup, saved_setups
from Weidr.files.file_list_source import FolderSwap, ListSort, build_file_list
from Weidr.files.marked_files import MarkedFiles
from tests.ui.app_window_fixtures import _teardown_app_window, make_png
from Weidr.ui.app_window.window_manager import WindowManager
from Weidr.ui.files.file_list_dialog_qt import FileListDialog
from Weidr.ui.files.recent_directory_window_qt import RecentDirectoryWindow
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.config import config
from Weidr.utils.constants import Mode, Sort, SortBy
from Weidr.utils.translations import _


@pytest.fixture
def listed(tmp_path):
    """Two PNGs outside the window's directory and a CSV listing them as z, y."""
    folder = tmp_path / "listed"
    folder.mkdir()
    y = str(folder / "y.png")
    z = str(folder / "z.png")
    make_png(y)
    make_png(z)
    csv_path = tmp_path / "lists" / "list.csv"
    csv_path.parent.mkdir()
    csv_path.write_text(f"path,score\n{z},1\n{y},2\n", encoding="utf-8", newline="")
    return {"csv": str(csv_path), "y": y, "z": z}


def _dialog(win, qtbot) -> FileListDialog:
    dialog = FileListDialog(win, win)
    qtbot.addWidget(dialog)
    return dialog


def _choose(dialog: FileListDialog, path: str) -> None:
    """Turn list mode on and load path, as a user would."""
    dialog._mode_check.setChecked(True)
    dialog._file_combo.setEditText(path)
    dialog._load_file()


def _button_texts(widget):
    return [b.text() for b in widget.findChildren(QPushButton)]


class TestRecentDirectoriesButton:
    def test_shown_when_setting_this_windows_directory(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        picker = RecentDirectoryWindow(win, True, win.app_actions, base_dir=media_dir)
        qtbot.addWidget(picker)
        assert _("File List…") in _button_texts(picker)

    def test_shown_when_picking_a_new_windows_directory(self, window_with_dir, qtbot):
        win, media_dir = window_with_dir
        picker = RecentDirectoryWindow(win, True, win.app_actions, base_dir=media_dir,
                                       run_compare_media="")
        qtbot.addWidget(picker)
        assert _("File List…") in _button_texts(picker)

    @pytest.mark.parametrize("kwargs, new_window_only", [
        ({}, False),
        ({"run_compare_media": ""}, True),
    ])
    def test_opens_the_dialog_for_the_pickers_target(
        self, window_with_dir, qtbot, monkeypatch, kwargs, new_window_only
    ):
        win, media_dir = window_with_dir
        opened = []
        monkeypatch.setattr(FileListDialog, "exec", lambda self: opened.append(self) or 0)
        picker = RecentDirectoryWindow(win, True, win.app_actions, base_dir=media_dir, **kwargs)
        qtbot.addWidget(picker)

        picker._open_file_list_dialog()

        assert len(opened) == 1
        qtbot.addWidget(opened[0])
        assert opened[0]._new_window_only is new_window_only

    @pytest.mark.parametrize("kwargs", [
        {"run_compare_media": "query.png"},
        {"extra_callback_args": (lambda **kw: None, [])},
    ])
    def test_hidden_for_other_pickers(self, window_with_dir, qtbot, kwargs):
        win, media_dir = window_with_dir
        picker = RecentDirectoryWindow(win, True, win.app_actions, base_dir=media_dir, **kwargs)
        qtbot.addWidget(picker)
        assert _("File List…") not in _button_texts(picker)


class TestOpenInThisWindow:
    def test_apply_opens_the_list_in_list_order(self, window_with_dir, listed, qtbot):
        win, media_dir = window_with_dir
        dialog = _dialog(win, qtbot)
        assert dialog._state_label.text() == _("Browsing directory {0}").format(media_dir)
        assert not dialog._mode_check.isChecked()
        assert not dialog._file_combo.isEnabled()

        _choose(dialog, listed["csv"])
        dialog._apply()

        assert dialog.result() == QDialog.Accepted
        assert win.file_browser.file_list is not None
        assert win.file_browser.get_files() == [listed["z"], listed["y"]]
        assert win.get_base_dir() == media_dir
        assert win.mode == Mode.BROWSE
        qtbot.waitUntil(lambda: win.media_path == listed["z"], timeout=2000)

    def test_sort_choice_is_applied_and_remembered(self, window_with_dir, listed, qtbot):
        win, _media_dir = window_with_dir
        dialog = _dialog(win, qtbot)
        _choose(dialog, listed["csv"])
        dialog._sort_combo.setCurrentIndex(dialog._sort_combo.findData("score"))
        dialog._descending_check.setChecked(True)
        dialog._apply()

        assert win.file_browser.list_sort == ListSort("score", True)
        assert win.file_browser.get_files() == [listed["y"], listed["z"]]

        reopened = _dialog(win, qtbot)
        assert reopened._file_combo.currentText() == listed["csv"]
        assert reopened._sort_combo.currentData() == "score"
        assert reopened._descending_check.isChecked()

    def test_row_filter(self, window_with_dir, listed, qtbot):
        win, _media_dir = window_with_dir
        dialog = _dialog(win, qtbot)
        _choose(dialog, listed["csv"])
        assert dialog._filter_column_combo.currentData() is None
        assert not dialog._filter_value_combo.isEnabled()

        dialog._filter_column_combo.setCurrentIndex(dialog._filter_column_combo.findData("score"))
        assert dialog._filter_value_combo.currentData() == "1"
        assert dialog._draft.file_list.paths == [listed["z"]]
        dialog._filter_value_combo.setCurrentIndex(dialog._filter_value_combo.findData("2"))
        dialog._apply()

        assert win.file_browser.get_files() == [listed["y"]]
        reopened = _dialog(win, qtbot)
        assert reopened._filter_column_combo.currentData() == "score"
        assert reopened._filter_value_combo.currentData() == "2"

        reopened._filter_column_combo.setCurrentIndex(0)
        reopened._apply()
        assert win.file_browser.get_files() == [listed["z"], listed["y"]]

    def test_turning_list_mode_off_returns_to_the_directory(self, window_with_dir, listed, qtbot):
        win, media_dir = window_with_dir
        directory_files = list(win.file_browser.get_files())
        win.open_file_list(build_file_list(listed["csv"], config.file_types))

        dialog = _dialog(win, qtbot)
        assert dialog._mode_check.isChecked() and dialog._mode_check.isEnabled()
        assert not dialog._note_label.isVisibleTo(dialog)
        dialog._mode_check.setChecked(False)
        assert not dialog._file_combo.isEnabled()
        dialog._apply()

        assert win.file_browser.file_list is None
        assert win.file_browser.get_files() == directory_files
        assert win.get_base_dir() == media_dir
        qtbot.waitUntil(lambda: win.media_path in directory_files, timeout=2000)

    def test_a_list_with_nothing_to_browse_is_refused(self, window_with_dir, tmp_path, qtbot):
        win, _media_dir = window_with_dir
        csv_path = tmp_path / "gone.csv"
        csv_path.write_text(f"path\n{tmp_path / 'gone.png'}\n", encoding="utf-8", newline="")
        dialog = _dialog(win, qtbot)
        _choose(dialog, str(csv_path))
        dialog._apply()

        assert dialog.result() != QDialog.Accepted
        assert dialog._summary_label.text() == \
            _("The list has no existing files of a supported type to browse.")
        assert win.file_browser.file_list is None

    def test_choosing_a_directory_leaves_the_list(self, window_with_dir, listed, qtbot):
        win, media_dir = window_with_dir
        win.open_file_list(build_file_list(listed["csv"], config.file_types))

        win.set_base_dir(media_dir)

        assert win.file_browser.file_list is None
        assert listed["z"] not in win.file_browser.get_files()

    def test_browsing_a_list_does_not_save_the_directory_cursor(self, window_with_dir, listed, qtbot):
        win, media_dir = window_with_dir
        win.cache_ctrl.store_info_cache()
        saved = app_info_cache.get(media_dir, "file_cursor")
        win.open_file_list(build_file_list(listed["csv"], config.file_types))
        qtbot.waitUntil(lambda: win.media_path == listed["z"], timeout=2000)

        win.cache_ctrl.store_info_cache()

        assert app_info_cache.get(media_dir, "file_cursor") == saved


class TestOtherLists:
    def test_a_list_from_elsewhere_cannot_be_turned_off(self, window_with_dir, listed, qtbot):
        win, _media_dir = window_with_dir
        win.file_browser.enable_explicit_file_list([listed["y"]])

        dialog = _dialog(win, qtbot)

        assert dialog._state_label.text() == _("Browsing a list of {0} files").format(1)
        assert dialog._mode_check.isChecked() and not dialog._mode_check.isEnabled()
        assert dialog._note_label.text() == \
            _("This window's list was not opened here and stays open.")


class TestOpenInNewWindow:
    def test_new_window_browses_the_list_with_records(self, window_with_dir, listed, qtbot):
        win, media_dir = window_with_dir
        dialog = _dialog(win, qtbot)
        _choose(dialog, listed["csv"])
        dialog._new_window_radio.setChecked(True)

        ids_before = set(WindowManager._secondary_toplevels.keys())
        dialog._apply()
        new_ids = set(WindowManager._secondary_toplevels.keys()) - ids_before

        assert len(new_ids) == 1
        new_window = WindowManager._secondary_toplevels[new_ids.pop()]
        try:
            qtbot.waitUntil(lambda: new_window.file_browser.file_list is not None, timeout=2000)
            assert new_window.file_browser.get_files() == [listed["z"], listed["y"]]
            assert new_window.file_browser.record_for(listed["y"])["score"] == "2"
            assert new_window.get_base_dir() is None
            qtbot.waitUntil(lambda: new_window.media_path == listed["z"], timeout=2000)
            # The window it was opened from is unchanged.
            assert win.file_browser.file_list is None
            assert win.get_base_dir() == media_dir
        finally:
            _teardown_app_window(new_window)


class TestNewWindowOnly:
    def _dialog(self, win, qtbot) -> FileListDialog:
        dialog = FileListDialog(win, win, new_window_only=True)
        qtbot.addWidget(dialog)
        return dialog

    def test_list_mode_and_new_window_are_fixed(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        dialog = self._dialog(win, qtbot)

        assert dialog._mode_check.isChecked() and not dialog._mode_check.isEnabled()
        assert dialog._new_window_radio.isChecked()
        assert not dialog._new_window_radio.isEnabled()
        assert not dialog._this_window_radio.isEnabled()
        assert dialog._state_label.isHidden()
        assert dialog._export_btn.isHidden()

    def test_starts_empty_when_this_window_browses_a_list(self, window_with_dir, listed, qtbot):
        win, _media_dir = window_with_dir
        win.open_file_list(build_file_list(listed["csv"], config.file_types))

        dialog = self._dialog(win, qtbot)

        assert dialog._draft.file_list is None
        assert dialog._file_combo.currentText() == ""

    def test_apply_opens_a_new_window_and_leaves_this_one(self, window_with_dir, listed, qtbot):
        win, media_dir = window_with_dir
        dialog = self._dialog(win, qtbot)
        dialog._file_combo.setEditText(listed["csv"])
        dialog._load_file()

        ids_before = set(WindowManager._secondary_toplevels.keys())
        dialog._apply()
        new_ids = set(WindowManager._secondary_toplevels.keys()) - ids_before

        assert len(new_ids) == 1
        new_window = WindowManager._secondary_toplevels[new_ids.pop()]
        try:
            qtbot.waitUntil(lambda: new_window.file_browser.file_list is not None, timeout=2000)
            assert new_window.file_browser.get_files() == [listed["z"], listed["y"]]
            assert win.file_browser.file_list is None
            assert win.get_base_dir() == media_dir
        finally:
            _teardown_app_window(new_window)


class TestSavedListsInPicker:
    @pytest.fixture
    def saved(self, listed):
        state = list_state(build_file_list(listed["csv"], config.file_types), ListSort())
        save_setup(state)
        return state

    def _picker(self, win, qtbot, **kwargs) -> RecentDirectoryWindow:
        picker = RecentDirectoryWindow(win, True, win.app_actions,
                                       base_dir=win.get_base_dir(), **kwargs)
        qtbot.addWidget(picker)
        return picker

    def test_hidden_without_saved_lists(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        assert self._picker(win, qtbot)._lists_section.isHidden()

    def test_shown_with_a_saved_list(self, window_with_dir, saved, qtbot):
        win, _media_dir = window_with_dir
        picker = self._picker(win, qtbot)
        assert not picker._lists_section.isHidden()
        assert picker._filtered_lists == [saved]
        assert describe_setup(saved) in [lbl.text() for lbl in
                                         picker._lists_viewport.findChildren(QLabel)]

    @pytest.mark.parametrize("kwargs", [
        {"run_compare_media": "query.png"},
        {"extra_callback_args": (lambda **kw: None, [])},
    ])
    def test_not_offered_to_pickers_that_need_a_directory(
        self, window_with_dir, saved, qtbot, kwargs
    ):
        win, _media_dir = window_with_dir
        assert self._picker(win, qtbot, **kwargs)._lists_section.isHidden()

    def test_a_filter_with_no_matching_list_hides_the_section(
        self, window_with_dir, saved, qtbot
    ):
        win, _media_dir = window_with_dir
        picker = self._picker(win, qtbot)
        picker._filter_text = "nomatch"
        picker._apply_filter()
        assert picker._lists_section.isHidden()
        picker._filter_text = "lis"
        picker._apply_filter()
        assert picker._filtered_lists == [saved]

    def test_opens_in_this_window(self, window_with_dir, listed, saved, qtbot):
        win, media_dir = window_with_dir
        picker = self._picker(win, qtbot)

        picker._open_saved_list_and_close(saved)

        assert win.file_browser.get_files() == [listed["z"], listed["y"]]
        assert win.get_base_dir() == media_dir

    def test_opens_in_a_new_window_from_the_new_window_picker(
        self, window_with_dir, listed, saved, qtbot
    ):
        win, media_dir = window_with_dir
        picker = self._picker(win, qtbot, run_compare_media="")

        ids_before = set(WindowManager._secondary_toplevels.keys())
        picker._open_saved_list_and_close(saved)
        new_ids = set(WindowManager._secondary_toplevels.keys()) - ids_before

        assert len(new_ids) == 1
        new_window = WindowManager._secondary_toplevels[new_ids.pop()]
        try:
            qtbot.waitUntil(lambda: new_window.file_browser.file_list is not None, timeout=2000)
            assert new_window.file_browser.get_files() == [listed["z"], listed["y"]]
            assert win.file_browser.file_list is None
            assert win.get_base_dir() == media_dir
        finally:
            _teardown_app_window(new_window)

    def test_a_list_that_no_longer_loads_is_reported_and_kept(
        self, window_with_dir, listed, saved, qtbot, monkeypatch
    ):
        win, _media_dir = window_with_dir
        toasts = []
        monkeypatch.setattr(win.app_actions, "toast", lambda msg, *a, **k: toasts.append(msg))
        picker = self._picker(win, qtbot)
        os.remove(listed["csv"])

        # False keeps the picker open.
        assert picker._on_saved_list_selected(saved) is False

        assert toasts == [_("Could not open the file list {0}.").format(saved["list_path"])]
        assert win.file_browser.file_list is None
        assert saved_setups() == [saved]

    def test_remove_one(self, window_with_dir, saved, qtbot):
        win, _media_dir = window_with_dir
        picker = self._picker(win, qtbot)
        picker._remove_saved_list_and_refresh(saved)
        assert saved_setups() == []
        assert picker._lists_section.isHidden()

    @pytest.mark.parametrize("answer", [False, True])
    def test_clear_all_asks_first(self, window_with_dir, saved, qtbot, monkeypatch, answer):
        win, _media_dir = window_with_dir
        calls = []
        monkeypatch.setattr("Weidr.ui.files.directory_picker_dialog.qt_alert",
                            lambda *a, **kw: calls.append(kw) or answer)
        picker = self._picker(win, qtbot)
        clear_btn, = [b for b in picker.findChildren(QPushButton)
                      if b.text() == _("Clear lists")]

        clear_btn.click()

        assert len(calls) == 1 and calls[0]["default_no"] is True
        assert saved_setups() == ([] if answer else [saved])
        assert picker._lists_section.isHidden() is answer

    def test_applying_the_dialog_saves_the_setup(self, window_with_dir, listed, qtbot):
        win, _media_dir = window_with_dir
        dialog = _dialog(win, qtbot)
        _choose(dialog, listed["csv"])
        dialog._apply()

        assert self._picker(win, qtbot)._filtered_lists == [
            list_state(win.file_browser.file_list, win.file_browser.list_sort)]


class TestListModeScope:
    """A list opened in a window with a directory: the directory stays the
    window's base_dir, but rules scoped to it must not reach the list's files,
    and the title and base directory entry name the list."""

    def test_directory_move_rule_does_not_move_list_files_while_browsing(
        self, window_with_dir, listed, tmp_path, qtbot, monkeypatch
    ):
        """A window opened on a directory with a profile-scoped MOVE
        prevalidation, then given a list of files from elsewhere: browsing the
        list must not move them. The classifier match and the move itself are
        stubbed; scope gating, the prevalidation and navigation are real."""
        from Weidr.compare.classifier_action import Prevalidation
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
        from Weidr.compare.classifier_pipeline import ClassifierPipelines
        from Weidr.compare.lookahead import Lookahead
        from Weidr.files.directory_profile import DirectoryProfile
        from lib.file_invalidation_cache import invalidate_policy_caches
        from Weidr.utils.constants import ClassifierActionType

        win, media_dir = window_with_dir
        target_dir = tmp_path / "sorted"
        target_dir.mkdir()

        move_rule = Prevalidation(name="Move from profiled dir", action=ClassifierActionType.MOVE,
                                  action_modifier=str(target_dir), use_embedding=False)
        move_rule.profile_name = "Profiled"
        move_rule.profile = DirectoryProfile(name="Profiled", directories=[media_dir])

        monkeypatch.setattr(Prevalidation, "_evaluate_image_path_match_for_mode",
                            lambda self, image_path, lookahead_eval_cache=None: (True, None))
        moved = []
        monkeypatch.setattr(
            Prevalidation, "run_action",
            lambda self, image_path, callbacks, base_directory=None, resolved_category=None: (
                moved.append(image_path) or self.action),
        )
        monkeypatch.setattr(ClassifierActionsManager, "_prevalidations_initialized", True)
        monkeypatch.setattr(ClassifierActionsManager, "prevalidations", [move_rule])
        monkeypatch.setattr(ClassifierActionsManager, "directories_to_exclude", [])
        monkeypatch.setattr(ClassifierActionsManager, "user_prevalidation_overrides", set())
        monkeypatch.setattr(ClassifierActionsManager, "prevalidated_cache", {})
        monkeypatch.setattr(Lookahead, "lookaheads", [])
        monkeypatch.setattr(ClassifierPipelines, "get_prevalidation_pipelines",
                            staticmethod(lambda: []))
        invalidate_policy_caches()
        win.compare_manager.set_prevalidations_running(True)

        # The rule applies to the window's own directory.
        in_dir = os.path.join(media_dir, "img01.png")
        assert win.compare_manager.skip_media(in_dir) is True
        assert moved == [in_dir]
        moved.clear()

        # Open a list in the same window and browse through it.
        def _shown_without_moves(path):
            assert moved == [], f"the directory's MOVE rule ran on list files: {moved}"
            assert win.media_path == path

        win.open_file_list(build_file_list(listed["csv"], config.file_types))
        qtbot.waitUntil(lambda: _shown_without_moves(listed["z"]), timeout=2000)
        win.media_navigator.show_next_media()
        qtbot.waitUntil(lambda: _shown_without_moves(listed["y"]), timeout=2000)

        assert os.path.isfile(listed["z"]) and os.path.isfile(listed["y"])
        assert win.get_base_dir() == media_dir

    def test_prevalidation_sees_no_directory_while_the_list_is_open(
        self, window_with_dir, listed, qtbot, monkeypatch
    ):
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager

        win, media_dir = window_with_dir
        seen = []

        def _fake_prevalidate(media_path, get_base_dir_func, callbacks, force=False, early=False,
                              get_list_path_func=None, get_record_func=None):
            seen.append((get_base_dir_func(), get_list_path_func and get_list_path_func()))
            return None

        monkeypatch.setattr(ClassifierActionsManager, "prevalidate_media",
                            staticmethod(_fake_prevalidate))
        win.compare_manager.set_prevalidations_running(True)

        win.open_file_list(build_file_list(listed["csv"], config.file_types))
        seen.clear()
        win.compare_manager.skip_media(listed["y"])
        assert seen == [(None, listed["csv"])]
        assert win.get_base_dir() == media_dir

        win.close_file_list()
        seen.clear()
        win.compare_manager.skip_media(os.path.join(media_dir, "img01.png"))
        assert seen == [(media_dir, None)]

    def test_title_and_entry_name_the_list_then_the_directory_again(
        self, window_with_dir, listed, qtbot
    ):
        from Weidr.utils.utils import Utils

        win, media_dir = window_with_dir
        entry = win.sidebar_panel.set_base_dir_box

        win.open_file_list(build_file_list(listed["csv"], config.file_types))
        assert win.base_title == _(" Weidr - Media Handler ") + "- " + \
            _("List: {0}").format("list.csv")
        assert entry.text() == ""
        assert entry.placeholderText() == _("Browsing list {0}").format("list.csv")

        win.close_file_list()
        assert win.base_title == _(" Weidr - Media Handler ") + "- " + \
            Utils.get_relative_dirpath(media_dir, levels=2)
        assert entry.text() == media_dir
        assert entry.placeholderText() == _("Enter base directory...")


class TestExportList:
    def test_disabled_without_a_dialog_list(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        assert not _dialog(win, qtbot)._export_btn.isEnabled()

    def test_writes_the_browsed_files_with_records(self, window_with_dir, listed, tmp_path,
                                                   qtbot, monkeypatch):
        import csv

        win, _media_dir = window_with_dir
        win.open_file_list(build_file_list(listed["csv"], config.file_types))
        out = str(tmp_path / "export.csv")
        monkeypatch.setattr("Weidr.ui.files.file_list_dialog_qt.QFileDialog.getSaveFileName",
                            lambda *a, **k: (out, ""))
        toasts = []
        monkeypatch.setattr(win.app_actions, "toast", lambda msg, *a, **k: toasts.append(msg))

        dialog = _dialog(win, qtbot)
        assert dialog._export_btn.isEnabled()
        dialog._export_list()

        with open(out, encoding="utf-8", newline="") as f:
            rows = list(csv.reader(f))
        assert rows == [["current_path", "path", "score"],
                        [listed["z"], listed["z"], "1"],
                        [listed["y"], listed["y"], "2"]]
        assert toasts == [_("Exported {0} rows to {1}").format(2, out)]


class TestSidebarListSort:
    """While a dialog list is open, the sidebar's sort combo offers list order
    and each column after the SortBy items."""

    @staticmethod
    def _open(win, listed):
        win.open_file_list(build_file_list(listed["csv"], config.file_types))
        return win.sidebar_panel.sort_by_choice, win.sidebar_panel.sort_direction_choice

    def test_list_sorts_are_offered_and_shown(self, window_with_dir, listed):
        win, _media_dir = window_with_dir
        combo, _direction = self._open(win, listed)
        members = len(SortBy.members())

        assert combo.count() == members + 3
        assert combo.currentIndex() == members
        assert combo.currentText() == _("List order")
        assert combo.itemText(members + 2) == _("List column: {0}").format("score")

    def test_choosing_a_column_and_direction(self, window_with_dir, listed):
        win, _media_dir = window_with_dir
        combo, direction = self._open(win, listed)

        combo.setCurrentText(_("List column: {0}").format("score"))
        assert win.file_browser.list_sort == ListSort("score", False)
        direction.setCurrentText(Sort.DESC.get_text())
        assert win.file_browser.list_sort == ListSort("score", True)
        assert win.file_browser.get_files() == [listed["y"], listed["z"]]

        combo.setCurrentText(_("List order"))
        assert win.file_browser.list_sort == ListSort(None, True)
        assert win.file_browser.get_files() == [listed["y"], listed["z"]]

    def test_a_file_attribute_sort_replaces_the_list_sort(self, window_with_dir, listed):
        win, _media_dir = window_with_dir
        combo, _direction = self._open(win, listed)

        combo.setCurrentText(SortBy.NAME.get_text())

        assert win.file_browser.list_sort is None
        assert win.file_browser.file_list is not None
        assert combo.count() == len(SortBy.members()) + 3

    @pytest.mark.parametrize("leave", ["close", "set_base_dir"])
    def test_leaving_the_list_removes_its_sorts(self, window_with_dir, listed, leave):
        win, media_dir = window_with_dir
        combo, _direction = self._open(win, listed)

        if leave == "close":
            win.close_file_list()
        else:
            win.set_base_dir(media_dir)

        assert combo.count() == len(SortBy.members())
        assert combo.currentText() == win.file_browser.get_sort_by().get_text()


class TestSessionAndMasonry:
    def test_window_state_store_records_the_open_list(self, window_with_dir, listed):
        from Weidr.files.file_list_settings import OPEN_LISTS_KEY

        win, media_dir = window_with_dir
        win.open_file_list(build_file_list(listed["csv"], config.file_types),
                           ListSort("score", True))

        win.cache_ctrl.store_info_cache(store_window_state=True)

        entries = [e for e in app_info_cache.get_meta(OPEN_LISTS_KEY, default_val=[])
                   if e.get("list_path") == listed["csv"]]
        assert entries == [{
            "list_path": listed["csv"], "path_column": "path",
            "filter_column": None, "filter_value": None,
            "list_sort": {"column": "score", "descending": True},
            "folder_swap_from": None, "folder_swap_to": None,
            "secondary": False, "base_dir": media_dir,
        }]

    def test_thumbnails_show_the_record(self, window_with_dir, listed):
        from Weidr.files.file_list_source import record_tooltip

        win, _media_dir = window_with_dir
        file_list = build_file_list(listed["csv"], config.file_types)
        win.open_file_list(file_list)

        win.masonry_browser.populate(win.file_browser.get_files())

        tooltips = {tile.filepath: tile.toolTip() for tile in win.masonry_browser._tiles}
        assert tooltips[listed["z"]] == record_tooltip(file_list, listed["z"])
        assert "score: 1" in tooltips[listed["z"]]

    def test_thumbnails_show_the_path_without_a_list(self, window_with_dir):
        win, _media_dir = window_with_dir
        files = win.file_browser.get_files()
        win.masonry_browser.populate(files)
        assert [t.toolTip() for t in win.masonry_browser._tiles] == \
            [t.filepath for t in win.masonry_browser._tiles]


@pytest.fixture
def labelled(tmp_path):
    """data/{A,B}/CONVERTED with x.png under A, and a CSV giving x.png
    true_label A and predicted_label B."""
    data = tmp_path / "labelled" / "data"
    for label in ("A", "B"):
        (data / label / "CONVERTED").mkdir(parents=True)
    x = str(data / "A" / "CONVERTED" / "x.png")
    make_png(x)
    csv_path = tmp_path / "lists" / "labels.csv"
    csv_path.parent.mkdir(exist_ok=True)
    csv_path.write_text(f"path,true_label,predicted_label\n{x},A,B\n",
                        encoding="utf-8", newline="")
    return {"csv": str(csv_path), "x": x,
            "target": str(data / "B" / "CONVERTED")}


@pytest.fixture
def _marks_state():
    saved = (MarkedFiles.file_marks[:], MarkedFiles.previous_marks[:],
             MarkedFiles.previous_action, MarkedFiles.last_set_target_dir,
             FileAction.action_history[:])
    yield
    (MarkedFiles.file_marks, MarkedFiles.previous_marks, MarkedFiles.previous_action,
     MarkedFiles.last_set_target_dir, FileAction.action_history) = saved


class TestFolderSwap:
    def test_dialog_sets_the_folder_columns(self, window_with_dir, labelled, qtbot):
        win, _media_dir = window_with_dir
        dialog = _dialog(win, qtbot)
        _choose(dialog, labelled["csv"])
        assert dialog._swap_from_combo.isEnabled()
        dialog._swap_from_combo.setCurrentIndex(dialog._swap_from_combo.findData("true_label"))
        dialog._swap_to_combo.setCurrentIndex(dialog._swap_to_combo.findData("predicted_label"))
        dialog._apply()

        assert win.file_browser.file_list.folder_swap == FolderSwap("true_label", "predicted_label")

        reopened = _dialog(win, qtbot)
        assert reopened._swap_from_combo.currentData() == "true_label"
        assert reopened._swap_to_combo.currentData() == "predicted_label"

    def test_moves_the_file_to_the_predicted_folder(
        self, window_with_dir, labelled, qtbot, bypass_password, _marks_state
    ):
        win, _media_dir = window_with_dir
        file_list = build_file_list(labelled["csv"], config.file_types)
        file_list.folder_swap = FolderSwap("true_label", "predicted_label")
        win.open_file_list(file_list)

        win.file_marks_ctrl.move_to_record_folder(media_path=labelled["x"])

        moved = os.path.join(labelled["target"], "x.png")
        assert os.path.isfile(moved) and not os.path.exists(labelled["x"])
        # A file the user moved leaves the browsed list.
        assert win.file_browser.get_files() == []

    def test_refusal_is_a_warning(self, window_with_dir, labelled, qtbot, bypass_password,
                                  _marks_state, monkeypatch):
        win, _media_dir = window_with_dir
        win.open_file_list(build_file_list(labelled["csv"], config.file_types))
        warnings = []
        monkeypatch.setattr(win.app_actions, "warn", lambda msg, *a, **kw: warnings.append(msg))

        win.file_marks_ctrl.move_to_record_folder(media_path=labelled["x"])

        assert warnings == [_("No folder columns are set for this list.")]
        assert os.path.isfile(labelled["x"])
