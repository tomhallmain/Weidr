"""UI tests for the File List dialog (ui/files/file_list_dialog_qt.py), its
button in the Recent Directories window, and AppWindow.open_file_list() /
close_file_list()."""
from __future__ import annotations

import os

import pytest
from PySide6.QtWidgets import QDialog, QPushButton

from files.file_list_source import ListSort, build_file_list
from tests.ui.app_window_fixtures import _teardown_app_window, make_png
from ui.app_window.window_manager import WindowManager
from ui.files.file_list_dialog_qt import FileListDialog
from ui.files.recent_directory_window_qt import RecentDirectoryWindow
from utils.app_info_cache import app_info_cache
from utils.config import config
from utils.constants import Mode, Sort, SortBy
from utils.translations import _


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

    @pytest.mark.parametrize("kwargs", [
        {"run_compare_media": ""},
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
        monkeypatch.setattr("ui.files.file_list_dialog_qt.QFileDialog.getSaveFileName",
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
        from files.file_list_settings import OPEN_LISTS_KEY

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
            "secondary": False, "base_dir": media_dir,
        }]

    def test_thumbnails_show_the_record(self, window_with_dir, listed):
        from files.file_list_source import record_tooltip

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

