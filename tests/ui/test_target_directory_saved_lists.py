"""Saved file lists in the Target Directories window, and the Go To File
dialog's related-file search over a picked list."""
from __future__ import annotations

import pytest

from Weidr.files.file_list_settings import list_state, save_setup
from Weidr.files.file_list_source import ListSort, build_file_list
from tests.ui.app_window_fixtures import make_png
from Weidr.ui.files.go_to_file_qt import GoToFile
from Weidr.ui.files.target_directory_window_qt import TargetDirectoryWindow
from Weidr.utils.config import config


@pytest.fixture
def saved(tmp_path):
    """A saved setup of a CSV listing two related files and one other."""
    folder = tmp_path / "listed"
    folder.mkdir()
    paths = {name: str(folder / name) for name in ("abc_1.png", "abc_2.png", "xyz.png")}
    for path in paths.values():
        make_png(path)
    csv_path = tmp_path / "list.csv"
    csv_path.write_text("path\n" + "\n".join(paths.values()) + "\n", encoding="utf-8", newline="")
    state = list_state(build_file_list(str(csv_path), config.file_types), ListSort())
    save_setup(state)
    return {"state": state, **paths}


def _picker(win, qtbot, **kwargs) -> TargetDirectoryWindow:
    picker = TargetDirectoryWindow(win, **kwargs)
    qtbot.addWidget(picker)
    return picker


class TestTargetDirectorySavedLists:
    def test_not_offered_without_a_list_callback(self, window_with_dir, saved, qtbot):
        win, _media_dir = window_with_dir
        assert _picker(win, qtbot, callback=lambda d: None)._lists_section.isHidden()

    def test_hidden_without_saved_lists(self, window_with_dir, qtbot):
        win, _media_dir = window_with_dir
        picker = _picker(win, qtbot, list_callback=lambda fl, st: None)
        assert picker._lists_section.isHidden()

    def test_picking_a_saved_list_gives_the_list(self, window_with_dir, saved, qtbot):
        win, _media_dir = window_with_dir
        picked = []
        picker = _picker(win, qtbot, list_callback=lambda fl, st: picked.append((fl, st)))
        assert not picker._lists_section.isHidden()

        picker._open_saved_list_and_close(saved["state"])

        assert len(picked) == 1
        file_list, state = picked[0]
        assert set(file_list.paths) == {saved["abc_1.png"], saved["abc_2.png"], saved["xyz.png"]}
        assert state["list_path"] == saved["state"]["list_path"]


class TestGoToFileOverAList:
    @pytest.fixture
    def go_to_file(self, window_with_dir, qtbot, monkeypatch):
        win, _media_dir = window_with_dir
        monkeypatch.setattr(config, "directories_to_search_for_related_images", [], raising=False)
        monkeypatch.setattr(GoToFile, "save_persisted_data", staticmethod(lambda: None))
        dialog = GoToFile(win, win.app_actions)
        qtbot.addWidget(dialog)
        return dialog

    def _results(self, dialog):
        return [dialog._results_list.item(i).text() for i in range(dialog._results_list.count())]

    def test_related_files_are_searched_in_the_list(self, go_to_file, saved):
        go_to_file._base_id_entry.setText("abc")
        file_list = build_file_list(saved["state"]["list_path"], config.file_types)

        go_to_file._on_target_list_selected(file_list, saved["state"])

        assert self._results(go_to_file) == [saved["abc_1.png"], saved["abc_2.png"]]
        assert go_to_file._target_list is file_list

    def test_editing_the_field_returns_to_a_directory(self, go_to_file, saved, tmp_path):
        file_list = build_file_list(saved["state"]["list_path"], config.file_types)
        go_to_file._on_target_list_selected(file_list, saved["state"])

        go_to_file._target_dir_entry.textEdited.emit(str(tmp_path))

        assert go_to_file._target_list is None
