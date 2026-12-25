"""UI tests for the clear-all button of DirectoryPickerDialog, exercised
through RecentDirectoryWindow: clearing the whole list must be confirmed."""
from __future__ import annotations

import os

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QPushButton

from Weidr.files.recent_directories import RecentDirectories
from Weidr.ui.files.recent_directory_window_qt import RecentDirectoryWindow
from Weidr.utils.translations import _


@pytest.fixture(autouse=True)
def _isolated_recent_directories():
    saved = RecentDirectories.directories[:]
    yield
    RecentDirectories.directories = saved


@pytest.fixture
def recent_dirs(tmp_path):
    dirs = []
    for name in ("alpha", "beta", "gamma"):
        d = tmp_path / name
        d.mkdir()
        dirs.append(os.path.normpath(str(d)))
    return dirs


@pytest.fixture
def alert_answer(monkeypatch):
    """Replace the confirmation prompt; set ``answer["value"]`` to choose the
    user's reply. Calls are recorded in ``answer["calls"]``."""
    answer = {"value": False, "calls": []}

    def _fake_alert(*args, **kwargs):
        answer["calls"].append((args, kwargs))
        return answer["value"]

    monkeypatch.setattr("Weidr.ui.files.directory_picker_dialog.qt_alert", _fake_alert)
    return answer


def _open_picker(win, qtbot, directories) -> RecentDirectoryWindow:
    RecentDirectories.directories = list(directories)
    picker = RecentDirectoryWindow(win, True, win.app_actions, base_dir=win.get_base_dir())
    qtbot.addWidget(picker)
    return picker


def _clear_all_button(picker) -> QPushButton:
    matches = [b for b in picker.findChildren(QPushButton) if b.text() == _("Clear targets")]
    assert len(matches) == 1
    return matches[0]


class TestClearAllConfirmation:
    def test_declining_keeps_every_directory(
        self, window_with_dir, qtbot, recent_dirs, alert_answer
    ):
        win, _media_dir = window_with_dir
        picker = _open_picker(win, qtbot, recent_dirs)
        alert_answer["value"] = False

        qtbot.mouseClick(_clear_all_button(picker), Qt.LeftButton)

        assert len(alert_answer["calls"]) == 1
        assert RecentDirectories.directories == recent_dirs
        assert picker._filtered_dirs == recent_dirs

    def test_confirming_clears_the_list(
        self, window_with_dir, qtbot, recent_dirs, alert_answer
    ):
        win, _media_dir = window_with_dir
        picker = _open_picker(win, qtbot, recent_dirs)
        alert_answer["value"] = True

        qtbot.mouseClick(_clear_all_button(picker), Qt.LeftButton)

        assert len(alert_answer["calls"]) == 1
        assert RecentDirectories.directories == []
        assert picker._filtered_dirs == []

    def test_prompt_is_yes_no_defaulting_to_no_and_states_the_count(
        self, window_with_dir, qtbot, recent_dirs, alert_answer
    ):
        win, _media_dir = window_with_dir
        picker = _open_picker(win, qtbot, recent_dirs)

        qtbot.mouseClick(_clear_all_button(picker), Qt.LeftButton)

        (args, kwargs), = alert_answer["calls"]
        assert args[0] is picker
        assert args[2] == _(
            "Remove all {0} directories from this list? This cannot be undone."
        ).format(len(recent_dirs))
        assert kwargs["kind"] == "askyesno"
        # Enter on the prompt must decline: the action cannot be undone.
        assert kwargs["default_no"] is True

    def test_empty_list_does_not_prompt(self, window_with_dir, qtbot, alert_answer):
        win, _media_dir = window_with_dir
        picker = _open_picker(win, qtbot, [])

        qtbot.mouseClick(_clear_all_button(picker), Qt.LeftButton)

        assert alert_answer["calls"] == []
        assert RecentDirectories.directories == []
