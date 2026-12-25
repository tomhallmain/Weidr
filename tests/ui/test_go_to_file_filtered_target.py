"""UI tests for Go To File on an existing file the window's file filter hides:
MediaNavigator.go_to_file(prompt_if_filtered=True), its dialog choices, and
file_filter_hiding (the MCP counterpart). Without the flag the search behaves
as it always has."""
import os

import pytest
from PySide6.QtWidgets import QMessageBox

from Weidr.compare.compare_manager import CompareManager
from Weidr.utils.constants import SortBy
from Weidr.utils.translations import _


@pytest.fixture
def no_prevalidation(monkeypatch):
    monkeypatch.setattr(CompareManager, "skip_media", lambda self, p: False)


@pytest.fixture
def temp_canvas_calls(monkeypatch):
    opened = []
    monkeypatch.setattr(
        "Weidr.ui.image.media_details.MediaDetails.open_temp_media_canvas",
        lambda **kwargs: opened.append(kwargs.get("media_path")),
    )
    return opened


@pytest.fixture
def filtered_window(window_with_dir, no_prevalidation):
    """The window showing img01.png with the file filter "img01" applied, so
    img02.png and img03.png exist but are not listed."""
    win, media_dir = window_with_dir
    win.sidebar_panel.file_filter_entry.setText("img01")
    win.sidebar_panel._on_set_file_filter()
    assert [os.path.basename(f) for f in win.file_browser.get_files()] == ["img01.png"]
    win.media_navigator.go_to_file(search_text=win.file_browser.get_files()[0])
    return win, media_dir


@pytest.fixture
def dialog(filtered_window, monkeypatch):
    """Replaces the window's alert; set dialog.answer to the button clicked."""
    win, _media_dir = filtered_window

    class _Dialog(list):
        answer = QMessageBox.StandardButton.Cancel

    shown = _Dialog()

    def fake_alert(title, message, kind="info", **kwargs):
        shown.append({"title": title, "message": message, "kind": kind, **kwargs})
        return shown.answer

    monkeypatch.setattr(win.notification_ctrl, "alert", fake_alert)
    return shown


def _current(win):
    return os.path.basename(win.media_navigator.get_active_media_filepath() or "")


def _filter_to_img03(win):
    """Filter "img03": the name-closest listed file to img01.png is img03.png."""
    win.sidebar_panel.file_filter_entry.setText("img03")
    win.sidebar_panel._on_set_file_filter()
    win.media_navigator.go_to_file(search_text=win.file_browser.get_files()[0])


class TestPromptIfFiltered:
    def test_dialog_names_the_file_and_the_filter(self, filtered_window, dialog, temp_canvas_calls):
        win, media_dir = filtered_window
        win.media_navigator.go_to_file(
            search_text=os.path.join(media_dir, "img03.png"), exact_match=False,
            prompt_if_filtered=True,
        )
        assert len(dialog) == 1
        assert dialog[0]["title"] == _("File hidden by filter")
        assert dialog[0]["message"] == _('{0} is hidden by the current file filter "{1}".').format(
            "img03.png", "img01")
        assert dialog[0]["kind"] == "askyesnocancel"
        assert dialog[0]["yes_text"] == _("Clear filter and go to it")
        assert dialog[0]["no_text"] == _("Open in viewer window")

    def test_clear_filter_and_go_to_it(self, filtered_window, dialog, temp_canvas_calls):
        win, media_dir = filtered_window
        dialog.answer = QMessageBox.StandardButton.Yes

        result = win.media_navigator.go_to_file(
            search_text="img03.png", exact_match=False, prompt_if_filtered=True,
        )

        assert result is True
        assert not win.file_browser.filter
        assert win.sidebar_panel.file_filter_entry.text() == ""
        assert len(win.file_browser.get_files()) == 3
        assert _current(win) == "img03.png"
        assert temp_canvas_calls == []

    def test_open_in_viewer_window_keeps_the_filter(self, filtered_window, dialog, temp_canvas_calls):
        win, media_dir = filtered_window
        dialog.answer = QMessageBox.StandardButton.No
        target = os.path.join(media_dir, "img03.png")

        result = win.media_navigator.go_to_file(
            search_text=target, exact_match=False, prompt_if_filtered=True,
        )

        assert result is True
        assert temp_canvas_calls == [target]
        assert win.file_browser.filter == "img01"
        assert _current(win) == "img01.png"

    def test_cancel_changes_nothing(self, filtered_window, dialog, temp_canvas_calls):
        win, media_dir = filtered_window

        result = win.media_navigator.go_to_file(
            search_text="img03.png", exact_match=False, prompt_if_filtered=True,
        )

        assert result is False
        assert temp_canvas_calls == []
        assert win.file_browser.filter == "img01"
        assert _current(win) == "img01.png"
        assert win.file_browser.current_file().endswith("img01.png")

    def test_closest_is_not_applied_to_a_filtered_target(self, filtered_window, dialog, temp_canvas_calls):
        """With closest on, the old path lands on the nearest listed file;
        a target the filter hides goes to the dialog instead."""
        win, media_dir = filtered_window
        _filter_to_img03(win)
        result = win.media_navigator.go_to_file(
            search_text="img01.png", exact_match=False, closest_sort_by=SortBy.NAME,
            prompt_if_filtered=True,
        )
        assert result is False  # cancelled
        assert len(dialog) == 1
        assert temp_canvas_calls == []

    def test_listed_target_is_unaffected(self, filtered_window, dialog, temp_canvas_calls):
        win, media_dir = filtered_window
        win.media_navigator.go_to_file(
            search_text="img01.png", exact_match=False, prompt_if_filtered=True,
        )
        assert dialog == []
        assert _current(win) == "img01.png"

    def test_partial_name_is_unaffected(self, filtered_window, dialog, temp_canvas_calls):
        """Text that names no existing file keeps the name-matching search."""
        win, media_dir = filtered_window
        result = win.media_navigator.go_to_file(
            search_text="img0", exact_match=False, prompt_if_filtered=True,
        )
        assert dialog == []
        assert result is True
        assert _current(win) == "img01.png"


class TestWithoutTheFlag:
    """Automatic callers (previous-file restore, return to browsing, ...)
    don't pass prompt_if_filtered and keep the existing behaviour."""

    def test_filtered_target_opens_in_temp_canvas_without_a_dialog(
        self, filtered_window, dialog, temp_canvas_calls,
    ):
        win, media_dir = filtered_window
        result = win.media_navigator.go_to_file(search_text="img03.png", exact_match=False)
        assert result is True
        assert dialog == []
        assert [os.path.basename(p) for p in temp_canvas_calls] == ["img03.png"]
        assert win.file_browser.filter == "img01"

    def test_closest_still_lands_on_a_listed_file(self, filtered_window, dialog, temp_canvas_calls):
        win, media_dir = filtered_window
        _filter_to_img03(win)
        result = win.media_navigator.go_to_file(
            search_text="img01.png", exact_match=False, closest_sort_by=SortBy.NAME,
        )
        assert result is True
        assert dialog == []
        assert temp_canvas_calls == []
        assert _current(win) == "img03.png"


class TestFileFilterHiding:
    def test_reports_the_filter_for_a_hidden_file(self, filtered_window):
        win, media_dir = filtered_window
        assert win.media_navigator.file_filter_hiding(os.path.join(media_dir, "img02.png")) == "img01"

    def test_none_for_a_listed_file(self, filtered_window):
        win, media_dir = filtered_window
        assert win.media_navigator.file_filter_hiding(os.path.join(media_dir, "img01.png")) is None

    def test_none_without_a_filter(self, window_with_dir):
        win, media_dir = window_with_dir
        assert win.media_navigator.file_filter_hiding(os.path.join(media_dir, "img02.png")) is None

    def test_cursor_kept(self, filtered_window):
        win, media_dir = filtered_window
        before = win.file_browser.current_file()
        win.media_navigator.file_filter_hiding(os.path.join(media_dir, "img02.png"))
        assert win.file_browser.current_file() == before
