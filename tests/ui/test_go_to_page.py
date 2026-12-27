"""Go To Page in the Go To File dialog, down to the displayed document."""

from __future__ import annotations

from unittest.mock import MagicMock

import pytest
from PySide6.QtCore import Qt

from Weidr.ui.files.go_to_file_qt import GoToFile


@pytest.fixture
def dialog(window_with_dir, qtbot, monkeypatch):
    win, _media_dir = window_with_dir
    actions = MagicMock()
    monkeypatch.setattr(GoToFile, "_app_actions", property(lambda self: actions))
    dlg = GoToFile(win, actions)
    qtbot.addWidget(dlg)
    dlg.show()
    qtbot.waitExposed(dlg)
    yield dlg
    dlg.close()


class TestDialog:
    def test_closes_after_going_to_the_page(self, dialog):
        dialog._app_actions.go_to_page.return_value = True
        dialog._page_entry.setText("87")
        dialog.go_to_page()
        dialog._app_actions.go_to_page.assert_called_once_with(87)
        assert not dialog.isVisible()

    def test_text_that_is_no_number_warns(self, dialog):
        dialog._page_entry.setText("abc")
        dialog.go_to_page()
        dialog._app_actions.warn.assert_called_once()
        dialog._app_actions.go_to_page.assert_not_called()
        assert dialog.isVisible()

    def test_enter_does_not_trigger_the_file_search(self, dialog, qtbot):
        dialog._app_actions.go_to_page.return_value = False
        dialog._search_entry.setText("img01.png")
        dialog._page_entry.setText("999")
        dialog._page_entry.setFocus()
        qtbot.waitUntil(lambda: dialog.focusWidget() is dialog._page_entry)
        # Outlast the dialog's own delayed focus on the search entry.
        qtbot.wait(20)
        dialog._page_entry.setFocus()
        qtbot.keyClick(dialog._page_entry, Qt.Key.Key_Return)
        dialog._app_actions.go_to_page.assert_called_once_with(999)
        dialog._app_actions.go_to_file.assert_not_called()


class TestNavigator:
    @pytest.fixture
    def navigator(self, window_with_dir, monkeypatch):
        win, _media_dir = window_with_dir
        go = MagicMock(return_value=True)
        monkeypatch.setattr(win.media_frame, "pdf_page_count", lambda: 10)
        monkeypatch.setattr(win.media_frame, "pdf_go_to_page", go)
        return win.media_navigator, go

    def test_page_is_one_based(self, navigator):
        nav, go = navigator
        assert nav.go_to_page(10) is True
        go.assert_called_once_with(9)

    @pytest.mark.parametrize("page", [0, 11])
    def test_out_of_range_is_refused(self, navigator, page):
        nav, go = navigator
        assert nav.go_to_page(page) is False
        go.assert_not_called()

    def test_refused_without_a_document(self, window_with_dir):
        win, _media_dir = window_with_dir
        assert win.media_navigator.go_to_page(1) is False
