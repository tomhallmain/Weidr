"""UI tests for FileActionsWindow (history list, filters, delete rows)."""

from datetime import datetime
import re

import pytest
from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication, QComboBox, QLabel, QPushButton

from Weidr.files.file_action import FileAction
from Weidr.ui.files.file_actions_window_qt import FileActionsWindow
from Weidr.utils.constants import FileActionKind
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils

_tr = _


def _label_texts(widget) -> list[str]:
    return [lbl.text() for lbl in widget.findChildren(QLabel) if lbl.text()]


def _seed_history() -> None:
    FileAction.action_history.clear()
    FileAction.action_history.extend(
        [
            FileAction(
                Utils.move_file,
                "/browse/out",
                original_marks=["/browse/in/moved.png"],
                new_files=["/browse/out/moved.png"],
                auto=False,
                timestamp=datetime(2025, 6, 1, 10, 0, 0),
            ),
            FileAction(
                Utils.copy_file,
                "/browse/copy",
                original_marks=["/browse/in/copied.png"],
                new_files=["/browse/copy/copied.png"],
                auto=False,
                timestamp=datetime(2025, 6, 1, 11, 0, 0),
            ),
            FileAction(
                Utils.move_file,
                "/browse/auto_out",
                original_marks=["/browse/in/auto_moved.png"],
                new_files=["/browse/auto_out/auto_moved.png"],
                auto=True,
                timestamp=datetime(2025, 6, 1, 12, 0, 0),
            ),
        ]
    )
    FileAction.add_delete_action("/browse/in/removed.jpg", auto=False)


@pytest.fixture
def file_actions_window(window_with_dir, qtbot, monkeypatch):
    """Open FileActionsWindow with history seeded and heavy callbacks stubbed."""
    win, _ = window_with_dir
    _seed_history()

    monkeypatch.setattr(
        "Weidr.ui.image.media_details.MediaDetails.open_temp_media_canvas",
        lambda **_kwargs: None,
    )
    monkeypatch.setattr(
        "Weidr.files.marked_files.MarkedFiles.move_marks_to_dir_static",
        lambda **_kwargs: None,
    )

    win.window_launcher.open_file_actions_window()
    qtbot.waitUntil(
        lambda: FileActionsWindow._instance is not None
        and FileActionsWindow._instance.isVisible(),
        timeout=5000,
    )
    actions_win = FileActionsWindow._instance
    qtbot.addWidget(actions_win)
    yield actions_win, win
    try:
        actions_win.close()
        actions_win.deleteLater()
    finally:
        FileActionsWindow._instance = None
        app = QApplication.instance()
        if app is not None:
            app.processEvents()


def _set_combo_by_data(combo: QComboBox, target_data) -> None:
    """Select the combo item whose userData equals target_data."""
    for i in range(combo.count()):
        if combo.itemData(i) == target_data:
            combo.setCurrentIndex(i)
            return
    raise ValueError(f"No combo item with data {target_data!r}")


class TestFileActionsWindowOpen:
    def test_open_file_actions_window_shows_history_entries(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        qtbot.waitUntil(
            lambda: any("moved.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )
        texts = _label_texts(actions_win)
        assert any("moved.png" in t for t in texts)
        assert any("copied.png" in t for t in texts)
        assert any("removed.jpg" in t for t in texts)
        assert any(t == _tr("Delete") for t in texts)
        assert any(t == _tr("Move") for t in texts)
        assert any(t == _tr("Copy") for t in texts)

    def test_initiator_combo_has_any_user_auto_options(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        combo = actions_win._initiator_combo
        labels = [combo.itemText(i) for i in range(combo.count())]
        assert _tr("Any") in labels
        assert _tr("User") in labels
        assert _tr("Auto") in labels
        assert combo.count() == 3


class TestFileActionsWindowFilters:
    def test_delete_type_filter_shows_only_delete_rows(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        _set_combo_by_data(actions_win._type_combo, FileActionKind.DELETE)

        qtbot.waitUntil(
            lambda: any("removed.jpg" in t for t in _label_texts(actions_win))
            and not any("moved.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )

    def test_move_type_filter_shows_only_move_rows(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        _set_combo_by_data(actions_win._type_combo, FileActionKind.MOVE)

        qtbot.waitUntil(
            lambda: any("moved.png" in t for t in _label_texts(actions_win))
            and not any("copied.png" in t for t in _label_texts(actions_win))
            and not any("removed.jpg" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )

    def test_copy_type_filter_shows_only_copy_rows(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        _set_combo_by_data(actions_win._type_combo, FileActionKind.COPY)

        qtbot.waitUntil(
            lambda: any("copied.png" in t for t in _label_texts(actions_win))
            and not any("moved.png" in t for t in _label_texts(actions_win))
            and not any("removed.jpg" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )

    def test_user_initiator_filter_shows_only_user_rows(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        qtbot.waitUntil(
            lambda: any("moved.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )
        _set_combo_by_data(actions_win._initiator_combo, False)

        qtbot.waitUntil(
            lambda: any("moved.png" in t for t in _label_texts(actions_win))
            and not any("auto_moved.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )
        texts = _label_texts(actions_win)
        assert any("copied.png" in t for t in texts)
        assert any("removed.jpg" in t for t in texts)

    def test_auto_initiator_filter_shows_only_auto_rows(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        qtbot.waitUntil(
            lambda: any("moved.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )
        _set_combo_by_data(actions_win._initiator_combo, True)

        qtbot.waitUntil(
            lambda: any("auto_moved.png" in t for t in _label_texts(actions_win))
            and not any("copied.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )
        texts = _label_texts(actions_win)
        assert not any("moved.png" == t for t in texts)
        assert not any("removed.jpg" in t for t in texts)

    def test_any_initiator_filter_restores_all_rows(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        _set_combo_by_data(actions_win._initiator_combo, True)
        qtbot.waitUntil(
            lambda: not any("copied.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )
        _set_combo_by_data(actions_win._initiator_combo, None)

        qtbot.waitUntil(
            lambda: any("copied.png" in t for t in _label_texts(actions_win))
            and any("auto_moved.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )

    def test_initiator_filter_label_shown_for_user_filter(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        _set_combo_by_data(actions_win._initiator_combo, False)
        app = QApplication.instance()
        if app is not None:
            app.processEvents()
        assert actions_win._filter_label.isVisible()
        assert _tr("user only") in actions_win._filter_label.text()

    def test_initiator_filter_label_shown_for_auto_filter(
        self, file_actions_window, qtbot
    ):
        actions_win, _app_win = file_actions_window
        _set_combo_by_data(actions_win._initiator_combo, True)
        app = QApplication.instance()
        if app is not None:
            app.processEvents()
        assert actions_win._filter_label.isVisible()
        assert _tr("auto only") in actions_win._filter_label.text()

    def test_clear_history_resets_initiator_filter(self, file_actions_window, qtbot):
        actions_win, _app_win = file_actions_window
        _set_combo_by_data(actions_win._initiator_combo, True)
        qtbot.waitUntil(
            lambda: not any("copied.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )

        actions_win._clear_action_history()
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

        assert actions_win._initiator_filter is None
        assert actions_win._initiator_combo.currentIndex() == 0

    def test_clear_history_empties_the_list(self, file_actions_window, qtbot):
        actions_win, _app_win = file_actions_window
        qtbot.waitUntil(
            lambda: any("moved.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )

        actions_win._clear_action_history()
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

        assert len(FileAction.action_history) == 0
        qtbot.waitUntil(
            lambda: not any("moved.png" in t for t in _label_texts(actions_win)),
            timeout=2000,
        )

    def test_clear_history_prompts_for_confirmation(
        self, file_actions_window, qtbot, monkeypatch
    ):
        """A confirmation must actually be shown before clearing -- not just
        skipped by the autouse ui_block_alert_dialogs fixture, which patches
        the dialog to always answer True regardless of whether it was really
        asked. Clearing history is permanent (no undo), so this must never
        be a silent, no-warning action."""
        actions_win, app_win = file_actions_window
        qtbot.waitUntil(
            lambda: any("moved.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )
        calls = []
        monkeypatch.setattr(
            app_win.app_actions,
            "alert",
            lambda *a, **k: calls.append((a, k)) or True,
        )

        actions_win._clear_action_history()

        assert len(calls) == 1
        assert calls[0][1].get("kind") == "askyesno"
        assert len(FileAction.action_history) == 0

    def test_clear_history_skipped_if_confirmation_declined(
        self, file_actions_window, qtbot, monkeypatch
    ):
        actions_win, app_win = file_actions_window
        qtbot.waitUntil(
            lambda: any("moved.png" in t for t in _label_texts(actions_win)),
            timeout=3000,
        )
        assert FileAction.action_history  # sanity: something to clear
        monkeypatch.setattr(app_win.app_actions, "alert", lambda *a, **k: False)

        actions_win._clear_action_history()

        assert len(FileAction.action_history) > 0

    def test_clear_history_noop_when_already_empty(
        self, file_actions_window, monkeypatch
    ):
        """No history to clear -- must not prompt for nothing."""
        actions_win, app_win = file_actions_window
        FileAction.action_history.clear()
        calls = []
        monkeypatch.setattr(
            app_win.app_actions, "alert", lambda *a, **k: calls.append((a, k)) or True
        )

        actions_win._clear_action_history()  # must not raise

        assert calls == []


def _bulk_move(count: int, target: str = "/browse/bulk") -> FileAction:
    return FileAction(
        Utils.move_file,
        target,
        original_marks=[f"/browse/in/bulk_{i:04d}.png" for i in range(count)],
        new_files=[f"{target}/bulk_{i:04d}.png" for i in range(count)],
        auto=False,
        timestamp=datetime(2025, 6, 1, 13, 0, 0),
    )


def _settle() -> None:
    """Run the deleteLater() calls from the window's clear_layout()."""
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)
    QApplication.processEvents()


def _bulk_row_count(widget) -> int:
    return sum(1 for t in _label_texts(widget) if t.startswith("bulk_"))


def _show_more_buttons(widget) -> list[QPushButton]:
    # Match the whole translated template: a locale may put a placeholder
    # first (de: "{0} weitere anzeigen ..."), leaving no literal prefix.
    pattern = re.compile(
        re.escape(_tr("Show {0} more ({1} hidden)"))
        .replace(re.escape("{0}"), r"\d+")
        .replace(re.escape("{1}"), r"\d+")
        + r"\Z"
    )
    return [b for b in widget.findChildren(QPushButton) if pattern.match(b.text())]


class TestFileActionsWindowFileRowCap:
    """A multi-file action shows a limited number of file rows so a large
    mark move cannot stall opening the window."""

    def test_large_move_shows_capped_rows_and_full_count(self, file_actions_window):
        actions_win, _app_win = file_actions_window
        total = 250
        FileAction.action_history.insert(0, _bulk_move(total))
        actions_win._refresh_filtered_history()
        _settle()

        cap = FileActionsWindow.INITIAL_FILE_ROWS_PER_ACTION
        assert _bulk_row_count(actions_win) == cap
        assert any(_tr(" ({0} files)").format(total) in t for t in _label_texts(actions_win))
        buttons = _show_more_buttons(actions_win)
        assert [b.text() for b in buttons] == [
            _tr("Show {0} more ({1} hidden)").format(
                FileActionsWindow.FILE_ROWS_PAGE_SIZE, total - cap
            )
        ]
        # Single-file actions are unaffected.
        assert any("copied.png" in t for t in _label_texts(actions_win))

    def test_show_more_expands_until_all_rows_shown(self, file_actions_window):
        actions_win, _app_win = file_actions_window
        total = 250
        FileAction.action_history.insert(0, _bulk_move(total))
        actions_win._refresh_filtered_history()
        _settle()

        expected = FileActionsWindow.INITIAL_FILE_ROWS_PER_ACTION
        while _show_more_buttons(actions_win):
            _show_more_buttons(actions_win)[0].click()
            _settle()
            expected = min(total, expected + FileActionsWindow.FILE_ROWS_PAGE_SIZE)
            assert _bulk_row_count(actions_win) == expected
        assert _bulk_row_count(actions_win) == total

    def test_expansion_is_per_action(self, file_actions_window):
        """FileAction equality is (action, target); two moves to the same
        directory still expand independently."""
        actions_win, _app_win = file_actions_window
        first, second = _bulk_move(50), _bulk_move(50)
        FileAction.action_history.insert(0, first)
        FileAction.action_history.insert(0, second)
        actions_win._refresh_filtered_history()
        _settle()

        cap = FileActionsWindow.INITIAL_FILE_ROWS_PER_ACTION
        assert _bulk_row_count(actions_win) == 2 * cap
        _show_more_buttons(actions_win)[0].click()
        _settle()

        assert _bulk_row_count(actions_win) == 50 + cap
        assert len(_show_more_buttons(actions_win)) == 1


class TestFileActionsWindowExport:
    def _export_button(self, actions_win):
        return next(b for b in actions_win.findChildren(QPushButton)
                    if b.text() == _tr("Export CSV"))

    def test_export_writes_the_history_to_the_chosen_file(
        self, file_actions_window, monkeypatch, tmp_path
    ):
        actions_win, _app_win = file_actions_window
        path = tmp_path / "history.csv"
        monkeypatch.setattr(
            "Weidr.ui.files.file_actions_window_qt.QFileDialog.getSaveFileName",
            lambda *a, **k: (str(path), ""),
        )
        self._export_button(actions_win).click()
        lines = path.read_text(encoding="utf-8").strip().splitlines()
        assert lines[0] == ",".join(FileAction.EXPORT_COLUMNS)
        assert len(lines) == 1 + len(FileAction.action_history)

    def test_cancelled_dialog_writes_nothing(
        self, file_actions_window, monkeypatch
    ):
        actions_win, _app_win = file_actions_window
        exported = []
        monkeypatch.setattr(
            "Weidr.ui.files.file_actions_window_qt.QFileDialog.getSaveFileName",
            lambda *a, **k: ("", ""),
        )
        monkeypatch.setattr(FileAction, "export_history_csv",
                            staticmethod(lambda path: exported.append(path) or 0))
        self._export_button(actions_win).click()
        assert exported == []
