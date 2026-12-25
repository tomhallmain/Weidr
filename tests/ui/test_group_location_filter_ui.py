"""
UI for the group location filter: the dialog, the sidebar button that opens
it, the group count label, and the move flow's removal from hidden groups.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QWidget

from Weidr.compare.compare_manager import CompareManager
from Weidr.compare.group_locations import LocationFilter, LocationPreview, location_label
from Weidr.ui.compare.group_location_filter_dialog_qt import GroupLocationFilterDialog
from Weidr.utils.constants import Mode
from Weidr.utils.translations import _


class _StubCompareManager:
    def __init__(self, location_filter=LocationFilter(), preview=None):
        self._filter = location_filter
        self._preview = preview
        self.previewed = []
        self.applied = []

    def get_location_filter(self):
        return self._filter

    def preview_location_filter(self, location_filter):
        self.previewed.append(location_filter)
        return self._preview

    def set_location_filter(self, location_filter):
        self.applied.append(location_filter)


_PREVIEW = LocationPreview(locations=[("A", 3), ("", 1)], spanning_groups=2, total_groups=5)


@pytest.fixture
def parent(qtbot):
    widget = QWidget()
    qtbot.addWidget(widget)
    return widget


def _dialog(qtbot, parent, cm):
    dlg = GroupLocationFilterDialog(parent, cm)
    qtbot.addWidget(dlg)
    return dlg


class TestGroupLocationFilterDialog:
    def test_controls_start_from_the_current_filter(self, qtbot, parent):
        cm = _StubCompareManager(LocationFilter(enabled=True, start_level=2, end_level=3), _PREVIEW)
        dlg = _dialog(qtbot, parent, cm)
        assert dlg._enabled_check.isChecked()
        assert dlg._start_spin.value() == 2
        assert dlg._end_spin.value() == 3
        assert not dlg._all_levels_check.isChecked()
        assert dlg.current_filter() == LocationFilter(enabled=True, start_level=2, end_level=3)

    def test_all_levels_filter_disables_the_end_level(self, qtbot, parent):
        cm = _StubCompareManager(LocationFilter(enabled=True, start_level=1, end_level=None), _PREVIEW)
        dlg = _dialog(qtbot, parent, cm)
        assert dlg._all_levels_check.isChecked()
        assert not dlg._end_spin.isEnabled()
        assert dlg.current_filter().end_level is None

    def test_preview_lists_locations_and_spanning_groups(self, qtbot, parent):
        dlg = _dialog(qtbot, parent, _StubCompareManager(preview=_PREVIEW))
        assert dlg._summary_label.text() == _(
            "{0} of {1} groups span two or more of these {2} locations:").format(2, 5, 2)
        items = [dlg._locations_list.item(i).text() for i in range(dlg._locations_list.count())]
        assert items == [
            _("{0} — {1} files").format("A", 3),
            _("{0} — {1} files").format(location_label("", LocationFilter()), 1),
        ]

    def test_preview_without_group_results(self, qtbot, parent):
        dlg = _dialog(qtbot, parent, _StubCompareManager(preview=None))
        assert dlg._summary_label.text() == _("No group results to preview.")
        assert dlg._locations_list.count() == 0

    def test_changing_levels_refreshes_the_preview(self, qtbot, parent):
        cm = _StubCompareManager(preview=_PREVIEW)
        dlg = _dialog(qtbot, parent, cm)
        dlg._start_spin.setValue(2)
        assert cm.previewed[-1].start_level == 2
        dlg._all_levels_check.setChecked(True)
        assert cm.previewed[-1].end_level is None
        assert not dlg._end_spin.isEnabled()

    def test_raising_the_start_level_raises_the_end_level(self, qtbot, parent):
        dlg = _dialog(qtbot, parent, _StubCompareManager(preview=_PREVIEW))
        dlg._start_spin.setValue(3)
        assert dlg._end_spin.value() == 3
        assert dlg._end_spin.minimum() == 3
        assert dlg.current_filter() == LocationFilter(enabled=False, start_level=3, end_level=3)

    def test_apply_sets_the_filter(self, qtbot, parent):
        cm = _StubCompareManager(preview=_PREVIEW)
        dlg = _dialog(qtbot, parent, cm)
        dlg._enabled_check.setChecked(True)
        dlg._end_spin.setValue(2)
        dlg._ok_btn.click()
        assert cm.applied == [LocationFilter(enabled=True, start_level=1, end_level=2)]

    def test_cancel_sets_nothing(self, qtbot, parent):
        cm = _StubCompareManager(preview=_PREVIEW)
        dlg = _dialog(qtbot, parent, cm)
        dlg._enabled_check.setChecked(True)
        dlg.reject()
        assert cm.applied == []


class TestSidebarButton:
    @pytest.mark.parametrize("mode", [Mode.GROUP, Mode.DUPLICATES])
    def test_shown_in_group_modes_and_removed_with_them(self, window, mode):
        window.mode = mode
        window.sidebar_panel.add_buttons_for_mode()
        assert "location_filter_btn" in window.sidebar_panel._dynamic_buttons
        window.sidebar_panel.remove_group_mode_buttons()
        assert "location_filter_btn" not in window.sidebar_panel._dynamic_buttons

    def test_not_shown_in_search_mode(self, window):
        window.mode = Mode.SEARCH
        window.sidebar_panel.add_buttons_for_mode()
        assert "location_filter_btn" not in window.sidebar_panel._dynamic_buttons


class TestGroupCountLabel:
    def test_total_counts_the_groups_shown(self, window, monkeypatch):
        """With the location filter hiding groups, "Group n of m" counts the
        groups in group_indexes, not every group in file_groups."""
        monkeypatch.setattr(CompareManager, "group_indexes", property(lambda self: [0, 3]))
        monkeypatch.setattr(CompareManager, "file_groups",
                            property(lambda self: {0: {}, 1: {}, 2: {}, 3: {}}))
        window.notification_ctrl.set_label_state(group_number=1, size=3)
        assert window.sidebar_panel.label_state.text() == _("GROUP_DETAILS").format(2, 2, 3)


class TestMoveRemovalFromHiddenGroups:
    def _patch(self, win, monkeypatch):
        monkeypatch.setattr(
            win.compare_manager, "capture_removal_undo_snapshot", lambda files, mode: None)
        monkeypatch.setattr(win.compare_manager, "current_match", lambda: None)
        monkeypatch.setattr(win.compare_manager, "_get_file_group_map", lambda mode: {})
        hidden_removals = []
        monkeypatch.setattr(win.compare_manager, "remove_file_from_hidden_groups",
                            lambda f: hidden_removals.append(f) or True)
        return hidden_removals

    @pytest.mark.parametrize("mode", [Mode.GROUP, Mode.DUPLICATES])
    def test_file_outside_the_shown_groups_is_removed_from_hidden_ones(
            self, window_with_dir, monkeypatch, mode):
        win, media_dir = window_with_dir
        hidden_removals = self._patch(win, monkeypatch)
        win.set_mode(mode)
        target = os.path.join(media_dir, "img01.png")
        win.file_ops_ctrl.handle_remove_files_from_groups([target])
        assert hidden_removals == [target]

    def test_search_mode_has_no_hidden_groups(self, window_with_dir, monkeypatch):
        win, media_dir = window_with_dir
        hidden_removals = self._patch(win, monkeypatch)
        win.set_mode(Mode.SEARCH)
        win.file_ops_ctrl.handle_remove_files_from_groups([os.path.join(media_dir, "img01.png")])
        assert hidden_removals == []

    def test_compare_manager_without_a_wrapper_removes_nothing(self, monkeypatch):
        # A new CompareManager can restore a primary instance from history.
        monkeypatch.setattr(CompareManager, "_primary_wrapper", lambda self: None)
        cm = CompareManager()
        assert cm.remove_file_from_hidden_groups("/nowhere.jpg") is False
        assert cm.preview_location_filter(LocationFilter()) is None
        assert cm.is_location_filter_active() is False
        assert cm.get_location_filter() is None
        cm.set_location_filter(LocationFilter(enabled=True))  # no-op, no error
