"""
Location filter dialog for group results.

Narrows the groups shown to those whose files sit in two or more locations
(folders at a chosen range of directory levels under the compare's base
directory), with a live preview of the locations and spanning groups the
current setting finds.
"""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QGridLayout, QHBoxLayout, QLabel, QListWidget,
    QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from Weidr.compare.group_locations import LocationFilter, location_label
from lib.multi_display_qt import SmartDialog
from Weidr.ui.app_style import AppStyle
from Weidr.utils.translations import _


MAX_LEVEL = 64


class GroupLocationFilterDialog(SmartDialog):
    """Modal dialog that edits and applies the compare's location filter.

    compare_manager needs get_location_filter(), preview_location_filter()
    and set_location_filter().
    """

    def __init__(self, parent: QWidget, compare_manager) -> None:
        super().__init__(
            parent=parent,
            position_parent=parent,
            title=_("Location Filter"),
            geometry="460x460",
            center=True,
        )
        self._cm = compare_manager
        self._build_ui(compare_manager.get_location_filter() or LocationFilter())
        QShortcut(QKeySequence(Qt.Key_Escape), self).activated.connect(self.reject)
        self._update_preview()

    def _build_ui(self, current: LocationFilter) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 20, 20, 20)
        outer.setSpacing(10)

        def lbl(text: str) -> QLabel:
            label = QLabel(text)
            label.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
            return label

        self._enabled_check = QCheckBox(_("Show only groups spanning two or more locations"))
        self._enabled_check.setChecked(current.enabled)
        outer.addWidget(self._enabled_check)

        explanation = lbl(_("A file's location is its folders at these levels under the "
                            "compare's base directory; level 1 is the base directory's "
                            "immediate subfolders."))
        explanation.setWordWrap(True)
        outer.addWidget(explanation)

        grid = QGridLayout()
        grid.setSpacing(8)
        grid.addWidget(lbl(_("From level:")), 0, 0)
        self._start_spin = QSpinBox()
        self._start_spin.setRange(1, MAX_LEVEL)
        self._start_spin.setValue(current.start_level)
        grid.addWidget(self._start_spin, 0, 1)

        grid.addWidget(lbl(_("To level:")), 1, 0)
        self._end_spin = QSpinBox()
        self._end_spin.setRange(current.start_level, MAX_LEVEL)
        self._end_spin.setValue(current.end_level or current.start_level)
        grid.addWidget(self._end_spin, 1, 1)
        self._all_levels_check = QCheckBox(_("All deeper levels"))
        self._all_levels_check.setChecked(current.end_level is None)
        self._end_spin.setEnabled(current.end_level is not None)
        grid.addWidget(self._all_levels_check, 1, 2)
        grid.setColumnStretch(3, 1)
        outer.addLayout(grid)

        self._summary_label = lbl("")
        outer.addWidget(self._summary_label)
        self._locations_list = QListWidget()
        outer.addWidget(self._locations_list, 1)

        btn_row = QHBoxLayout()
        self._ok_btn = QPushButton(_("Apply"))
        self._ok_btn.setDefault(True)
        self._ok_btn.clicked.connect(self._on_apply)
        btn_row.addWidget(self._ok_btn)
        cancel_btn = QPushButton(_("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        btn_row.addStretch()
        outer.addLayout(btn_row)

        self._start_spin.valueChanged.connect(self._on_start_changed)
        self._end_spin.valueChanged.connect(self._update_preview)
        self._all_levels_check.toggled.connect(self._on_all_levels_toggled)

    def _on_start_changed(self, value: int) -> None:
        # Raising the minimum also raises the value when it falls below it.
        self._end_spin.setMinimum(value)
        self._update_preview()

    def _on_all_levels_toggled(self, checked: bool) -> None:
        self._end_spin.setEnabled(not checked)
        self._update_preview()

    def current_filter(self) -> LocationFilter:
        """The filter the dialog's controls describe."""
        start = self._start_spin.value()
        end: Optional[int] = None if self._all_levels_check.isChecked() else self._end_spin.value()
        return LocationFilter(enabled=self._enabled_check.isChecked(),
                              start_level=start, end_level=end)

    def _update_preview(self) -> None:
        location_filter = self.current_filter()
        preview = self._cm.preview_location_filter(location_filter)
        self._locations_list.clear()
        if preview is None or preview.total_groups == 0:
            self._summary_label.setText(_("No group results to preview."))
            return
        self._summary_label.setText(
            _("{0} of {1} groups span two or more of these {2} locations:").format(
                preview.spanning_groups, preview.total_groups, len(preview.locations)))
        for location, count in preview.locations:
            self._locations_list.addItem(
                _("{0} — {1} files").format(location_label(location, location_filter), count))

    def _on_apply(self) -> None:
        self._cm.set_location_filter(self.current_filter())
        self.accept()
