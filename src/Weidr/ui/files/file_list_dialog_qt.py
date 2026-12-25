"""
File List dialog: shows what a window is browsing, turns list mode on and
off, and sets up the list (file, path column, sort) to open in that window or
a new one. The logic lives in Weidr.files.file_list_settings.
"""
from __future__ import annotations

import os
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup, QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout,
    QLabel, QPushButton, QRadioButton, QVBoxLayout, QWidget,
)

from Weidr.files.file_list_settings import (
    FileListDraft,
    can_leave_list,
    describe_browser_state,
    leave_list_note,
    recent_lists,
)
from Weidr.files.file_list_source import ListSort, export_file_list
from lib.multi_display_qt import SmartDialog
from Weidr.ui.app_style import AppStyle
from Weidr.utils.config import config
from Weidr.utils.translations import _


class FileListDialog(SmartDialog):
    """Acts on app_window: its file_browser, base directory,
    open_file_list() and close_file_list().

    With new_window_only, the dialog only opens a list in a new window:
    app_window's own browsing state is neither shown nor changeable.

    "Run Pipeline…" runs a classifier pipeline over the list set up here, in
    its sort order; with *pipeline_name* that pipeline, without asking."""

    def __init__(self, parent: QWidget, app_window, new_window_only: bool = False,
                 pipeline_name: Optional[str] = None) -> None:
        super().__init__(
            parent=parent,
            position_parent=parent,
            title=_("File List"),
            geometry="560x520",
            center=True,
        )
        self._app = app_window
        self._new_window_only = new_window_only
        self._pipeline_name = pipeline_name
        self._fb = app_window.file_browser
        self._base_dir: Optional[str] = app_window.get_base_dir()
        self._draft = FileListDraft(config.file_types)
        self._updating = False
        self._build_ui()
        QShortcut(QKeySequence(Qt.Key_Escape), self).activated.connect(self.reject)

        # A new window starts from no list; app_window's list is its own.
        current = None if new_window_only else self._fb.file_list
        if current is not None:
            self._draft.load(current.list_path, path_column=current.path_column,
                             list_sort=self._fb.list_sort or ListSort(),
                             row_filter=(current.filter_column, current.filter_value),
                             folder_swap=(
                                 (current.folder_swap.from_column, current.folder_swap.to_column)
                                 if current.folder_swap is not None else (None, None)))
            self._file_combo.setEditText(current.list_path)
        self._refresh_controls()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(20, 20, 20, 20)
        outer.setSpacing(10)

        def lbl(text: str = "") -> QLabel:
            label = QLabel(text)
            label.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
            label.setWordWrap(True)
            return label

        self._state_label = lbl(describe_browser_state(self._fb, self._base_dir))
        outer.addWidget(self._state_label)

        browsing_list = self._fb.file_list is not None or self._fb.use_file_paths_json
        self._mode_check = QCheckBox(_("Browse a file list"))
        self._mode_check.setChecked(browsing_list or self._new_window_only)
        # Turning list mode off is only possible for a list opened here, in a
        # window with a directory to return to.
        self._mode_check.setEnabled(not self._new_window_only and (
            not browsing_list or can_leave_list(self._fb, self._base_dir)))
        self._mode_check.toggled.connect(lambda _checked: self._refresh_controls())
        outer.addWidget(self._mode_check)

        self._note_label = lbl(leave_list_note(self._fb, self._base_dir))
        self._note_label.setVisible(bool(self._note_label.text()))
        outer.addWidget(self._note_label)

        if self._new_window_only:
            self._state_label.setVisible(False)
            self._note_label.setVisible(False)

        grid = QGridLayout()
        grid.setSpacing(8)

        grid.addWidget(lbl(_("List file:")), 0, 0)
        self._file_combo = QComboBox()
        self._file_combo.setEditable(True)
        self._file_combo.setInsertPolicy(QComboBox.NoInsert)
        self._file_combo.addItems(recent_lists())
        self._file_combo.setCurrentIndex(-1)
        self._file_combo.activated.connect(lambda _i: self._load_file())
        self._file_combo.lineEdit().returnPressed.connect(self._load_file)
        grid.addWidget(self._file_combo, 0, 1)
        self._browse_btn = QPushButton(_("Browse…"))
        self._browse_btn.clicked.connect(self._browse)
        grid.addWidget(self._browse_btn, 0, 2)

        grid.addWidget(lbl(_("Path column:")), 1, 0)
        self._column_combo = QComboBox()
        self._column_combo.currentIndexChanged.connect(self._on_column_changed)
        grid.addWidget(self._column_combo, 1, 1, 1, 2)
        self._preview_label = lbl()
        grid.addWidget(self._preview_label, 2, 1, 1, 2)

        grid.addWidget(lbl(_("Sort:")), 3, 0)
        self._sort_combo = QComboBox()
        self._sort_combo.currentIndexChanged.connect(self._on_sort_changed)
        grid.addWidget(self._sort_combo, 3, 1)
        self._descending_check = QCheckBox(_("Descending"))
        self._descending_check.toggled.connect(lambda _checked: self._on_sort_changed())
        grid.addWidget(self._descending_check, 3, 2)

        grid.addWidget(lbl(_("Only rows where:")), 4, 0)
        filter_row = QHBoxLayout()
        self._filter_column_combo = QComboBox()
        self._filter_column_combo.currentIndexChanged.connect(self._on_filter_column_changed)
        filter_row.addWidget(self._filter_column_combo, 1)
        filter_row.addWidget(lbl("="))
        self._filter_value_combo = QComboBox()
        self._filter_value_combo.currentIndexChanged.connect(self._on_filter_value_changed)
        filter_row.addWidget(self._filter_value_combo, 1)
        grid.addLayout(filter_row, 4, 1, 1, 2)

        grid.addWidget(lbl(_("Move between folders:")), 5, 0)
        swap_row = QHBoxLayout()
        self._swap_from_combo = QComboBox()
        self._swap_from_combo.currentIndexChanged.connect(lambda _i: self._on_folder_swap_changed())
        swap_row.addWidget(self._swap_from_combo, 1)
        swap_row.addWidget(lbl("\u2192"))
        self._swap_to_combo = QComboBox()
        self._swap_to_combo.currentIndexChanged.connect(lambda _i: self._on_folder_swap_changed())
        swap_row.addWidget(self._swap_to_combo, 1)
        swap_tip = _("Two columns naming folders. Ctrl+Shift+F, or Move there in the media "
                     "details, moves the current file from the folder in its path named in "
                     "the first column to the folder named in the second, keeping the "
                     "folders below it: data/A/CONVERTED to data/B/CONVERTED.")
        self._swap_from_combo.setToolTip(swap_tip)
        self._swap_to_combo.setToolTip(swap_tip)
        grid.addLayout(swap_row, 5, 1, 1, 2)

        grid.addWidget(lbl(_("Open in:")), 6, 0)
        open_in = QHBoxLayout()
        self._this_window_radio = QRadioButton(_("This window"))
        self._new_window_radio = QRadioButton(_("A new window"))
        if self._new_window_only:
            self._new_window_radio.setChecked(True)
        else:
            self._this_window_radio.setChecked(True)
        group = QButtonGroup(self)
        group.addButton(self._this_window_radio)
        group.addButton(self._new_window_radio)
        open_in.addWidget(self._this_window_radio)
        open_in.addWidget(self._new_window_radio)
        open_in.addStretch()
        grid.addLayout(open_in, 6, 1, 1, 2)
        grid.setColumnStretch(1, 1)
        outer.addLayout(grid)

        self._summary_label = lbl()
        outer.addWidget(self._summary_label)
        self._copy_missing_btn = QPushButton(_("Copy missing paths"))
        self._copy_missing_btn.clicked.connect(self._copy_missing)
        outer.addWidget(self._copy_missing_btn, 0, Qt.AlignLeft)
        outer.addStretch()

        buttons = QHBoxLayout()
        self._export_btn = QPushButton(_("Export list…"))
        self._export_btn.setToolTip(_("Write the files browsed now, with their records, to a CSV file."))
        self._export_btn.setEnabled(self._fb.file_list is not None)
        self._export_btn.clicked.connect(self._export_list)
        self._export_btn.setVisible(not self._new_window_only)
        buttons.addWidget(self._export_btn)
        self._run_pipeline_btn = QPushButton(_("Run Pipeline…"))
        self._run_pipeline_btn.setToolTip(
            _("Run a classifier pipeline over the files of this list, in its sort order."))
        self._run_pipeline_btn.clicked.connect(self._run_pipeline)
        buttons.addWidget(self._run_pipeline_btn)
        self._add_to_profile_btn = QPushButton(_("Add to Profile…"))
        self._add_to_profile_btn.setToolTip(
            _("Add this list file to a profile; the profile's rules then also apply while browsing it."))
        self._add_to_profile_btn.clicked.connect(self._add_to_profile)
        buttons.addWidget(self._add_to_profile_btn)
        buttons.addStretch()
        self._apply_btn = QPushButton(_("Apply"))
        self._apply_btn.clicked.connect(self._apply)
        buttons.addWidget(self._apply_btn)
        cancel_btn = QPushButton(_("Cancel"))
        cancel_btn.clicked.connect(self.reject)
        buttons.addWidget(cancel_btn)
        outer.addLayout(buttons)

    # ------------------------------------------------------------------
    # Loading and settings
    # ------------------------------------------------------------------
    def _browse(self) -> None:
        start = os.path.dirname(self._file_combo.currentText()) or self._base_dir or ""
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Choose a file list"), start,
            _("File lists (*.csv *.tsv *.tab *.json);;All files (*)"))
        if path:
            self._file_combo.setEditText(path)
            self._load_file()

    def _load_file(self) -> None:
        self._draft.load(self._file_combo.currentText().strip())
        self._refresh_controls()

    def _on_column_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        self._draft.set_path_column(self._column_combo.itemData(index))
        self._refresh_controls()

    def _on_sort_changed(self, _index: int = 0) -> None:
        if self._updating:
            return
        self._draft.set_sort(self._sort_combo.currentData(), self._descending_check.isChecked())

    def _on_filter_column_changed(self, index: int) -> None:
        if self._updating or index < 0:
            return
        column = self._filter_column_combo.itemData(index)
        values = self._draft.filter_values(column) if column is not None else []
        # A column alone filters nothing: start from its most common value.
        self._draft.set_filter(column, values[0][0] if values else None)
        self._refresh_controls()

    def _on_filter_value_changed(self, index: int) -> None:
        if self._updating or index < 0 or self._draft.row_filter is None:
            return
        self._draft.set_filter(self._draft.row_filter[0], self._filter_value_combo.itemData(index))
        self._refresh_controls()

    def _on_folder_swap_changed(self) -> None:
        if self._updating:
            return
        self._draft.set_folder_swap(self._swap_from_combo.currentData(),
                                    self._swap_to_combo.currentData())

    def _fill_folder_swap_controls(self) -> None:
        swap = self._draft.folder_swap
        for combo, selected in ((self._swap_from_combo, swap.from_column if swap else None),
                                (self._swap_to_combo, swap.to_column if swap else None)):
            combo.clear()
            combo.addItem(_("(off)"), None)
            for column in self._draft.columns:
                combo.addItem(column, column)
            combo.setCurrentIndex(max(combo.findData(selected), 0))

    def _fill_filter_controls(self) -> None:
        draft = self._draft
        self._filter_column_combo.clear()
        self._filter_column_combo.addItem(_("Every row"), None)
        for column in draft.columns:
            self._filter_column_combo.addItem(column, column)
        self._filter_value_combo.clear()
        if draft.row_filter is None:
            self._filter_column_combo.setCurrentIndex(0)
            return
        column, value = draft.row_filter
        self._filter_column_combo.setCurrentIndex(self._filter_column_combo.findData(column))
        for distinct, count in draft.filter_values(column):
            shown = distinct if distinct else _("(empty)")
            self._filter_value_combo.addItem(_("{0} ({1} rows)").format(shown, count), distinct)
        self._filter_value_combo.setCurrentIndex(self._filter_value_combo.findData(value))

    def _refresh_controls(self) -> None:
        """Fill the column and sort choices from the draft and enable what applies."""
        self._updating = True
        try:
            draft = self._draft
            previews = draft.previews()
            self._column_combo.clear()
            for column in draft.columns:
                self._column_combo.addItem(column, column)
            if draft.path_column in draft.columns:
                self._column_combo.setCurrentIndex(draft.columns.index(draft.path_column))
            values = previews.get(draft.path_column or "", [])
            self._preview_label.setText(
                _("Values: {0}").format(", ".join(values)) if values else "")

            self._sort_combo.clear()
            self._sort_combo.addItem(_("List order"), None)
            for column in draft.columns:
                self._sort_combo.addItem(column, column)
            sort_index = self._sort_combo.findData(draft.list_sort.column)
            self._sort_combo.setCurrentIndex(max(sort_index, 0))
            self._descending_check.setChecked(draft.list_sort.descending)
            self._fill_filter_controls()
            self._fill_folder_swap_controls()

            self._summary_label.setText(draft.summary())
            has_missing = bool(draft.file_list and draft.file_list.missing)
            self._copy_missing_btn.setVisible(has_missing)

            list_mode = self._mode_check.isChecked()
            for widget in (self._file_combo, self._browse_btn, self._sort_combo,
                           self._descending_check):
                widget.setEnabled(list_mode)
            for radio in (self._this_window_radio, self._new_window_radio):
                radio.setEnabled(list_mode and not self._new_window_only)
            self._column_combo.setEnabled(list_mode and draft.is_tabular)
            self._filter_column_combo.setEnabled(list_mode and draft.is_tabular)
            for combo in (self._swap_from_combo, self._swap_to_combo):
                combo.setEnabled(list_mode and draft.is_tabular)
            self._filter_value_combo.setEnabled(
                list_mode and draft.is_tabular and draft.row_filter is not None)
        finally:
            self._updating = False

    def _copy_missing(self) -> None:
        if self._draft.file_list is not None:
            QGuiApplication.clipboard().setText("\n".join(self._draft.file_list.missing))

    def _export_list(self) -> None:
        """Write the window's open list, as browsed now, to a CSV file the user picks."""
        file_list = self._fb.file_list
        if file_list is None:
            return
        stem = os.path.splitext(os.path.basename(file_list.list_path))[0]
        default = os.path.join(os.path.dirname(file_list.list_path), stem + "_current.csv")
        path, _filter = QFileDialog.getSaveFileName(
            self, _("Export File List"), default, _("CSV files (*.csv);;All files (*)"))
        if not path:
            return
        app_actions = self._app.app_actions
        try:
            rows = export_file_list(file_list, self._fb.get_files(), path)
        except OSError as e:
            app_actions.alert(_("Export Error"),
                              _("Failed to export the file list: {0}").format(e),
                              kind="error", master=self)
            return
        app_actions.toast(_("Exported {0} rows to {1}").format(rows, path))

    def _add_to_profile(self) -> None:
        """Add the list file set up here to a profile the user picks."""
        from PySide6.QtWidgets import QInputDialog
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
        from Weidr.files.directory_profile import DirectoryProfile

        list_path = self._draft.list_path
        if not list_path:
            self._summary_label.setText(_("Choose a list file."))
            return
        names = [p.name for p in DirectoryProfile.directory_profiles]
        if not names:
            self._summary_label.setText(_("There are no profiles to add the list to."))
            return
        name, ok = QInputDialog.getItem(self, _("Add to Profile"), _("Profile:"), names, 0, False)
        if not ok:
            return
        profile = DirectoryProfile.get_profile_by_name(name)
        if profile is None:
            return
        if profile.contains_file_list(list_path):
            self._summary_label.setText(_("The list is already in profile {0}.").format(name))
            return
        profile.file_lists.append(list_path)
        ClassifierActionsManager.invalidate_list_context_cache(
            reason=f"file list added to profile '{name}'")
        self._summary_label.setText(_("Added the list to profile {0}.").format(name))

    def _run_pipeline(self) -> None:
        """Run a pipeline over the list set up here; the window follows the
        run's moves when it has this list open."""
        from Weidr.compare.classifier_pipeline import ClassifierPipelines
        from Weidr.files.file_list_source import order_paths
        from Weidr.ui.compare.classifier_pipelines_tab_qt import ClassifierPipelinesTab
        from Weidr.utils.path_utils import canonical_path

        refusal = self._draft.open_refusal()
        if refusal:
            self._summary_label.setText(refusal)
            return
        file_list = self._draft.file_list
        pipeline = None
        if self._pipeline_name:
            pipeline = ClassifierPipelines.get_pipeline_by_name(self._pipeline_name)
        else:
            names = [p.name for p in ClassifierPipelines.get_all_pipelines()]
            if not names:
                self._summary_label.setText(_("There are no pipelines to run."))
                return
            from PySide6.QtWidgets import QInputDialog
            name, ok = QInputDialog.getItem(self, _("Run Pipeline"), _("Pipeline:"), names, 0, False)
            if not ok:
                return
            pipeline = ClassifierPipelines.get_pipeline_by_name(name)
        if pipeline is None:
            self._summary_label.setText(_("The pipeline no longer exists."))
            return
        open_list = None if self._new_window_only else self._fb.file_list
        follow_moves = (
            open_list is not None
            and canonical_path(open_list.list_path) == canonical_path(file_list.list_path)
        )
        paths = order_paths(file_list, self._draft.list_sort) if self._draft.list_sort is not None else None
        self.accept()
        ClassifierPipelinesTab.run_on_file_list(
            self._app, self._app.app_actions, pipeline, file_list, paths,
            follow_moves=follow_moves)

    # ------------------------------------------------------------------
    # Apply
    # ------------------------------------------------------------------
    def _apply(self) -> None:
        if not self._mode_check.isChecked():
            if can_leave_list(self._fb, self._base_dir):
                self._app.close_file_list()
            self.accept()
            return

        refusal = self._draft.open_refusal()
        if refusal:
            self._summary_label.setText(refusal)
            return

        self._draft.remember()
        if self._new_window_radio.isChecked():
            from Weidr.ui.app_window.window_manager import WindowManager
            WindowManager.add_secondary_window(
                base_dir=None,
                loaded_file_list=self._draft.file_list,
                list_sort=self._draft.list_sort,
            )
        else:
            self._app.open_file_list(self._draft.file_list, self._draft.list_sort)
        self.accept()
