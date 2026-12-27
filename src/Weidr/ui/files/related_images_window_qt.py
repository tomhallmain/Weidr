"""
RelatedImagesWindow -- the related-image action family in one place (PySide6).

Collects the related-image key-chord actions behind labeled buttons with
their chords displayed alongside (doubling as the family's cheat sheet),
plus a persistent result area fed by the related-images result signal on
app_actions — toasts expire, the result area doesn't.

Results arrive through the RelatedImagesResultSignals bridge (see
ui/app_window/related_images_events.py): thread-safe queued delivery for reports from
worker threads, and Qt disconnects the connection automatically when this
window is destroyed — no manual registration lifecycle. The window sets
WA_DeleteOnClose so closing destroys it (each open is a fresh window).

Opened via Ctrl+Shift+Y. The mark-all-downstream bulk action is a button here.
"""

from __future__ import annotations

import os
import time

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QSpinBox, QVBoxLayout,
)

from lib.multi_display_qt import SmartDialog
from Weidr.ui.app_style import AppStyle
from Weidr.utils.translations import _, format_shortcut
from Weidr.utils.utils import Utils


class RelatedImagesWindow(SmartDialog):
    """Modeless dialog of related-image actions with a rolling result label.

    Buttons invoke the exact same controller methods the key bindings call —
    this window is pure exposure, no action logic of its own. It deliberately
    stays open across actions so their outcomes stay readable in the result
    area after the corresponding toasts have expired.
    """

    _MAX_RESULT_LINES = 3

    # Missing-seed count range, kept for the session across window opens.
    _missing_seed_min_value: int = 2
    _missing_seed_max_value: int = 0
    # Pipeline chosen for the coverage reports, likewise.
    _coverage_pipeline: str = ""

    def __init__(self, app_window, geometry: str = "620x860") -> None:
        super().__init__(
            parent=app_window,
            position_parent=app_window,
            title=_("Related Images"),
            geometry=geometry,
            respect_title_bar=True,
        )
        self._app = app_window
        self._results: list[str] = []
        # Close destroys the window: Qt then auto-disconnects the result
        # signal (receiver gone) and the next open builds a fresh window.
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(6)

        header = QLabel(_("Related Image Actions"))
        header.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; font-weight: bold; font-size: 12pt;"
        )
        outer.addWidget(header)

        # The window that opened this dialog is where "current media" comes
        # from for every action below — name its directory so that's never
        # ambiguous when several windows are open. get_base_dir is a required
        # AppActions action, so this is the stable API for it.
        source_dir = app_window.app_actions.get_base_dir() or _("(no directory)")
        self._source_label = QLabel(_("Current media source: {0}").format(source_dir))
        self._source_label.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        self._source_label.setWordWrap(True)
        self._source_label.setToolTip(
            _("Actions in this window use the current media of the window "
              "that opened it.")
        )
        outer.addWidget(self._source_label)

        app = self._app
        outer.addLayout(self._build_action_grid([
            (_("View related image"), "Shift+R",
             lambda: app.window_launcher.show_related_media()),
            (_("Next downstream image in open window"), "Shift+T",
             lambda: app.search_ctrl.find_related_media_in_open_window()),
        ]))

        outer.addWidget(self._section_label(_("Mark files")))
        outer.addLayout(self._build_action_grid([
            (_("Set marks from downstream images"), "Shift+Y",
             lambda: app.file_marks_ctrl.set_marks_from_downstream_related_images()),
            (_("Mark sources with downstream files in current directory"), "Ctrl+Y",
             lambda: app.file_marks_ctrl.mark_sources_with_downstream_in_dir()),
            (_("Mark all downstream files in current directory"), "—",
             lambda: app.file_marks_ctrl.mark_downstream_files_in_dir()),
            (_("Mark files without a related image in current directory"), "—",
             lambda: app.file_marks_ctrl.mark_files_without_related_images_in_dir()),
            (_("Search all open windows for downstream images"), "Alt+Y",
             lambda: app.file_marks_ctrl.set_marks_from_downstream_related_images_all_windows()),
            (_("Mark related image family of current image"), "Ctrl+U",
             lambda: app.file_marks_ctrl.mark_related_family_of_current()),
            (_("Mark files whose related image is not at the stored path"), "—",
             lambda: app.related_files_ctrl.mark_files_with_dead_reference()),
            (_("Mark the largest group whose originals are now here"), "—",
             lambda: app.related_files_ctrl.mark_moved_references()),
        ]))

        suffix_row = QHBoxLayout()
        suffix_row.setSpacing(4)
        self._suffix_entry = QLineEdit()
        self._suffix_entry.setPlaceholderText(_("Suffixes, e.g. edit, upscale"))
        self._suffix_entry.setToolTip(
            _("Comma- or space-separated suffixes. Every image family in the "
              "current directory with at least one related image per suffix "
              "is marked in full: the seed and all its related images.")
        )
        suffix_btn = QPushButton(_("Mark families with all suffixes"))
        run_suffix_action = lambda: app.file_marks_ctrl.mark_families_with_all_suffixes_in_dir(
            suffixes_text=self._suffix_entry.text())
        suffix_btn.clicked.connect(lambda _=False: run_suffix_action())
        self._suffix_entry.returnPressed.connect(run_suffix_action)
        suffix_row.addWidget(self._suffix_entry, 3)
        suffix_row.addWidget(suffix_btn, 2)
        outer.addLayout(suffix_row)

        missing_seed_row = QHBoxLayout()
        missing_seed_row.setSpacing(4)
        count_lbl = QLabel(_("Images without seed:"))
        count_lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        self._missing_seed_min = QSpinBox()
        self._missing_seed_min.setRange(1, 99999)
        self._missing_seed_min.setValue(RelatedImagesWindow._missing_seed_min_value)
        self._missing_seed_min.setToolTip(_("Minimum number of images in the family, not counting the missing seed."))
        to_lbl = QLabel(_("to"))
        to_lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        self._missing_seed_max = QSpinBox()
        # 0 is shown as "no limit" and means no upper bound.
        self._missing_seed_max.setRange(0, 99999)
        self._missing_seed_max.setSpecialValueText(_("no limit"))
        self._missing_seed_max.setValue(RelatedImagesWindow._missing_seed_max_value)
        self._missing_seed_max.setToolTip(_("Maximum number of images in the family, not counting the missing seed."))
        missing_seed_btn = QPushButton(_("Mark families with a missing seed in current directory"))
        missing_seed_btn.clicked.connect(lambda _=False: self._run_missing_seed_action())
        missing_seed_row.addWidget(count_lbl)
        missing_seed_row.addWidget(self._missing_seed_min)
        missing_seed_row.addWidget(to_lbl)
        missing_seed_row.addWidget(self._missing_seed_max)
        missing_seed_row.addWidget(missing_seed_btn, 1)
        outer.addLayout(missing_seed_row)
        outer.addLayout(self._build_reference_rows(source_dir=app_window.app_actions.get_base_dir() or ""))

        outer.addWidget(self._section_label(_("Marked files")))
        outer.addLayout(self._build_action_grid([
            (_("Move marked files…"), "Ctrl+M",
             lambda: app.file_marks_ctrl.open_move_marks_window()),
            (_("Change references of marked files…"), "—",
             lambda: app.related_files_ctrl.replace_references_in_marked()),
        ]))

        outer.addWidget(self._section_label(_("Current directory")))
        outer.addLayout(self._build_action_grid([
            (_("Correct references to the current directory"), "—",
             lambda: app.related_files_ctrl.move_references_here()),
        ]))
        outer.addLayout(self._build_coverage_row())

        outer.addWidget(self._section_label(_("Results")))

        self._result_label = QLabel(_("(no results yet)"))
        self._result_label.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        self._result_label.setWordWrap(True)
        self._result_label.setAlignment(Qt.AlignTop | Qt.AlignLeft)
        outer.addWidget(self._result_label, 1)

        self._app.app_actions.related_images_signals().result.connect(self._on_result)
        QShortcut(QKeySequence(Qt.Key_Escape), self).activated.connect(self.close)

    @staticmethod
    def _section_label(text: str) -> QLabel:
        label = QLabel(text)
        label.setStyleSheet(f"color: {AppStyle.FG_COLOR}; font-weight: bold;")
        return label

    @staticmethod
    def _build_action_grid(actions) -> QGridLayout:
        """One row per (label, key chord, function): a button and the chord."""
        grid = QGridLayout()
        grid.setSpacing(4)
        grid.setColumnStretch(0, 4)
        grid.setColumnStretch(1, 1)
        for row, (label, chord, func) in enumerate(actions):
            btn = QPushButton(label)
            btn.clicked.connect(lambda _=False, f=func: f())
            grid.addWidget(btn, row, 0)
            chord_lbl = QLabel(format_shortcut(chord))
            chord_lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
            chord_lbl.setAlignment(Qt.AlignCenter)
            grid.addWidget(chord_lbl, row, 1)
        return grid

    def _build_coverage_row(self) -> QGridLayout:
        """Pipeline choice and the coverage reports checked against it."""
        ctrl = self._app.related_files_ctrl
        rows = QGridLayout()
        rows.setSpacing(4)
        label = QLabel(_("Missing files by pipeline:"))
        label.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        rows.addWidget(label, 0, 0)
        self._pipeline_combo = QComboBox()
        self._pipeline_combo.addItems(ctrl.coverage_pipeline_names())
        self._pipeline_combo.setToolTip(
            _("Pipelines with a category map and an enabled GENERATE node. The reports show which "
              "categories the pipeline would still find missing. Nothing is generated or changed.")
        )
        index = self._pipeline_combo.findText(RelatedImagesWindow._coverage_pipeline)
        if index >= 0:
            self._pipeline_combo.setCurrentIndex(index)
        rows.addWidget(self._pipeline_combo, 0, 1)
        for column, (text, report) in enumerate((
            (_("Report for current stem group"), ctrl.report_coverage_of_current),
            (_("Report for all stem groups"), ctrl.report_coverage_of_directory),
        )):
            button = QPushButton(text)
            button.setEnabled(self._pipeline_combo.count() > 0)
            button.clicked.connect(lambda _=False, r=report: self._run_coverage_report(r))
            rows.addWidget(button, 1, column)
        return rows

    def _run_coverage_report(self, report) -> None:
        RelatedImagesWindow._coverage_pipeline = self._pipeline_combo.currentText()
        report(RelatedImagesWindow._coverage_pipeline)

    def _build_reference_rows(self, source_dir: str) -> QGridLayout:
        """Directory entry and marking the files that refer into it."""
        ctrl = self._app.related_files_ctrl
        rows = QGridLayout()
        rows.setSpacing(4)
        self._reference_dir_entry = QLineEdit(source_dir)
        self._reference_dir_entry.setToolTip(
            _("Finds the files of the current window whose related image is in this directory, going by "
              "the path stored in the file. To find outdated references, the directory need not exist.")
        )
        rows.addWidget(self._reference_dir_entry, 0, 0)
        browse_button = QPushButton(_("Browse…"))
        browse_button.clicked.connect(lambda _=False: self._browse_reference_dir())
        rows.addWidget(browse_button, 0, 1)

        self._reference_subdirs = QCheckBox(_("Include subdirectories"))
        self._reference_subdirs.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        rows.addWidget(self._reference_subdirs, 0, 2)
        mark_button = QPushButton(_("Mark files referring to this directory"))
        mark_button.clicked.connect(lambda _=False: ctrl.mark_files_referring_into(
            self._reference_dir_entry.text(), self._reference_subdirs.isChecked()))
        rows.addWidget(mark_button, 1, 0, 1, 3)
        return rows

    def _browse_reference_dir(self) -> None:
        directory = QFileDialog.getExistingDirectory(
            self, _("Select directory"), self._reference_dir_entry.text())
        if directory:
            self._reference_dir_entry.setText(directory)

    def _run_missing_seed_action(self) -> None:
        min_members = self._missing_seed_min.value()
        max_value = self._missing_seed_max.value()
        RelatedImagesWindow._missing_seed_min_value = min_members
        RelatedImagesWindow._missing_seed_max_value = max_value
        self._app.file_marks_ctrl.mark_families_with_missing_seed_in_dir(
            min_members=min_members,
            max_members=max_value if max_value > 0 else None,
        )

    # ------------------------------------------------------------------
    # Result reporting
    # ------------------------------------------------------------------
    _MAX_LISTED_FILES = 3

    @staticmethod
    def _outcome_label(outcome: str) -> str:
        """Translated display text for an outcome token.

        The tokens themselves are internal identifiers (see
        AppActions.report_related_images), so they never reach the user
        untranslated; an unrecognised one falls back to its own text rather
        than being dropped.
        """
        return {
            "blocked": _("cancelled"),
            "deferred": _("waiting"),
            "no_media": _("no media"),
            "no_files": _("no files"),
            "too_many_files": _("too many files"),
        }.get(outcome, outcome)

    @staticmethod
    def _mechanism_label(mechanism: str) -> str:
        """Translated display text for a match-mechanism token.

        Internal identifiers, as with the outcome tokens -- an unrecognised
        one falls back to its own text.
        """
        return {
            "metadata": _("metadata"),
            "basename": _("filename"),
            "stem": _("name prefix"),
        }.get(mechanism, mechanism)

    @staticmethod
    def _short_dir(directory: str) -> str:
        return Utils.get_relative_dirpath(directory, levels=2)

    @classmethod
    def _format_detail(cls, data) -> list:
        """Render the structured payload from AppActions.report_related_images
        as indented detail lines under the headline.

        Every key is optional; each block is skipped when its key is absent,
        so an action reports only what it actually knows.
        """
        if not isinstance(data, dict):
            return []
        lines = []

        source = data.get("source")
        if source:
            lines.append(_("source: {0}").format(os.path.basename(source)))

        found_by_dir = data.get("found_by_dir")
        searched_dirs = data.get("searched_dirs")
        base_dir = data.get("base_dir")
        if found_by_dir:
            lines.append("   ".join(
                f"{cls._short_dir(d)}: {n}" for d, n in found_by_dir.items()
            ))
        elif searched_dirs:
            lines.append(_("directories searched: {0}").format(len(searched_dirs)))
        elif base_dir:
            lines.append(_("in {0}").format(cls._short_dir(base_dir)))

        scanned = data.get("scanned")
        found = data.get("found")
        if scanned is not None:
            if found is not None:
                lines.append(_("{0} of {1} file(s) scanned").format(found, scanned))
            else:
                lines.append(_("{0} file(s) scanned").format(scanned))

        position, total = data.get("position"), data.get("total")
        if position is not None and total is not None:
            lines.append(_("{0} of {1} in cycle").format(position, total))

        lines.extend(data.get("details") or ())

        by_mechanism = data.get("by_mechanism")
        if by_mechanism:
            lines.append(_("matched by: ") + ", ".join(
                f"{cls._mechanism_label(k)} {n}" for k, n in by_mechanism.items()
            ))

        if data.get("cached"):
            lines.append(_("from a cached scan"))

        files = data.get("files")
        if files:
            shown = ", ".join(os.path.basename(f) for f in files[:cls._MAX_LISTED_FILES])
            remaining = len(files) - cls._MAX_LISTED_FILES
            if remaining > 0:
                shown += _(", and {0} more").format(remaining)
            lines.append(shown)

        skipped_dirs = data.get("skipped_dirs")
        if skipped_dirs:
            lines.append(_("large unconfirmed directories skipped: {0}").format(
                len(skipped_dirs)))

        return lines

    def _on_result(self, message: str, action_label=None, data=None) -> None:
        """Append an action outcome to the rolling result area.

        Delivered via the RelatedImagesResultSignals bridge — deferred flows
        (actions that detour through the recent-directory picker) report long
        after the button handler returned, and land here the same way; Qt
        queues cross-thread reports onto the main thread and drops the
        connection when this window is destroyed.
        """
        stamp = time.strftime("%H:%M:%S")
        outcome = data.get("outcome") if isinstance(data, dict) else None
        header = action_label
        if outcome:
            tag = f"({self._outcome_label(outcome)})"
            header = f"{tag} {action_label}" if action_label else tag
        parts = [f"[{stamp}]  {header}\n{message}" if header else f"[{stamp}]  {message}"]
        parts.extend("    " + detail for detail in self._format_detail(data))
        self._results.insert(0, "\n".join(parts))
        del self._results[self._MAX_RESULT_LINES:]
        self._result_label.setText("\n\n".join(self._results))
