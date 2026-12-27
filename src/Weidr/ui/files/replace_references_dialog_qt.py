"""
The two steps of replacing text in marked files' references (PySide6):
ReplaceReferencesDialog asks what to replace, ReplacementPreviewDialog shows
the outcome before anything is written.
"""

from __future__ import annotations

import os
from typing import Dict, List

from PySide6.QtWidgets import (
    QDialogButtonBox, QGridLayout, QLabel, QPlainTextEdit, QVBoxLayout, QWidget,
)

from lib.aware_entry_qt import AwareEntry
from lib.multi_display_qt import SmartDialog
from Weidr.files.related_image_references import ReferenceChange, ReplacementSurvey
from Weidr.ui.app_style import AppStyle
from Weidr.utils.translations import _


class ReplaceReferencesDialog(SmartDialog):
    def __init__(self, parent: QWidget, file_count: int, find: str, replace: str) -> None:
        super().__init__(
            parent=parent, position_parent=parent, title=_("Change References of Marked Files"),
            geometry="640x200", center=True,
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)
        intro = QLabel(_("Replace part of the related image's path stored in the marked files ({0}):").format(
            file_count))
        intro.setWordWrap(True)
        intro.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        layout.addWidget(intro)

        grid = QGridLayout()
        self.find_entry = AwareEntry(self)
        self.find_entry.setText(find)
        self.replace_entry = AwareEntry(self)
        self.replace_entry.setText(replace)
        tooltip = _("Every occurrence is replaced. Upper and lower case, and / and \\, count as the same.")
        for row, (text, entry) in enumerate((
            (_("Find:"), self.find_entry), (_("Replace with:"), self.replace_entry),
        )):
            label = QLabel(text)
            label.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
            grid.addWidget(label, row, 0)
            entry.setToolTip(tooltip)
            grid.addWidget(entry, row, 1)
        layout.addLayout(grid)

        buttons = QDialogButtonBox(self)
        self.preview_button = buttons.addButton(_("Preview"), QDialogButtonBox.ButtonRole.AcceptRole)
        self.preview_button.setDefault(True)
        buttons.addButton(_("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.find_entry.textChanged.connect(lambda _text: self._update_button())
        self._update_button()
        (self.replace_entry if find else self.find_entry).setFocus()

    def _update_button(self) -> None:
        self.preview_button.setEnabled(bool(self.find_entry.text()))


class ReplacementPreviewDialog(SmartDialog):
    """Accepted to make the changes; with *go_back* set after it is rejected,
    the text to replace is to be entered again."""

    def __init__(self, parent: QWidget, survey: ReplacementSurvey) -> None:
        super().__init__(
            parent=parent, position_parent=parent, title=_("Change References of Marked Files"),
            geometry="900x600", center=True,
        )
        self.go_back = False
        layout = QVBoxLayout(self)
        self.text_edit = QPlainTextEdit(preview_text(survey))
        self.text_edit.setReadOnly(True)
        self.text_edit.setLineWrapMode(QPlainTextEdit.LineWrapMode.NoWrap)
        self.text_edit.setStyleSheet(f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR};")
        layout.addWidget(self.text_edit, 1)

        buttons = QDialogButtonBox(self)
        self.change_button = buttons.addButton(
            _("Change references"), QDialogButtonBox.ButtonRole.AcceptRole)
        self.change_button.setEnabled(bool(survey.changes))
        back_button = buttons.addButton(_("Back"), QDialogButtonBox.ButtonRole.ActionRole)
        back_button.clicked.connect(self._go_back)
        buttons.addButton(_("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _go_back(self) -> None:
        self.go_back = True
        self.reject()


def preview_text(survey: ReplacementSurvey) -> str:
    """What the replacement does, with the unusual matches first."""
    def _lines(changes: Dict[str, ReferenceChange]) -> List[str]:
        lines = []
        for path, change in changes.items():
            lines += [os.path.basename(path), f"    {change.old}", f"    → {change.new}"]
            lines += [f"    ({note.get_text()})" for note in survey.notes.get(path, ())]
        return lines

    lines = [
        _("References in {0} image(s) will be changed.").format(len(survey.changes)),
        _("Find: {0}").format(survey.find),
        _("Replace with: {0}").format(survey.replace),
    ]
    if survey.changes:
        lines.append(_("This cannot be undone."))
    unusual = {p: c for p, c in survey.changes.items() if p in survey.notes}
    regular = {p: c for p, c in survey.changes.items() if p not in survey.notes}
    for heading, changes in (
        (_("Please check, unusual matches: {0}"), unusual),
        (_("Other changes: {0}"), regular),
        (_("Not changed, no other file at the new path: {0}"), survey.target_missing),
    ):
        if changes:
            lines += ["", heading.format(len(changes)), *_lines(changes)]
    counts = [text.format(count) for count, text in (
        (survey.not_matching, _("Not changed, text not found: {0}")),
        (survey.without_reference, _("Not changed, no reference: {0}")),
        (survey.not_png, _("Not changed, not a PNG file: {0}")),
    ) if count]
    return "\n".join(lines + ([""] + counts if counts else []))
