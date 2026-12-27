"""
RenameFileDialog -- asks for a media file's new name (PySide6).
"""

from __future__ import annotations

import os
from typing import Callable, Optional

from PySide6.QtWidgets import (
    QCheckBox, QDialogButtonBox, QHBoxLayout, QLabel, QVBoxLayout, QWidget,
)

from lib.aware_entry_qt import AwareEntry
from lib.multi_display_qt import SmartDialog
from Weidr.ui.app_style import AppStyle
from Weidr.utils.translations import _


class RenameFileDialog(SmartDialog):
    """
    Edits the name without its extension, which stays fixed beside it.

    *rename* is called with the entered name and whether to update references.
    It returns an error to show, with the dialog left open, or None when the
    file was renamed. An unchanged name closes the dialog without calling it.
    """

    # Updating references reads every image in the directory; up to this many
    # media files it is preselected.
    MAX_FILES_PRESELECTED = 200

    def __init__(
        self,
        parent: QWidget,
        media_path: str,
        media_count: int,
        rename: Callable[[str, bool], Optional[str]],
    ) -> None:
        super().__init__(
            parent=parent, position_parent=parent, title=_("Rename File"),
            geometry="520x200", center=True,
        )
        self._rename = rename
        self._stem, extension = os.path.splitext(os.path.basename(media_path))

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 20)
        layout.setSpacing(12)

        file_label = QLabel(_("New name for {0}:").format(os.path.basename(media_path)))
        file_label.setWordWrap(True)
        file_label.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        file_label.setToolTip(media_path)
        layout.addWidget(file_label)

        name_row = QHBoxLayout()
        self.name_entry = AwareEntry(self)
        self.name_entry.setText(self._stem)
        self.name_entry.textEdited.connect(lambda _text: self._show_error(None))
        name_row.addWidget(self.name_entry, 1)
        extension_label = QLabel(extension)
        extension_label.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        name_row.addWidget(extension_label)
        layout.addLayout(name_row)

        self.error_label = QLabel()
        self.error_label.setWordWrap(True)
        self.error_label.setStyleSheet("color: #e06c75;")
        self.error_label.hide()
        layout.addWidget(self.error_label)

        self.references_checkbox = QCheckBox(
            _("Update references in related images (media files in the directory: {0})").format(media_count))
        self.references_checkbox.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        self.references_checkbox.setToolTip(_(
            "Images in this directory can name this file in their metadata as the image they "
            "were made from. The new name is entered there; the images themselves stay as they are."))
        self.references_checkbox.setChecked(media_count <= self.MAX_FILES_PRESELECTED)
        layout.addWidget(self.references_checkbox)

        buttons = QDialogButtonBox(self)
        rename_button = buttons.addButton(_("Rename"), QDialogButtonBox.ButtonRole.AcceptRole)
        rename_button.setDefault(True)
        buttons.addButton(_("Cancel"), QDialogButtonBox.ButtonRole.RejectRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.name_entry.setFocus()
        self.name_entry.selectAll()

    def accept(self) -> None:
        stem = self.name_entry.text()
        if stem == self._stem:
            self.reject()
            return
        error = self._rename(stem, self.references_checkbox.isChecked())
        if error:
            self._show_error(error)
            self.name_entry.setFocus()
            return
        super().accept()

    def _show_error(self, error: Optional[str]) -> None:
        self.error_label.setText(error or "")
        self.error_label.setVisible(bool(error))
