"""TextReportWindow -- read-only text with a copy button (PySide6)."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import QHBoxLayout, QPlainTextEdit, QPushButton, QVBoxLayout, QWidget

from lib.multi_display_qt import SmartDialog
from Weidr.ui.app_style import AppStyle
from Weidr.utils.translations import _


class TextReportWindow(SmartDialog):
    """Modeless window for a report too long for a message."""

    def __init__(self, parent: QWidget, title: str, text: str, geometry: str = "800x600") -> None:
        super().__init__(parent=parent, position_parent=parent, title=title, geometry=geometry)
        self.has_closed = False
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose, True)

        layout = QVBoxLayout(self)
        self.text_edit = QPlainTextEdit(text)
        self.text_edit.setReadOnly(True)
        self.text_edit.setStyleSheet(f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR};")
        layout.addWidget(self.text_edit, 1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        copy_button = QPushButton(_("Copy All Text"))
        copy_button.clicked.connect(self.copy_all)
        buttons.addWidget(copy_button)
        layout.addLayout(buttons)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self).activated.connect(self.close)

    def copy_all(self) -> None:
        QGuiApplication.clipboard().setText(self.text_edit.toPlainText())

    def closeEvent(self, event) -> None:  # noqa: N802
        self.has_closed = True
        super().closeEvent(event)
