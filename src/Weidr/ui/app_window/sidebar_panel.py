"""
SidebarPanel -- owns the sidebar QWidget and its layout.

Contains the QScrollArea wrapping a QVBoxLayout with all sidebar widgets
(labels, entries, buttons, checkboxes, dropdowns). Exposes references to
key widgets so that controllers can read/write them.
"""

from __future__ import annotations
from datetime import datetime

from typing import TYPE_CHECKING, Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from Weidr.files.file_list_source import ListSort
from lib.aware_entry_qt import AwareEntry
from lib.loading_spinner_qt import LoadingSpinnerBadge
from lib.scroll_frame_qt import ScrollFrame
from lib.tooltip_qt import create_tooltip
from Weidr.utils.config import config
from Weidr.utils.constants import Mode, Sort, SortBy
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

if TYPE_CHECKING:
    from Weidr.ui.app_window.app_window import AppWindow
logger = get_logger("sidebar_panel")


class _ElidedLabel(QLabel):
    """Multi-line label that shortens each line in the middle to fit its width.
    The full text stays available through full_text() and the tooltip."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full_text = ""
        # Ignored: a long name must not widen the sidebar column.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)

    def full_text(self) -> str:
        return self._full_text

    def set_full_text(self, text: str) -> None:
        self._full_text = text or ""
        self.setToolTip(self._full_text)
        self._elide()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        metrics = self.fontMetrics()
        width = max(0, self.contentsRect().width())
        self.setText("\n".join(
            metrics.elidedText(line, Qt.TextElideMode.ElideMiddle, width)
            for line in self._full_text.split("\n")) if self._full_text else "")


class _CopyIconButton(QPushButton):
    """Small square button drawing a page (copy filename) or a folder holding a
    page (copy full path) in the current text colour, so it follows the theme."""

    SIZE = 22

    def __init__(self, kind: str, parent=None):
        super().__init__("", parent)
        self._kind = kind
        self.setFixedSize(self.SIZE, self.SIZE)
        self.setStyleSheet("padding: 0px;")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def paintEvent(self, event) -> None:  # noqa: N802
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        pen = QPen(self.palette().color(self.foregroundRole()), 1.2)
        painter.setPen(pen)
        s = self.SIZE
        if self._kind == "path":
            # Folder outline with a tab, a page inside.
            painter.drawPolygon(QPolygonF([
                QPointF(4, 7), QPointF(9, 7), QPointF(10.5, 8.5), QPointF(s - 4, 8.5),
                QPointF(s - 4, s - 5), QPointF(4, s - 5)]))
            painter.drawRect(QRectF(8, 11, 6, 5))
        else:
            # Page with a folded corner and two text lines.
            left, top, right, bottom, fold = 6.5, 4.5, s - 6.5, s - 4.5, 4
            painter.drawPolygon(QPolygonF([
                QPointF(left, top), QPointF(right - fold, top), QPointF(right, top + fold),
                QPointF(right, bottom), QPointF(left, bottom)]))
            painter.drawLine(QPointF(right - fold, top), QPointF(right - fold, top + fold))
            painter.drawLine(QPointF(right - fold, top + fold), QPointF(right, top + fold))
            painter.drawLine(QPointF(left + 2, top + 8), QPointF(right - 2, top + 8))
            painter.drawLine(QPointF(left + 2, top + 11), QPointF(right - 2, top + 11))
        painter.end()


class SidebarPanel(QWidget):
    """
    Sidebar widget containing all navigation controls, search inputs,
    labels, and dynamically-added mode buttons.

    Mirrors the sidebar built inside the original ``App.__init__``.
    """

    def __init__(self, parent: QWidget, app_window: AppWindow):
        super().__init__(parent)
        self._app = app_window
        self._dynamic_buttons: dict[str, QWidget] = {}

        self._init_ui()

    # ==================================================================
    # UI construction
    # ==================================================================
    def _init_ui(self) -> None:
        """Build the sidebar layout with all persistent widgets."""
        outer = QVBoxLayout(self)
        outer.setContentsMargins(4, 4, 4, 4)
        outer.setSpacing(2)

        # Scrollable area for sidebar content
        self._scroll = ScrollFrame(self)
        outer.addWidget(self._scroll)
        self._add_spacer()

        # -- Mode label + loading spinner (inline row) ---------------
        mode_row = QWidget(self)
        mode_row_layout = QHBoxLayout(mode_row)
        mode_row_layout.setContentsMargins(0, 0, 0, 0)
        mode_row_layout.setSpacing(4)
        self.label_mode = QLabel(Mode.BROWSE.get_text(), mode_row)
        mode_row_layout.addWidget(self.label_mode, 1)
        self.loading_spinner = LoadingSpinnerBadge(mode_row)
        mode_row_layout.addWidget(self.loading_spinner)
        self._scroll.add_widget(mode_row)

        self.label_state = QLabel(_("Set a directory to run comparison."), self)
        self.label_state.setWordWrap(True)
        self._scroll.add_widget(self.label_state)

        # -- Current media name + copy buttons (inline row) ----------------
        media_row = QWidget(self)
        media_row_layout = QHBoxLayout(media_row)
        media_row_layout.setContentsMargins(0, 4, 0, 0)
        media_row_layout.setSpacing(2)
        self.label_current_media_name = _ElidedLabel(media_row)
        media_row_layout.addWidget(self.label_current_media_name, 1)
        self.copy_image_basename_btn = _CopyIconButton("name", media_row)
        self.copy_image_basename_btn.clicked.connect(
            lambda: self._app.file_ops_ctrl.copy_media_basename())
        create_tooltip(self.copy_image_basename_btn, _("Copy media basename"))
        self.copy_image_path_btn = _CopyIconButton("path", media_row)
        self.copy_image_path_btn.clicked.connect(
            lambda: self._app.file_ops_ctrl.copy_media_path())
        create_tooltip(self.copy_image_path_btn, _("Copy media path"))
        for btn in (self.copy_image_basename_btn, self.copy_image_path_btn):
            media_row_layout.addWidget(btn, 0, Qt.AlignmentFlag.AlignTop)
        self._scroll.add_widget(media_row)
        self._add_spacer()

        # ========== Settings UI ===========================================

        # Toggle theme button
        self.toggle_theme_btn = self._make_button(
            _("Toggle theme"), lambda: self._app.toggle_theme()
        )
        create_tooltip(self.toggle_theme_btn, _("Switch between light and dark theme."))
        self._add_spacer()

        # Set directory
        self.set_base_dir_btn = self._make_button(
            _("Set directory"), lambda: self._app.set_base_dir()
        )
        create_tooltip(
            self.set_base_dir_btn,
            _("Set the base directory to browse or run comparisons on."),
        )

        self.set_base_dir_box = AwareEntry(self)
        self.set_base_dir_box.setPlaceholderText(_("Enter base directory..."))
        self.set_base_dir_box.returnPressed.connect(lambda: self._app.set_base_dir())
        self._scroll.add_widget(self.set_base_dir_box)

        self.open_directory_notes_btn = self._make_button(
            _("Directory notes"),
            lambda: self._app.window_launcher.open_directory_notes_window(),
        )
        create_tooltip(
            self.open_directory_notes_btn,
            _("Open and edit notes associated with the current directory."),
        )
        self._add_spacer()

        # Browsing section
        self._add_label(_("Browsing options"))

        # File filter: ';'-separated glob terms, prefix '!' to exclude
        self._add_label(_("Filter files (';' separated, '!' to exclude)"))
        self.file_filter_entry = AwareEntry(self)
        current_year = datetime.now().year
        self.file_filter_entry.setPlaceholderText(_("e.g. {0};!_edit").format(current_year))
        self.file_filter_entry.returnPressed.connect(self._on_set_file_filter)
        self._scroll.add_widget(self.file_filter_entry)

        # Sort by + sort direction (same row)
        self._add_label(_("Browsing mode - Sort by"))
        sort_row = QWidget(self)
        sort_row_layout = QHBoxLayout(sort_row)
        sort_row_layout.setContentsMargins(0, 0, 0, 0)
        sort_row_layout.setSpacing(4)

        self.sort_by_choice = QComboBox(self)
        for text in SortBy.members():
            self.sort_by_choice.addItem(text)
        # Items after these are the open file list's own sorts (sync_list_sort_choices).
        # They aren't SortBy members: SortBy also feeds the per-directory saved sort,
        # Go To File and the classifier pipeline editor, where list sorts don't apply.
        self._sort_by_member_count = self.sort_by_choice.count()
        self.sort_by_choice.setCurrentText(config.sort_by.get_text())
        self.sort_by_choice.currentTextChanged.connect(self._on_sort_by_changed)
        sort_row_layout.addWidget(self.sort_by_choice, 3)

        self.sort_direction_choice = QComboBox(self)
        self.sort_direction_choice.addItem(Sort.ASC.get_text())
        self.sort_direction_choice.addItem(Sort.DESC.get_text())
        self.sort_direction_choice.setEnabled(config.sort_by != SortBy.RANDOMIZE)
        self.sort_direction_choice.currentTextChanged.connect(self._on_sort_changed)
        sort_row_layout.addWidget(self.sort_direction_choice, 1)

        self._scroll.add_widget(sort_row)

        # Checkboxes
        self.recursive_check = QCheckBox(_("Recurse subdirectories"), self)
        self.recursive_check.setChecked(config.browse_recursive)
        self.recursive_check.stateChanged.connect(self._on_toggle_recursive)
        self._scroll.add_widget(self.recursive_check)

        self.fill_canvas_check = QCheckBox(_("Media resize to full window"), self)
        self.fill_canvas_check.setChecked(config.fill_canvas)
        self.fill_canvas_check.stateChanged.connect(self._on_toggle_fill_canvas)
        self._scroll.add_widget(self.fill_canvas_check)

        self.search_return_closest_check = QCheckBox(_("Search only return closest"), self)
        self.search_return_closest_check.setChecked(config.search_only_return_closest)
        self.search_return_closest_check.stateChanged.connect(self._on_toggle_search_return_closest)
        self._scroll.add_widget(self.search_return_closest_check)
        self._add_spacer()

        # ========== Search UI =============================================
        self._add_label(_("Search"))

        # Search image
        self.set_search_btn = self._make_button(
            _("Set search file"), lambda: self._app.search_ctrl.set_search_for_media()
        )
        create_tooltip(
            self.set_search_btn,
            _("Set a media file to search for similar media.\n"
              "Uses embedding similarity to find visually similar media."),
        )

        self.search_media_path_box = AwareEntry(self)
        self.search_media_path_box.setPlaceholderText(_("Search media path..."))
        self.search_media_path_box.returnPressed.connect(
            lambda: self._app.search_ctrl.set_search_for_media()
        )
        self._scroll.add_widget(self.search_media_path_box)

        # Negative search image
        self.set_negative_search_btn = self._make_button(
            _("Set negative search file"),
            lambda: self._app.search_ctrl.set_negative_search_for_media(),
        )
        create_tooltip(
            self.set_negative_search_btn,
            _("Set a media file to search away from — results will exclude media similar to this."),
        )
        self.search_media_negative_path_box = AwareEntry(self)
        self.search_media_negative_path_box.setPlaceholderText(_("Negative search media path..."))
        self.search_media_negative_path_box.returnPressed.connect(
            lambda: self._app.search_ctrl.set_negative_search_for_media()
        )
        self._scroll.add_widget(self.search_media_negative_path_box)

        # Search text (embedding)
        self.search_text_btn = self._make_button(
            _("Search text (embedding mode)"),
            lambda: self._app.search_ctrl.set_search_for_text(),
        )
        create_tooltip(
            self.search_text_btn,
            _("Positive text: Find media similar to this text.\n"
              "Negative text: Exclude media similar to this text.\n"
              "Both use embedding similarity matching."),
        )

        # Positive text
        self._add_label(_("Positive text:"))
        self.search_text_box = AwareEntry(self)
        self.search_text_box.returnPressed.connect(
            lambda: self._app.search_ctrl.set_search_for_text()
        )
        self._scroll.add_widget(self.search_text_box)

        # Negative text
        self._add_label(_("Negative text:"))
        self.search_text_negative_box = AwareEntry(self)
        self.search_text_negative_box.returnPressed.connect(
            lambda: self._app.search_ctrl.set_search_for_text()
        )
        self._scroll.add_widget(self.search_text_negative_box)
        self._add_spacer()

        # ========== Compare tools =========================================
        self._add_label(_("Compare tools"))

        self.classifier_actions_btn = self._make_button(
            _("Classifier Actions"),
            lambda: self._app.window_launcher.open_classifier_actions_window(),
        )
        create_tooltip(
            self.classifier_actions_btn,
            _("Configure rules for automatically copying or moving files"
              " based on classifier results."),
        )
        self.hf_model_manager_btn = self._make_button(
            _("Model Manager"),
            lambda: self._app.window_launcher.open_hf_model_manager_window(),
        )
        create_tooltip(
            self.hf_model_manager_btn,
            _("Manage HuggingFace models used for media embeddings and comparison."),
        )
        self.embedding_seed_library_btn = self._make_button(
            _("Embedding Seed Library"),
            lambda: self._app.window_launcher.open_embedding_seed_library_window(),
        )
        create_tooltip(
            self.embedding_seed_library_btn,
            _("Browse and manage named embedding vectors saved as reusable search seeds."),
        )
        self._add_spacer()

        # ========== Run context-aware UI ==================================
        self._add_label(_("Compare actions"))

        self.label_compare_mode = self._add_label("")
        self.label_compare_mode.setWordWrap(True)
        self.refresh_compare_mode_label()
        self._app.compare_manager.set_modes_changed_callback(self.refresh_compare_mode_label)

        self.compare_settings_btn = self._make_button(
            _("Compare Settings"),
            lambda: self._app.window_launcher.open_compare_settings_window(),
        )
        create_tooltip(
            self.compare_settings_btn,
            _("Configure settings for media comparison and duplicate detection."),
        )

        # Progress bar (hidden by default)
        self.progress_bar = QProgressBar(self)
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setVisible(False)
        self._scroll.add_widget(self.progress_bar)

        # Compare buttons
        self.run_compare_btn = self._make_button(
            _("Run media compare"),
            lambda: self._app.search_ctrl.run_compare(),
        )
        create_tooltip(
            self.run_compare_btn,
            _("Run embedding-based similarity comparison on all media in the directory."),
        )
        self.find_duplicates_btn = self._make_button(
            _("Find duplicates"),
            lambda: self._app.search_ctrl.run_compare(find_duplicates=True),
        )
        create_tooltip(
            self.find_duplicates_btn,
            _("Find duplicate or near-duplicate media in the directory."),
        )
        # Search current media
        self.search_current_media_btn = self._make_button(
            _("Search current media"),
            lambda: self._app.search_ctrl.set_current_media_run_search(),
        )
        create_tooltip(
            self.search_current_media_btn,
            _("Search for media similar to the currently displayed media.\n"
              "Uses embedding similarity matching."),
        )
        self._add_spacer()

        self._add_label(_("File actions"))
        # File action buttons
        self.image_details_btn = self._make_button(
            _("Media details"),
            lambda: self._app.window_launcher.open_media_details(),
        )
        create_tooltip(
            self.image_details_btn,
            _("Show detailed metadata and information about the current media file."),
        )
        self.file_actions_btn = self._make_button(
            _("File actions"),
            lambda: self._app.window_launcher.open_file_actions_window(),
        )
        create_tooltip(
            self.file_actions_btn,
            _("View history of and reverse file actions (copy, move, delete) run on marked files."),
        )
        self.file_action_sets_btn = self._make_button(
            _("File action sets"),
            lambda: self._app.window_launcher.open_file_action_sets_window(),
        )
        create_tooltip(
            self.file_action_sets_btn,
            _("Configure and execute sets of file actions (copy/move) against the currently marked files."),
        )
        self.interceptor_rules_btn = self._make_button(
            _("Interceptor rules"),
            lambda: self._app.window_launcher.open_file_interceptor_rules_window(),
        )
        create_tooltip(
            self.interceptor_rules_btn,
            _("Configure rules that block or transform marked files as they are "
              "moved or copied to a target directory."),
        )
        self.auto_sort_confirm_btn = self._make_button(
            _("Auto-sort confirmation"),
            lambda: self._app.window_launcher.open_auto_sort_confirmation_window(),
        )
        create_tooltip(
            self.auto_sort_confirm_btn,
            _("Choose which automatically sorted categories ask for confirmation "
              "before their media is viewed."),
        )
        self.open_media_location_btn = self._make_button(
            _("Open media location"),
            lambda: self._app.file_ops_ctrl.open_media_location(),
        )
        create_tooltip(
            self.open_media_location_btn,
            _("Open the folder containing the current file in the system file manager."),
        )
        self.delete_image_btn = self._make_button(
            _("---- DELETE ----"),
            lambda: self._app.file_ops_ctrl.delete_media(),
        )
        create_tooltip(
            self.delete_image_btn,
            _("Permanently delete the current media file from disk."),
        )
        self._add_spacer()

        # -- Mode-specific button container --------------------------------
        self._mode_button_container = QVBoxLayout()
        self._mode_button_container.setContentsMargins(0, 0, 0, 0)
        mode_widget = QWidget(self)
        mode_widget.setLayout(self._mode_button_container)
        self._scroll.add_widget(mode_widget)

    def _add_spacer(self, height: int = 15) -> None:
        """Insert a simple vertical spacer in the sidebar content."""
        spacer = QWidget(self)
        spacer.setFixedHeight(max(0, int(height)))
        self._scroll.add_widget(spacer)

    # ==================================================================
    # Widget factory helpers
    # ==================================================================
    def _add_label(self, text: str) -> QLabel:
        """Add a simple text label to the sidebar."""
        lbl = QLabel(text, self)
        self._scroll.add_widget(lbl)
        return lbl

    def _make_button(self, text: str, command: Callable) -> QPushButton:
        """Create a button, connect its signal, and add it to the scroll area."""
        btn = QPushButton(text, self)
        btn.clicked.connect(command)
        self._scroll.add_widget(btn)
        return btn

    # ==================================================================
    # Dynamic (mode-specific) button management
    # ==================================================================
    def add_button(self, name: str, text: str, command: Callable) -> QPushButton:
        """Add a dynamically-named button to the mode button container."""
        if name in self._dynamic_buttons:
            return self._dynamic_buttons[name]
        btn = QPushButton(text, self)
        btn.clicked.connect(command)
        self._mode_button_container.addWidget(btn)
        self._dynamic_buttons[name] = btn
        return btn

    def destroy_button(self, name: str) -> None:
        """Remove a dynamically-added button by name."""
        btn = self._dynamic_buttons.pop(name, None)
        if btn is not None:
            self._mode_button_container.removeWidget(btn)
            btn.deleteLater()

    def add_buttons_for_mode(self) -> None:
        """Add buttons appropriate for the current application mode."""
        mode = self._app.mode
        if self._app.has_added_buttons_for_mode.get(mode, False):
            return

        if mode == Mode.SEARCH:
            cm = self._app.compare_manager
            if (cm.search_media_path
                    and cm.search_media_path.strip() != ""
                    and "toggle_media_view_btn" not in self._dynamic_buttons):
                self.add_button(
                    "toggle_media_view_btn",
                    _("Toggle media view"),
                    self._app.media_navigator.toggle_media_view,
                )
                self.add_button(
                    "replace_current_media_btn",
                    _("Replace with search media"),
                    self._app.file_ops_ctrl.replace_current_media_with_search_media,
                )

        elif mode == Mode.GROUP:
            self.add_button(
                "prev_group_btn",
                _("Previous group"),
                self._app.compare_manager.show_prev_group,
            )
            self.add_button(
                "next_group_btn",
                _("Next group"),
                self._app.compare_manager.show_next_group,
            )
            self.add_button(
                "random_purge_btn",
                _("Random purge"),
                self._app.compare_manager.random_purge_groups,
            )
            self.add_button(
                "view_ungrouped_btn",
                _("View ungrouped files"),
                self._app.compare_manager.enter_complement_mode,
            )
            self._add_location_filter_button()

        elif mode == Mode.DUPLICATES:
            self._add_location_filter_button()

        elif mode == Mode.GROUP_COMPLEMENT:
            self.add_button(
                "return_to_groups_btn",
                _("Return to groups"),
                self._app.compare_manager.return_to_group_mode,
            )

        self._app.has_added_buttons_for_mode[mode] = True

    def _add_location_filter_button(self) -> None:
        if "location_filter_btn" not in self._dynamic_buttons:
            self.add_button(
                "location_filter_btn",
                _("Location filter…"),
                self.open_location_filter_dialog,
            )

    def open_location_filter_dialog(self) -> None:
        """Open the dialog that narrows group results to groups spanning locations."""
        from Weidr.ui.compare.group_location_filter_dialog_qt import GroupLocationFilterDialog
        GroupLocationFilterDialog(self._app, self._app.compare_manager).exec()

    def remove_all_mode_buttons(self) -> None:
        """Remove all dynamically-added mode buttons and reset flags."""
        for name in list(self._dynamic_buttons.keys()):
            self.destroy_button(name)
        for mode in self._app.has_added_buttons_for_mode:
            self._app.has_added_buttons_for_mode[mode] = False

    def remove_search_mode_buttons(self) -> None:
        """Remove buttons specific to search mode."""
        for name in ("toggle_media_view_btn", "replace_current_media_btn"):
            self.destroy_button(name)
        # Buttons are gone -- clear the "already added" guard so a later
        # add_buttons_for_mode() call actually re-adds them instead of no-op'ing.
        self._app.has_added_buttons_for_mode[Mode.SEARCH] = False

    def remove_group_mode_buttons(self) -> None:
        """Remove buttons specific to group/duplicates mode."""
        for name in ("prev_group_btn", "next_group_btn", "random_purge_btn", "view_ungrouped_btn",
                     "location_filter_btn"):
            self.destroy_button(name)
        self._app.has_added_buttons_for_mode[Mode.GROUP] = False
        self._app.has_added_buttons_for_mode[Mode.DUPLICATES] = False

    def remove_complement_mode_buttons(self) -> None:
        """Remove buttons specific to group-complement mode."""
        self.destroy_button("return_to_groups_btn")
        self._app.has_added_buttons_for_mode[Mode.GROUP_COMPLEMENT] = False

    # ==================================================================
    # Progress bar
    # ==================================================================
    def start_progress_bar(self) -> None:
        """Show an indeterminate (bouncing) progress bar."""
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setVisible(True)

    def stop_progress_bar(self) -> None:
        """Hide the progress bar."""
        self.progress_bar.setVisible(False)
        self.progress_bar.setRange(0, 100)

    # ==================================================================
    # Sidebar-triggered actions (signal handlers)
    # ==================================================================
    def _on_sort_by_changed(self, text: str) -> None:
        """Handle sort-by dropdown change."""
        if self.sort_by_choice.currentIndex() >= self._sort_by_member_count:
            self._apply_list_sort_choice(self.sort_by_choice.currentIndex())
            return
        try:
            new_sort_by = SortBy.get(text)
            self._app.file_browser.set_sort_by(new_sort_by)
            self._app.file_browser.refresh()
            self.sort_direction_choice.setEnabled(new_sort_by != SortBy.RANDOMIZE)
            if self._app.mode == Mode.BROWSE:
                self._app.media_navigator.show_next_media()
        except Exception as e:
            logger.error(_("Error changing sort: {0}").format(e))

    def _on_sort_changed(self, text: str) -> None:
        """Handle sort-direction dropdown change."""
        list_sort = self._app.file_browser.list_sort
        if list_sort is not None:
            self._set_list_sort(ListSort(list_sort.column, text == Sort.DESC.get_text()))
            return
        try:
            sort = Sort.DESC if text == Sort.DESC.get_text() else Sort.ASC
            self._app.file_browser.set_sort(sort)
            self._app.file_browser.refresh()
            if self._app.mode == Mode.BROWSE:
                self._app.media_navigator.show_next_media()
        except Exception as e:
            logger.error(_("Error changing sort direction: {0}").format(e))

    def _on_set_file_filter(self) -> None:
        """Handle inclusion pattern entry Return key."""
        if self._app.slideshow_config.end_slideshows():
            self._app.media_navigator.stop_slideshow_timers()
            self._app.clear_new_media_queue()
            self._app.notification_ctrl.toast(_("Ended slideshows"))
        pattern = self.file_filter_entry.text().strip()
        self._app.file_browser.set_filter(pattern if pattern else None)
        self._app.refresh(file_check=False)

    def clear_file_filter(self) -> None:
        """Clear the file filter entry and apply it, as if the user had
        emptied the entry and pressed Return."""
        self.file_filter_entry.clear()
        self._on_set_file_filter()

    def _on_toggle_recursive(self, state: int) -> None:
        """Handle recursive checkbox toggle."""
        is_recursive = state == Qt.CheckState.Checked.value
        self._app.apply_recursive_toggle(is_recursive)

    def _on_toggle_fill_canvas(self, state: int) -> None:
        """Handle fill-canvas checkbox toggle."""
        self._app.media_frame.set_fill_canvas(state == Qt.CheckState.Checked.value)

    def _on_toggle_search_return_closest(self, state: int) -> None:
        """Handle search-return-closest checkbox toggle."""
        self._app.compare_manager.toggle_search_only_return_closest()

    # ==================================================================
    # External update hooks
    # ==================================================================
    def set_mode_label(self, text: str) -> None:
        """Update the mode indicator label."""
        self.label_mode.setText(text)

    def refresh_compare_mode_label(self) -> None:
        """Show the compare mode the next compare uses, or how many are
        combined, with their names in the tooltip."""
        manager = self._app.compare_manager
        modes = list(dict.fromkeys(
            cfg.compare_mode for cfg in manager.get_mode_instances() if cfg.enabled))
        if len(modes) > 1:
            text = _("Multiple compare modes ({0})").format(len(modes))
            tooltip = "\n".join(mode.get_text() for mode in modes)
        else:
            mode = modes[0] if modes else manager.compare_mode
            text = _("Compare mode: {0}").format(mode.get_text() if mode else _("None"))
            tooltip = ""
        self.label_compare_mode.setText(text)
        self.label_compare_mode.setToolTip(tooltip)

    def update_base_dir_display(self, base_dir: str) -> None:
        """Update the base directory entry widget."""
        self.set_base_dir_box.setPlaceholderText(_("Enter base directory..."))
        self.set_base_dir_box.setText(base_dir)

    def show_list_in_base_dir_display(self, list_name: str) -> None:
        """While a list is browsed: an empty entry naming the list, so Enter
        opens the directory picker and typing a directory leaves the list."""
        self.set_base_dir_box.setText("")
        self.set_base_dir_box.setPlaceholderText(_("Browsing list {0}").format(list_name))

    def update_current_media_label(self, text: str) -> None:
        """Update the current media name label: relative folder, filename and any
        extra line, each shortened to fit; the tooltip holds the full text."""
        self.label_current_media_name.set_full_text(text)

    def update_state_label(self, text: str) -> None:
        """Update the file state label (e.g. '5 / 120')."""
        self.label_state.setText(text)

    def sync_list_sort_choices(self) -> None:
        """
        While a list opened from the File List dialog is open, offer its sorts
        (list order, then each column) after the file attribute sorts, and show
        the list sort when it orders the files. Without one, remove them.
        """
        fb = self._app.file_browser
        combo = self.sort_by_choice
        if fb.file_list is None and combo.count() == self._sort_by_member_count:
            return
        combo.blockSignals(True)
        self.sort_direction_choice.blockSignals(True)
        try:
            while combo.count() > self._sort_by_member_count:
                combo.removeItem(combo.count() - 1)
            if fb.file_list is not None:
                combo.addItem(_("List order"))
                for column in fb.file_list.columns:
                    combo.addItem(_("List column: {0}").format(column))
            list_sort = fb.list_sort
            if list_sort is not None:
                offset = 0 if list_sort.column is None else \
                    1 + fb.file_list.columns.index(list_sort.column)
                combo.setCurrentIndex(self._sort_by_member_count + offset)
                direction = Sort.DESC if list_sort.descending else Sort.ASC
                self.sort_direction_choice.setCurrentText(direction.get_text())
                self.sort_direction_choice.setEnabled(True)
            else:
                combo.setCurrentText(fb.get_sort_by().get_text())
                self.sort_direction_choice.setCurrentText(fb.sort.get_text())
                self.sort_direction_choice.setEnabled(fb.get_sort_by() != SortBy.RANDOMIZE)
        finally:
            combo.blockSignals(False)
            self.sort_direction_choice.blockSignals(False)

    def _apply_list_sort_choice(self, index: int) -> None:
        file_list = self._app.file_browser.file_list
        if file_list is None:
            return
        offset = index - self._sort_by_member_count
        column = None if offset == 0 else file_list.columns[offset - 1]
        descending = self.sort_direction_choice.currentText() == Sort.DESC.get_text()
        self.sort_direction_choice.setEnabled(True)
        self._set_list_sort(ListSort(column, descending))

    def _set_list_sort(self, list_sort: ListSort) -> None:
        try:
            self._app.file_browser.set_list_sort(list_sort)
            if self._app.mode == Mode.BROWSE:
                self._app.media_navigator.show_next_media()
        except Exception as e:
            logger.error(_("Error changing list sort: {0}").format(e))

    def set_sort_by_value(self, text: str) -> None:
        """Programmatically set the sort-by combo without triggering the signal."""
        self.sort_by_choice.blockSignals(True)
        self.sort_by_choice.setCurrentText(text)
        self.sort_by_choice.blockSignals(False)

    def set_sort_value(self, text: str) -> None:
        """Programmatically set the sort-direction combo without triggering the signal."""
        self.sort_direction_choice.blockSignals(True)
        self.sort_direction_choice.setCurrentText(text)
        self.sort_direction_choice.blockSignals(False)
