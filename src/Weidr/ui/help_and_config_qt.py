"""
HelpAndConfig -- keyboard shortcuts and editable settings (PySide6).

Help tab: shortcut reference tables (main window, move marks, media details,
go to file).  Config tab: editable application settings.
"""

from __future__ import annotations

import threading
from typing import Optional

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtGui import QShortcut, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QScrollArea, QSizePolicy, QTabWidget,
    QVBoxLayout, QWidget,
)

from lib.multi_display_qt import SmartDialog
from lib.qt_alert import qt_alert
from Weidr.ui.app_style import AppStyle
from Weidr.utils.config import config
from Weidr.utils.llm_config import is_remote_url
from Weidr.utils.llm_secrets import REFUSAL_RETRY_API_KEY_ID, get_llm_api_key, set_llm_api_key
from Weidr.utils.translations import _, format_shortcut


class _ResultBridge(QObject):
    """Carries a worker thread's result to the GUI thread."""

    posted = Signal(object)


class HelpAndConfig(SmartDialog):
    """Help & Config dialog with keyboard shortcut tables and config settings."""

    has_run_import = False

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        position_parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(
            parent=parent,
            position_parent=position_parent or parent,
            title=_("Help and Config"),
            geometry="900x600",
        )
        self._help_labels: list[QLabel] = []

        tab_style = f"""
            QTabWidget::pane {{
                border: 1px solid {AppStyle.BORDER_COLOR};
                background: {AppStyle.BG_COLOR};
            }}
            QTabBar::tab {{
                color: {AppStyle.FG_COLOR};
                background: {AppStyle.BG_COLOR};
                padding: 6px 18px;
            }}
            QTabBar::tab:selected {{ background: {AppStyle.BG_INPUT}; }}
            QTabBar::tab:hover    {{ background: {AppStyle.BG_INPUT}; }}
        """
        tab_widget = QTabWidget(self)
        tab_widget.setStyleSheet(tab_style)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(tab_widget)

        col_0_width = 250

        # ==============================================================
        # Helper: create a scrollable grid tab in *tabs* (default: the
        # top-level tabs) and point self._grid at it
        # ==============================================================
        def _start_tab(label: str, tabs: QTabWidget = tab_widget) -> QVBoxLayout:
            outer = QWidget()
            outer.setStyleSheet(f"background: {AppStyle.BG_COLOR};")
            outer_vbox = QVBoxLayout(outer)
            outer_vbox.setContentsMargins(0, 0, 0, 0)
            outer_vbox.setSpacing(0)
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            scroll.setStyleSheet(
                f"QScrollArea {{ background: {AppStyle.BG_COLOR}; border: none; }}"
            )
            viewport = QWidget()
            viewport.setStyleSheet(f"background: {AppStyle.BG_COLOR};")
            grid = QGridLayout(viewport)
            grid.setAlignment(Qt.AlignTop)
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 9)
            scroll.setWidget(viewport)
            outer_vbox.addWidget(scroll)
            tabs.addTab(outer, label)
            self._grid = grid
            self._row = 0
            return outer_vbox

        # ==============================================================
        # Help tab
        # ==============================================================
        _start_tab(_("Help"))

        # --- Main Window Shortcuts -------------------------------------
        self._add_section_title(_("Main Window Shortcuts"))

        self._add_sub_section_title(_("Navigation"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Left/Right Arrow\nMouse Wheel Up/Down": _("Show previous/next media"),
            "Home": _("Go to first sorted media"),
            "End": _("Go to last sorted media"),
            "Page Up/Down": _("Page through media"),
            "Shift+Backspace": _("Go back to previously viewed media"),
            "Shift+Left/Right Arrow": _("Show previous/next group"),
            "Ctrl+Shift+Left/Right Arrow": _("Show previous/next supergroup"),
        }, col_0_width)

        self._add_sub_section_title(_("View"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Shift+F / F11": _("Toggle fullscreen"),
            "Escape": _("Exit fullscreen"),
            "Ctrl+H": _("Hide/show sidebar"),
            "Ctrl+Shift+G": _("Toggle masonry/grid view"),
            "Ctrl+B": _("Return to browsing mode"),
            "Ctrl+S": _("Toggle slideshow"),
        }, col_0_width)

        self._add_sub_section_title(_("Info / Details"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Shift+D": _("Show media details"),
            "Shift+R": _("View related image (controlnet, etc.)"),
            "Shift+T": _("Find related images in open window"),
            "Shift+E": _("Copy image prompt to clipboard"),
            "Shift+K": _("View last moved media mark"),
            "Ctrl+Shift+K": _("View last system-moved media"),
            "Shift+H / F1": _("Show help window"),
            "Right Click": _("Open context menu"),
        }, col_0_width)

        self._add_sub_section_title(_("Search / Compare"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Shift+A": _("Search current media in current window"),
            "Ctrl+A": _("Search current media in new window"),
            "Shift+Z": _("Add current media to negative search"),
            "Ctrl+Shift+S": _("Run next text embedding search preset"),
            "Ctrl+L": _("Run last seek-to-trigger action"),
        }, col_0_width)

        self._add_sub_section_title(_("Image Generation"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Shift+I": _("Run image generation"),
            "Shift+Q": _("Randomly modify image"),
            "Shift+W": _("Source a random prompt"),
            "Ctrl+Return": _("Continue image generation"),
            "Ctrl+Shift+Return": _("Cancel image generation"),
            "Ctrl+Alt+Return": _("Revert image generation to simple settings"),
        }, col_0_width)

        self._add_sub_section_title(_("Marks"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Shift+M": _("Add or remove a mark for current media"),
            "Shift+N": _("Add all marks between most recently set and current selected inclusive, or all marks in current group"),
            "Shift+G": _("Go to next mark"),
            "Shift+C": _("Clear marks list"),
            "Ctrl+C": _("Copy marks list"),
            "Ctrl+D": _("Set current marks from previous marks list"),
            "Shift+Y": _("Set marks from downstream related images"),
            "Ctrl+Y": _("Mark sources with downstream files in current directory"),
            "Ctrl+Shift+Y": _("Open related images window (includes mark-all-downstream action)"),
            "Alt+Y": _("Set marks from downstream related images in all open windows"),
            "Ctrl+U": _("Mark the related image family of the current image"),
            "0-9": _("Run hotkey marks action"),
            "Shift+0-9": _("Run hotkey marks action (shift variant)"),
        }, col_0_width)

        self._add_sub_section_title(_("Marks Actions"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Ctrl+R": _("Run previous marks action"),
            "Ctrl+E": _("Run penultimate marks action"),
            "Ctrl+Shift+E": _("Run third-most-recent marks action"),
            "Ctrl+T": _("Run permanent marks action"),
            "Ctrl+Shift+T": _("Run file action set"),
            "Ctrl+Shift+F": _("Move to the folder named by the file list row"),
            "Ctrl+Z": _("Undo previous marks changes"),
            "Ctrl+X": _("Undo last marked files move"),
            "Ctrl+Shift+I": _("Create interpolation GIF from marked files"),
        }, col_0_width)

        self._add_sub_section_title(_("File Operations"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Shift+O": _("Open media location"),
            "Shift+P": _("Open image in GIMP"),
            "Shift+V": _("Hide current media"),
            "F2": _("Rename current media file"),
            "Shift+B": _("Clear all hidden media"),
            "Shift+U": _("Run refacdir"),
            "Shift+S": _("Capture screenshot or copy PDF/SVG/HTML image"),
            "Shift+Delete\nMouse Wheel Click": _("Delete media (or marked file group if marks window selected)"),
            "Ctrl+Shift+Delete": _("Delete current base directory and all contents"),
            "Ctrl+Shift+P": _("Interactive crop"),
            "Ctrl+Shift+B": _("Interactive box"),
            "Ctrl+Shift+R": _("Reapply last crop/box selection to current media"),
        }, col_0_width)

        self._add_sub_section_title(_("Prevalidation"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Shift+J": _("Run content filters for all files in the current directory"),
            "Shift+L": _("Toggle content filters"),
            "Ctrl+Shift+D": _("Toggle extra debug logging"),
        }, col_0_width)

        self._add_sub_section_title(_("Window Management"))
        self._add_help_table({
            _("Command"): _("Description"),
            "Ctrl+Q": _("Quit"),
            "Ctrl+Tab": _("Cycle to next window"),
            "Ctrl+Shift+Tab": _("Cycle to previous window"),
            "Shift+Escape": _("Close secondary window"),
            "Ctrl+W": _("Open new compare window"),
            "Ctrl+G": _("Open Go to file window"),
            "Ctrl+I": _("Open Go to file window with current media"),
            "Ctrl+F": _("Open Favorites window"),
            "Ctrl+N": _("Open marks action history window"),
            "Ctrl+M": _("Open marks window"),
            "Ctrl+K": _("Open marks window (no GUI)"),
            "Ctrl+J": _("Open content filters window"),
            "Ctrl+P": _("Open security configuration window"),
            "Ctrl+V": _("Open type configuration window"),
            "Ctrl+Shift+C": _("Open compare settings window"),
            "Ctrl+Shift+M": _("Open model manager window"),
            "Ctrl+Shift+N": _("Open directory notes window"),
        }, col_0_width)

        # --- Move Marks Window Shortcuts ------------------------------
        self._add_divider()
        self._add_section_title(_("Move Marks Window Shortcuts"))

        marks_scope = QLabel(
            _("These shortcuts apply when the Move Marks dialog has keyboard focus "
              "(Ctrl+M full window, or Ctrl+K minimal). They take priority over the "
              "same keys in the main window while this dialog is active."),
        )
        marks_scope.setWordWrap(True)
        marks_scope.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        marks_scope.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        marks_scope.setContentsMargins(0, 0, 0, 8)
        marks_scope.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR};"
        )
        self._grid.addWidget(marks_scope, self._row, 0, 1, 2)
        self._row += 1
        self._help_labels.append(marks_scope)

        self._add_help_table({
            _("Command"): _("Description"),
            "Escape": _("Close Move Marks window"),
            "Enter": _("Move marked files to inferred target (filtered row, filter text, or last used)"),
            "Shift+Enter": _("Copy marked files instead of move"),
            "Ctrl+Enter": _("Choose destination folder, then move or copy"),
            "Alt+Enter": _("Move or copy using the penultimate marks action target"),
            "Shift+Delete": _("Delete all marked files"),
            "Ctrl+T": _("Arm permanent mark target (next Move/Copy sets the permanent action)"),
            "Ctrl+Shift+O": _("Sort filtered target directories by CLIP embedding (GUI mode only)"),
            "Ctrl+H": _("Open hotkey actions configuration (password)"),
            "Page Up / Page Down": _("Rotate the filtered target list in chunks"),
            "Up / Down": _("Rotate the filtered target list one row (GUI updates the list)"),
            "Backspace": _("Remove last character from target name filter"),
            _("Letter keys"): _("Filter target directories by name (both window modes)"),
            "Right Click": _("Test marked files in directory (use Ctrl/Alt/Shift for variants)"),
            "Mouse Wheel Click": _("Delete all marked files"),
        }, col_0_width)

        # --- Image Details Shortcuts ----------------------------------
        self._add_divider()
        self._add_section_title(_("Image Details Shortcuts"))

        self._add_help_table({
            _("Command"): _("Description"),
            "Shift+C": _("Crop Image (Smart Detect)"),
            "Shift+L": _("Rotate Image Left"),
            "Shift+R": _("Rotate Image Right"),
            "Shift+E": _("Enhance Image"),
            "Shift+A": _("Random Crop"),
            "Shift+Q": _("Randomly Modify Image"),
            "Shift+H": _("Flip Image Horizontally"),
            "Shift+V": _("Flip Image Vertically"),
            "Shift+X": _("Copy Without EXIF"),
            "Shift+J": _("Convert to JPG"),
            "Shift+D": _("Show Metadata"),
            "Shift+R": _("Open Related Image"),
            "Shift+I": _("Run Image Generation"),
            "Shift+Y": _("Redo Prompt"),
        }, col_0_width)

        note = QLabel(
            _("Note: Using Ctrl instead of Shift marks the created file "
              "and opens the marks window without GUI."),
        )
        note.setWordWrap(True)
        note.setAlignment(Qt.AlignLeft | Qt.AlignTop)
        note.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Minimum)
        note.setContentsMargins(10, 10, 10, 10)
        note.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR}; padding: 0;"
        )
        self._grid.addWidget(note, self._row, 0, 1, 2)
        note.setMinimumHeight(note.sizeHint().height())
        self._row += 1
        self._help_labels.append(note)

        # --- Go To File Shortcuts -------------------------------------
        self._add_divider()
        self._add_section_title(_("Go To File Shortcuts"))

        self._add_help_table({
            _("Command"): _("Description"),
            "Ctrl+G": _("Go To Last Moved"),
            "Ctrl+B": _("Browse File"),
            "Ctrl+R": _("Current Media"),
            "Ctrl+F": _("Find Related Files"),
            "Ctrl+E": _("Extract Base ID"),
            "Ctrl+D": _("Browse Directory"),
        }, col_0_width)

        # ==============================================================
        # Config tab: its own row of tabs above a Save bar that collects
        # the widgets of all of them, so Save is in view on every one.
        # ==============================================================
        config_page = QWidget()
        config_page.setStyleSheet(f"background: {AppStyle.BG_COLOR};")
        config_page_vbox = QVBoxLayout(config_page)
        config_page_vbox.setContentsMargins(0, 0, 0, 0)
        config_page_vbox.setSpacing(0)
        config_tabs = QTabWidget()
        config_tabs.setStyleSheet(tab_style)
        config_page_vbox.addWidget(config_tabs)
        tab_widget.addTab(config_page, _("Config"))

        _start_tab(_("General"), config_tabs)

        # --- General --------------------------------------------------
        self._add_sub_section_title(_("General"))
        self._cb_always_open_new_windows = self._add_checkbox_row(
            _("Always Open New Windows"), config.always_open_new_windows,
        )
        self._le_font_size = self._add_entry_row(
            _("Font Size"), str(config.font_size),
        )
        self._le_default_main_window_size = self._add_entry_row(
            _("Default Main Window Size"), str(config.default_main_window_size),
        )
        self._le_default_secondary_window_size = self._add_entry_row(
            _("Default Secondary Window Size"), str(config.default_secondary_window_size),
        )
        self._le_background_opacity = self._add_entry_row(
            _("Background Opacity (0.0-1.0; depends on OS compositing support)"),
            str(config.background_opacity),
        )
        self._cb_show_negative_prompt = self._add_checkbox_row(
            _("Show Negative Prompt in Image Details"), config.show_negative_prompt,
        )
        self._cb_media_volume_use_eq = self._add_checkbox_row(
            _("Use Per-Instance EQ Volume Control"), config.media_volume_use_eq,
        )
        self._cb_show_toasts = self._add_checkbox_row(
            _("Show Toasts"), config.show_toasts,
        )
        self._le_toasts_persist = self._add_entry_row(
            _("Toasts Persist (sec)"), str(config.toasts_persist_seconds),
        )
        self._le_title_notify_persist = self._add_entry_row(
            _("Title Notify Persist (sec)"), str(config.title_notify_persist_seconds),
        )

        # --- Slideshow ------------------------------------------------
        self._add_sub_section_title(_("Slideshow"))
        self._le_slideshow_interval = self._add_entry_row(
            _("Interval (sec)"), str(config.slideshow_interval_seconds),
        )
        self._le_slideshow_video_cap = self._add_entry_row(
            _("Video (sec): 0=interval, >0=max, <0=full clip"),
            str(config.slideshow_dynamic_video_max_seconds),
        )
        self._le_slideshow_gif_cap = self._add_entry_row(
            _("GIF/WebP (sec): 0=interval, >0=max, <0=one full loop"),
            str(config.slideshow_dynamic_gif_max_seconds),
        )
        self._le_slideshow_pdf_pages = self._add_entry_row(
            _("PDF pages: 0=interval, N>0=N×interval, N<0=page count×interval"),
            str(config.slideshow_dynamic_pdf_max_pages),
        )

        # --- Comparison / Search -------------------------------------
        self._add_sub_section_title(_("Comparison / Search"))

        sort_label = self._make_label(_("Sort By"), col_0_width)
        sort_label.setFixedWidth(col_0_width)
        sort_value = self._make_label(str(config.sort_by))
        self._grid.addWidget(sort_label, self._row, 0, Qt.AlignLeft | Qt.AlignTop)
        self._grid.addWidget(sort_value, self._row, 1, Qt.AlignLeft | Qt.AlignTop)
        self._row += 1

        self._le_max_search_results = self._add_entry_row(
            _("Max Search Results"), str(config.max_search_results),
        )
        self._cb_presets_exclusive = self._add_checkbox_row(
            _("Text Embedding Presets Exclusive Mode"), config.text_embedding_search_presets_exclusive,
        )
        self._le_dup_threshold_embedding = self._add_entry_row(
            _("Potential Duplicate Threshold (embedding)"), str(config.threshold_potential_duplicate_embedding),
        )
        self._le_dup_threshold_color = self._add_entry_row(
            _("Potential Duplicate Threshold (color)"), str(config.threshold_potential_duplicate_color),
        )
        self._le_embed_sample_ratio = self._add_entry_row(
            _("Embedding Compare Dynamic Media Sample Ratio"), str(config.compare_embedding_dynamic_media_sample_ratio),
        )
        self._le_embed_max_samples = self._add_entry_row(
            _("Embedding Compare Dynamic Media Max Samples"), str(config.compare_embedding_dynamic_media_max_samples),
        )

        # --- File Operations / Marks ---------------------------------
        self._add_sub_section_title(_("File Operations / Marks"))
        self._cb_image_tagging = self._add_checkbox_row(
            _("Image Tagging Enabled"), config.image_tagging_enabled,
        )
        self._cb_escape_backslash = self._add_checkbox_row(
            _("Escape Backslash Filepaths"), config.escape_backslash_filepaths,
        )
        self._cb_delete_instantly = self._add_checkbox_row(
            _("Delete Instantly"), config.delete_instantly,
        )
        self._le_trash_folder = self._add_entry_row(
            _("Trash Folder"), str(config.trash_folder or ""),
        )
        self._cb_clear_marks_errors = self._add_checkbox_row(
            _("Clear Marks with Errors After Move"), config.clear_marks_with_errors_after_move,
        )
        self._cb_overwrite_on_move = self._add_checkbox_row(
            _("Overwrite Existing Files When Moving Marks"), config.move_marks_overwrite_existing_file,
        )
        self._le_file_actions_history_max = self._add_entry_row(
            _("Marks Action History Max"), str(config.file_actions_history_max),
        )

        # --- File Check ----------------------------------------------
        self._add_sub_section_title(_("File Check"))
        self._le_file_check_interval = self._add_entry_row(
            _("File Check Interval (sec)"), str(config.file_check_interval_seconds),
        )
        self._le_skip_file_check_over = self._add_entry_row(
            _("Skip File Check If Files Over"), str(config.file_check_skip_if_n_files_over),
        )

        # --- Screenshots ---------------------------------------------
        self._add_sub_section_title(_("Screenshots"))
        self._le_screenshot_directory = self._add_entry_row(
            _("Screenshot Directory"), str(config.screenshot_directory or ""),
        )
        self._cb_save_screenshot_same_dir = self._add_checkbox_row(
            _("Save Screenshot to Same Directory"), config.save_screenshot_to_same_dir,
        )

        # --- Prevalidation (Dynamic Media) ---------------------------
        self._add_sub_section_title(_("Prevalidation (Dynamic Media)"))
        self._cb_enable_prevalidations = self._add_checkbox_row(
            _("Enable Prevalidations"), config.enable_prevalidations,
        )
        self._cb_prevalidate_direct_display = self._add_checkbox_row(
            _("Prevalidate on Direct Media Display (go-to-file, Home/End, related image)"),
            config.prevalidate_on_direct_media_display,
        )
        self._le_dyn_min_samples = self._add_entry_row(
            _("Min Sample Count"), str(config.dynamic_media_min_sample_count),
        )
        self._le_dyn_max_frames = self._add_entry_row(
            _("Max Sample Frames"), str(config.dynamic_media_max_sample_frames),
        )
        self._le_dyn_max_pages = self._add_entry_row(
            _("Max Sample Pages"), str(config.dynamic_media_max_sample_pages),
        )
        self._le_dyn_max_duration = self._add_entry_row(
            _("Max Sample Duration (sec, 0=no cap)"), str(config.dynamic_media_max_sample_duration_seconds),
        )
        self._le_dyn_max_size_mb = self._add_entry_row(
            _("Max Sample File Size (MB, 0=no cap)"), str(config.dynamic_media_max_sample_size_mb),
        )

        # --- Large Images --------------------------------------------
        self._add_sub_section_title(_("Large Images"))
        self._le_large_dim_threshold = self._add_entry_row(
            _("Large Image Threshold (px)"), str(config.large_image_dim_threshold_px),
        )
        self._le_large_preview_overscan = self._add_entry_row(
            _("Large Preview Overscan"), str(config.large_image_preview_overscan),
        )
        self._le_large_preview_max_dim = self._add_entry_row(
            _("Large Preview Max Dimension"), str(config.large_image_preview_max_dim),
        )
        self._cb_large_hq_downscale = self._add_checkbox_row(
            _("Large Image HQ Idle Downscale"), config.large_image_enable_hq_idle_downscale,
        )
        self._cb_large_full_promotion = self._add_checkbox_row(
            _("Large Image Full-Res Promotion"), config.large_image_enable_full_res_promotion,
        )
        self._le_large_hq_ratio_threshold = self._add_entry_row(
            _("Large HQ Downscale Ratio Threshold"), str(config.large_image_hq_downscale_ratio_threshold),
        )
        self._le_large_promotion_min_ram = self._add_entry_row(
            _("Large Promotion Min Free RAM (GB)"), str(config.large_image_promotion_min_free_ram_gb),
        )
        self._le_large_promotion_max_mb = self._add_entry_row(
            _("Large Promotion Max Estimated (MB)"), str(config.large_image_promotion_max_estimated_mb),
        )
        self._le_large_promotion_ram_fraction = self._add_entry_row(
            _("Large Promotion RAM Fraction"), str(config.large_image_promotion_available_ram_fraction),
        )

        # --- External Tools ------------------------------------------
        self._add_sub_section_title(_("External Tools"))
        self._le_gimp_exe = self._add_entry_row(
            _("GIMP Executable Location"), str(config.gimp_exe_loc or ""),
        )
        self._le_gimp_locale = self._add_entry_row(
            _("GIMP Locale (blank = follow app locale)"), str(config.gimp_locale or ""),
        )
        self._le_sd_prompt_reader = self._add_entry_row(
            _("Stable Diffusion Prompt Reader Location"), str(config.sd_prompt_reader_loc or ""),
        )
        self._le_chromium_exe = self._add_entry_row(
            _("Chrome/Edge/Chromium Executable for HTML and ePub (blank = auto-detect)"),
            str(config.chromium_exe_loc or ""),
        )

        # ==============================================================
        # Config > Media Edits tab: frame extraction and random image edits
        # ==============================================================
        _start_tab(_("Media Edits"), config_tabs)

        self._add_sub_section_title(_("Frame Extraction"))
        self._cb_frames_use_first = self._add_checkbox_row(
            _("Extract the First Frame"), config.frame_extraction_use_first_frame,
        )
        self._cb_frames_use_last = self._add_checkbox_row(
            _("Extract the Last Frame"), config.frame_extraction_use_last_frame,
        )
        self._cb_frames_use_trigger = self._add_checkbox_row(
            _("Extract the Triggering Frame"), config.frame_extraction_use_trigger,
        )
        self._le_frames_trigger_action = self._add_entry_row(
            _("Trigger Action Name (blank = skip that strategy)"),
            str(config.frame_extraction_trigger_action or ""),
        )
        self._le_frames_trigger_kind = self._add_entry_row(
            _("Trigger Kind (classifier_action or prevalidation)"),
            str(config.frame_extraction_trigger_kind),
        )
        self._cb_frames_skip_duplicates = self._add_checkbox_row(
            _("Skip Frames Already Extracted"), config.frame_extraction_skip_duplicate_frames,
        )
        self._le_frames_last_lookback = self._add_entry_row(
            _("Last Frame Lookback (sec)"),
            str(config.frame_extraction_last_frame_lookback_seconds),
        )
        self._le_frames_output_directory = self._add_entry_row(
            _("Frame Output Directory"), str(config.peek_output_directory or ""),
        )
        self._cb_frames_save_same_dir = self._add_checkbox_row(
            _("Save Frames to Same Directory"), config.peek_save_to_same_dir,
        )

        self._add_sub_section_title(_("Frame Extraction (PEEK)"))
        self._cb_enable_peek = self._add_checkbox_row(
            _("Enable PEEK Frame Detection (needs the optional peek package)"),
            config.enable_peek_frame_detection,
        )
        self._le_peek_device = self._add_entry_row(
            _("PEEK Device (auto, cpu, cuda)"), str(config.peek_device),
        )
        self._le_peek_default_k = self._add_entry_row(
            _("PEEK Frames per Media"), str(config.peek_default_k),
        )
        self._le_peek_default_fps = self._add_entry_row(
            _("PEEK Candidate Sample Rate (fps)"), str(config.peek_default_fps),
        )
        self._le_peek_max_candidates = self._add_entry_row(
            _("PEEK Max Candidate Frames"), str(config.peek_max_candidate_frames),
        )
        self._le_peek_max_frames = self._add_entry_row(
            _("PEEK Max Frames Written per Media"), str(config.peek_max_frames_per_media),
        )
        self._le_peek_minutes_per_extra = self._add_entry_row(
            _("PEEK Minutes per Extra Frame (0 = flat count)"),
            str(config.peek_minutes_per_extra_frame),
        )
        self._le_peek_max_duration = self._add_entry_row(
            _("PEEK Max Video Duration (sec, 0 = no limit)"),
            str(config.peek_max_video_duration_seconds),
        )

        self._add_sub_section_title(_("Random Image Edits"))
        self._cb_preview_random_edits = self._add_checkbox_row(
            _("Preview Random Edits Before Writing (modify / scramble)"),
            config.preview_random_edits,
        )

        # ==============================================================
        # Config > LLM tab
        # ==============================================================
        _start_tab(_("LLM"), config_tabs)
        self._build_llm_tab()

        # -- Save button (below the Config tabs, outside their scroll areas)
        save_bar = QWidget()
        save_bar.setStyleSheet(
            f"background: {AppStyle.BG_COLOR}; "
            f"border-top: 1px solid {AppStyle.BORDER_COLOR};"
        )
        save_bar_layout = QHBoxLayout(save_bar)
        save_bar_layout.setContentsMargins(8, 6, 8, 6)
        self._save_btn = QPushButton(_("Save Config"))
        self._save_btn.setStyleSheet(
            f"QPushButton {{ color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_INPUT}; "
            f"border: 1px solid {AppStyle.BORDER_COLOR}; padding: 4px 16px; }}"
            f"QPushButton:hover {{ background: {AppStyle.BG_COLOR}; }}"
        )
        self._save_btn.clicked.connect(self._save_config)
        save_bar_layout.addWidget(self._save_btn)
        save_bar_layout.addStretch()
        config_page_vbox.addWidget(save_bar)

        # -- Escape to close ---------------------------------------------
        shortcut = QShortcut(QKeySequence(Qt.Key_Escape), self)
        shortcut.activated.connect(self.close)

    # ==================================================================
    # Helpers
    # ==================================================================
    def close_windows(self, event=None) -> None:  # noqa: D401
        self.close()

    def _save_config(self) -> None:
        """Collect Config-tab widget values and delegate validation + persistence."""
        # Checkboxes supply bool directly; line edits supply str for config to coerce.
        checkbox_fields: list[tuple[str, str]] = [
            ("_cb_always_open_new_windows",    "always_open_new_windows"),
            ("_cb_show_negative_prompt",       "show_negative_prompt"),
            ("_cb_media_volume_use_eq",        "media_volume_use_eq"),
            ("_cb_show_toasts",                "show_toasts"),
            ("_cb_presets_exclusive",          "text_embedding_search_presets_exclusive"),
            ("_cb_image_tagging",              "image_tagging_enabled"),
            ("_cb_escape_backslash",           "escape_backslash_filepaths"),
            ("_cb_delete_instantly",           "delete_instantly"),
            ("_cb_clear_marks_errors",         "clear_marks_with_errors_after_move"),
            ("_cb_overwrite_on_move",          "move_marks_overwrite_existing_file"),
            ("_cb_save_screenshot_same_dir",   "save_screenshot_to_same_dir"),
            ("_cb_enable_prevalidations",      "enable_prevalidations"),
            ("_cb_prevalidate_direct_display", "prevalidate_on_direct_media_display"),
            ("_cb_large_hq_downscale",         "large_image_enable_hq_idle_downscale"),
            ("_cb_large_full_promotion",       "large_image_enable_full_res_promotion"),
            # Media Edits tab
            ("_cb_frames_use_first",           "frame_extraction_use_first_frame"),
            ("_cb_frames_use_last",            "frame_extraction_use_last_frame"),
            ("_cb_frames_use_trigger",         "frame_extraction_use_trigger"),
            ("_cb_frames_skip_duplicates",     "frame_extraction_skip_duplicate_frames"),
            ("_cb_frames_save_same_dir",       "peek_save_to_same_dir"),
            ("_cb_enable_peek",                "enable_peek_frame_detection"),
            ("_cb_preview_random_edits",       "preview_random_edits"),
            # LLM tab
            ("_cb_llm_enabled",                "llm_enabled"),
            ("_cb_llm_send_jpeg",              "llm_send_images_as_jpeg"),
            ("_cb_llm_use_streaming",          "llm_use_streaming"),
            ("_cb_llm_stream_redundancy",      "llm_stream_redundancy"),
            ("_cb_llm_track",                  "llm_track_prompts_and_responses"),
            ("_cb_llm_audio_enabled",          "llm_audio_enabled"),
        ]
        entry_fields: list[tuple[str, str]] = [
            ("_le_font_size",                    "font_size"),
            ("_le_toasts_persist",               "toasts_persist_seconds"),
            ("_le_title_notify_persist",         "title_notify_persist_seconds"),
            ("_le_default_main_window_size",     "default_main_window_size"),
            ("_le_default_secondary_window_size","default_secondary_window_size"),
            ("_le_background_opacity",           "background_opacity"),
            ("_le_slideshow_interval",           "slideshow_interval_seconds"),
            ("_le_slideshow_video_cap",          "slideshow_dynamic_video_max_seconds"),
            ("_le_slideshow_gif_cap",            "slideshow_dynamic_gif_max_seconds"),
            ("_le_slideshow_pdf_pages",          "slideshow_dynamic_pdf_max_pages"),
            ("_le_max_search_results",           "max_search_results"),
            ("_le_dup_threshold_embedding",      "threshold_potential_duplicate_embedding"),
            ("_le_dup_threshold_color",          "threshold_potential_duplicate_color"),
            ("_le_embed_sample_ratio",           "compare_embedding_dynamic_media_sample_ratio"),
            ("_le_embed_max_samples",            "compare_embedding_dynamic_media_max_samples"),
            ("_le_trash_folder",                 "trash_folder"),
            ("_le_file_actions_history_max",     "file_actions_history_max"),
            ("_le_file_check_interval",          "file_check_interval_seconds"),
            ("_le_skip_file_check_over",         "file_check_skip_if_n_files_over"),
            ("_le_screenshot_directory",         "screenshot_directory"),
            ("_le_dyn_min_samples",              "dynamic_media_min_sample_count"),
            ("_le_dyn_max_frames",               "dynamic_media_max_sample_frames"),
            ("_le_dyn_max_pages",                "dynamic_media_max_sample_pages"),
            ("_le_dyn_max_duration",             "dynamic_media_max_sample_duration_seconds"),
            ("_le_dyn_max_size_mb",              "dynamic_media_max_sample_size_mb"),
            ("_le_large_dim_threshold",          "large_image_dim_threshold_px"),
            ("_le_large_preview_overscan",       "large_image_preview_overscan"),
            ("_le_large_preview_max_dim",        "large_image_preview_max_dim"),
            ("_le_large_hq_ratio_threshold",     "large_image_hq_downscale_ratio_threshold"),
            ("_le_large_promotion_min_ram",      "large_image_promotion_min_free_ram_gb"),
            ("_le_large_promotion_max_mb",       "large_image_promotion_max_estimated_mb"),
            ("_le_large_promotion_ram_fraction", "large_image_promotion_available_ram_fraction"),
            ("_le_gimp_exe",                     "gimp_exe_loc"),
            ("_le_gimp_locale",                  "gimp_locale"),
            ("_le_sd_prompt_reader",             "sd_prompt_reader_loc"),
            ("_le_chromium_exe",                 "chromium_exe_loc"),
            # Media Edits tab
            ("_le_frames_trigger_action",        "frame_extraction_trigger_action"),
            ("_le_frames_trigger_kind",          "frame_extraction_trigger_kind"),
            ("_le_frames_last_lookback",         "frame_extraction_last_frame_lookback_seconds"),
            ("_le_frames_output_directory",      "peek_output_directory"),
            ("_le_peek_device",                  "peek_device"),
            ("_le_peek_default_k",               "peek_default_k"),
            ("_le_peek_default_fps",             "peek_default_fps"),
            ("_le_peek_max_candidates",          "peek_max_candidate_frames"),
            ("_le_peek_max_frames",              "peek_max_frames_per_media"),
            ("_le_peek_minutes_per_extra",       "peek_minutes_per_extra_frame"),
            ("_le_peek_max_duration",            "peek_max_video_duration_seconds"),
            # LLM tab
            ("_le_llm_base_url",                 "llm_base_url"),
            ("_le_llm_classifier_model",         "llm_classifier_model"),
            ("_le_llm_chat_model",               "llm_chat_model"),
            ("_le_llm_timeout",                  "llm_timeout_seconds"),
            ("_le_llm_classifier_timeout",       "llm_classifier_timeout_seconds"),
            ("_le_llm_image_max_dim",            "llm_image_max_dim"),
            ("_le_llm_max_concurrent",           "llm_max_concurrent_requests"),
            ("_le_llm_context_length",           "llm_context_length"),
            ("_le_llm_keep_alive",               "llm_keep_alive"),
            ("_le_llm_daily_limit",              "llm_daily_request_limit"),
            ("_le_llm_refusal_retries",          "llm_refusal_retries"),
            ("_le_llm_refusal_retry_temperature", "llm_refusal_retry_temperature"),
            ("_le_llm_refusal_retry_model",      "llm_refusal_retry_model"),
            ("_le_llm_refusal_retry_base_url",   "llm_refusal_retry_base_url"),
            ("_le_llm_refusal_retry_timeout",    "llm_refusal_retry_timeout_seconds"),
            ("_le_llm_audio_base_url",           "llm_audio_base_url"),
            ("_le_llm_audio_timeout",            "llm_audio_timeout_seconds"),
            ("_le_llm_audio_max_seconds",        "llm_audio_max_seconds"),
        ]
        # Fixed-choice combos supply their item data; the editable model
        # combo supplies its text.
        combo_fields: list[tuple[str, str]] = [
            ("_combo_llm_backend",               "llm_backend"),
            ("_combo_llm_vision",                "llm_supports_vision"),
            ("_combo_llm_video",                 "llm_supports_video"),
            ("_combo_llm_thinking",              "llm_thinking_model"),
            ("_combo_llm_audio_language",        "llm_audio_language"),
            ("_combo_llm_refusal_retry_backend", "llm_refusal_retry_backend"),
        ]

        raw: dict[str, object] = {}
        for widget_attr, config_key in checkbox_fields:
            raw[config_key] = getattr(self, widget_attr).isChecked()
        for widget_attr, config_key in entry_fields:
            raw[config_key] = getattr(self, widget_attr).text()
        for widget_attr, config_key in combo_fields:
            raw[config_key] = getattr(self, widget_attr).currentData()
        raw["llm_model_name"] = self._combo_llm_model.currentText()
        # The keys live in encrypted storage, never in config.json.
        raw["llm_api_key"] = ""
        raw["llm_refusal_retry_api_key"] = ""

        try:
            errors = config.apply_and_persist(raw)
        except Exception as exc:
            qt_alert(
                self,
                _("Save Failed"),
                _("Could not write config file:\n\n") + str(exc),
                kind="error",
            )
            return

        if errors:
            qt_alert(
                self,
                _("Config Validation Error"),
                _("Fix these fields before saving:\n\n") + "\n".join(errors),
                kind="warning",
            )
            return

        api_key = self._le_llm_api_key.text().strip()
        retry_api_key = self._le_llm_refusal_retry_api_key.text().strip()
        keys_saved = api_key == get_llm_api_key() or set_llm_api_key(api_key)
        if retry_api_key != get_llm_api_key(key_id=REFUSAL_RETRY_API_KEY_ID):
            keys_saved = set_llm_api_key(retry_api_key, REFUSAL_RETRY_API_KEY_ID) and keys_saved
        if not keys_saved:
            qt_alert(
                self,
                _("API Key Not Saved"),
                _("The other settings were saved, but the API key could not be written "
                  "to encrypted storage. See the log for details."),
                kind="error",
            )

        remote_urls = []
        if config.llm_enabled and is_remote_url(self._llm_resolved_url()):
            remote_urls.append(self._llm_resolved_url())
            if not (config.llm_model_name or config.llm_classifier_model or config.llm_chat_model):
                qt_alert(
                    self,
                    _("Model Name Needed"),
                    _("The LLM server {0} is not on this computer. Enter the model name: "
                      "hosted APIs do not always list their models.").format(self._llm_resolved_url()),
                    kind="warning",
                )
        if config.llm_enabled and config.llm_audio_enabled and is_remote_url(self._llm_audio_resolved_url()):
            remote_urls.append(self._llm_audio_resolved_url())
        retry_url = self._llm_refusal_retry_resolved_url()
        if (config.llm_enabled and config.llm_refusal_retries > 0 and retry_url
                and retry_url not in remote_urls and is_remote_url(retry_url)):
            remote_urls.append(retry_url)
        for url in remote_urls:
            qt_alert(
                self,
                _("LLM Server on Another Machine"),
                _("The LLM server {0} is not on this computer. Media you ask "
                  "the LLM about will be sent to it.").format(url),
                kind="warning",
            )

        qt_alert(
            self,
            _("Config Saved"),
            _("Settings saved successfully.\n\n"
              "Some changes (font size, window sizes, toast timing, etc.) "
              "require restarting the application to take full effect."),
        )

    # ------------------------------------------------------------------
    # LLM tab
    # ------------------------------------------------------------------
    def _build_llm_tab(self) -> None:
        tri_state = [("auto", _("Auto")), ("true", _("Yes")), ("false", _("No"))]

        self._add_sub_section_title(_("Server"))
        self._cb_llm_enabled = self._add_checkbox_row(_("Enable LLM Features"), config.llm_enabled)
        self._combo_llm_backend = self._add_combo_row(
            _("Backend"),
            [
                ("openai_compatible", _("OpenAI-compatible (Basalt, llama.cpp, LM Studio, vLLM)")),
                ("ollama", _("Ollama (native API)")),
                ("anthropic", _("Anthropic (Claude, paid)")),
            ],
            config.llm_backend,
        )
        self._le_llm_base_url = self._add_entry_row(
            _("Server URL (blank = backend default)"), str(config.llm_base_url or ""),
        )
        self._le_llm_api_key = self._add_entry_row(
            _("API Key (local servers need none)"), get_llm_api_key(),
        )
        self._le_llm_api_key.setEchoMode(QLineEdit.Password)
        self._combo_llm_backend.currentIndexChanged.connect(self._update_llm_url_placeholder)
        self._update_llm_url_placeholder()

        self._llm_test_btn = QPushButton(_("Test Connection"))
        self._llm_test_btn.setStyleSheet(
            f"QPushButton {{ color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_INPUT}; "
            f"border: 1px solid {AppStyle.BORDER_COLOR}; padding: 2px 12px; }}"
        )
        self._llm_test_btn.clicked.connect(self._test_llm_connection)
        self._llm_test_label = self._make_label("")
        self._grid.addWidget(self._llm_test_btn, self._row, 0, Qt.AlignLeft | Qt.AlignTop)
        self._grid.addWidget(self._llm_test_label, self._row, 1, Qt.AlignTop)
        self._row += 1
        self._llm_test_bridge = _ResultBridge(self)
        self._llm_test_bridge.posted.connect(self._show_llm_test_result)

        self._add_sub_section_title(_("Models"))
        self._combo_llm_model = self._add_combo_row(
            _("Model (blank = first model the server lists)"),
            [(config.llm_model_name, config.llm_model_name)] if config.llm_model_name else [],
            config.llm_model_name,
            editable=True,
        )
        self._le_llm_classifier_model = self._add_entry_row(
            _("Model for Classifier Questions (blank = model above)"),
            str(config.llm_classifier_model or ""),
        )
        self._le_llm_chat_model = self._add_entry_row(
            _("Model for Media Chat (blank = model above)"), str(config.llm_chat_model or ""),
        )
        self._combo_llm_vision = self._add_combo_row(
            _("Model Reads Images"), tri_state, str(config.llm_supports_vision).lower(),
        )
        self._combo_llm_video = self._add_combo_row(
            _("Model Reads Video"), tri_state, str(config.llm_supports_video).lower(),
        )
        self._combo_llm_thinking = self._add_combo_row(
            _("Model Reasons Before Answering"), tri_state, str(config.llm_thinking_model).lower(),
        )

        self._add_sub_section_title(_("Requests"))
        self._le_llm_timeout = self._add_entry_row(
            _("Media Chat Timeout (sec)"), str(config.llm_timeout_seconds),
        )
        self._le_llm_classifier_timeout = self._add_entry_row(
            _("Classifier Question Timeout (sec)"), str(config.llm_classifier_timeout_seconds),
        )
        self._le_llm_image_max_dim = self._add_entry_row(
            _("Largest Image Side Sent (px)"), str(config.llm_image_max_dim),
        )
        self._cb_llm_send_jpeg = self._add_checkbox_row(
            _("Send Images as JPEG Without Metadata"), config.llm_send_images_as_jpeg,
        )
        self._le_llm_daily_limit = self._add_entry_row(
            _("Daily Request Limit for Remote Servers (0 = none)"),
            str(config.llm_daily_request_limit or 0),
        )
        self._llm_usage_label = self._add_label_row(_("Requests to This Server"), self._llm_usage_text())
        self._le_llm_max_concurrent = self._add_entry_row(
            _("Simultaneous Requests (match the server's limit)"),
            str(config.llm_max_concurrent_requests),
        )
        self._le_llm_context_length = self._add_entry_row(
            _("Context Size in Tokens (Ollama; 0 = model default)"), str(config.llm_context_length or 0),
        )
        self._le_llm_keep_alive = self._add_entry_row(
            _("Keep Model Loaded (Ollama; e.g. 10m, -1 = always)"), str(config.llm_keep_alive or ""),
        )
        self._cb_llm_use_streaming = self._add_checkbox_row(
            _("Stream Responses"), config.llm_use_streaming,
        )
        self._cb_llm_stream_redundancy = self._add_checkbox_row(
            _("Stop Streamed Responses That Repeat Themselves"), config.llm_stream_redundancy,
        )
        self._cb_llm_track = self._add_checkbox_row(
            _("Keep a Prompt/Response History File"), config.llm_track_prompts_and_responses,
        )

        self._add_sub_section_title(_("Refusals and Unclear Answers"))
        self._le_llm_refusal_retries = self._add_entry_row(
            _("Times to Ask Again (0-3)"), str(config.llm_refusal_retries),
        )
        self._le_llm_refusal_retries.setToolTip(
            _("A classifier question or LLM classifier whose answer was a refusal or unreadable is "
              "sent again as a new request, without the earlier answer."))
        self._le_llm_refusal_retry_temperature = self._add_entry_row(
            _("Temperature When Asking Again"), str(config.llm_refusal_retry_temperature),
        )
        self._le_llm_refusal_retry_model = self._add_entry_row(
            _("Model When Asking Again (blank = same model)"), str(config.llm_refusal_retry_model or ""),
        )
        self._combo_llm_refusal_retry_backend = self._add_combo_row(
            _("Backend When Asking Again"),
            [
                ("", _("Same as the server above")),
                ("openai_compatible", _("OpenAI-compatible (Basalt, llama.cpp, LM Studio, vLLM)")),
                ("ollama", _("Ollama (native API)")),
                ("anthropic", _("Anthropic (Claude, paid)")),
            ],
            str(config.llm_refusal_retry_backend or ""),
        )
        self._combo_llm_refusal_retry_backend.setToolTip(
            _("Another backend or server URL sends the requests that ask again to that server, "
              "for example a local model when the server above is a paid API. The model above "
              "is then a model of that server; blank is the server's default model."))
        self._le_llm_refusal_retry_base_url = self._add_entry_row(
            _("Server URL When Asking Again (blank = same server)"),
            str(config.llm_refusal_retry_base_url or ""),
        )
        self._le_llm_refusal_retry_api_key = self._add_entry_row(
            _("API Key When Asking Again (only for another server)"),
            get_llm_api_key(key_id=REFUSAL_RETRY_API_KEY_ID),
        )
        self._le_llm_refusal_retry_api_key.setEchoMode(QLineEdit.Password)
        self._le_llm_refusal_retry_timeout = self._add_entry_row(
            _("Timeout When Asking Again (sec, 0 = classifier timeout)"),
            str(config.llm_refusal_retry_timeout_seconds or 0),
        )
        self._combo_llm_refusal_retry_backend.currentIndexChanged.connect(
            self._update_llm_refusal_retry_url_placeholder)
        self._combo_llm_backend.currentIndexChanged.connect(self._update_llm_refusal_retry_url_placeholder)
        self._update_llm_refusal_retry_url_placeholder()

        self._add_sub_section_title(_("Audio Service (systemone)"))
        self._cb_llm_audio_enabled = self._add_checkbox_row(
            _("Ask Questions About Audio Files"), config.llm_audio_enabled,
        )
        self._le_llm_audio_base_url = self._add_entry_row(
            _("Audio Service URL (blank = default)"), str(config.llm_audio_base_url or ""),
        )
        self._le_llm_audio_base_url.setPlaceholderText(self._llm_audio_default_url())
        self._combo_llm_audio_language = self._add_combo_row(
            _("Question Language"),
            [("en", _("English")), ("pl", _("Polish"))],
            str(config.llm_audio_language or "en"),
        )
        self._le_llm_audio_timeout = self._add_entry_row(
            _("Audio Question Timeout (sec)"), str(config.llm_audio_timeout_seconds),
        )
        self._le_llm_audio_max_seconds = self._add_entry_row(
            _("Longest Audio Sent (sec, from the start)"), str(config.llm_audio_max_seconds),
        )

    @staticmethod
    def _llm_audio_default_url() -> str:
        from extensions.llm.settings import BACKEND_SYSTEMONE, DEFAULT_BASE_URLS
        return DEFAULT_BASE_URLS[BACKEND_SYSTEMONE]

    def _llm_audio_resolved_url(self) -> str:
        return self._le_llm_audio_base_url.text().strip() or self._llm_audio_default_url()

    def _llm_usage_text(self) -> str:
        from extensions.llm import usage
        from Weidr.utils.llm_config import PURPOSE_CHAT, llm_settings_from_config

        try:
            session, today = usage.counts(llm_settings_from_config(PURPOSE_CHAT))
        except Exception:
            return _("(unknown)")
        return _("{0} this session, {1} today").format(session, today)

    def _llm_resolved_url(self) -> str:
        from extensions.llm.settings import DEFAULT_BASE_URLS

        url = self._le_llm_base_url.text().strip()
        return url or DEFAULT_BASE_URLS.get(self._combo_llm_backend.currentData(), "")

    def _llm_refusal_retry_resolved_url(self) -> str:
        """The URL of the retry server; empty when retries go to the main server."""
        from extensions.llm.settings import DEFAULT_BASE_URLS

        backend = self._combo_llm_refusal_retry_backend.currentData()
        url = self._le_llm_refusal_retry_base_url.text().strip()
        if not (backend or url):
            return ""
        return url or DEFAULT_BASE_URLS.get(backend or self._combo_llm_backend.currentData(), "")

    def _update_llm_refusal_retry_url_placeholder(self, *_args) -> None:
        from extensions.llm.settings import DEFAULT_BASE_URLS

        backend = self._combo_llm_refusal_retry_backend.currentData()
        self._le_llm_refusal_retry_base_url.setPlaceholderText(
            DEFAULT_BASE_URLS.get(backend, "") if backend else "")

    def _update_llm_url_placeholder(self, *_args) -> None:
        from extensions.llm.settings import DEFAULT_BASE_URLS

        self._le_llm_base_url.setPlaceholderText(
            DEFAULT_BASE_URLS.get(self._combo_llm_backend.currentData(), "")
        )

    def _test_llm_connection(self) -> None:
        """Check the server in the fields (saved or not) on a worker thread
        and offer the models it lists."""
        from extensions.llm import LLMClient, LLMSettings, LLMResponseException

        try:
            settings = LLMSettings(
                backend=self._combo_llm_backend.currentData(),
                base_url=self._le_llm_base_url.text().strip() or None,
                api_key=self._le_llm_api_key.text().strip(),
                state_key="config_test",
            )
        except ValueError as e:
            self._llm_test_label.setText(str(e))
            return
        self._llm_test_btn.setEnabled(False)
        self._llm_test_label.setText(_("Testing {0} ...").format(settings.resolved_base_url))
        bridge = self._llm_test_bridge

        def work() -> None:
            result: dict = {"url": settings.resolved_base_url, "backend": settings.backend}
            try:
                client = LLMClient(settings)
                result["health"] = client.health(use_cache=False)
                if result["health"].reachable:
                    try:
                        result["models"] = client.list_models()
                    except LLMResponseException as e:
                        result["models_error"] = str(e)
            except Exception as e:
                result["error"] = str(e)
            try:
                bridge.posted.emit(result)
            except RuntimeError:
                pass  # The dialog was closed meanwhile.

        threading.Thread(target=work, name="llm-config-test", daemon=True).start()

    def _show_llm_test_result(self, result: dict) -> None:
        self._llm_test_btn.setEnabled(True)
        if "error" in result:
            self._llm_test_label.setText(_("Test failed: {0}").format(result["error"]))
            return
        health = result["health"]
        if not health.reachable:
            self._llm_test_label.setText(_("Not reachable: {0}").format(health.detail))
            return
        lines = [_("Reachable, model loaded") if health.ready else _("Reachable, model not loaded yet")]
        models = result.get("models")
        if models is not None:
            lines.append(_("Models: {0}").format(", ".join(models) if models else _("(none listed)")))
            current = self._combo_llm_model.currentText()
            self._combo_llm_model.clear()
            self._combo_llm_model.addItems(models)
            self._combo_llm_model.setEditText(current)
        elif "models_error" in result:
            if is_remote_url(result["url"]):
                lines.append(_("This server does not list its models; enter the model name."))
            else:
                lines.append(_("Could not list models: {0}").format(result["models_error"]))
        if result.get("backend") == "openai_compatible" and _looks_like_ollama(result["url"]):
            lines.append(_("This looks like Ollama. Choose the \"Ollama (native API)\" backend: "
                           "only it gives answer confidences and the context size."))
        self._llm_test_label.setText("\n".join(lines))

    # ------------------------------------------------------------------
    # Internal builders
    # ------------------------------------------------------------------
    def _add_sub_section_title(self, text: str) -> None:
        title = QLabel(text)
        title.setAlignment(Qt.AlignLeft | Qt.AlignVCenter)
        title.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR}; "
            f"font-weight: bold; padding-top: 8px; padding-bottom: 2px;"
        )
        self._grid.addWidget(title, self._row, 0, 1, 2)
        self._row += 1

    def _add_section_title(self, text: str) -> None:
        title = QLabel(text)
        title.setAlignment(Qt.AlignCenter)
        title.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR}; "
            f"font-weight: bold; padding-bottom: 6px;"
        )
        self._grid.addWidget(title, self._row, 0, 1, 2)
        self._row += 1

    def _add_divider(self) -> None:
        line = QFrame()
        line.setFrameShape(QFrame.HLine)
        line.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; margin-top: 10px; margin-bottom: 6px;"
        )
        self._grid.addWidget(line, self._row, 0, 1, 2)
        self._row += 1

    def _add_help_table(self, items: dict[str, str], col_0_width: int) -> None:
        for key, value in items.items():
            key_label = self._make_label(format_shortcut(key), col_0_width)
            # Keep command labels visually stable: no auto-wrap in column 0.
            # Explicit newlines in the shortcut text still render as intended.
            key_label.setFixedWidth(col_0_width)
            key_label.setWordWrap(False)
            val_label = self._make_label(value)
            self._grid.addWidget(key_label, self._row, 0, Qt.AlignLeft | Qt.AlignTop)
            self._grid.addWidget(val_label, self._row, 1, Qt.AlignTop)
            self._row += 1
            self._help_labels.extend([key_label, val_label])

    def _make_label(self, text: str, max_width: int | None = None) -> QLabel:
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        if max_width is not None:
            lbl.setMaximumWidth(max_width)
        lbl.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR};"
        )
        return lbl

    def _add_checkbox_row(self, label_text: str, initial: bool) -> QCheckBox:
        lbl = self._make_label(label_text, 250)
        lbl.setFixedWidth(250)
        cb = QCheckBox()
        cb.setChecked(initial)
        cb.setStyleSheet(
            f"QCheckBox {{ color: {AppStyle.FG_COLOR}; background: {AppStyle.BG_COLOR}; }}"
        )
        self._grid.addWidget(lbl, self._row, 0, Qt.AlignLeft | Qt.AlignTop)
        self._grid.addWidget(cb, self._row, 1, Qt.AlignLeft | Qt.AlignTop)
        self._row += 1
        return cb

    def _add_combo_row(
        self,
        label_text: str,
        items: list[tuple[str, str]],
        current: str,
        editable: bool = False,
    ) -> QComboBox:
        """*items* are (value, label) pairs; *current* selects by value, or
        is the text of an editable combo."""
        lbl = self._make_label(label_text, 250)
        lbl.setFixedWidth(250)
        combo = QComboBox()
        combo.setEditable(editable)
        combo.setFixedWidth(300)
        combo.setStyleSheet(
            f"QComboBox {{ color: {AppStyle.FG_COLOR}; "
            f"background: {AppStyle.BG_INPUT}; "
            f"border: 1px solid {AppStyle.BORDER_COLOR}; "
            f"padding: 2px 4px; }}"
        )
        for value, label in items:
            combo.addItem(label, value)
        if editable:
            combo.setEditText(current or "")
        else:
            index = combo.findData(current)
            combo.setCurrentIndex(index if index >= 0 else 0)
        self._grid.addWidget(lbl, self._row, 0, Qt.AlignLeft | Qt.AlignTop)
        self._grid.addWidget(combo, self._row, 1, Qt.AlignLeft | Qt.AlignTop)
        self._row += 1
        return combo

    def _add_label_row(self, label_text: str, value: str) -> QLabel:
        lbl = self._make_label(label_text, 250)
        lbl.setFixedWidth(250)
        value_lbl = self._make_label(value)
        self._grid.addWidget(lbl, self._row, 0, Qt.AlignLeft | Qt.AlignTop)
        self._grid.addWidget(value_lbl, self._row, 1, Qt.AlignLeft | Qt.AlignTop)
        self._row += 1
        return value_lbl

    def _add_entry_row(self, label_text: str, initial: str) -> QLineEdit:
        lbl = self._make_label(label_text, 250)
        lbl.setFixedWidth(250)
        entry = QLineEdit(initial)
        entry.setFixedWidth(300)
        entry.setStyleSheet(
            f"QLineEdit {{ color: {AppStyle.FG_COLOR}; "
            f"background: {AppStyle.BG_INPUT}; "
            f"border: 1px solid {AppStyle.BORDER_COLOR}; "
            f"padding: 2px 4px; }}"
        )
        self._grid.addWidget(lbl, self._row, 0, Qt.AlignLeft | Qt.AlignTop)
        self._grid.addWidget(entry, self._row, 1, Qt.AlignLeft | Qt.AlignTop)
        self._row += 1
        return entry


def _looks_like_ollama(url: str) -> bool:
    """Ollama's default port; a server moved to another port is not detected."""
    from urllib.parse import urlparse
    try:
        return urlparse(url if "://" in url else "http://" + url).port == 11434
    except ValueError:
        return False

