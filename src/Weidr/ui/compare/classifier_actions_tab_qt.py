"""
ClassifierActionsTab -- tab listing classifier actions (PySide6).

Buttons for add / modify / delete / copy / run, plus batch validation controls.

Non-UI: ``ClassifierAction``, ``ClassifierActionsManager``,
``DirectoryProfile`` (``Weidr.files.directory_profile``).
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_action import ClassifierAction
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.files.directory_profile import DirectoryProfile
from lib.layout_utils_qt import clear_layout
from lib.qt_alert import qt_alert
from Weidr.ui.app_style import AppStyle
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.config import config
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _
logger = get_logger("classifier_actions_tab_qt")

_PROFILE_CACHE_KEY = "classifier_actions_profile"


class ClassifierActionsTab(QWidget):
    """
    Tab content widget for managing classifier actions.

    Can be embedded inside a QTabWidget (ClassifierManagementWindow)
    or used standalone.
    """

    _modify_window = None  # ClassifierActionModifyWindow or None

    # Emitted from a run's worker thread when it finishes; rows are rebuilt
    # on the GUI thread so each Run/Cancel button shows the current state.
    _run_finished = Signal()

    BATCH_VALIDATION_MAX_IMAGES = 40000

    # ------------------------------------------------------------------
    # Static action runner (non-UI logic, kept for API compat)
    # ------------------------------------------------------------------
    @staticmethod
    def run_classifier_action(
        classifier_action: ClassifierAction,
        directory_paths: list[str],
        callbacks: ActionCallbacks,
        profile_name_or_path: Optional[str] = None,
        on_complete: Optional[Callable[[dict], None]] = None,
        file_list_paths: Optional[list[str]] = None,
    ) -> None:
        """Run a classifier action across *directory_paths*, then the files of
        the list files *file_list_paths* (a profile's lists), each file with
        its own folder as base directory. A list that can't be read is
        skipped with a warning."""
        media_paths = None
        prototype_only = classifier_action.use_prototype and not classifier_action.has_non_prototype_validation()
        if not prototype_only or file_list_paths:
            # ClassifierAction does no directory walking itself — only this layer
            # knows each directory's cached sort preference (app_info_cache), so
            # gathering happens here before handing the resolved list down.
            # Listed files need the per-file sweep, which handles prototype-only
            # rules as well.
            media_paths = ClassifierActionsManager.gather_sorted_media_paths(directory_paths)
            if file_list_paths:
                media_paths = media_paths + ClassifierActionsTab._listed_media_paths(file_list_paths)
        classifier_action.run(
            directory_paths,
            callbacks,
            profile_name_or_path,
            ClassifierActionsTab.BATCH_VALIDATION_MAX_IMAGES,
            media_paths=media_paths,
            on_complete=on_complete,
        )

    @staticmethod
    def _listed_media_paths(file_list_paths: list[str]) -> list[tuple]:
        """(media_path, base_directory) pairs of the files of *file_list_paths*,
        in list order, each file once."""
        from Weidr.compare.pipeline_file_list_run import profile_list_snapshots

        snapshots, unreadable = profile_list_snapshots(file_list_paths)
        for list_path, reason in unreadable:
            logger.warning(_("File list {0} could not be read and is skipped: {1}").format(list_path, reason))
        pairs: list[tuple] = []
        seen = set()
        for snapshot in snapshots:
            for path in snapshot.paths:
                key = os.path.normcase(os.path.normpath(path))
                if key not in seen:
                    seen.add(key)
                    pairs.append((path, os.path.dirname(path)))
        return pairs

    @staticmethod
    def _is_modify_window_valid() -> bool:
        win = ClassifierActionsTab._modify_window
        if win is None:
            return False
        try:
            return win.isVisible()
        except Exception:
            ClassifierActionsTab._modify_window = None
            return False

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------
    def __init__(self, parent: QWidget, app_actions) -> None:
        super().__init__(parent)
        self._app_actions = app_actions
        self._filtered = ClassifierActionsManager.classifier_actions[:]
        self._run_finished.connect(self._rebuild_rows)

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        # -- Title + buttons row ------------------------------------------
        title_row = QHBoxLayout()
        title_lbl = QLabel(_("Classifier Actions"))
        title_lbl.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; font-weight: bold; font-size: 13pt;"
        )
        title_row.addWidget(title_lbl)

        add_btn = QPushButton(_("Add Classifier Action"))
        add_btn.clicked.connect(lambda: self._open_modify_window())
        title_row.addWidget(add_btn)

        clear_btn = QPushButton(_("Clear Classifier Actions"))
        clear_btn.clicked.connect(self._clear_all)
        title_row.addWidget(clear_btn)

        run_all_btn = QPushButton(_("Run All"))
        run_all_btn.clicked.connect(self._run_all)
        title_row.addWidget(run_all_btn)

        title_row.addStretch()
        root.addLayout(title_row)

        # -- Profile selection --------------------------------------------
        prof_row = QHBoxLayout()
        prof_lbl = QLabel(_("Run on Profile:"))
        prof_lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        prof_row.addWidget(prof_lbl)

        self._profile_combo = QComboBox()
        self._refresh_profile_combo()
        saved_profile = app_info_cache.get_meta(_PROFILE_CACHE_KEY, "")
        if saved_profile and self._profile_combo.findText(saved_profile) >= 0:
            self._profile_combo.setCurrentText(saved_profile)
        self._profile_combo.currentTextChanged.connect(
            lambda text: app_info_cache.set_meta(_PROFILE_CACHE_KEY, text)
        )
        prof_row.addWidget(self._profile_combo, 1)
        prof_row.addStretch()
        root.addLayout(prof_row)

        # -- Scrollable list of actions -----------------------------------
        self._scroll = QScrollArea()
        self._scroll.setWidgetResizable(True)
        self._scroll.setStyleSheet(
            f"QScrollArea {{ border: none; background: {AppStyle.BG_COLOR}; }}"
        )
        self._scroll_content = QWidget()
        self._scroll_layout = QVBoxLayout(self._scroll_content)
        self._scroll_layout.setContentsMargins(0, 0, 0, 0)
        self._scroll_layout.setSpacing(2)
        self._scroll.setWidget(self._scroll_content)
        root.addWidget(self._scroll, 1)

        self._rebuild_rows()

    # ------------------------------------------------------------------
    # Profile combo
    # ------------------------------------------------------------------
    def _refresh_profile_combo(self) -> None:
        current = self._profile_combo.currentText()
        self._profile_combo.clear()
        options = [p.name for p in DirectoryProfile.directory_profiles]
        self._profile_combo.addItems(options)
        if current in options:
            self._profile_combo.setCurrentText(current)
        elif options:
            self._profile_combo.setCurrentIndex(0)
        self._profile_combo.setEnabled(bool(options))

    # ------------------------------------------------------------------
    # Rebuild action rows
    # ------------------------------------------------------------------
    def _rebuild_rows(self) -> None:
        clear_layout(self._scroll_layout)

        # Header
        hdr = QHBoxLayout()
        for text, stretch in [
            ("", 0), (_("Active"), 0), (_("Name"), 1), (_("Action"), 0),
            ("", 0), ("", 0), ("", 0), ("", 0),
        ]:
            lbl = QLabel(text)
            lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR}; font-weight: bold;")
            hdr.addWidget(lbl, stretch)
        self._scroll_layout.addLayout(hdr)

        for idx, ca in enumerate(self._filtered):
            row = QHBoxLayout()

            run_btn = QPushButton(_("Cancel") if ca.is_running else _("Run"))
            run_btn.clicked.connect(lambda _=False, c=ca: self._run_single(c))
            row.addWidget(run_btn)

            active_cb = QCheckBox()
            active_cb.setChecked(ca.is_active)
            active_cb.stateChanged.connect(lambda state, c=ca: setattr(c, "is_active", bool(state)))
            row.addWidget(active_cb)

            name_lbl = QLabel(str(ca))
            name_lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
            name_lbl.setWordWrap(True)
            row.addWidget(name_lbl, 1)

            action_lbl = QLabel(ca.action.get_translation())
            action_lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
            row.addWidget(action_lbl)

            mod_btn = QPushButton(_("Modify"))
            mod_btn.clicked.connect(lambda _=False, c=ca: self._open_modify_window(c))
            row.addWidget(mod_btn)

            copy_btn = QPushButton(_("Copy"))
            copy_btn.clicked.connect(lambda _=False, c=ca: self._open_copy_window(c))
            row.addWidget(copy_btn)

            del_btn = QPushButton(_("Delete"))
            del_btn.clicked.connect(lambda _=False, c=ca: self._delete(c))
            row.addWidget(del_btn)

            down_btn = QPushButton(_("Move down"))
            down_btn.clicked.connect(lambda _=False, i=idx, c=ca: self._move_down(i, c))
            row.addWidget(down_btn)

            self._scroll_layout.addLayout(row)

        # -- Action pipelines section ------------------------------------
        from Weidr.compare.classifier_pipeline import ClassifierPipelines
        action_pipelines = ClassifierPipelines.get_action_pipelines()
        if action_pipelines:
            sep = QLabel(_("Pipelines"))
            sep.setStyleSheet(
                f"color: {AppStyle.FG_COLOR}; font-weight: bold; margin-top: 8px;"
            )
            self._scroll_layout.addWidget(sep)

            for pipeline in action_pipelines:
                row = QHBoxLayout()

                run_btn = QPushButton(_("Run"))
                run_btn.clicked.connect(
                    lambda _=False, p=pipeline: self._run_single_pipeline(p)
                )
                row.addWidget(run_btn)

                active_cb = QCheckBox()
                active_cb.setChecked(pipeline.is_active)
                active_cb.stateChanged.connect(
                    lambda state, p=pipeline, cb=active_cb: self._set_pipeline_active(p, bool(state), cb)
                )
                row.addWidget(active_cb)

                name_lbl = QLabel(pipeline.name)
                name_lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
                name_lbl.setWordWrap(True)
                row.addWidget(name_lbl, 1)

                type_lbl = QLabel(_("Pipeline"))
                type_lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
                row.addWidget(type_lbl)

                self._scroll_layout.addLayout(row)

        self._scroll_layout.addStretch()

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------
    def _open_modify_window(self, classifier_action=None) -> None:
        from Weidr.ui.compare.classifier_management_window_qt import ClassifierActionModifyWindow

        if self._is_modify_window_valid():
            try:
                ClassifierActionsTab._modify_window.close()
            except Exception:
                ClassifierActionsTab._modify_window = None

        ClassifierActionsTab._modify_window = ClassifierActionModifyWindow(
            self.window(),
            self._app_actions,
            self.refresh_classifier_actions,
            classifier_action,
        )
        ClassifierActionsTab._modify_window.show()

    def _open_copy_window(self, classifier_action) -> None:
        from Weidr.ui.compare.classifier_action_copy_window_qt import ClassifierActionCopyWindow

        ClassifierActionCopyWindow(
            self.window(),
            self._app_actions,
            classifier_action,
            source_type="classifier_action",
            refresh_classifier_actions_callback=self.refresh_classifier_actions,
            refresh_prevalidations_callback=None,
        ).show()

    def refresh_classifier_actions(self, classifier_action=None) -> None:
        if (
            classifier_action is not None
            and classifier_action not in ClassifierActionsManager.classifier_actions
        ):
            ClassifierActionsManager.classifier_actions.insert(0, classifier_action)
        self._filtered = ClassifierActionsManager.classifier_actions[:]
        self.refresh()

    def _delete(self, classifier_action) -> None:
        if (
            classifier_action is not None
            and classifier_action in ClassifierActionsManager.classifier_actions
        ):
            ClassifierActionsManager.classifier_actions.remove(classifier_action)
        self.refresh()

    def _move_down(self, idx: int, classifier_action) -> None:
        classifier_action.move_index(idx, 1)
        self.refresh()

    def _clear_all(self) -> None:
        ClassifierActionsManager.classifier_actions.clear()
        self._filtered.clear()
        self.refresh()

    def refresh(self) -> None:
        from Weidr.compare.classifier_pipeline import ClassifierPipelines
        ClassifierPipelines.load()
        self._refresh_profile_combo()
        self._filtered = ClassifierActionsManager.classifier_actions[:]
        self._rebuild_rows()

    # ------------------------------------------------------------------
    # Run single / run all
    # ------------------------------------------------------------------
    def _get_selected_profile(self) -> Optional[DirectoryProfile]:
        name = self._profile_combo.currentText().strip()
        if not name:
            logger.error(_("No profile selected"))
            return None
        profile = DirectoryProfile.get_profile_by_name(name)
        if profile is None:
            logger.error(_("Profile {0} not found").format(name))
        return profile

    def _format_directory_message(self, directories: list[str]) -> str:
        if len(directories) > 10:
            parent_counts: dict[str, int] = defaultdict(int)
            for d in directories:
                parent_counts[os.path.dirname(d)] += 1
            return "\n".join(f"{p} - {c} " + _("directories") for p, c in sorted(parent_counts.items()))
        return "\n".join(f"  - {d}" for d in directories)

    @staticmethod
    def _format_file_lists_message(profile) -> str:
        if not profile.file_lists:
            return ""
        return "\n\n" + _("File lists (after the directories):") + "\n" + "\n".join(
            f"  - {p}" for p in profile.file_lists)

    def _run_single(self, classifier_action: ClassifierAction) -> None:
        if classifier_action.is_running:
            self._confirm_cancel(classifier_action)
            return
        profile = self._get_selected_profile()
        if profile is None:
            return
        if not classifier_action.can_run:
            self._app_actions.warn(
                _("This classifier action cannot run until configuration is fixed: {0}").format(
                    classifier_action.initialization_error or _("unknown error")
                )
            )
            return

        msg = _("Run classifier action '{0}' on the following directories?").format(
            classifier_action.name
        )
        full = f"{msg}\n\n{self._format_directory_message(profile.directories)}"
        full += self._format_file_lists_message(profile)

        if not qt_alert(self, _("Run Classifier Action"), full, kind="askokcancel"):
            return

        ClassifierActionsTab.run_classifier_action(
            classifier_action,
            profile.directories,
            self._app_actions.prevalidation_callbacks_with_mark,
            profile.name,
            on_complete=self._notify_classifier_action_complete,
            file_list_paths=list(profile.file_lists),
        )
        self._rebuild_rows()

    def _confirm_cancel(self, classifier_action: ClassifierAction) -> None:
        msg = _("Classifier action '{0}' is running. Cancel it after the current file?").format(
            classifier_action.name
        )
        if qt_alert(self, _("Cancel Classifier Action"), msg, kind="askokcancel"):
            classifier_action.cancel_run()

    def _notify_classifier_action_complete(self, stats: dict) -> None:
        """Show a success toast summarizing a finished classifier action run,
        mirroring the summary shown when running all prevalidations."""
        counts = (
            stats.get("files_checked", 0),
            stats.get("outcomes", 0),
            stats.get("moves", 0),
            stats.get("copies", 0),
            stats.get("deletes", 0),
            stats.get("errors", 0),
        )
        if stats.get("cancelled"):
            message = _(
                "Classifier action '{0}' was cancelled.\n"
                "Files checked: {1} — outcomes: {2} — moves: {3} — copies: {4} — deletes: {5} — errors: {6}"
            ).format(stats.get("action_name", ""), *counts)
        else:
            message = _(
                "Classifier action '{0}' finished.\n"
                "Files checked: {1} — outcomes: {2} — moves: {3} — copies: {4} — deletes: {5} — errors: {6}"
            ).format(stats.get("action_name", ""), *counts)
        if stats.get("llm_calls"):
            message += "\n" + _("LLM requests: {0}").format(stats["llm_calls"])
        self._app_actions.success(message, time_in_seconds=10)
        try:
            self._run_finished.emit()
        except (RuntimeError, AttributeError):
            pass  # the widget is deleted, or was never initialized

    def _set_pipeline_active(self, pipeline, value: bool, checkbox=None) -> None:
        from Weidr.ui.compare.classifier_pipelines_tab_qt import ClassifierPipelinesTab
        if value and ClassifierPipelinesTab.refuse_if_invalid(self, pipeline, _("Activate Pipeline")):
            ClassifierPipelinesTab.uncheck_silently(checkbox)
            return
        pipeline.is_active = value

    def _run_single_pipeline(self, pipeline) -> None:
        from Weidr.ui.compare.classifier_pipelines_tab_qt import ClassifierPipelinesTab
        profile = self._get_selected_profile()
        if profile is None:
            return
        if ClassifierPipelinesTab.refuse_if_invalid(self, pipeline, _("Run Pipeline")):
            return
        directories = list(profile.directories)
        msg = _("Run pipeline '{0}' on profile '{1}'?").format(pipeline.name, profile.name)
        msg += ClassifierPipelinesTab.profile_lists_note(profile)
        notes, plan = ClassifierPipelinesTab.history_notes(pipeline.name, directories)
        if notes:
            msg += "\n\n" + "\n".join(notes)
        choice = ClassifierPipelinesTab.confirm_run(self, _("Run Pipeline"), msg, plan, alert=qt_alert)
        if choice is None:
            return
        if choice == "resume":
            ClassifierPipelinesTab.resume_run(self, self._app_actions, plan.resumable.run_id)
            return
        ClassifierPipelinesTab.start_batch_run(
            self, self._app_actions, pipeline, directories, profile.name,
            **ClassifierPipelinesTab.follow_open_list(self._app_actions, profile.file_lists),
        )

    def _run_all(self) -> None:
        profile = self._get_selected_profile()
        if profile is None:
            return

        active = [ca for ca in self._filtered if ca.is_active and ca.can_run]
        if not active:
            self._app_actions.warn(_("No active classifier actions to run"))
            return

        action_list = "\n".join(f"  - {ca.name}" for ca in active)
        dir_list = self._format_directory_message(profile.directories)
        msg = _("Run {0} active classifier action(s) on the following directories?").format(
            len(active)
        )
        full = (
            f"{msg}\n\n" + _("Active actions:") + f"\n{action_list}"
            "\n\n" + _("Directories:") + f"\n{dir_list}"
        ) + self._format_file_lists_message(profile)

        if not qt_alert(self, _("Run All Classifier Actions"), full, kind="askokcancel"):
            return

        callbacks = self._app_actions.prevalidation_callbacks_with_mark
        for ca in active:
            if ca.is_running:
                continue
            ClassifierActionsTab.run_classifier_action(
                ca, profile.directories, callbacks, profile.name,
                on_complete=self._notify_classifier_action_complete,
                file_list_paths=list(profile.file_lists),
            )
        self._rebuild_rows()
