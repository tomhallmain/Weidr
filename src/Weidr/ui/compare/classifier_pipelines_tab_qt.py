"""
PySide6 tab widget for managing ClassifierPipelines.

Embedded as the third tab in ClassifierManagementWindow.
Phase 4a: list view with active toggle, delete, move-down, duplicate, and
"Run on Current" buttons.  New/Edit open ClassifierPipelineEditorDialog
(Phase 4b, lazy import).

Cache-invalidation policy
--------------------------
A ``PrevalidationPipeline`` is gated and cached by ``prevalidate_media()``
exactly like a ``Prevalidation`` -- same ``prevalidated_cache``/file-bucket
store, same ``profile``/``profile_name`` gating check. Toggle/copy/delete
here mirror PrevalidationsTab's rules for the identical reasons documented
there, reusing the same ``ClassifierActionsManager`` helpers
(``get_profile_scope_dirs``, ``invalidate_for_removal``) so the two object
kinds can't drift out of sync. Plain (non-prevalidation) ``ClassifierPipeline``
mutations never touch this cache -- guarded by an ``isinstance`` check at
each call site.
"""

from __future__ import annotations

import copy
import os
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel, QMenu,
    QMessageBox, QPushButton, QScrollArea, QVBoxLayout, QWidget,
)

from Weidr.compare import classifier_pipeline_batch as pipeline_batch
from Weidr.compare import pipeline_run_service
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.compare.classifier_pipeline import (
    ClassifierPipeline,
    ClassifierPipelines,
    PrevalidationPipeline,
)
from Weidr.compare.pipeline_profile_run import SELECTED_PROFILE_META_KEY, last_profile_meta_key
from Weidr.compare.pipeline_run_history import format_run_time
from Weidr.files.directory_profile import DirectoryProfile
from lib.layout_utils_qt import clear_layout
from lib.qt_alert import qt_alert
from Weidr.ui.app_style import AppStyle
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("classifier_pipelines_tab_qt")

_PROFILE_CACHE_KEY = SELECTED_PROFILE_META_KEY
# Directory of the last pipeline JSON import or export, offered by the next dialog.
_JSON_DIR_CACHE_KEY = "classifier_pipeline_json_dir"
# Validation problems listed after an import; the rest are counted.
_IMPORT_PROBLEMS_SHOWN = 10


def _open_file_list(app_actions) -> tuple:
    """(FileList, paths in browsing order) open in the window of
    *app_actions*, or (None, []). Sessions without the action, or whose
    action gives anything but such a pair, have no list open."""
    try:
        getter = app_actions.get_open_file_list
    except AttributeError:
        return None, []
    result = getter()
    if not (isinstance(result, tuple) and len(result) == 2):
        return None, []
    file_list, paths = result
    if file_list is None or not isinstance(getattr(file_list, "list_path", None), str):
        return None, []
    return file_list, list(paths or [])


def _open_list_record(app_actions, path: str):
    """The row of *path* in the list open in the window of *app_actions*, or None."""
    try:
        getter = app_actions.get_open_list_record
    except AttributeError:
        return None
    try:
        record = getter(path)
    except Exception:
        logger.debug("File list row lookup failed for %s", path, exc_info=True)
        return None
    return record if isinstance(record, dict) else None


def _owning_window(app_actions):
    """The window *app_actions* belongs to, if it can be told."""
    master = getattr(app_actions, "_master", None)
    return master if hasattr(master, "file_browser") else None


class ClassifierPipelinesTab(QWidget):
    """
    Tab content widget for managing ClassifierPipelines.

    Can be embedded inside a QTabWidget (ClassifierManagementWindow)
    or used standalone.
    """

    _editor_window = None  # ClassifierPipelineEditorDialog or None

    # Session-scoped record of confirmed "Run Current" prompts: pipeline name →
    # disabled-node signature at confirmation time. While the signature is
    # unchanged, repeat current-media runs skip the confirmation dialog.
    _current_media_confirmed: dict = {}

    # ------------------------------------------------------------------
    # Construction
    # ------------------------------------------------------------------

    def __init__(self, parent: QWidget, app_actions) -> None:
        super().__init__(parent)
        self._app_actions = app_actions

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(6)

        # -- Title + toolbar --------------------------------------------------
        title_row = QHBoxLayout()

        title_lbl = QLabel(_("Classifier Pipelines"))
        title_lbl.setStyleSheet(
            f"color: {AppStyle.FG_COLOR}; font-weight: bold; font-size: 13pt;"
        )
        title_row.addWidget(title_lbl)

        new_btn = QPushButton(_("New Pipeline"))
        new_btn.clicked.connect(lambda: self._open_editor())
        title_row.addWidget(new_btn)

        demo_btn = QPushButton(_("Load Demo"))
        demo_btn.setToolTip(_("Insert the built-in demo pipeline"))
        demo_btn.clicked.connect(self._load_demo)
        title_row.addWidget(demo_btn)

        example_btn = QPushButton(_("Load Example"))
        example_btn.setToolTip(_("Insert an example pipeline shipped with the app"))
        self._example_menu = QMenu(example_btn)
        self._example_menu.aboutToShow.connect(self._populate_example_menu)
        example_btn.setMenu(self._example_menu)
        title_row.addWidget(example_btn)

        import_btn = QPushButton(_("Import..."))
        import_btn.setToolTip(_("Add pipelines from a JSON file (an exported pipeline or a pipeline run dump)"))
        import_btn.clicked.connect(self._import)
        title_row.addWidget(import_btn)

        title_row.addStretch()
        root.addLayout(title_row)

        # -- Profile selector (for batch run) ---------------------------------
        profile_row = QHBoxLayout()
        profile_lbl = QLabel(_("Run on profile:"))
        profile_lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        profile_row.addWidget(profile_lbl)
        self._profile_combo = QComboBox()
        self._refresh_profile_combo()
        saved_profile = app_info_cache.get_meta(_PROFILE_CACHE_KEY, "")
        if saved_profile and self._profile_combo.findText(saved_profile) >= 0:
            self._profile_combo.setCurrentText(saved_profile)
        self._profile_combo.currentTextChanged.connect(
            lambda text: app_info_cache.set_meta(_PROFILE_CACHE_KEY, text)
        )
        profile_row.addWidget(self._profile_combo, 1)
        profile_row.addStretch()
        root.addLayout(profile_row)

        # -- Scrollable list --------------------------------------------------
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

        ClassifierPipelines.load()
        self._rebuild_rows()

    # ------------------------------------------------------------------
    # Row construction
    # ------------------------------------------------------------------

    # Column indices for the pipeline grid
    _COL_ACTIVE  = 0
    _COL_NAME    = 1
    _COL_TYPE    = 2
    _COL_NODES   = 3
    _COL_PROFILE = 4
    _COL_FLOW    = 5
    _COL_RUN     = 6
    _COL_RUN_LIST = 7
    _COL_RUN_CUR = 8
    _COL_RERUN   = 9
    _COL_EDIT    = 10
    _COL_DUP     = 11
    _COL_EXPORT  = 12
    _COL_DEL     = 13
    _COL_DOWN    = 14

    def _rebuild_rows(self) -> None:
        clear_layout(self._scroll_layout)

        grid = QGridLayout()
        grid.setSpacing(4)
        grid.setColumnStretch(self._COL_NAME, 2)
        grid.setColumnStretch(self._COL_FLOW, 3)

        _FG = AppStyle.FG_COLOR

        # Header row
        for col, text in [
            (self._COL_ACTIVE,  _("Active")),
            (self._COL_NAME,    _("Name")),
            (self._COL_TYPE,    _("Type")),
            (self._COL_NODES,   _("Nodes")),
            (self._COL_PROFILE, _("Profile")),
            (self._COL_FLOW,    _("Flow")),
        ]:
            lbl = QLabel(text)
            lbl.setStyleSheet(f"color: {_FG}; font-weight: bold;")
            grid.addWidget(lbl, 0, col)

        for idx, pipeline in enumerate(ClassifierPipelines.get_all_pipelines()):
            r = idx + 1

            active_cb = QCheckBox()
            active_cb.setChecked(pipeline.is_active)
            active_cb.stateChanged.connect(
                lambda state, p=pipeline, cb=active_cb: self._toggle_active(p, bool(state), cb)
            )
            grid.addWidget(active_cb, r, self._COL_ACTIVE)

            name_lbl = QLabel(pipeline.name)
            name_lbl.setStyleSheet(f"color: {_FG};")
            grid.addWidget(name_lbl, r, self._COL_NAME)

            type_text = (
                _("Prevalidation") if isinstance(pipeline, PrevalidationPipeline)
                else _("General")
            )
            type_lbl = QLabel(type_text)
            type_lbl.setStyleSheet(f"color: {_FG};")
            grid.addWidget(type_lbl, r, self._COL_TYPE)

            nodes_lbl = QLabel(str(len(pipeline.nodes)))
            nodes_lbl.setStyleSheet(f"color: {_FG};")
            nodes_lbl.setAlignment(Qt.AlignCenter)
            grid.addWidget(nodes_lbl, r, self._COL_NODES)

            profile_text = getattr(pipeline, "profile_name", None) or "—"
            profile_lbl = QLabel(profile_text)
            profile_lbl.setStyleSheet(f"color: {_FG};")
            grid.addWidget(profile_lbl, r, self._COL_PROFILE)

            flow_lbl = QLabel(pipeline.flow_summary())
            flow_lbl.setStyleSheet(f"color: {_FG};")
            flow_lbl.setWordWrap(True)
            flow_lbl.setAlignment(Qt.AlignTop | Qt.AlignLeft)
            grid.addWidget(flow_lbl, r, self._COL_FLOW)

            run_btn = QPushButton(_("Run"))
            run_btn.setToolTip(_("Run on all files in the selected profile's directories"))
            run_btn.clicked.connect(lambda _=False, p=pipeline: self._run_on_profile(p))
            grid.addWidget(run_btn, r, self._COL_RUN)

            run_list_btn = QPushButton(_("Run on List…"))
            run_list_btn.setToolTip(
                _("Run on the files of the file list open in this window, or of a list file"))
            run_list_btn.clicked.connect(lambda _=False, p=pipeline: self._run_on_list(p))
            grid.addWidget(run_list_btn, r, self._COL_RUN_LIST)

            run_cur_btn = QPushButton(_("Run Current"))
            run_cur_btn.setToolTip(_("Run on the currently displayed media item only"))
            run_cur_btn.clicked.connect(
                lambda _=False, p=pipeline: self._run_on_current_media(p)
            )
            grid.addWidget(run_cur_btn, r, self._COL_RUN_CUR)

            has_dump = pipeline_batch.find_latest_dump(pipeline) is not None
            rerun_btn = QPushButton(_("Rerun Last"))
            rerun_btn.setToolTip(
                _("Re-dispatch generates and re-execute scrambles from the most recent run")
            )
            rerun_btn.setEnabled(has_dump)
            rerun_btn.clicked.connect(lambda _=False, p=pipeline: self._rerun_last(p))
            grid.addWidget(rerun_btn, r, self._COL_RERUN)

            edit_btn = QPushButton(_("Edit"))
            edit_btn.clicked.connect(lambda _=False, p=pipeline: self._open_editor(p))
            grid.addWidget(edit_btn, r, self._COL_EDIT)

            dup_btn = QPushButton(_("Copy"))
            dup_btn.clicked.connect(lambda _=False, p=pipeline: self._copy(p))
            grid.addWidget(dup_btn, r, self._COL_DUP)

            export_btn = QPushButton(_("Export"))
            export_btn.setToolTip(_("Save this pipeline to a JSON file"))
            export_btn.clicked.connect(lambda _=False, p=pipeline: self._export(p))
            grid.addWidget(export_btn, r, self._COL_EXPORT)

            del_btn = QPushButton(_("Delete"))
            del_btn.clicked.connect(lambda _=False, p=pipeline: self._delete(p))
            grid.addWidget(del_btn, r, self._COL_DEL)

            down_btn = QPushButton(_("↓"))
            down_btn.setFixedWidth(28)
            down_btn.setToolTip(_("Move down"))
            down_btn.clicked.connect(
                lambda _=False, i=idx, p=pipeline: self._move_down(i, p)
            )
            grid.addWidget(down_btn, r, self._COL_DOWN)

        self._scroll_layout.addLayout(grid)
        self._scroll_layout.addStretch()

    # ------------------------------------------------------------------
    # Public refresh
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        ClassifierPipelines.load()
        self._refresh_profile_combo()
        self._rebuild_rows()

    def _refresh_profile_combo(self) -> None:
        current = self._profile_combo.currentText() if hasattr(self, "_profile_combo") else ""
        self._profile_combo.clear()
        names = [p.name for p in DirectoryProfile.directory_profiles]
        self._profile_combo.addItems(names or [_("(no profiles)")])
        if current in names:
            self._profile_combo.setCurrentText(current)
        self._profile_combo.setEnabled(bool(names))

    # ------------------------------------------------------------------
    # Toolbar / row actions
    # ------------------------------------------------------------------

    def _load_demo(self) -> None:
        demo = ClassifierPipelines.build_demo_pipeline()
        self._insert_demo(demo)

    def _insert_demo(self, demo: ClassifierPipeline) -> None:
        demo.name = ClassifierPipelines.unique_name(demo.name)
        ClassifierPipelines.add_pipeline(demo)
        ClassifierPipelines.store()
        self._rebuild_rows()

    def _populate_example_menu(self) -> None:
        self._example_menu.clear()
        paths = ClassifierPipelines.list_example_files()
        if not paths:
            action = self._example_menu.addAction(_("(no examples found)"))
            action.setEnabled(False)
            return
        for path in paths:
            try:
                label = ", ".join(p.name for p in ClassifierPipelines.read_json_file(path))
            except (OSError, ValueError):
                logger.exception(_("Failed to read example pipeline file {0}").format(path))
                label = os.path.basename(path)
            action = self._example_menu.addAction(label)
            action.triggered.connect(lambda _=False, fp=path: self._import_file(fp))

    def _import(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(
            self, _("Import Pipeline"), app_info_cache.get_meta(_JSON_DIR_CACHE_KEY, ""),
            _("JSON files (*.json)"),
        )
        if not path:
            return
        app_info_cache.set_meta(_JSON_DIR_CACHE_KEY, os.path.dirname(path))
        self._import_file(path)

    def _import_file(self, path: str) -> None:
        """Add every pipeline in the JSON file at *path*, inactive and under a
        unique name, then report any validation problems. Imported pipelines
        may name classifiers or directories that do not exist on this machine,
        so validation problems are reported rather than refused."""
        try:
            pipelines = ClassifierPipelines.read_json_file(path)
        except (OSError, ValueError) as e:
            qt_alert(self, _("Import Pipeline"),
                     _("Could not import {path}:\n{err}").format(path=path, err=e), kind="error")
            return

        problems: list[str] = []
        for pipeline in pipelines:
            # Inactive until reviewed: an active prevalidation pipeline acts on
            # media as soon as it is browsed.
            pipeline.is_active = False
            pipeline.name = ClassifierPipelines.unique_name(pipeline.name)
            problems += [f"{pipeline.name}: {err}" for err in pipeline.validate()]
            ClassifierPipelines.add_pipeline(pipeline)
        ClassifierPipelines.store()
        self._rebuild_rows()

        message = _("Imported {n} pipeline(s), inactive:\n{names}").format(
            n=len(pipelines), names="\n".join(f"  {p.name}" for p in pipelines))
        if problems:
            shown = [f"  {p}" for p in problems[:_IMPORT_PROBLEMS_SHOWN]]
            if len(problems) > _IMPORT_PROBLEMS_SHOWN:
                shown.append("  " + _("…and {n} more").format(n=len(problems) - _IMPORT_PROBLEMS_SHOWN))
            message += "\n\n" + _("Fix these before activating:\n{problems}").format(
                problems="\n".join(shown))
        qt_alert(self, _("Import Pipeline"), message, kind="warning" if problems else "info")

    def _export(self, pipeline: ClassifierPipeline) -> None:
        start = os.path.join(app_info_cache.get_meta(_JSON_DIR_CACHE_KEY, ""),
                             ClassifierPipelines.json_file_name(pipeline))
        path, _filter = QFileDialog.getSaveFileName(
            self, _("Export Pipeline"), start, _("JSON files (*.json)"),
        )
        if not path:
            return
        app_info_cache.set_meta(_JSON_DIR_CACHE_KEY, os.path.dirname(path))
        try:
            ClassifierPipelines.write_json_file(pipeline, path)
        except OSError as e:
            qt_alert(self, _("Export Pipeline"),
                     _("Could not write {path}:\n{err}").format(path=path, err=e), kind="error")
            return
        try:
            self._app_actions.title_notify(
                _("Exported pipeline '{name}' to {path}").format(name=pipeline.name, path=path))
        except Exception:
            pass

    @staticmethod
    def refuse_if_invalid(parent: QWidget, pipeline: ClassifierPipeline, title: str) -> bool:
        """Show *pipeline*'s run_errors() and return True when it has any."""
        errors = pipeline.run_errors()
        if errors:
            qt_alert(parent, title,
                     str(pipeline_batch.PipelineValidationError(pipeline.name, errors)), kind="error")
        return bool(errors)

    @staticmethod
    def uncheck_silently(checkbox: Optional[QCheckBox]) -> None:
        """Uncheck *checkbox* without emitting stateChanged."""
        if checkbox is not None:
            checkbox.blockSignals(True)
            checkbox.setChecked(False)
            checkbox.blockSignals(False)

    def _toggle_active(self, pipeline: ClassifierPipeline, value: bool,
                       checkbox: Optional[QCheckBox] = None) -> None:
        if value and ClassifierPipelinesTab.refuse_if_invalid(self, pipeline, _("Activate Pipeline")):
            ClassifierPipelinesTab.uncheck_silently(checkbox)
            return
        pipeline.is_active = value
        ClassifierPipelines.store()
        if isinstance(pipeline, PrevalidationPipeline):
            dirs = ClassifierActionsManager.get_profile_scope_dirs(pipeline)
            label = f"pipeline '{pipeline.name}' {'activated' if value else 'deactivated'}"
            if dirs is None:
                # Global scope: clear all in-memory entries and memo, but leave
                # buckets intact — stale entries self-invalidate via signature mismatch.
                logger.info("Prevalidation cache: session-cache eviction — %s (global)", label)
                ClassifierActionsManager.invalidate_session_cache_only()
            else:
                ClassifierActionsManager.invalidate_for_directories(
                    dirs, evict_buckets=False
                )

    def _open_editor(self, pipeline: Optional[ClassifierPipeline] = None) -> None:
        try:
            from Weidr.ui.compare.classifier_pipeline_editor_qt import (
                ClassifierPipelineEditorDialog,
            )
        except ImportError:
            qt_alert(self, _("Not Available"), _("Pipeline editor not yet available."))
            return

        if self._is_editor_valid():
            try:
                ClassifierPipelinesTab._editor_window.close()
            except Exception:
                ClassifierPipelinesTab._editor_window = None

        ClassifierPipelinesTab._editor_window = ClassifierPipelineEditorDialog(
            self.window(),
            self._app_actions,
            self.refresh,
            pipeline,
        )
        ClassifierPipelinesTab._editor_window.show()

    def _copy(self, pipeline: ClassifierPipeline) -> None:
        new_pipeline = copy.deepcopy(pipeline)
        base = pipeline.name
        existing_names = {p.name for p in ClassifierPipelines.get_all_pipelines()}
        candidate = base + _(" (copy)")
        counter = 2
        while candidate in existing_names:
            candidate = base + _(" (copy {0})").format(counter)
            counter += 1
        new_pipeline.name = candidate
        ClassifierPipelines.add_pipeline(new_pipeline)
        ClassifierPipelines.store()
        if isinstance(new_pipeline, PrevalidationPipeline):
            # New object has no prior state to diff against — conservative
            # full eviction, mirroring PrevalidationsTab's copy handling.
            logger.info(
                "Prevalidation cache: full eviction — pipeline '%s' copied from '%s'"
                " (no prior snapshot to diff against)",
                candidate, base,
            )
            ClassifierActionsManager.clear_prevalidation_result_cache()
        self._rebuild_rows()

    def _delete(self, pipeline: ClassifierPipeline) -> None:
        # Read dirs before removal; the object's profile attrs are still valid
        # after list removal since we hold a reference to the same instance.
        dirs = (
            ClassifierActionsManager.get_profile_scope_dirs(pipeline)
            if isinstance(pipeline, PrevalidationPipeline) else set()
        )
        ClassifierPipelines.remove_pipeline(pipeline.name)
        ClassifierPipelines.store()
        if isinstance(pipeline, PrevalidationPipeline):
            ClassifierActionsManager.invalidate_for_removal(
                dirs, reason=f"pipeline '{pipeline.name}' deleted"
            )
        self._rebuild_rows()

    def _move_down(self, idx: int, pipeline: ClassifierPipeline) -> None:
        pipelines = ClassifierPipelines.get_all_pipelines()
        if idx >= len(pipelines) - 1:
            return
        pipelines[idx], pipelines[idx + 1] = pipelines[idx + 1], pipelines[idx]
        ClassifierPipelines.store()
        self._rebuild_rows()

    def _run_on_profile(self, pipeline: ClassifierPipeline) -> None:
        profile_name = self._profile_combo.currentText().strip()
        profile = DirectoryProfile.get_profile_by_name(profile_name)
        if profile is None:
            qt_alert(self, _("Run Pipeline"), _("No profile selected or profile not found."))
            return

        if ClassifierPipelinesTab.refuse_if_invalid(self, pipeline, _("Run Pipeline")):
            return

        directories = list(profile.directories)

        details: list[str] = []
        if pipeline.seed_category:
            seed_suffix = pipeline.category_map.get(pipeline.seed_category, "")
            suffix_note = f" ({seed_suffix})" if seed_suffix else ""
            details.append(_("Seed category: {cat}{suffix}").format(
                cat=pipeline.seed_category, suffix=suffix_note))
        if pipeline.preferred_target_category:
            details.append(_("Preferred source category: {cat} ({suffix})").format(
                cat=pipeline.preferred_target_category,
                suffix=pipeline.preferred_target_suffix()))

        disabled_note = ClassifierPipelinesTab._disabled_nodes_note(pipeline)
        if disabled_note:
            details.append(disabled_note)

        _last_profile_key = last_profile_meta_key(pipeline.name)
        last_profile = app_info_cache.get_meta(_last_profile_key, "")
        if last_profile and last_profile != profile_name:
            details.append(_("Last run on: {profile} (now switching to: {current})").format(
                profile=last_profile, current=profile_name))
        elif last_profile:
            details.append(_("Last run on: {profile}").format(profile=last_profile))

        history_notes, plan = ClassifierPipelinesTab.history_notes(pipeline.name, directories)
        details.extend(history_notes)

        details_block = ("\n" + "\n".join(details) + "\n") if details else ""
        msg = _("Run pipeline '{name}' on profile '{profile}'?{details}\n\nDirectories:\n{dirs}").format(
            name=pipeline.name,
            profile=profile_name,
            details=details_block,
            dirs="\n".join(f"  {d}" for d in directories),
        )
        msg += ClassifierPipelinesTab.profile_lists_note(profile)
        choice = ClassifierPipelinesTab.confirm_run(self, _("Run Pipeline on Profile"), msg, plan)
        if choice is None:
            return
        if choice == "resume":
            ClassifierPipelinesTab.resume_run(self, self._app_actions, plan.resumable.run_id)
            return

        app_info_cache.set_meta(_last_profile_key, profile_name)
        ClassifierPipelinesTab.start_batch_run(
            self, self._app_actions, pipeline, directories, profile_name,
            **ClassifierPipelinesTab.follow_open_list(self._app_actions, profile.file_lists),
        )

    @staticmethod
    def profile_lists_note(profile) -> str:
        """Confirmation lines naming the file lists a run on *profile* also
        goes over, or ""."""
        if not profile.file_lists:
            return ""
        return "\n\n" + _("File lists (after the directories):") + "\n" + "\n".join(
            f"  {list_path}" for list_path in profile.file_lists)

    @staticmethod
    def follow_open_list(app_actions, list_paths) -> dict:
        """start_batch_run's follow_list_path when the window of
        *app_actions* has one of *list_paths* open, else nothing."""
        from Weidr.files.directory_profile import DirectoryProfile

        file_list, _paths = _open_file_list(app_actions)
        if file_list is None:
            return {}
        open_key = DirectoryProfile.normalize_list_path(file_list.list_path)
        if any(DirectoryProfile.normalize_list_path(p) == open_key for p in list_paths or ()):
            return {"follow_list_path": file_list.list_path}
        return {}

    def _run_on_list(self, pipeline: ClassifierPipeline) -> None:
        """Run on the list open in this window, or on a list chosen in the
        File List dialog."""
        file_list, paths = _open_file_list(self._app_actions)
        if file_list is not None:
            choice = qt_alert(
                self, _("Run Pipeline on File List"),
                _("Run pipeline '{name}' on the list open in this window ({list}, {count} file(s)), "
                  "or choose another list?").format(
                    name=pipeline.name, list=os.path.basename(file_list.list_path), count=len(paths)),
                kind="askyesnocancel", yes_text=_("Open List"), no_text=_("Choose List…"),
            )
            if choice == QMessageBox.StandardButton.Yes:
                ClassifierPipelinesTab.run_on_file_list(
                    self, self._app_actions, pipeline, file_list, paths, follow_moves=True)
                return
            if choice != QMessageBox.StandardButton.No:
                return
        window = _owning_window(self._app_actions)
        if window is None:
            qt_alert(self, _("Run Pipeline on File List"), _("No window is open to choose a list in."))
            return
        from Weidr.ui.files.file_list_dialog_qt import FileListDialog
        FileListDialog(self, window, pipeline_name=pipeline.name).exec()

    @staticmethod
    def run_on_file_list(parent: QWidget, app_actions, pipeline: ClassifierPipeline, file_list,
                         paths: Optional[list] = None, *, follow_moves: bool = False) -> None:
        """Confirm and start a run of *pipeline* over *file_list*, in the
        order of *paths* (default: list order). With *follow_moves*, the
        list is the one open in the window of *app_actions*, which drops
        the files the run moves."""
        from Weidr.compare.pipeline_file_list_run import FileListSnapshot

        title = _("Run Pipeline on File List")
        if ClassifierPipelinesTab.refuse_if_invalid(parent, pipeline, title):
            return
        snapshot = FileListSnapshot.of(file_list, paths)
        if not snapshot.paths:
            qt_alert(parent, title, _("The list has no files to run on."), kind="warning")
            return
        details = [_("{0} file(s) in list order.").format(len(snapshot.paths))]
        if snapshot.missing_at_start:
            details.append(_("{0} listed file(s) are missing and will be skipped.").format(
                snapshot.missing_at_start))
        if snapshot.filter_column:
            details.append(_("Rows where {0} = {1}").format(snapshot.filter_column, snapshot.filter_value or ""))
        disabled_note = ClassifierPipelinesTab._disabled_nodes_note(pipeline)
        if disabled_note:
            details.append(disabled_note)
        notes, plan = ClassifierPipelinesTab.history_notes(pipeline.name, [], file_list=snapshot)
        details.extend(notes)
        msg = _("Run pipeline '{name}' on the file list {list}?\n\n{details}").format(
            name=pipeline.name, list=snapshot.list_path, details="\n".join(details))
        choice = ClassifierPipelinesTab.confirm_run(parent, title, msg, plan)
        if choice is None:
            return
        ClassifierPipelinesTab.start_batch_run(
            parent, app_actions, pipeline, [], None,
            resume_from=plan.resumable.run_id if choice == "resume" else None,
            file_list=snapshot, follow_moves=follow_moves,
        )

    # ------------------------------------------------------------------
    # Run history: confirmation notes and resume
    # ------------------------------------------------------------------

    @staticmethod
    def history_notes(pipeline_name: str, directories: list, *, file_list=None) -> tuple:
        """Confirmation lines about earlier and running runs that touch
        *directories*, or the folders of *file_list* (a FileListSnapshot),
        and the RunPlan they were built from."""
        plan = pipeline_run_service.plan_run(pipeline_name, directories, file_list=file_list)
        notes: list[str] = []
        last = plan.last_run
        if last is not None:
            if plan.last_run_same_set:
                text = _("Last run of this pipeline on these directories: {date} ({status}, profile '{profile}')")
            else:
                text = _("Last run of this pipeline on overlapping directories: {date} ({status}, profile '{profile}')")
            notes.append(text.format(date=format_run_time(last.started_at),
                                     status=last.status.label(),
                                     profile=last.profile_name or "—"))
            for current_dir, earlier_dir in plan.last_run_overlap[:5]:
                notes.append(_("  Overlap: {0} ↔ {1}").format(current_dir, earlier_dir))
        for record in plan.running:
            notes.append(_("WARNING: pipeline '{name}' is running on overlapping directories (started {date}).").format(
                name=record.pipeline_name, date=format_run_time(record.started_at)))
        if plan.resumable is not None:
            if file_list is not None:
                text = _("The last run on this list did not finish ({status}, {count} file(s) processed).")
            else:
                text = _("The last run on these directories did not finish ({status}, {count} file(s) processed).")
            notes.append(text.format(status=plan.resumable.status.label(), count=plan.resumable.files_evaluated))
        return notes, plan

    @staticmethod
    def confirm_run(parent: QWidget, title: str, message: str, plan, alert=None) -> Optional[str]:
        """Ask whether to run, offering to resume an unfinished run on the
        same directories. Returns "new", "resume" or None (cancelled).

        *alert* defaults to this module's qt_alert; a caller passes its own
        module's so tests patching it there still see the dialog. Without
        history the dialog is the plain OK/Cancel confirmation."""
        alert = alert or qt_alert
        if plan.resumable is not None:
            choice = alert(
                parent, title,
                message + "\n\n" + _("Resume the unfinished run, or start a new run from the beginning?"),
                kind="askyesnocancel", yes_text=_("Resume"), no_text=_("Start New Run"),
            )
            if choice == QMessageBox.StandardButton.Yes:
                return "resume"
            if choice == QMessageBox.StandardButton.No:
                return "new"
            return None
        if plan.running:
            ok = alert(parent, title, message, kind="askyesno",
                       yes_text=_("Run Anyway"), no_text=_("Cancel"), default_no=True)
            return "new" if ok else None
        return "new" if alert(parent, title, message, kind="askokcancel") else None

    @staticmethod
    def resume_run(parent: QWidget, app_actions, run_id: str) -> bool:
        """Confirm and start resuming the unfinished run *run_id* over the
        directories it recorded. Returns True if the resume was started."""
        check = pipeline_run_service.check_resume(run_id)
        if check.problem:
            qt_alert(parent, _("Resume Pipeline Run"), check.problem, kind="error")
            return False
        record, pipeline = check.record, check.pipeline
        if ClassifierPipelinesTab.refuse_if_invalid(parent, pipeline, _("Resume Pipeline Run")):
            return False
        if record.is_file_list_run:
            return ClassifierPipelinesTab._resume_file_list_run(parent, app_actions, record, check)
        notes: list[str] = []
        if check.pipeline_changed:
            notes.append(_("The pipeline was edited since this run; the current definition will be used."))
        if check.missing_directories:
            notes.append(_("Missing directories (skipped): {0}").format(
                ", ".join(check.missing_directories)))
        if check.missing_lists:
            notes.append(_("Missing file lists (skipped): {0}").format(
                ", ".join(check.missing_lists)))
        if check.profile_changed and record.profile_name:
            notes.append(_("Profile '{0}' has changed since this run; the directories recorded at that time are used.").format(
                record.profile_name))
        msg = _("Resume pipeline '{name}' from {date}? {count} file(s) already processed will be skipped.\n\nDirectories:\n{dirs}").format(
            name=record.pipeline_name,
            date=format_run_time(record.started_at),
            count=record.files_evaluated + record.files_skipped,
            dirs="\n".join(f"  {d}" for d in record.directories),
        )
        list_paths = [s.list_path for s in record.list_sources]
        if list_paths:
            msg += "\n\n" + _("File lists (after the directories):") + "\n" + "\n".join(
                f"  {p}" for p in list_paths)
        if notes:
            msg += "\n\n" + "\n".join(notes)
        if not qt_alert(parent, _("Resume Pipeline Run"), msg, kind="askokcancel"):
            return False
        ClassifierPipelinesTab.start_batch_run(
            parent, app_actions, pipeline, list(record.directories), record.profile_name,
            resume_from=run_id,
            **ClassifierPipelinesTab.follow_open_list(app_actions, list_paths),
        )
        return True

    @staticmethod
    def _resume_file_list_run(parent: QWidget, app_actions, record, check) -> bool:
        """Resume a run over a file list with the list as it is now: the one
        open in the window when it is the same list (it may have followed
        the run's moves), else the list file read again."""
        from Weidr.compare.pipeline_file_list_run import FileListSnapshot
        from Weidr.compare.pipeline_run_history import RunSource
        from Weidr.files.file_list_source import FileListError, build_file_list
        from Weidr.utils.config import config

        title = _("Resume Pipeline Run")
        source = record.run_source
        file_list, paths = _open_file_list(app_actions)
        follow_moves = (
            file_list is not None and source.same_list(FileListSnapshot.of(file_list).run_source()))
        if not follow_moves:
            try:
                file_list = build_file_list(
                    source.list_path, config.file_types, path_column=source.path_column,
                    filter_column=source.filter_column, filter_value=source.filter_value)
            except (FileListError, OSError) as e:
                qt_alert(parent, title, _("Could not read the file list {0}: {1}").format(source.list_path, e),
                         kind="error")
                return False
            paths = None
        snapshot = FileListSnapshot.of(file_list, paths)
        msg = _("Resume pipeline '{name}' from {date}? {count} file(s) already processed will be skipped.\n\nFile list: {list}").format(
            name=record.pipeline_name,
            date=format_run_time(record.started_at),
            count=record.files_evaluated + record.files_skipped,
            list=source.list_path,
        )
        if check.pipeline_changed:
            msg += "\n\n" + _("The pipeline was edited since this run; the current definition will be used.")
        if not qt_alert(parent, title, msg, kind="askokcancel"):
            return False
        ClassifierPipelinesTab.start_batch_run(
            parent, app_actions, check.pipeline, [], None, resume_from=record.run_id,
            file_list=snapshot, follow_moves=follow_moves,
        )
        return True

    @staticmethod
    def start_batch_run(parent: QWidget, app_actions, pipeline: ClassifierPipeline,
                        directories: list, profile_name: str, *,
                        resume_from: Optional[str] = None,
                        file_list=None, follow_moves: bool = False,
                        follow_list_path: Optional[str] = None) -> None:
        """Run *pipeline* over *directories*, or over *file_list* (a
        FileListSnapshot), on a worker thread, after asking whether to
        continue when it generates and Teikr is unreachable.
        The caller has validated the pipeline and confirmed the run, including
        any overlap with runs already in progress. *resume_from* continues
        that unfinished run; *directories* are then its recorded ones. With
        *follow_moves*, the window of *app_actions* has the list open and
        keeps the files the run moved in it; *follow_list_path* names the
        list the window has open when it is one of a profile run's lists."""
        if pipeline.has_generate_action():
            from extensions.teikr_client import TeikrClient
            if not TeikrClient.is_reachable():
                if not qt_alert(
                    parent,
                    _("Teikr Not Available"),
                    _(
                        "This pipeline has GENERATE actions but Teikr is not "
                        "reachable.\n\nGenerated images will not be produced unless Teikr "
                        "is started before the run completes.\n\nContinue anyway?"
                    ),
                    kind="askokcancel",
                ):
                    return

        # Capture the generation type on the main thread before the worker starts.
        # Pipeline-level setting takes priority; fall back to the application's global mode.
        if pipeline.generation_type is not None:
            generation_type = pipeline.generation_type
        else:
            from Weidr.ui.image.media_details import MediaDetails
            generation_type = MediaDetails.get_image_specific_generation_mode()

        from Weidr.compare import pipeline_run_service
        from Weidr.files.marked_files import MarkedFiles

        try:
            if file_list is not None:
                active = pipeline_run_service.begin_file_list_run(
                    pipeline, file_list, source="gui",
                    resume_from=resume_from, allow_running_overlap=True,
                )
            else:
                active = pipeline_run_service.begin_run(
                    pipeline, directories, profile_name=profile_name, source="gui",
                    resume_from=resume_from, allow_running_overlap=True,
                )
        except pipeline_run_service.RunRefused as e:
            qt_alert(parent, _("Run Pipeline"),
                     _("This run cannot start:\n{0}").format(e), kind="error")
            return

        def _worker():
            try:
                outcome = pipeline_run_service.execute_run(
                    active,
                    generation_type=generation_type,
                    hide_callback=app_actions.hide_media,
                    notify_callback=app_actions.title_notify,
                    add_mark_callback=MarkedFiles.add_mark_if_not_present,
                    blur_callback=app_actions.request_media_blur,
                )
            except Exception as e:
                logger.exception(_("Pipeline run {0} failed").format(active.run_id))
                try:
                    app_actions.title_notify(
                        _("Pipeline {0} failed: {1}").format(pipeline.name, e))
                except Exception:
                    pass
                return
            try:
                app_actions.title_notify(outcome.summary)
            except Exception:
                pass
            moves = getattr(outcome, "moves", None)
            followed = file_list.list_path if follow_moves and file_list is not None else follow_list_path
            if followed and moves:
                try:
                    app_actions.follow_file_list_moves(followed, moves)
                except Exception:
                    logger.exception(
                        _("Pipeline run {0}: the open list could not follow the moves").format(active.run_id)
                    )

        from Weidr.utils.running_tasks_registry import start_thread
        try:
            start_thread(_worker, use_asyncio=False)
        except Exception as e:
            pipeline_run_service.abandon(active, str(e))
            raise

    # ------------------------------------------------------------------
    # Run on current media
    # ------------------------------------------------------------------

    @staticmethod
    def _disabled_nodes_note(pipeline: ClassifierPipeline) -> str:
        """One-line disabled-node listing for run confirmations, or "" if none."""
        disabled = [n.name for n in pipeline.nodes if not n.enabled]
        if not disabled:
            return ""
        return _("Disabled nodes (will be skipped): {nodes}").format(
            nodes=", ".join(disabled)
        )

    @staticmethod
    def _disabled_nodes_signature(pipeline: ClassifierPipeline) -> tuple:
        return (
            pipeline.name,
            tuple(sorted(n.name for n in pipeline.nodes if not n.enabled)),
        )

    def _run_on_current_media(self, pipeline: ClassifierPipeline) -> None:
        media_path = None
        try:
            media_path = self._app_actions.get_active_media_filepath()
        except Exception:
            logger.exception(_("Failed to resolve active media filepath"))
        if not media_path:
            qt_alert(self, _("Run Pipeline"), _("No active media to run on."))
            return

        signature = ClassifierPipelinesTab._disabled_nodes_signature(pipeline)
        if ClassifierPipelinesTab._current_media_confirmed.get(pipeline.name) != signature:
            note = ClassifierPipelinesTab._disabled_nodes_note(pipeline)
            details_block = ("\n" + note + "\n") if note else ""
            msg = _("Run pipeline '{name}' on the current media?{details}\n\nMedia:\n  {path}").format(
                name=pipeline.name, details=details_block, path=media_path,
            )
            if not qt_alert(self, _("Run Pipeline on Current Media"), msg, kind="askokcancel"):
                return
            ClassifierPipelinesTab._current_media_confirmed[pipeline.name] = signature

        if pipeline.has_generate_action():
            from extensions.teikr_client import TeikrClient
            if not TeikrClient.is_reachable():
                if not qt_alert(
                    self,
                    _("Teikr Not Available"),
                    _(
                        "This pipeline has GENERATE actions but Teikr is not "
                        "reachable.\n\nGenerated images will not be produced unless Teikr "
                        "is started before the run completes.\n\nContinue anyway?"
                    ),
                    kind="askokcancel",
                ):
                    return

        # Capture the generation type on the main thread before the worker starts.
        # Pipeline-level setting takes priority; fall back to the application's global mode.
        if pipeline.generation_type is not None:
            generation_type = pipeline.generation_type
        else:
            from Weidr.ui.image.media_details import MediaDetails
            generation_type = MediaDetails.get_image_specific_generation_mode()

        # batch_size=None: no intermediate flush, so the single-file run sends the
        # generation server exactly one run_batch call after the pipeline completes.
        all_generates, _on_generate, _dispatch_generate_batch = (
            pipeline_batch.make_generate_batch_state(generation_type, None)
        )

        from Weidr.compare.action_callbacks import ActionCallbacks
        from Weidr.files.marked_files import MarkedFiles

        callbacks = ActionCallbacks(
            hide_callback=self._app_actions.hide_media,
            notify_callback=self._app_actions.title_notify,
            add_mark_callback=MarkedFiles.add_mark_if_not_present,
            blur_callback=self._app_actions.request_media_blur,
            generate_callback=_on_generate,
            scramble_callback=pipeline_batch.run_one_scramble,
        )
        base_directory = os.path.dirname(media_path)
        # The file's row in the list the window browses, read here on the
        # main thread, for column conditions and question placeholders.
        record = _open_list_record(self._app_actions, media_path)
        record_kwargs = {"record_lookup": lambda _path: record} if record is not None else {}

        def _worker():
            from Weidr.compare.classifier_pipeline_runner import run_pipeline_with_context
            from Weidr.files.related_image import clear_base_stem_dir_cache, clear_generate_gate_cache
            from Weidr.utils.constants import ClassifierActionType

            clear_base_stem_dir_cache()
            clear_generate_gate_cache()
            try:
                # assume_seed: the user picked this image, so it is the seed of
                # its stem group by definition — keeps the seed_category guard
                # effective even when the filename doesn't look like a seed.
                outcome = run_pipeline_with_context(
                    pipeline, media_path, callbacks,
                    base_directory=base_directory, assume_seed=True, **record_kwargs,
                )
                result = outcome.action
                _dispatch_generate_batch()   # flush generate remainder
                context = outcome.context
                evaluated_path = context.evaluated_path if context is not None else media_path
                summary = _("Pipeline '{name}' on {file}: {action}").format(
                    name=pipeline.name,
                    file=os.path.basename(evaluated_path),
                    action=result.value if isinstance(result, ClassifierActionType) else _("(no action)"),
                )
                if outcome.record_missing:
                    summary += "\n" + _("A file list value was missing, so no action was taken.")
                elif outcome.ocr_failed:
                    summary += "\n" + _("Text recognition failed, so no action was taken.")
                elif outcome.unanswered:
                    summary += "\n" + _("An LLM question got no answer, so no action was taken.")
                if context is not None and context.substituted:
                    summary += "\n" + _("Preferred source file evaluated in place of {0}").format(
                        os.path.basename(media_path)
                    )
                elif context is not None and context.skip_reason is not None:
                    summary += "\n" + context.skip_reason
                elif context is not None and context.preferred_to_generate is not None:
                    summary += "\n" + _("Preferred source file {0} missing; requested from "
                                         "the seed.").format(
                        os.path.basename(context.preferred_to_generate)
                    )
                if all_generates:
                    summary += "\n" + _("{n} generation request(s) queued").format(
                        n=len(all_generates)
                    )
                logger.info(summary)
                try:
                    self._app_actions.title_notify(summary)
                except Exception:
                    pass
            except Exception:
                logger.exception(_("Pipeline run error on {0}").format(media_path))

        from Weidr.utils.running_tasks_registry import start_thread
        start_thread(_worker, use_asyncio=False)

    # ------------------------------------------------------------------
    # Rerun last
    # ------------------------------------------------------------------

    def _rerun_last(self, pipeline: ClassifierPipeline) -> None:
        dump_path = pipeline_batch.find_latest_dump(pipeline)
        if dump_path is None:
            qt_alert(
                self, _("Rerun Last"),
                _("No previous run dump found for '{name}'.").format(name=pipeline.name),
            )
            return

        try:
            import json
            dump = json.loads(dump_path.read_text(encoding="utf-8"))
        except Exception as e:
            qt_alert(self, _("Rerun Last"),
                     _("Could not load dump file:\n{err}").format(err=e))
            return

        generates = dump.get("generates", [])
        scrambles = dump.get("scrambles", [])
        ts_raw = dump.get("timestamp", "")
        try:
            from datetime import datetime
            ts = datetime.fromisoformat(ts_raw).strftime("%Y-%m-%d %H:%M:%S")
        except Exception:
            ts = ts_raw

        msg = _(
            "Rerun last run of '{name}'?\n\n"
            "Run date: {ts}\n"
            "Generates to re-dispatch: {n_gen}\n"
            "Scrambles to re-execute:  {n_scr}"
        ).format(name=pipeline.name, ts=ts, n_gen=len(generates), n_scr=len(scrambles))
        if not qt_alert(self, _("Rerun Last"), msg, kind="askokcancel"):
            return

        generation_type_value = dump.get("stats", {}).get("generation_type_value")

        def _worker():
            gen_count = 0
            scr_count = 0

            if generates:
                try:
                    from extensions.teikr_client import TeikrClient
                    from Weidr.utils.constants import ImageGenerationType
                    try:
                        gen_type = ImageGenerationType(generation_type_value)
                    except (ValueError, TypeError):
                        from Weidr.ui.image.media_details import MediaDetails
                        gen_type = MediaDetails.get_image_specific_generation_mode()
                    batch_args = [
                        {
                            "image": g["path"],
                            "append": False,
                            **({'edit_suffix': g["modifier"]} if g.get("modifier") else {}),
                        }
                        for g in generates
                    ]
                    TeikrClient().run_batch(gen_type, batch_args)
                    gen_count = len(generates)
                except Exception:
                    logger.exception(_("Rerun: generate batch dispatch failed"))

            if scrambles:
                from concurrent.futures import ThreadPoolExecutor
                with ThreadPoolExecutor(max_workers=4) as pool:
                    futures = [
                        pool.submit(
                            pipeline_batch.run_one_scramble,
                            s["path"], s.get("modifier"), True,
                        )
                        for s in scrambles
                    ]
                    for f in futures:
                        try:
                            f.result()
                            scr_count += 1
                        except Exception:
                            logger.exception(_("Rerun: scramble item failed"))

            summary = _(
                "Rerun complete for '{name}'.\n"
                "Generates dispatched: {n_gen}  Scrambles executed: {n_scr}"
            ).format(name=pipeline.name, n_gen=gen_count, n_scr=scr_count)
            logger.info(summary)
            try:
                self._app_actions.title_notify(summary)
            except Exception:
                pass

        from Weidr.utils.running_tasks_registry import start_thread
        start_thread(_worker, use_asyncio=False)

    # ------------------------------------------------------------------
    # Pipeline run dump
    # ------------------------------------------------------------------


    # ------------------------------------------------------------------
    # Editor window helpers
    # ------------------------------------------------------------------

    @classmethod
    def _is_editor_valid(cls) -> bool:
        win = cls._editor_window
        if win is None:
            return False
        try:
            return win.isVisible()
        except Exception:
            cls._editor_window = None
            return False
