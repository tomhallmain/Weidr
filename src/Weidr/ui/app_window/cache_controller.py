"""CacheController -- persistence: loading and storing the app info cache."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Optional

from Weidr.files.file_list_settings import OPEN_LISTS_KEY, list_state
from Weidr.files.file_list_source import FileList
from Weidr.ui.app_window.qt_scheduler import QtScheduler
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.config import config
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

if TYPE_CHECKING:
    from Weidr.files.file_browser import FileBrowser
    from Weidr.ui.app_window.app_window import AppWindow
logger = get_logger("cache_controller")


class CacheController:
    """
    Owns persistence: loading and storing the application info cache,
    recent directories, marked file targets, and display position.
    Also owns the periodic file-check and cache-store timers.
    """

    def __init__(self, app_window: AppWindow, file_browser: FileBrowser, scheduler=None):
        self._app = app_window
        self._fb = file_browser

        # Fires the periodic store. Defaults to the Qt timer because this
        # controller belongs to a window; injectable so the same periodic work
        # can run without an event loop.
        self._scheduler = scheduler if scheduler is not None else QtScheduler()

    # ------------------------------------------------------------------
    # Load
    # ------------------------------------------------------------------
    def load_info_cache(self) -> Optional[str]:
        """
        Load cached application state. Returns the cached base directory
        if one exists, or None.
        """
        try:
            from Weidr.ui.files.marked_file_mover_qt import MarkedFiles
            from Weidr.files.recent_directories import RecentDirectories
            from Weidr.files.file_action import FileAction
            from Weidr.files.file_action_set import FileActionSets
            from Weidr.ui.image.media_details import MediaDetails
            from Weidr.ui.compare.classifier_management_window_qt import ClassifierManagementWindow
            from Weidr.ui.files.favorites_window_qt import FavoritesWindow
            from Weidr.ui.files.go_to_file_qt import GoToFile
            from Weidr.ui.files.target_directory_window_qt import TargetDirectoryWindow
            from Weidr.compare.embedding_seed import EmbeddingSeed
            from Weidr.files.auto_sort_confirmation import AutoSortConfirmation
            from Weidr.files.file_interceptor_rules_manager import FileInterceptorRulesManager
            from Weidr.files.file_metadata_cache import file_metadata_cache

            file_metadata_cache.load()
            MarkedFiles.load_target_dirs()
            RecentDirectories.load_recent_directories()
            FileAction.load_actions()
            FileInterceptorRulesManager.load_rules()
            AutoSortConfirmation.load()
            FileActionSets.load()
            MediaDetails.load_image_generation_mode()
            ClassifierManagementWindow.set_prevalidations()
            ClassifierManagementWindow.set_classifier_actions()
            from Weidr.compare.classifier_actions_manager import ClassifierActionsManager

            ClassifierActionsManager.load_prevalidation_file_cache_from_disk()
            from Weidr.image.classifier_prediction_cache import classifier_prediction_cache

            classifier_prediction_cache.load()
            from Weidr.compare.pipeline_run_history import pipeline_run_history

            pipeline_run_history.load()
            FavoritesWindow.load_favorites()
            GoToFile.load_persisted_data()
            TargetDirectoryWindow.load_recent_directories()
            EmbeddingSeed.load_seeds()

            return app_info_cache.get_meta("base_dir")
        except Exception as e:
            logger.error(_("Error loading info cache: {0}").format(e))
            import traceback
            logger.error(traceback.format_exc())
            return None

    # ------------------------------------------------------------------
    # Store
    # ------------------------------------------------------------------
    def store_info_cache(self, store_window_state: bool = False) -> None:
        """Persist current application state to the info cache."""
        from Weidr.ui.files.marked_file_mover_qt import MarkedFiles
        from Weidr.files.recent_directories import RecentDirectories
        from Weidr.files.file_action import FileAction
        from Weidr.files.file_action_set import FileActionSets
        from Weidr.ui.image.media_details import MediaDetails
        from Weidr.ui.compare.classifier_management_window_qt import ClassifierManagementWindow
        from Weidr.ui.files.favorites_window_qt import FavoritesWindow
        from Weidr.ui.files.go_to_file_qt import GoToFile
        from Weidr.ui.files.target_directory_window_qt import TargetDirectoryWindow
        from Weidr.ui.app_window.window_manager import WindowManager
        from Weidr.image.frame_cache import FrameCache
        from Weidr.compare.embedding_seed import EmbeddingSeed

        base_dir = self._app.get_base_dir()
        if config.debug2:
            logger.debug(f"App info cache has_changes={app_info_cache.has_changes} and store will be attempted")

        if base_dir and base_dir != "":
            if not self._app.is_secondary():
                app_info_cache.set_meta("base_dir", base_dir)

            # A list opened in this window holds files from anywhere; its
            # current file isn't a cursor for the base directory.
            browsing_list = isinstance(getattr(self._fb, "file_list", None), FileList)
            if self._app.media_path and self._app.media_path != "" and not browsing_list:
                cursor_media_path = self._app.media_path
                if os.path.dirname(cursor_media_path) != base_dir:
                    resolved_media_path = FrameCache.get_media_path_for_cached(cursor_media_path)
                    if resolved_media_path:
                        cursor_media_path = resolved_media_path
                app_info_cache.set(base_dir, "file_cursor", os.path.basename(cursor_media_path))

            app_info_cache.set(base_dir, "recursive", self._fb.is_recursive())
            app_info_cache.set(base_dir, "sort_by", self._fb.get_sort_by().name)
            app_info_cache.set(base_dir, "sort", self._fb.sort.name)
            app_info_cache.set(
                base_dir, "compare_mode",
                self._app.compare_manager.get_primary_mode_name(),
            )

        if store_window_state:
            # open_windows_snapshot = [
            #     (w.window_id, w.is_secondary(), w.base_dir) for w in WindowManager.get_open_windows()
            # ]
            secondary_base_dirs = []
            open_lists = []
            for win in WindowManager.get_open_windows():
                file_list = getattr(win.file_browser, "file_list", None)
                has_list = isinstance(file_list, FileList)
                if has_list:
                    open_lists.append(dict(
                        list_state(file_list, win.file_browser.list_sort),
                        secondary=win.is_secondary(), base_dir=win.base_dir))
                # A list window without a directory is reopened from open_lists.
                if (win.is_secondary() and win.base_dir not in secondary_base_dirs
                        and not (has_list and win.base_dir is None)):
                    secondary_base_dirs.append(win.base_dir)
            app_info_cache.set_meta(OPEN_LISTS_KEY, open_lists)
            # logger.info(
            #     f"store_info_cache(store_window_state=True) on window id={self._app.window_id} "
            #     f"(is_secondary={self._app.is_secondary()}): registered windows={open_windows_snapshot} "
            #     f"-> computed secondary_base_dirs={secondary_base_dirs}"
            # )
            app_info_cache.set_meta("secondary_base_dirs", secondary_base_dirs)

            # Store main window display position and virtual screen info
            if not self._app.is_secondary():
                try:
                    app_info_cache.set_display_position(self._app)
                    app_info_cache.set_virtual_screen_info(self._app)
                except Exception as e:
                    logger.warning(
                        _("Failed to store display position or virtual screen info: {0}").format(e)
                    )

        from Weidr.files.auto_sort_confirmation import AutoSortConfirmation
        from Weidr.files.file_interceptor_rules_manager import FileInterceptorRulesManager

        RecentDirectories.store_recent_directories()
        MarkedFiles.store_target_dirs()
        FileAction.store_actions()
        FileInterceptorRulesManager.store_rules()
        AutoSortConfirmation.save()
        FileActionSets.store()
        MediaDetails.store_image_generation_mode()
        ClassifierManagementWindow.store_prevalidations()
        ClassifierManagementWindow.store_classifier_actions()
        FavoritesWindow.store_favorites()
        GoToFile.save_persisted_data()
        TargetDirectoryWindow.save_recent_directories()
        EmbeddingSeed.store_seeds()
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager

        ClassifierActionsManager.store_prevalidation_file_cache_to_disk()
        from Weidr.image.classifier_prediction_cache import classifier_prediction_cache

        classifier_prediction_cache.store()
        from Weidr.compare.pipeline_run_history import pipeline_run_history

        pipeline_run_history.store()
        from Weidr.files.file_metadata_cache import file_metadata_cache

        file_metadata_cache.store()
        if app_info_cache.has_changes:
            logger.info("Storing app info cache")
            app_info_cache.store()

    # ------------------------------------------------------------------
    # Display position
    # ------------------------------------------------------------------
    def apply_cached_display_position(self) -> bool:
        """
        Restore the window geometry from the cached display position.
        Returns True if a position was applied.
        """
        try:
            position_data = app_info_cache.get_display_position()
            if not position_data:
                return False
            if not position_data.is_valid():
                logger.warning(_("Invalid cached display position data"))
                return False
            virtual_info = app_info_cache.get_virtual_screen_info()
            if not position_data.is_visible_on_display(self._app, virtual_info):
                return False
            self._app.setGeometry(
                position_data.x,
                position_data.y,
                position_data.width,
                position_data.height,
            )
            return True
        except Exception as e:
            logger.warning(_("Failed to apply cached display position: {0}").format(e))
            return False

    # ------------------------------------------------------------------
    # Periodic cache store (replaces start_thread + async do_periodic_store_cache)
    # ------------------------------------------------------------------
    def start_periodic_store(self) -> None:
        """
        Start a periodic timer to store the cache at intervals.

        Replaces the async ``do_periodic_store_cache`` coroutine.
        """
        self._scheduler.start(
            self._app.store_cache_config.interval_seconds,
            self._on_periodic_store,
        )

    def stop_periodic_store(self) -> None:
        self._scheduler.stop()

    def _on_periodic_store(self) -> None:
        """Called by the scheduler; on the GUI thread under the Qt one."""
        try:
            self.store_info_cache(store_window_state=True)
        except Exception as e:
            logger.debug(f"Error in periodic store info cache: {e}")
