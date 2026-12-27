"""
AppWindow -- main application window orchestrator (PySide6).

Each AppWindow instance is scoped to a single working base directory
(``base_dir``); secondary windows are separate instances with their own
``base_dir``.  The class owns the top-level SmartMainWindow, builds the
widget layout, instantiates controller objects, assembles the AppActions
dict, and coordinates top-level lifecycle and cross-cutting state (mode,
directory changes, navigation).

UI layout is a horizontal splitter: ``SidebarPanel`` on the left (directory
and search controls) and a stacked media area on the right whose primary
pane is ``MediaFrame`` (full viewer).  The sidebar is a widget and may be
hidden at construction time.

Domain logic is delegated to controller modules:
    MediaNavigator, SearchController, FileMarksController,
    FileOpsController, WindowLauncher, KeyBindingManager, ContextMenuBuilder,
    NotificationController, WindowManager, CacheController.
"""

import os
import functools
import threading
import time
from collections import deque
from datetime import datetime
from typing import Deque, List, Optional, Set

from PySide6.QtCore import Qt, QTimer, Signal, Slot, QThread, QMetaObject
from PySide6.QtWidgets import QApplication, QHBoxLayout, QSplitter, QStackedWidget, QWidget, QVBoxLayout, QFrame

from Weidr.compare.compare_manager import CompareManager
from Weidr.files.file_browser import FileBrowser
from Weidr.files.marked_files import MarkedFiles
from lib.multi_display_qt import SmartMainWindow
from Weidr.ui.app_style import AppStyle
from Weidr.ui.custom_title_bar import FramelessWindowMixin, WindowResizeHandler
from Weidr.ui.app_window.cache_controller import CacheController
from Weidr.ui.app_window.context_menu_builder import ContextMenuBuilder
from Weidr.ui.app_window.file_marks_controller import FileMarksController
from Weidr.ui.app_window.file_ops_controller import FileOpsController
from Weidr.ui.app_window.key_binding_manager import KeyBindingManager
from Weidr.ui.app_window.masonry_browser import MasonryBrowser
from Weidr.ui.app_window.media_frame import MediaFrame
from Weidr.ui.app_window.media_navigator import MediaNavigator
from Weidr.ui.app_window.notification_controller import NotificationController
from Weidr.ui.app_window.qt_responsiveness import QtResponsiveness
from Weidr.ui.app_window.file_task import FileTask
from Weidr.ui.app_window.related_files_controller import RelatedFilesController
from Weidr.ui.app_window.rename_controller import RenameController
from Weidr.ui.app_window.search_controller import SearchController
from Weidr.ui.app_window.sidebar_panel import SidebarPanel
from Weidr.ui.app_window.window_launcher import WindowLauncher
from Weidr.ui.app_window.window_manager import WindowManager
from Weidr.utils.app_actions import AppActions
from Weidr.utils.config import config, FileCheckConfig, SlideshowConfig, StoreCacheConfig
from Weidr.utils.constants import Mode, Direction, ViewMode
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename
from Weidr.utils.repo_paths import resource_root
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils
logger = get_logger("app_window")


class _MainThreadBridge(QWidget):
    """Marshals arbitrary callables from worker threads to the main/GUI thread.

    Uses ``QMetaObject.invokeMethod`` with ``BlockingQueuedConnection`` so that
    the calling (worker) thread blocks until the callable finishes on the main
    thread.  When already on the main thread the callable runs directly.
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.hide()  # invisible helper widget
        self._lock = threading.Lock()
        self._func = None
        self._args = ()
        self._kwargs = {}
        self._result = None
        self._error = None

    @Slot()
    def _execute(self):
        try:
            self._result = self._func(*self._args, **self._kwargs)
        except Exception as e:
            self._error = e

    def invoke(self, func, *args, **kwargs):
        """Call *func* on the main thread, blocking until it returns."""
        app = QApplication.instance()
        if app is None or QThread.currentThread() == app.thread():
            return func(*args, **kwargs)
        with self._lock:
            self._func = func
            self._args = args
            self._kwargs = kwargs
            self._result = None
            self._error = None
            QMetaObject.invokeMethod(
                self, "_execute", Qt.ConnectionType.BlockingQueuedConnection,
            )
            if self._error:
                raise self._error
            return self._result

    def wrap(self, func):
        """Return a wrapper that always invokes *func* on the main thread."""
        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            return self.invoke(func, *args, **kwargs)
        return wrapper


class AppWindow(FramelessWindowMixin, SmartMainWindow):
    """
    Main application window.

    Scoped to a single ``base_dir`` (see module docstring for layout).
    Orchestrates controllers via composition and also holds window-level
    state: mode, view mode, search directory, slideshow config, media path,
    navigation direction, and fullscreen.

    Inherits FramelessWindowMixin for a custom draggable title bar, and
    SmartMainWindow for automatic geometry persistence.
    """

    # Signal for thread-safe title updates.
    # notification_manager fires threading.Timer callbacks that call
    # app_actions.title() from a background thread.  Using a Signal
    # ensures setWindowTitle always runs on the main / GUI thread.
    _sig_set_title = Signal(str)

    # Restore pre-flight file counts by directory path. Process-wide: measured
    # on the primary window, consumed by each secondary's deferred
    # set_base_dir. Popped on use so a later load of the same directory
    # measures it fresh instead of trusting a stale count.
    _preflight_file_counts: dict = {}

    def __init__(
        self,
        base_dir: Optional[str] = None,
        media_path: Optional[str] = None,
        sidebar_visible: bool = config.sidebar_visible,
        do_search: bool = False,
        window_id: int = 0,
        file_list: Optional[List[str]] = None,
        loaded_file_list=None,
        list_sort=None,
    ):
        super().__init__(restore_geometry=(window_id == 0))

        # Set up frameless window with custom title bar
        self.setup_frameless_window(
            title=_(" Weidr - Media Handler "), corner_radius=10
        )

        # Set icon in the custom title bar and connect context menu
        icon_path = os.path.join(resource_root(), "assets", "icon.png")
        if os.path.isfile(icon_path):
            title_bar = self.get_title_bar()
            if title_bar:
                title_bar.set_icon(icon_path)

        # Connect title bar right-click context menu
        title_bar = self.get_title_bar()
        if title_bar:
            title_bar.context_menu_requested.connect(self._show_title_bar_context_menu)

        # Thread-safe title update signal → slot
        self._sig_set_title.connect(self._on_set_title)

        self.window_id = window_id
        self.base_title = ""

        # ------------------------------------------------------------------
        # Core state
        # ------------------------------------------------------------------
        self.mode = Mode.BROWSE
        self.view_mode = ViewMode.FULL
        self.fullscreen = False
        self.delete_lock = False
        self.media_path: Optional[str] = None
        self.prev_media_path: Optional[str] = None
        self.search_dir: Optional[str] = None
        self.is_toggled_view_matches = True
        self.direction = Direction.FORWARD
        self.has_added_buttons_for_mode = {
            Mode.BROWSE: False,
            Mode.GROUP: False,
            Mode.SEARCH: False,
            Mode.DUPLICATES: False,
            Mode.GROUP_COMPLEMENT: False,
        }
        # Refresh guards:
        # - Prevent nested refresh execution.
        # - Briefly suppress timer-driven file-check refresh after a move refresh.
        self._is_refreshing = False
        self._suppress_file_check_refresh_until = 0.0
        self._incremental_status_timer: Optional[QTimer] = None
        self._base_dir_load_spinner_active = False
        # Directories this window already showed the recursive-prevalidation
        # warning for, so reloading one does not repeat it.
        self._recursive_prevalidation_warned_dirs: Set[str] = set()
        # True while set_base_dir syncs the recursive checkbox; base_dir still
        # names the previous directory at that point.
        self._syncing_recursive_check = False
        self._startup_media_path: Optional[str] = media_path
        # Show-new-media slideshow queue: files discovered by the periodic
        # file-check while the mode is active, shown one per tick.
        self._new_media_queue: Deque[str] = deque()
        self._new_media_queue_set: Set[str] = set()

        # ------------------------------------------------------------------
        # Backend (non-UI) objects -- shared across controllers
        # ------------------------------------------------------------------
        self.file_browser = FileBrowser(
            recursive=config.browse_recursive, sort_by=config.sort_by
        )
        # Secondary directories approved by _startup_load's pre-flight, handed
        # to _restore_secondary_windows. None means no pre-flight ran.
        self._pending_restore_dirs: Optional[list] = None
        # Without the Qt responsiveness adapter the compare wrappers do no UI
        # yielding, and long loops (e.g. random purge) would freeze the window.
        self.compare_manager = CompareManager(
            master=self, responsiveness=QtResponsiveness(),
            get_base_dir=self.get_prevalidation_base_dir,
        )
        self.file_check_config = FileCheckConfig(self.window_id)
        self.slideshow_config = SlideshowConfig(self.window_id)
        self.store_cache_config = StoreCacheConfig(self.window_id)

        # ------------------------------------------------------------------
        # Window title
        # ------------------------------------------------------------------
        self.setWindowTitle(_(" Weidr - Media Handler "))

        # ------------------------------------------------------------------
        # Central widget: frameless structure with custom title bar
        # ------------------------------------------------------------------
        grip_size = getattr(self, '_frameless_grip_size', 8)

        # Outer widget for translucent background (needed for rounded corners)
        outer_widget = QWidget()
        outer_widget.setObjectName("transparentOuter")
        outer_widget.setAttribute(Qt.WA_TranslucentBackground)
        self.setCentralWidget(outer_widget)
        outer_layout = QVBoxLayout(outer_widget)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        # Main container frame with rounded corners
        self._main_frame = QFrame()
        self._main_frame.setObjectName("mainFrame")
        outer_layout.addWidget(self._main_frame)

        root_layout = QVBoxLayout(self._main_frame)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)

        # Custom title bar at the top
        title_bar = self.get_title_bar()
        if title_bar:
            root_layout.addWidget(title_bar)

        # Content area below title bar
        content_widget = QWidget()
        content_widget.setObjectName("contentArea")
        content_layout = QHBoxLayout(content_widget)
        content_layout.setContentsMargins(0, 0, 0, 0)
        content_layout.setSpacing(0)
        root_layout.addWidget(content_widget)

        # Splitter inside content: sidebar | media frame
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setObjectName("contentSplitter")
        content_layout.addWidget(self.splitter)

        # Sidebar panel (left)
        self.sidebar_panel = SidebarPanel(parent=self, app_window=self)
        self.splitter.addWidget(self.sidebar_panel)

        # Right-side stack: full viewer (index 0) or masonry grid (index 1)
        self._media_stack = QStackedWidget()
        self._media_stack.setObjectName("mediaStack")
        self.splitter.addWidget(self._media_stack)

        self.media_frame = MediaFrame(parent=self)
        self._media_stack.addWidget(self.media_frame)   # index 0 — ViewMode.FULL
        self.media_frame.seek_requested.connect(self.seek_media_position)
        self.media_frame.play_pause_requested.connect(self.toggle_media_play_pause)
        self.media_frame.volume_requested.connect(self.set_media_volume)
        self.media_frame.mute_requested.connect(self.toggle_media_mute)
        self.media_frame.speed_requested.connect(self.set_media_playback_rate)

        self.masonry_browser = MasonryBrowser(parent=self)
        self.masonry_browser.tooltip_for = self._masonry_tooltip
        self._media_stack.addWidget(self.masonry_browser)  # index 1 — ViewMode.MASONRY
        self.masonry_browser.tile_activated.connect(self._on_masonry_tile_activated)

        # Give most space to the media area
        self.splitter.setStretchFactor(0, 1)  # sidebar
        self.splitter.setStretchFactor(1, 9)  # media stack

        if not sidebar_visible:
            self.sidebar_panel.setVisible(False)

        # Install resize handler for frameless edge resizing
        self._resize_handler = WindowResizeHandler(self, grip_size)

        # Apply combined stylesheet (base + frameless)
        self._apply_theme()

        # ------------------------------------------------------------------
        # Controllers
        # ------------------------------------------------------------------
        self.notification_ctrl = NotificationController(app_window=self)
        self.notification_ctrl.set_loading_spinner(
            self.sidebar_panel.loading_spinner
        )

        self.cache_ctrl = CacheController(
            app_window=self,
            file_browser=self.file_browser,
        )

        self.media_navigator = MediaNavigator(
            app_window=self,
            file_browser=self.file_browser,
            compare_manager=self.compare_manager,
            media_frame=self.media_frame,
        )

        self.search_ctrl = SearchController(
            app_window=self,
            file_browser=self.file_browser,
            compare_manager=self.compare_manager,
            sidebar_panel=self.sidebar_panel,
        )

        self.file_marks_ctrl = FileMarksController(
            app_window=self,
            file_browser=self.file_browser,
            compare_manager=self.compare_manager,
            media_navigator=self.media_navigator,
        )

        self.rename_ctrl = RenameController(self)
        self.related_files_ctrl = RelatedFilesController(self)

        self.file_ops_ctrl = FileOpsController(
            app_window=self,
            file_browser=self.file_browser,
            compare_manager=self.compare_manager,
            media_navigator=self.media_navigator,
        )

        self.window_launcher = WindowLauncher(
            app_window=self,
        )

        # ------------------------------------------------------------------
        # Thread-safety bridge (compare engine calls app_actions from a
        # worker thread; the bridge marshals those calls to the main thread)
        # ------------------------------------------------------------------
        self._thread_bridge = _MainThreadBridge(parent=self)

        # ------------------------------------------------------------------
        # Assemble AppActions dict
        # ------------------------------------------------------------------
        self.app_actions = self._build_app_actions()

        # CompareManager was created early (without app_actions) so
        # controllers could receive it.  Now wire in the real values.
        self.compare_manager.set_app_actions(self, self.app_actions)

        # ------------------------------------------------------------------
        # Key bindings & context menu (need app_actions / controllers ready)
        # ------------------------------------------------------------------
        self.key_binding_mgr = KeyBindingManager(app_window=self)
        self.context_menu_builder = ContextMenuBuilder(app_window=self)

        # ------------------------------------------------------------------
        # Register with WindowManager
        # ------------------------------------------------------------------
        if window_id == 0:
            WindowManager.set_primary(self)
        WindowManager.register(self)

        # ------------------------------------------------------------------
        # Notification manager callback
        # ------------------------------------------------------------------
        from Weidr.utils.notification_manager import notification_manager
        notification_manager.set_app_actions(self.app_actions, self.window_id)

        # ------------------------------------------------------------------
        # Load cache, apply initial base directory
        # ------------------------------------------------------------------
        if not self.is_secondary():
            initial_base_dir = self.cache_ctrl.load_info_cache()
            if base_dir:
                initial_base_dir = base_dir
            # Armed before set_base_dir so the one confirmation covers this
            # window's own directory too, not just the secondaries restored
            # later. Zero-timers fire in arm order, so this settles first.
            QTimer.singleShot(0, lambda bd=initial_base_dir: self._startup_load(bd))
        elif base_dir:
            QTimer.singleShot(0, lambda bd=base_dir: self.set_base_dir(bd))

        # Restore window geometry (SmartMainWindow feature)
        self.restore_window_geometry()
        QTimer.singleShot(0, self._apply_default_sidebar_width)

        # ------------------------------------------------------------------
        # Start periodic timers (replaces start_thread + async)
        # ------------------------------------------------------------------
        self.file_ops_ctrl.start_file_check_timer()
        if not self.is_secondary():
            self.cache_ctrl.start_periodic_store()
            # The secondary-window restore is armed by _startup_load, not here:
            # arming it now lets it fire while _startup_load is still blocked in
            # its confirmation dialog (a modal pumps the event loop), before the
            # decision it is supposed to consume exists.

        # Handle an initial explicit file list (browsing a user-defined list
        # of files instead of scanning a directory -- e.g. FileActionsWindow's
        # "Search in New Window" / "Open in New Window", whose corpus has no
        # single base_dir; see FileBrowser.enable_explicit_file_list()).
        # Scheduled like set_base_dir() above so it settles before the
        # media_path/do_search timer below, which may need to find media_path
        # within it.
        if file_list:
            def _activate_file_list(fl=file_list):
                self.file_browser.enable_explicit_file_list(fl)
                # Mirror set_base_dir()'s own "show the first file" fallback --
                # nothing else displays anything if there's no media_path to
                # navigate to below (e.g. "Open in New Window", a browse-only
                # companion to "Search in New Window" with no query media).
                if media_path is None:
                    self.set_mode(Mode.BROWSE)
                    self.media_navigator.show_next_media()
            QTimer.singleShot(0, _activate_file_list)

        # A list opened from the File List dialog into a new window: a
        # Weidr.files.file_list_source.FileList, with its ListSort.
        if loaded_file_list is not None:
            QTimer.singleShot(
                0, lambda fl=loaded_file_list, ls=list_sort: self.open_file_list(fl, ls))

        # Handle initial media_path / do_search
        if media_path is not None:
            if do_search:
                # Populate the search box with media_path directly rather than
                # relying on it already being set (nothing does that for a
                # brand-new window) -- Utils.get_valid_file resolves an
                # absolute, already-existing path regardless of base_dir, so
                # this works whether base_dir is real or None (file_list case).
                def _run_initial_search(mp=media_path, fl=file_list):
                    self.sidebar_panel.search_media_path_box.setText(mp)
                    self.search_ctrl.set_search(file_list=fl)
                QTimer.singleShot(200, _run_initial_search)
            else:
                QTimer.singleShot(200, lambda ip=media_path: self.media_navigator.go_to_file(search_text=ip))

        if self.is_secondary():
            QTimer.singleShot(300, lambda: self.cache_ctrl.store_info_cache())

        logger.info(f"AppWindow created (id={window_id})")

    def _startup_load(self, initial_base_dir: Optional[str]) -> None:
        """Confirm every large directory this session will open, then load ours.

        This window's own directory and the secondaries restored afterwards are
        one decision for the user, so they are pre-flighted together here
        rather than each prompting when it happens to load.
        """
        from Weidr.utils.app_info_cache import app_info_cache

        cached_dirs = list(app_info_cache.get_meta("secondary_base_dirs", default_val=[]))
        candidates = list(cached_dirs)
        if initial_base_dir and initial_base_dir not in candidates:
            candidates.insert(0, initial_base_dir)

        approved = set(self._confirm_large_directories_for_restore(candidates))
        self._pending_restore_dirs = [d for d in cached_dirs if d in approved]

        if initial_base_dir and initial_base_dir in approved:
            self.set_base_dir(initial_base_dir)
        elif initial_base_dir:
            logger.info(
                _("Skipping load of declined large directory: {0}").format(initial_base_dir)
            )

        # Armed only now that the decision exists. Arming it in __init__ let it
        # fire inside the confirmation dialog above, finding no decision and
        # raising a second dialog of its own.
        QTimer.singleShot(100, self._restore_secondary_windows)

    def _restore_secondary_windows(self) -> None:
        """Re-open the secondary windows _startup_load approved."""
        if self._pending_restore_dirs is None:
            # Only reachable if this ran without _startup_load, which arms it.
            # Deliberately does not pre-flight as a fallback: a confirmation
            # raised from here is the second dialog this design exists to
            # avoid, and it would list only the secondaries.
            logger.warning(_("Secondary restore ran with no pre-flight decision; skipping"))
            return
        cached_dirs = self._pending_restore_dirs
        self._pending_restore_dirs = None
        # Lists open at the last store come back with their windows: the main
        # window's here, a secondary's passed to the window restored for its
        # directory, and list windows without a directory reopened as new ones.
        from Weidr.files.file_list_settings import reopen_list, saved_open_lists
        saved_lists = saved_open_lists()
        main_state = next((s for s in saved_lists if not s.get("secondary")), None)
        if main_state is not None:
            reopened = reopen_list(main_state, config.file_types)
            if reopened is not None:
                self.open_file_list(*reopened)
        secondary_states = [s for s in saved_lists if s.get("secondary")]

        def _list_kwargs(state) -> dict:
            reopened = reopen_list(state, config.file_types) if state is not None else None
            if reopened is None:
                return {}
            return {"loaded_file_list": reopened[0], "list_sort": reopened[1]}

        # logger.info(f"Restoring {len(cached_dirs)} secondary window(s) from last session: {cached_dirs}")
        for _dir in cached_dirs:
            state = next((s for s in secondary_states if s.get("base_dir") == _dir), None)
            if state is not None:
                secondary_states.remove(state)
            WindowManager.add_secondary_window(_dir, **_list_kwargs(state))
        for state in secondary_states:
            if state.get("base_dir") is None:
                kwargs = _list_kwargs(state)
                if kwargs:
                    WindowManager.add_secondary_window(None, **kwargs)
        # Re-focus the primary after all secondaries have been opened
        QTimer.singleShot(50, self._refocus_primary)

    def _confirm_large_directories_for_restore(self, cached_dirs: list) -> list:
        """Settle every large-directory confirmation up front, in one dialog.
        Returns the directories to actually restore.

        Restoring N large directories otherwise raises N modal prompts from
        deferred set_base_dir calls. Each pumps the Qt event loop, letting
        timers armed by other windows (go_to_file, store_info_cache) fire
        inside a half-finished __init__.

        Deciding before any window exists makes that unreachable rather than
        rarer: confirmed directories go into the process-wide
        FileBrowser.have_confirmed_directories, so the per-window check
        short-circuits and never reaches its prompt.
        """
        from Weidr.files.file_browser import FileBrowser, count_matching_files, is_slow_file_count
        from Weidr.utils.app_info_cache import app_info_cache as base_cache

        if not cached_dirs:
            return cached_dirs

        large: list[tuple[str, int]] = []
        for directory in cached_dirs:
            if directory in FileBrowser.have_confirmed_directories:
                continue
            # Retry, not a plain isdir: at startup a cold external drive reports
            # as non-existent, dropping it from the pre-flight and leaving it to
            # raise the per-window modal this exists to prevent. Probing the
            # drive root here also wakes it, so set_base_dir's later retry
            # succeeds first try.
            if not Utils.isdir_with_retry(directory):
                continue
            recursive = base_cache.get(directory, "recursive", default_val=False)
            count = count_matching_files(directory, recursive=recursive)
            # Cached for every directory counted, not only the large ones: a
            # small one would otherwise be gathered again by
            # _check_large_directory_before_load purely to be re-measured.
            AppWindow._preflight_file_counts[directory] = count
            if is_slow_file_count(count, directory):
                large.append((directory, count))

        if not large:
            return cached_dirs

        labels = [
            _("{dir}  —  {count} files").format(dir=directory, count=count)
            for directory, count in large
        ]
        selected = self.notification_ctrl.alert(
            _("Large Directories Detected"),
            _("{n} directories from the last session have a large number of files, "
              "or a fair-sized number on external storage, and will be slow to load. "
              "Uncheck any you do not want to load now.").format(n=len(large)),
            kind="askokcancel",
            severity="high",
            items=[(label, True) for label in labels],
        )
        if selected is False:
            logger.info(_("Restoring large directories cancelled by the user: {0}").format(len(large)))
            confirmed: set = set()
        else:
            confirmed = {
                directory for (directory, _count), label in zip(large, labels)
                if label in selected
            }

        for directory in confirmed:
            if directory not in FileBrowser.have_confirmed_directories:
                FileBrowser.have_confirmed_directories.append(directory)

        declined = {directory for directory, _count in large} - confirmed
        if declined:
            logger.info(_("Large directories not restored: {0}").format(len(declined)))
        return [d for d in cached_dirs if d not in declined]

    def _refocus_primary(self) -> None:
        """Raise and focus the primary window."""
        self.raise_()
        self.activateWindow()

    # ------------------------------------------------------------------
    # AppActions assembly
    # ------------------------------------------------------------------
    def _build_app_actions(self) -> AppActions:
        """Wire the AppActions dict, mapping action names to controller methods.

        Actions that touch the Qt GUI are wrapped via :class:`_MainThreadBridge`
        so that the compare engine (which runs on a worker thread) can call them
        safely.  Pure-data / thread-safe getters are left unwrapped.
        """
        ts = self._thread_bridge.wrap  # shorthand

        actions = {
            # Window title -- thread-safe via Signal so that
            # notification_manager's Timer thread never touches Qt directly
            "title": self._sig_set_title.emit,
            # Window management (static)
            "new_window": ts(WindowManager.add_secondary_window),
            "get_window": WindowManager.get_window,
            "get_open_windows": WindowManager.get_open_windows,
            "refresh_all_compares": ts(WindowManager.refresh_all_compares),
            "find_window_with_compare": WindowManager.find_window_with_compare,
            # Notifications
            "toast": ts(self.notification_ctrl.toast),
            "title_notify": ts(self.notification_ctrl.title_notify),
            "_alert": ts(self.notification_ctrl.alert),
            "start_loading_spinner": self.notification_ctrl.start_loading_spinner,
            "stop_loading_spinner": self.notification_ctrl.stop_loading_spinner,
            "start_progress_bar": self.search_ctrl._sidebar.start_progress_bar,
            "stop_progress_bar": self.search_ctrl._sidebar.stop_progress_bar,
            # Navigation / display
            "refresh": ts(self.refresh),
            # A pipeline run over a file list: the list open here, and
            # dropping the files the run moved from it.
            "get_open_file_list": self.open_file_list_and_order,
            "get_open_list_path": self.open_list_path,
            "open_file_list": ts(self.open_file_list),
            "close_file_list": ts(self.close_file_list),
            "get_open_list_record": self.open_list_record,
            "follow_file_list_moves": ts(self.follow_file_list_moves),
            "refocus": ts(self.refocus),
            "set_mode": ts(self.set_mode),
            "is_fullscreen": lambda: self.fullscreen,
            "get_active_media_filepath": self.media_navigator.get_active_media_filepath,
            "create_media": ts(self.media_navigator.create_media),
            "show_next_media": ts(self.media_navigator.show_next_media),
            "show_prev_media": ts(self.media_navigator.show_prev_media),
            "restart_slideshow_timer_after_interaction": ts(
                self.media_navigator.restart_slideshow_timer_after_interaction
            ),
            "play_media": ts(self.play_media),
            "pause_media": ts(self.pause_media),
            "toggle_media_play_pause": ts(self.toggle_media_play_pause),
            "seek_media": ts(self.seek_media_position),
            "stop_media": ts(self.stop_media),
            "set_media_volume": ts(self.set_media_volume),
            "get_media_volume": self.get_media_volume,
            "toggle_media_mute": ts(self.toggle_media_mute),
            "set_media_mute": ts(self.set_media_mute),
            "is_media_muted": self.is_media_muted,
            # Window launchers
            "get_media_details": ts(self.window_launcher.open_media_details),
            "open_move_marks_window": ts(self.file_marks_ctrl.open_move_marks_window),
            "move_to_record_folder": ts(self.file_marks_ctrl.move_to_record_folder),
            "open_password_admin_window": ts(self.window_launcher.open_password_admin_window),
            "open_file_action_sets_window": ts(self.window_launcher.open_file_action_sets_window),
            # Search / compare
            "run_image_generation": ts(self.search_ctrl.run_image_generation),
            "set_marks_from_downstream_related_images": ts(self.file_marks_ctrl.set_marks_from_downstream_related_images),
            "run_compare": ts(self.search_ctrl.run_compare),
            "get_compare_mode": lambda: self.compare_manager.compare_mode,
            "set_compare_mode": ts(self.compare_manager.set_compare_mode),
            "set_prevalidations_running": ts(self.window_launcher.set_prevalidations_running),
            "apply_compare_settings": ts(self.window_launcher.apply_compare_settings),
            # File navigation
            "go_to_file": ts(self.media_navigator.go_to_file),
            "file_filter_hiding": ts(self.media_navigator.file_filter_hiding),
            "go_to_file_by_index": ts(self.media_navigator.go_to_file_by_index),
            "go_to_page": ts(self.media_navigator.go_to_page),
            "set_base_dir": ts(self.set_base_dir),
            "get_base_dir": self.get_base_dir,
            # File operations
            "delete": ts(self.file_ops_ctrl.handle_delete),
            "hide_current_media": ts(self.file_ops_ctrl.hide_current_media),
            "hide_media": ts(self.file_ops_ctrl.hide_media),
            "request_media_blur": ts(self.media_frame.request_blur),
            "copy_media_path": ts(self.file_ops_ctrl.copy_media_path),
            "release_media_canvas": ts(self.release_media_canvas),
            "is_compare_running": self.is_compare_running,
            "restore_compare_state_for_undone_move": ts(self.restore_compare_state_for_undone_move),
            "invalidate_removal_undo_snapshot": self.compare_manager.invalidate_removal_undo_snapshot,
            # Persistence
            "store_info_cache": self.cache_ctrl.store_info_cache,
            # Masonry grid
            "refresh_masonry": ts(self._refresh_masonry_if_active),
            # Internal (prefixed with _)
            "_set_toggled_view_matches": ts(self.media_navigator.set_toggled_view_matches),
            "_set_label_state": ts(self.notification_ctrl.set_label_state),
            "_add_buttons_for_mode": ts(self.sidebar_panel.add_buttons_for_mode),
        }
        return AppActions(actions=actions, master=self)

    # ------------------------------------------------------------------
    # Title bar / theme helpers
    # ------------------------------------------------------------------
    def setWindowTitle(self, title: str) -> None:
        """Override to keep the custom title bar text in sync."""
        super().setWindowTitle(title)
        title_bar = self.get_title_bar()
        if title_bar:
            title_bar.set_title(title)

    def _on_set_title(self, title: str) -> None:
        """Slot for :pyattr:`_sig_set_title` -- always runs on the GUI thread.

        Calls processEvents() so that the title-bar repaint happens
        immediately, even when the main thread is about to block on a
        long-running operation (e.g. TensorFlow model loading).

        WARNING: this method must never be called directly from a worker thread.
        Always route title updates via ``_sig_set_title.emit(...)`` so Qt can
        marshal execution to the main thread safely.
        """
        self.setWindowTitle(title)
        from PySide6.QtWidgets import QApplication
        QApplication.processEvents()

    def _apply_theme(self) -> None:
        """Apply the combined base + frameless stylesheet and title bar theme."""
        is_dark = AppStyle.IS_DEFAULT_THEME
        AppStyle.set_background_opacity(config.background_opacity)
        stylesheet = AppStyle.get_stylesheet() + AppStyle.get_frameless_stylesheet(is_dark)
        self.setStyleSheet(stylesheet)
        self.media_frame.set_background_color(
            AppStyle.MEDIA_BG if is_dark else AppStyle.LIGHT_MEDIA_BG
        )
        self.apply_frameless_theme(is_dark)

    def _apply_default_sidebar_width(self) -> None:
        """
        Apply a smaller default sidebar width.

        Uses DPI scaling and config.font_size as a fallback user scaling
        preference so translated labels still fit at larger UI scales.
        """
        if not self.sidebar_panel.isVisible():
            return

        total_width = self.splitter.width()
        if total_width <= 1:
            total_width = self.width()
        if total_width <= 1:
            return

        dpi_scale = max(1.0, float(self.logicalDpiX()) / 96.0)
        font_scale = max(1.0, float(getattr(config, "font_size", 8)) / 8.0)
        ui_scale = max(dpi_scale, font_scale)

        preferred_sidebar_width = int(round(280 * ui_scale))
        min_sidebar_width = int(round(180 * ui_scale))
        max_sidebar_width = int(total_width * 0.45)

        sidebar_width = max(
            min_sidebar_width,
            min(preferred_sidebar_width, max_sidebar_width),
        )
        media_width = max(1, total_width - sidebar_width)
        self.splitter.setSizes([sidebar_width, media_width])

    # ------------------------------------------------------------------
    # Title bar directory color
    # ------------------------------------------------------------------
    def _apply_directory_title_bar_color(self, directory: str) -> None:
        """Apply any stored custom title bar color for the given directory."""
        from Weidr.utils.app_info_cache import app_info_cache
        title_bar = self.get_title_bar()
        if not title_bar:
            return
        color = app_info_cache.get_directory_color(directory)
        if color:
            title_bar.set_custom_bg_color(color)
        else:
            title_bar.clear_custom_bg_color()

    def _show_title_bar_context_menu(self, global_pos) -> None:
        """Show a context menu specific to the title bar."""
        from PySide6.QtWidgets import QMenu
        menu = QMenu(self)

        menu.addAction(
            _("Set Title Bar Color..."),
            self._set_title_bar_color_for_directory,
        )

        # Only show the clear option if a custom color is currently set
        from Weidr.utils.app_info_cache import app_info_cache
        current_color = app_info_cache.get_directory_color(self.base_dir) if self.base_dir else None
        if current_color:
            menu.addAction(
                _("Clear Title Bar Color"),
                self._clear_title_bar_color_for_directory,
            )

        menu.exec(global_pos)

    def _set_title_bar_color_for_directory(self) -> None:
        """Open a color picker and set the title bar color for the current directory."""
        from PySide6.QtWidgets import QColorDialog
        from PySide6.QtGui import QColor
        from Weidr.utils.app_info_cache import app_info_cache

        if not self.base_dir:
            self.notification_ctrl.toast(_("No directory loaded."))
            return

        # Use the current custom color (or the theme background) as the initial color
        current_hex = app_info_cache.get_directory_color(self.base_dir)
        initial_color = QColor(current_hex) if current_hex else QColor(AppStyle.BG_COLOR)

        color = QColorDialog.getColor(initial_color, self, _("Choose Title Bar Color"))
        if color.isValid():
            color_hex = color.name()  # "#rrggbb"
            app_info_cache.set_directory_color(self.base_dir, color_hex)
            title_bar = self.get_title_bar()
            if title_bar:
                title_bar.set_custom_bg_color(color_hex)
            self.notification_ctrl.toast(
                _("Title bar color set for this directory.")
            )

    def _clear_title_bar_color_for_directory(self) -> None:
        """Clear the custom title bar color for the current directory."""
        from Weidr.utils.app_info_cache import app_info_cache

        if not self.base_dir:
            return

        app_info_cache.set_directory_color(self.base_dir, None)
        title_bar = self.get_title_bar()
        if title_bar:
            title_bar.clear_custom_bg_color()
        self.notification_ctrl.toast(
            _("Title bar color cleared for this directory.")
        )

    # ------------------------------------------------------------------
    # Properties / simple accessors
    # ------------------------------------------------------------------
    def is_secondary(self) -> bool:
        return self.window_id != 0

    @property
    def base_dir(self):
        d = self.file_browser.directory if self.file_browser else None
        # "." is the FileBrowser default before any directory is selected;
        # treat it as "no directory" so callers can do `if base_dir:` safely.
        return d if d and d != "." else None

    def get_base_dir(self) -> str:
        return self.base_dir

    def get_prevalidation_base_dir(self) -> Optional[str]:
        """The directory prevalidation scopes rules to. None while a list from
        the File List dialog is open: its files come from anywhere, so rules
        scoped to this window's directory (through a directory profile, or
        a MOVE target equal to it) must not act on them."""
        if self.file_browser.file_list is not None:
            return None
        return self.base_dir

    def get_search_dir(self) -> str:
        """Return the search directory, falling back to base_dir."""
        return self.get_base_dir() if self.search_dir is None else self.search_dir

    # ------------------------------------------------------------------
    # Top-level actions
    # ------------------------------------------------------------------
    def set_base_dir(self, base_dir_from_dir_window: Optional[str] = None) -> None:
        """
        Set the base directory and reload files.

        If *base_dir_from_dir_window* is provided it is used directly; otherwise
        the sidebar entry is read, and if it is empty the recent-directory window
        is opened.
        """
        from Weidr.files.recent_directories import RecentDirectories
        from Weidr.utils.app_info_cache import app_info_cache as base_cache
        from Weidr.utils.constants import CompareMode

        self.cache_ctrl.store_info_cache()

        dir_from_sidebar_entry = False
        if base_dir_from_dir_window is not None:
            new_dir = base_dir_from_dir_window
        else:
            entry_text = self.sidebar_panel.set_base_dir_box.text().strip()
            if not entry_text or entry_text == _("Enter base directory...") or entry_text == self.base_dir:
                if len(RecentDirectories.directories) == 0:
                    from lib.fast_directory_picker_qt import get_existing_directory

                    chosen = get_existing_directory(
                        self, _("Set media comparison directory"), self.get_base_dir()
                    )
                    if not chosen:
                        return
                    new_dir = chosen
                    RecentDirectories.directories.append(new_dir)
                else:
                    self.window_launcher.open_recent_directory_window()
                    return
            else:
                new_dir = entry_text
                dir_from_sidebar_entry = True

        if not new_dir or not Utils.isdir_with_retry(new_dir):
            # isdir_with_retry (not a plain os.path.isdir) matters here: this runs
            # for every new/restored secondary window immediately after construction
            # (via the base_dir_from_dir_window path), and a sleeping external or
            # slow-to-mount network drive can report as invalid before it's had
            # time to wake -- a plain single-shot check would silently abandon
            # the window right here with no retry and no visible warning below
            # (dir_from_sidebar_entry is False on that path).
            if dir_from_sidebar_entry:
                self.app_actions.warn(
                    _("Path is not an existing directory:\n{0}").format(new_dir),
                    time_in_seconds=12,
                )
            return

        # Check for large directory before loading
        if self._check_large_directory_before_load(new_dir):
            return  # user cancelled

        # From here: no more early returns. Hide masonry (if active) and start the
        # spinner together — both are suppressed during dialogs and cancelled paths.
        if self.view_mode == ViewMode.MASONRY:
            self._media_stack.setCurrentIndex(0)
        self._start_base_dir_load_spinner()
        try:
            # Restore per-directory settings from cache (read before compare/directory work)
            recursive = base_cache.get(new_dir, "recursive", default_val=False)
            sort_by_text = base_cache.get(new_dir, "sort_by", default_val=None)
            sort_text = base_cache.get(new_dir, "sort", default_val=None)
            compare_mode_text = base_cache.get(new_dir, "compare_mode", default_val=None)
            prevalidations_running = base_cache.get(
                new_dir, "prevalidations_running", default_val=config.enable_prevalidations
            )
            self.compare_manager.set_prevalidations_running(prevalidations_running)

            # Clear stale compare if the directory changed
            if self.compare_manager.has_compare() and new_dir != self.compare_manager.compare().base_dir:
                self.compare_manager.clear_compare()
                self.notification_ctrl.set_label_state(group_number=None, size=0)
                self.sidebar_panel.remove_all_mode_buttons()

            if recursive != self.file_browser.recursive:
                self.file_browser.set_recursive(recursive)
                self._syncing_recursive_check = True
                try:
                    self.sidebar_panel.recursive_check.setChecked(recursive)
                finally:
                    self._syncing_recursive_check = False

            if sort_by_text:
                try:
                    from Weidr.files.file_browser import SortBy
                    sb = SortBy.get(sort_by_text)
                    self.file_browser.sort_by = sb
                    self.sidebar_panel.set_sort_by_value(sb.get_text())
                    self.sidebar_panel.sort_direction_choice.setEnabled(sb != SortBy.RANDOMIZE)
                except Exception as e:
                    logger.error(_("Error setting stored sort by: {0}").format(e))

            if sort_text:
                try:
                    from Weidr.utils.constants import Sort
                    sort = Sort.get(sort_text)
                    if sort == Sort.RANDOM:
                        # Set along with SortBy.RANDOMIZE; not a choice in the direction combo.
                        sort = Sort.ASC
                    self.file_browser.sort = sort
                    self.sidebar_panel.set_sort_value(sort.get_text())
                except Exception as e:
                    logger.error(_("Error setting stored sort direction: {0}").format(e))

            # Apply directory to file browser
            self.sidebar_panel.update_base_dir_display(new_dir)
            previous_file = base_cache.get(new_dir, "file_cursor") or base_cache.get(new_dir, "image_cursor")
            previous_file_path = (
                Utils.get_valid_file(new_dir, previous_file)
                if previous_file and previous_file != ""
                else None
            )
            preferred_initial_file = None
            if (
                self._startup_media_path
                and isinstance(self._startup_media_path, str)
                and os.path.isfile(self._startup_media_path)
                and os.path.dirname(self._startup_media_path) == new_dir
            ):
                preferred_initial_file = self._startup_media_path
            elif previous_file_path and os.path.isfile(previous_file_path):
                # Seed incremental loading with the cached media when available.
                preferred_initial_file = previous_file_path

            self.file_browser.set_directory_with_preferred_file(
                new_dir, preferred_file=preferred_initial_file
            )
            # Setting the directory leaves a File List dialog list; drop its sorts.
            self.sidebar_panel.sync_list_sort_choices()
            self._start_incremental_status_updates()
        except Exception:
            self._stop_base_dir_load_spinner_if_active()
            raise
        finally:
            if not self.file_browser.is_incremental_loading:
                self._stop_base_dir_load_spinner_if_active()

        if compare_mode_text:
            try:
                mode_to_set = CompareMode.get(compare_mode_text) if isinstance(compare_mode_text, str) else compare_mode_text
                if mode_to_set != self.compare_manager.compare_mode:
                    self.compare_manager.set_compare_mode(mode_to_set)
            except Exception as e:
                logger.error(_("Error setting stored compare mode: {0}").format(e))

        if self.compare_manager.compare_mode is None:
            self.compare_manager.set_compare_mode(CompareMode.CLIP_EMBEDDING)

        # Navigate to the previously-viewed file, or show the first
        if not self.compare_manager.has_compare():
            self.set_mode(Mode.BROWSE)
            if self.file_browser.is_incremental_loading:
                progress_text = self.file_browser.get_incremental_progress_text()
                if progress_text:
                    self.notification_ctrl.set_label_state(text=progress_text)
            else:
                if previous_file and previous_file != "":
                    if not self.media_navigator.go_to_file(search_text=previous_file, retry_with_delay=1):
                        self.media_navigator.show_next_media()
                else:
                    self.media_navigator.show_next_media()
                self.notification_ctrl.set_label_state()
                self._refresh_masonry_if_active()
            self._sync_media_empty_directory_message()

        self.setWindowTitle(self.get_title_from_base_dir(overwrite=True))
        self._apply_directory_title_bar_color(new_dir)
        RecentDirectories.set_recent_directory(new_dir)
        self.warn_if_prevalidations_hide_subdirectory_media()

        # Return focus to the main canvas so global shortcuts work without Escape
        # after navigating via the base-directory entry field.
        if QApplication.focusWidget() is self.sidebar_panel.set_base_dir_box:
            self.refocus()

    def open_file_list(self, file_list, list_sort=None) -> None:
        """Browse a FileList from the File List dialog, from its first file.
        The window keeps its base directory for everything but browsing."""
        from Weidr.files.file_list_source import ListSort

        self.file_browser.enable_file_list(
            file_list, list_sort if list_sort is not None else ListSort())
        self._sync_browsing_target_display()
        self._show_browser_files()

    def open_file_list_and_order(self) -> tuple:
        """(the FileList open in this window, its files in browsing order),
        or (None, []) when no list is open."""
        file_list = self.file_browser.file_list
        if file_list is None:
            return None, []
        return file_list, list(self.file_browser.get_files())

    def open_list_path(self) -> Optional[str]:
        """Path of the FileList open in this window, or None."""
        file_list = self.file_browser.file_list
        return file_list.list_path if file_list is not None else None

    def open_list_record(self, path: str) -> Optional[dict]:
        """The row of *path* in the FileList open in this window, or None.
        Reads only dicts, so it is safe from the prevalidation worker."""
        file_list = self.file_browser.file_list
        return file_list.record_for(path) if file_list is not None else None

    def follow_file_list_moves(self, list_path: str, moves) -> None:
        """After a pipeline run over the list open here, drop the files the
        run moved from the browsed list (the list file records them when the
        pipeline records moves)."""
        from Weidr.utils.path_utils import canonical_path

        file_list = self.file_browser.file_list
        if (file_list is None or not moves
                or canonical_path(file_list.list_path) != canonical_path(list_path)):
            return
        self.refresh(removed_files=[old for old, _new in moves])

    def close_file_list(self) -> None:
        """Leave a list opened by open_file_list(), back at the file that
        was current before it opened."""
        if self.file_browser.file_list is None:
            return
        self.file_browser.disable_file_list()
        self._sync_browsing_target_display()
        self._show_browser_files(self.file_browser.current_file())

    def _sync_browsing_target_display(self) -> None:
        """Title and base directory entry name the open list, or the base
        directory when no list is open."""
        self.setWindowTitle(self.get_title_from_base_dir(overwrite=True))
        file_list = self.file_browser.file_list
        if file_list is not None:
            self.sidebar_panel.show_list_in_base_dir_display(
                os.path.basename(file_list.list_path))
        else:
            self.sidebar_panel.update_base_dir_display(self.base_dir or "")

    def _masonry_tooltip(self, path: str) -> str:
        """A thumbnail's tooltip: its path, with its row while a File List
        dialog list is open."""
        from Weidr.files.file_list_source import record_tooltip

        file_list = self.file_browser.file_list
        return path if file_list is None else record_tooltip(file_list, path)

    def _show_browser_files(self, current_file: Optional[str] = None) -> None:
        self.sidebar_panel.sync_list_sort_choices()
        self.set_mode(Mode.BROWSE)
        # Only a file in this window's files: go_to_file otherwise searches
        # other windows and can open the file in a temporary canvas.
        in_files = current_file is not None and current_file in self.file_browser.get_files()
        if not (in_files and self.media_navigator.go_to_file(search_text=current_file)):
            self.media_navigator.show_next_media()
        self.notification_ctrl.set_label_state()
        self._refresh_masonry_if_active()
        self._sync_media_empty_directory_message()

    def warn_if_prevalidations_hide_subdirectory_media(self) -> None:
        """Warn once per directory when recursive browsing is on, the directory
        has subdirectories, and an active MOVE/COPY prevalidation applies here.

        Prevalidations skip every matching file, including files a MOVE/COPY
        rule already placed in a subdirectory, so those stay hidden in every
        mode until prevalidations are turned off for this directory.
        """
        if self._syncing_recursive_check:
            return
        base_dir = self.get_base_dir()
        if (not base_dir
                or base_dir in self._recursive_prevalidation_warned_dirs
                or not self.file_browser.recursive
                or not self.compare_manager.prevalidations_running):
            return
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
        if not ClassifierActionsManager.has_move_prevalidation_for_base_dir(base_dir):
            return
        try:
            with os.scandir(base_dir) as entries:
                has_subdirs = any(e.is_dir(follow_symlinks=False) for e in entries)
        except OSError:
            return
        if not has_subdirs:
            return
        self._recursive_prevalidation_warned_dirs.add(base_dir)
        self.app_actions.warn(
            _("Prevalidations with a move/copy rule are active while browsing recursively. "
              "Matching media in subdirectories, including media a rule already moved there, "
              "will be skipped. Turn off prevalidations to view it."),
            time_in_seconds=12,
        )

    def apply_recursive_toggle(self, is_recursive: bool) -> None:
        """Apply a user toggle of the recursive checkbox to the current directory.

        The rescan can run as an incremental load, which returns with an empty
        list and fills it from a background thread; the status tick then shows
        the first file once one arrives.
        """
        self.file_browser.set_recursive(is_recursive)
        self.warn_if_prevalidations_hide_subdirectory_media()
        if self.mode != Mode.BROWSE:
            return
        if self.file_browser.is_incremental_loading:
            self.media_navigator.clear_media()
            self._start_incremental_status_updates()
            return
        if not self.file_browser.has_files():
            self.media_navigator.clear_media()
            recursive_str = "" if is_recursive else _(" (try setting recursive to True)")
            self.notification_ctrl.toast(
                _("No files found for current browsing settings.") + recursive_str
            )
        elif self.media_path:
            self.media_navigator.show_next_media()
        self.notification_ctrl.set_label_state()
        self._sync_media_empty_directory_message()

    def _start_base_dir_load_spinner(self) -> None:
        """Show the sidebar loading spinner for base-directory scan/load."""
        self._base_dir_load_spinner_active = True
        self.notification_ctrl.start_loading_spinner(force=True)

    def _stop_base_dir_load_spinner_if_active(self) -> None:
        """Hide the base-dir load spinner if this window started it."""
        if self._base_dir_load_spinner_active:
            self._base_dir_load_spinner_active = False
            self.notification_ctrl.stop_loading_spinner()

    def _start_incremental_status_updates(self) -> None:
        if not self.file_browser.is_incremental_loading:
            return
        if self._incremental_status_timer is not None:
            self._incremental_status_timer.stop()
        self._incremental_status_timer = QTimer(self)
        self._incremental_status_timer.timeout.connect(self._on_incremental_status_tick)
        self._incremental_status_timer.start(1000)
        self._on_incremental_status_tick()

    def _on_incremental_status_tick(self) -> None:
        if not self.file_browser.is_incremental_loading:
            if self._incremental_status_timer is not None:
                self._incremental_status_timer.stop()
                self._incremental_status_timer = None
            self._stop_base_dir_load_spinner_if_active()
            self.notification_ctrl.set_status_title(None)
            self.notification_ctrl.set_label_state()
            if self.mode == Mode.BROWSE and self.media_path is None and self.file_browser.has_files():
                self.media_navigator.show_next_media()
            self._sync_media_empty_directory_message()
            self._refresh_masonry_if_active()
            return
        if self.mode == Mode.BROWSE and self.media_path is None and self.file_browser.has_files():
            # Show the first available item as soon as batches arrive.
            self.media_navigator.show_next_media()
        progress_text = self.file_browser.get_incremental_progress_text()
        if progress_text:
            self.notification_ctrl.set_label_state(text=progress_text)
            if not self.sidebar_panel.isVisible():
                self.notification_ctrl.set_status_title(progress_text)

    def get_title_from_base_dir(self, overwrite: bool = False) -> str:
        """Generate the window title from the current base directory."""
        if overwrite:
            file_list = self.file_browser.file_list
            if file_list is not None:
                location = _("List: {0}").format(os.path.basename(file_list.list_path))
            else:
                location = Utils.get_relative_dirpath(self.base_dir, levels=2)
            self.base_title = _(" Weidr - Media Handler ") + "- " + location
        title = self.base_title
        if self.is_prevalidations_suppressed():
            title += _(" [PV DISABLED]")
        return title

    def _check_large_directory_before_load(self, base_dir: str, threshold: int = 5000) -> bool:
        """
        Check if a directory has many files before loading.
        Returns True if the user cancels, False to proceed.
        """
        if self.file_browser.has_confirmed_dir() and self.file_browser.directory == base_dir:
            return False

        if base_dir in FileBrowser.have_confirmed_directories:
            # Already settled -- by the bulk pre-flight, or by a previous load.
            # Returning here is also what keeps this method's modal unreachable
            # during the restore loop; see _confirm_large_directories_for_restore.
            return False

        preflight_count = AppWindow._preflight_file_counts.pop(base_dir, None)
        if preflight_count is not None:
            # Measured moments ago by the pre-flight. Re-gathering here would be
            # the second of three scans of the same directory (pre-flight, this
            # check, then the real load) for no new information.
            from Weidr.files.file_browser import is_slow_file_count
            if not is_slow_file_count(preflight_count, base_dir, threshold=threshold):
                return False

        # Snapshot all mutable state that _gather_files touches
        original_directory = self.file_browser.directory
        original_files = self.file_browser._files.copy()
        original_filepaths = self.file_browser.filepaths.copy()

        is_slow = False
        try:
            self.file_browser.directory = base_dir
            # Must match drive to *base_dir*: is_slow_total_files() uses a 5× factor for
            # "external" paths; leaving the flag from a previous directory mis-classifies
            # e.g. C:\ after browsing D:\ and triggers the large-dir prompt far below threshold.
            self.file_browser._update_drive_characteristics()
            if self.file_browser.has_confirmed_dir():
                return False
            self.file_browser._gather_files()
            is_slow = self.file_browser.is_slow_total_files(threshold=threshold)
        finally:
            # Restore ALL mutated state BEFORE the modal dialog runs.
            # The alert() below pumps the Qt event loop, which can fire the
            # periodic store_info_cache() timer.  If file_browser.directory
            # still pointed at base_dir at that moment, the timer would write
            # the current (old) sort into base_dir's cache entry, corrupting
            # the sort that is about to be read back in set_base_dir().
            self.file_browser.directory = original_directory
            self.file_browser._files = original_files
            self.file_browser.filepaths = original_filepaths
            self.file_browser._update_drive_characteristics()

        if not is_slow:
            return False

        ok = self.notification_ctrl.alert(
            _("Large Directory Detected: {0}").format(base_dir),
            _("A directory with a large number of files or a directory with a fair-sized number "
              "of files on external storage was detected, which may result in a slow load time. "
              "Please confirm you want to load the full directory."),
            kind="askokcancel",
        )
        if not ok:
            logger.info(f"User canceled loading large directory: {base_dir}")
            return True
        # file_browser.directory is original_directory here (restored above), so
        # set_dir_confirmed() would mark the wrong dir; append base_dir directly.
        if base_dir not in self.file_browser.have_confirmed_directories:
            self.file_browser.have_confirmed_directories.append(base_dir)
        return False

    def set_mode(self, mode: Mode, do_update: bool = True) -> None:
        """Change the current application mode."""
        self.mode = mode
        self.sidebar_panel.set_mode_label(mode.get_text())
        if mode != Mode.SEARCH:
            self.sidebar_panel.remove_search_mode_buttons()
        if mode not in (Mode.GROUP, Mode.DUPLICATES):
            self.sidebar_panel.remove_group_mode_buttons()
        if mode != Mode.GROUP_COMPLEMENT:
            self.sidebar_panel.remove_complement_mode_buttons()

    def restore_compare_state_for_undone_move(self) -> None:
        """Reverse the compare-result change of a move-out whose move was undone.

        Called after move endpoints in MarkedFiles (Ctrl+Z undo_move_marks, and
        moves that may return files, e.g. the file actions window's undo). When
        every file of the pending removal-undo snapshot exists again, the
        compare manager restores group state and checkpoint; this then returns
        the UI to the compare view that was active before the move-out.
        """
        snapshot = self.compare_manager.maybe_restore_removal_undo_snapshot()
        if snapshot is None:
            return
        self.notification_ctrl.toast(
            _("Restored compare result state for {0} file(s) moved back").format(
                len(snapshot.removed_files)
            )
        )
        if snapshot.app_mode == Mode.BROWSE:
            return
        if self.mode == Mode.BROWSE:
            # The removal had emptied the last group and dropped the app back
            # to browse mode; return to the compare view the user was in.
            self.set_mode(snapshot.app_mode)
        if snapshot.app_mode == Mode.GROUP_COMPLEMENT:
            # files_matched/match_index were already restored verbatim by
            # maybe_restore_removal_undo_snapshot() -- unlike GROUP/DUPLICATES,
            # there is no group to rebuild from (file_groups holds the real,
            # untouched groups, not the complement), so just redisplay it.
            self.media_navigator.create_media(self.compare_manager.current_match())
            return
        self.compare_manager.set_current_group(start_match_index=snapshot.match_index)

    def _sync_media_empty_directory_message(self) -> None:
        """
        Show an empty-directory message only when BROWSE has zero displayable files.
        """
        if self.mode != Mode.BROWSE:
            self.media_frame.hide_empty_directory_message()
            return
        if self.file_browser.count() == 0:
            self.media_frame.show_empty_directory_message()
        else:
            self.media_frame.hide_empty_directory_message()

    def return_to_browsing_mode(self, event=None, suppress_toast: bool = False) -> None:
        """Return to browsing mode, clearing compare state."""
        self.set_mode(Mode.BROWSE)
        self.file_browser.refresh()
        self.notification_ctrl.set_label_state()
        if self.media_path is not None:
            if not self.media_navigator.go_to_file(search_text=self.media_path, retry_with_delay=1):
                self.media_navigator.home()
        self._sync_media_empty_directory_message()
        self.cache_ctrl.store_info_cache()
        if not suppress_toast:
            self.notification_ctrl.toast(_("Browsing mode set."))

    def check_many_files(
        self,
        window: "AppWindow",
        action: Optional[str] = None,
        threshold: int = 2000,
    ) -> bool:
        """
        Check if a window has too many files and prompt the user.

        *action* is a translated phrase completing "it may take a while to ...".

        Returns True if user cancels, False if user wants to proceed.
        """
        if action is None:
            action = _("do this action")
        if not window.file_browser.has_confirmed_dir() and window.file_browser.is_slow_total_files(threshold=threshold):
            ok = self.notification_ctrl.alert(
                _("Many Files"),
                _("There are a lot of files in {0} and it may take a while to {1}.\n\n"
                  "Would you like to proceed?").format(window.base_dir, action),
                kind="askokcancel",
            )
            if not ok:
                return True
            window.file_browser.set_dir_confirmed()
        return False

    def refresh(
        self,
        show_new_media: bool = False,
        refresh_cursor: bool = False,
        file_check: bool = True,
        removed_files: Optional[list] = None,
        from_file_check: bool = False,
        force: bool = False,
    ) -> None:
        """
        Refresh the file list and update the display.

        When *force* is True, run a full rescan even while incremental directory
        loading is in progress (used after bulk operations such as directory-wide
        prevalidations).
        """
        if removed_files is None:
            removed_files = []

        if self.file_browser.is_incremental_loading and not force:
            progress_text = self.file_browser.get_incremental_progress_text()
            if progress_text:
                self.notification_ctrl.set_label_state(text=progress_text)
            # TODO: During incremental load we should explicitly disallow a
            # subset of mutating actions instead of only returning early here.
            return

        now = time.monotonic()
        if from_file_check and now < self._suppress_file_check_refresh_until:
            if config.debug:
                logger.debug("Skipped file-check refresh during post-move settle window")
            return
        if self._is_refreshing:
            if config.debug:
                logger.debug("Skipped re-entrant refresh call")
            return

        self._is_refreshing = True
        active_media_in_removed = (
            self.media_navigator.get_active_media_filepath() in removed_files
        )
        try:
            prev_files = set(self.file_browser.get_files()) if show_new_media else None

            self.file_browser.refresh(
                refresh_cursor=refresh_cursor,
                file_check=file_check,
                removed_files=removed_files,
                direction=self.direction,
            )

            if prev_files is not None:
                current_files = self.file_browser.get_files()
                # Iterate current_files (not a set difference) so the queue
                # preserves the browser's sort order.
                new_files = [f for f in current_files if f not in prev_files]
                self._new_media_queue.extend(
                    f for f in new_files if f not in self._new_media_queue_set
                )
                self._new_media_queue_set.update(new_files)

            if len(removed_files) > 0:
                # Give the just-moved state time to settle before the next periodic file-check refresh.
                self._suppress_file_check_refresh_until = time.monotonic() + 1.0
                if self.mode == Mode.BROWSE:
                    self.notification_ctrl.set_label_state()
                else:
                    self.file_ops_ctrl.handle_remove_files_from_groups(removed_files)
                if self.compare_manager.has_compare():
                    self.compare_manager.compare().remove_from_groups(removed_files)

            if self.file_browser.has_files():
                if self.mode != Mode.BROWSE:
                    self._sync_media_empty_directory_message()
                    return
                has_new_media = False
                if show_new_media and self._new_media_queue:
                    has_new_media = self._show_next_queued_media()
                if active_media_in_removed:
                    self.media_navigator.last_chosen_direction_func()
                elif len(removed_files) > 0:
                    # A mark/move (or similar) operation touched files other than
                    # the one on screen. The displayed media isn't changing, but
                    # give the slideshow interval a fresh countdown so the time
                    # spent on that operation doesn't count against it (see
                    # MediaNavigator.restart_slideshow_timer_after_interaction).
                    self.media_navigator.restart_slideshow_timer_after_interaction()
                if not has_new_media:
                    self.notification_ctrl.set_label_state()
                if show_new_media and has_new_media:
                    # Brief delete-lock to prevent misdeletion after automatic media change
                    self.delete_lock = True
                    QTimer.singleShot(1000, lambda: setattr(self, 'delete_lock', False))
            else:
                self.media_navigator.clear_media()
                self.notification_ctrl.set_label_state()
                self.notification_ctrl.alert(
                    _("Warning"), _("No files found in directory after refresh."), kind="warning"
                )
            self._sync_media_empty_directory_message()

            if config.debug:
                logger.debug("Refreshed files")
        finally:
            self._is_refreshing = False

    def _show_next_queued_media(self) -> bool:
        """Pop and display the next file from the show-new-media queue.

        Each candidate goes through skip_media, the same prevalidation/hidden
        check as ordinary navigation; vetoed or missing files are dropped and
        the next queued file is tried.
        """
        while self._new_media_queue:
            next_file = self._new_media_queue.popleft()
            self._new_media_queue_set.discard(next_file)
            if not os.path.isfile(next_file):
                continue
            if self.compare_manager.skip_media(next_file):
                continue
            self.file_browser.go_to_file(next_file)
            self.media_navigator.create_media(next_file)
            self._update_queue_notification()
            return True
        return False

    def _update_queue_notification(self) -> None:
        remaining = len(self._new_media_queue)
        if remaining > 0:
            self.notification_ctrl.set_label_state(
                text=_("NEW_MEDIA_QUEUED").format(remaining)
            )
        else:
            self.notification_ctrl.set_label_state()

    def follow_rename(self, rename: PathRename) -> None:
        """Bring the display up to date with a file the app renamed. The file
        browser and compare manager have followed the rename already."""
        self._new_media_queue = deque(rename.apply(f) for f in self._new_media_queue)
        self._new_media_queue_set = {rename.apply(f) for f in self._new_media_queue_set}
        self.search_ctrl.follow_rename(rename)
        self.media_navigator.follow_rename(rename)
        if self.mode == Mode.BROWSE and self.file_browser.has_files():
            self.notification_ctrl.set_label_state()
        self._refresh_masonry_if_active()

    def clear_new_media_queue(self) -> None:
        """Discard the show-new-media queue (called when the mode is toggled off)."""
        self._new_media_queue.clear()
        self._new_media_queue_set.clear()

    def refocus(self, event=None) -> None:
        """Return keyboard focus to the main window."""
        self.activateWindow()
        self.media_frame.setFocus()

    def play_media(self, event=None) -> None:
        """Resume/start VLC playback in the media frame."""
        self.media_frame.video_play()

    def pause_media(self, event=None) -> None:
        """Pause VLC playback in the media frame."""
        self.media_frame.video_pause()

    def toggle_media_play_pause(self, event=None) -> None:
        """Toggle VLC playback state in the media frame."""
        self.media_frame.video_toggle_pause()

    def stop_media(self, event=None) -> None:
        """Stop VLC playback in the media frame."""
        self.media_frame.video_stop()

    def seek_media_position(self, position_ms: int, pause_after: bool = False) -> None:
        """Seek VLC playback to an absolute millisecond position."""
        self.media_frame.video_seek_ms(position_ms, pause_after=pause_after)

    def set_media_volume(self, volume: int) -> None:
        """Set VLC volume level (0-100)."""
        self.media_frame.set_volume(volume)

    def get_media_volume(self) -> int:
        """Return current VLC volume level (0-100)."""
        return self.media_frame.get_volume()

    def toggle_media_mute(self, event=None) -> None:
        """Toggle VLC mute state."""
        self.media_frame.toggle_mute()

    def set_media_playback_rate(self, rate: float) -> None:
        """Set VLC playback speed (1.0 = normal speed)."""
        self.media_frame.set_playback_rate(rate)

    def get_media_playback_rate(self) -> float:
        """Return the current VLC playback speed."""
        return self.media_frame.get_playback_rate()

    def set_media_mute(self, muted: bool) -> None:
        """Set VLC mute state explicitly."""
        self.media_frame.set_mute(muted)

    def is_media_muted(self) -> bool:
        """Return whether VLC audio is muted."""
        return self.media_frame.is_muted()

    def _get_screenshot_directory(self, active_path: Optional[str] = None) -> str:
        configured = config.screenshot_directory
        if configured and str(configured).strip():
            out_dir = str(configured).strip().replace("{HOME}", os.path.expanduser("~"))
        elif config.save_screenshot_to_same_dir and active_path:
            out_dir = os.path.dirname(active_path) or os.path.join(
                os.path.expanduser("~"), "Pictures", "Screenshots"
            )
        else:
            out_dir = os.path.join(os.path.expanduser("~"), "Pictures", "Screenshots")
        return os.path.normpath(out_dir)

    def is_compare_running(self) -> bool:
        """Return True while a compare worker is active in the background."""
        return self.search_ctrl.is_compare_running()

    def is_prevalidations_suppressed(self) -> bool:
        """Return True when prevalidation rules exist but are disabled for this window.

        This is a quick heuristic for surfacing a warning — the rules may not
        actually apply to the current base directory, but their presence combined
        with the per-window disabled state is sufficient signal.
        """
        from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
        return (
            not self.compare_manager.prevalidations_running
            and bool(ClassifierActionsManager.prevalidations)
        )

    def release_media_canvas(self) -> None:
        """Release media resources and flush deferred Qt cleanup work."""
        self.media_frame.release_media()
        app = QApplication.instance()
        if app is not None:
            app.processEvents()

    def _copy_cached_media_to_clipboard(self, media_path: str) -> tuple[bool, str]:
        """Copy the FrameCache raster for *media_path* to the system clipboard.

        For PDFs and ePubs, prefers the currently displayed page JPEG over the
        page-0 cache entry so that Shift+S captures whatever page the user is viewing.
        """
        from PySide6.QtGui import QGuiApplication, QImageReader

        from Weidr.image.frame_cache import FrameCache

        cached_path = self.media_frame.pdf_current_page_path() or FrameCache.get_cached_path(media_path)
        if not cached_path:
            try:
                cached_path = FrameCache.get_image_path(media_path)
            except Exception as e:
                return False, str(e)
        if not cached_path or not os.path.isfile(cached_path):
            return False, _("No cached image for this file.")
        img = QImageReader(cached_path).read()
        if img.isNull():
            return False, _("Could not read cached image.")
        clipboard = QGuiApplication.clipboard()
        if clipboard is None:
            return False, _("Clipboard unavailable.")
        clipboard.setImage(img)
        return True, ""

    def take_media_screenshot(self, event=None) -> None:
        """Save screenshot for time-based media, or copy cached raster for PDF/ePub/SVG/HTML."""
        from Weidr.utils.constants import MediaType
        from Weidr.utils.media_utils import get_media_type_for_path

        active_path = self.media_navigator.get_active_media_filepath()
        if not active_path:
            return

        if self.media_frame.has_time_based_media():
            out_dir = self._get_screenshot_directory(active_path=active_path)
            try:
                os.makedirs(out_dir, exist_ok=True)
            except Exception as e:
                self.notification_ctrl.alert(
                    _("Screenshot Failed"),
                    _("Unable to create screenshot directory:\n{0}\n\n{1}").format(out_dir, str(e)),
                    kind="error",
                )
                return

            stem = os.path.splitext(os.path.basename(active_path))[0] or "media"
            safe_stem = "".join(ch if (ch.isalnum() or ch in ("-", "_")) else "_" for ch in stem).strip("_") or "media"
            filename = f"{safe_stem}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}.png"
            out_path = os.path.join(out_dir, filename)

            ok, error = self.media_frame.save_media_screenshot(out_path)
            if not ok:
                self.notification_ctrl.alert(
                    _("Screenshot Failed"),
                    _("Unable to save screenshot.\n\n{0}").format(error),
                    kind="error",
                )
                return

            self.app_actions.success(
                _("Screenshot saved to:\n{0}").format(out_path)
            )
            return

        media_type = get_media_type_for_path(active_path)
        if media_type in (MediaType.PDF, MediaType.EPUB, MediaType.SVG, MediaType.HTML):
            ok, error = self._copy_cached_media_to_clipboard(active_path)
            if not ok:
                self.notification_ctrl.alert(
                    _("Screenshot Failed"),
                    _("Unable to copy image to clipboard.\n\n{0}").format(error),
                    kind="error",
                )
                return
            self.app_actions.success(_("Copied image to clipboard."))
            return

        self.app_actions.warn(
            _("Screenshots are available for videos, animated GIFs, and PDF/ePub/SVG/HTML files.")
        )

    # ------------------------------------------------------------------
    # View toggles (kept on AppWindow -- they touch the top-level layout)
    # ------------------------------------------------------------------
    def toggle_fullscreen(self, event=None) -> None:
        self.fullscreen = not self.fullscreen
        if self.fullscreen:
            self.sidebar_panel.setVisible(False)
            self.set_title_bar_visible(False)
            self.showFullScreen()
        else:
            self.sidebar_panel.setVisible(True)
            self.set_title_bar_visible(True)
            self.showNormal()

    def end_fullscreen(self, event=None) -> bool:
        if self.fullscreen:
            self.toggle_fullscreen()
        return True

    def toggle_sidebar(self, event=None) -> None:
        showing_sidebar = not self.sidebar_panel.isVisible()
        self.sidebar_panel.setVisible(showing_sidebar)
        if showing_sidebar:
            # Re-apply startup sizing when restoring sidebar visibility so
            # Ctrl+H does not reopen it at an oversized width.
            QTimer.singleShot(0, self._apply_default_sidebar_width)

    def _get_masonry_files(self) -> list:
        """Return the ordered file list appropriate for the current mode.

        In browse mode this is the file browser's sorted list. In compare modes
        (GROUP, DUPLICATES, SEARCH) the list is ordered group-by-group so that
        related files appear together in the grid.
        """
        if self.mode == Mode.BROWSE:
            return self.file_browser.get_files()
        if self.mode == Mode.GROUP_COMPLEMENT:
            return list(self.compare_manager.files_matched)
        if self.compare_manager.has_compare():
            return self.compare_manager.get_grouped_filepaths(self.mode)
        return []

    def toggle_masonry_view(self, event=None) -> None:
        """Toggle between the single-media viewer and the masonry thumbnail grid."""
        if self.view_mode == ViewMode.FULL:
            self.view_mode = ViewMode.MASONRY
            if hasattr(self.media_frame, "pause_video_if_playing"):
                self.media_frame.pause_video_if_playing()
            self._media_stack.setCurrentIndex(1)
            # Defer populate by one event-loop tick so the viewport is laid out
            # and viewport().width() returns the correct value before tile widths
            # are computed.
            files = self._get_masonry_files()
            current = self.media_path
            QTimer.singleShot(0, lambda: self.masonry_browser.populate(files, current_file=current))
            self.notification_ctrl.toast(_("Masonry view"))
        else:
            self.view_mode = ViewMode.FULL
            self._media_stack.setCurrentIndex(0)
            self.media_frame.setFocus()
            self.notification_ctrl.toast(_("Full-window view"))

    def _refresh_masonry_if_active(self) -> None:
        """Repopulate the masonry grid if view_mode is MASONRY and reveal it.

        Called after a directory load completes and after a comparison finishes
        so the grid always reflects current state without forcing the user to
        re-toggle. In compare modes the file list is ordered group-by-group so
        related files appear together. An empty list (no results) is passed
        through as-is so the grid stays visible but blank rather than disappearing.
        """
        if self.view_mode != ViewMode.MASONRY:
            return
        self.masonry_browser.populate(
            self._get_masonry_files(), current_file=self.media_path
        )
        self.media_frame.pause_video_if_playing()
        QTimer.singleShot(0, lambda: self._media_stack.setCurrentIndex(1))

    def _on_masonry_tile_activated(self, filepath: str) -> None:
        """Handle a tile click: set context and return to single view.

        In browse mode the file cursor is set on the file browser.
        In compare modes the correct group is located first so that the sidebar
        group counter, the files_matched list, and all navigation (next/prev
        within group) are correct immediately after the transition.
        """
        if self.mode == Mode.BROWSE:
            self.file_browser.go_to_file(filepath)
            self.media_navigator.create_media(filepath)
        elif self.mode == Mode.SEARCH:
            # SEARCH mode has a single flat group; files_matched is already sorted
            # correctly by run_search(). Seeking via set_current_group would rebuild
            # files_matched in the wrong order (ascending vs. score-descending).
            self.compare_manager.seek_to_file(filepath)
            self.media_navigator.create_media(filepath)
        elif self.mode == Mode.GROUP_COMPLEMENT:
            # files_matched is the complement list itself; no group lookup needed.
            self.compare_manager.seek_to_file(filepath)
            self.media_navigator.create_media(filepath)
        else:
            # GROUP / DUPLICATES: locate the right group then navigate into it.
            group_info = self.compare_manager.get_file_group_for_filepath(filepath, self.mode)
            if group_info is not None:
                group_idx, file_idx = group_info
                self.compare_manager.current_group_index = group_idx
                self.compare_manager.set_current_group(start_match_index=file_idx)
            else:
                # Fallback: file not found in any group (e.g. grid is stale)
                self.media_navigator.create_media(filepath)
        self.view_mode = ViewMode.FULL
        self._media_stack.setCurrentIndex(0)
        self.media_frame.setFocus()

    def toggle_theme(self, to_theme: Optional[str] = None, do_toast: bool = True) -> None:
        """Switch between dark and light themes."""
        AppStyle.toggle_theme(to_theme)
        self._apply_theme()
        if do_toast:
            self.notification_ctrl.toast(
                _("Theme switched to {0}.").format(AppStyle.get_theme_name())
            )

    # ------------------------------------------------------------------
    # Context menu (right-click)
    # ------------------------------------------------------------------
    def contextMenuEvent(self, event):  # noqa: N802
        """Show the right-click context menu at the cursor position."""
        self.context_menu_builder.show(event.globalPos())

    # ------------------------------------------------------------------
    # Middle-click → delete media file
    # ------------------------------------------------------------------
    def mousePressEvent(self, event):  # noqa: N802
        """Middle mouse button (wheel click) deletes the current media file."""
        if event.button() == Qt.MouseButton.MiddleButton:
            self.file_ops_ctrl.delete_media()
            event.accept()
            return
        super().mousePressEvent(event)

    # ------------------------------------------------------------------
    # Mouse scroll → navigate media
    # ------------------------------------------------------------------
    def wheelEvent(self, event):  # noqa: N802
        """Scroll up/down navigates between media files.

        In masonry view the QScrollArea consumes wheel events before they reach
        here, but guard explicitly so stray events don't navigate the file list
        while the grid is visible.  Shift is reserved for future pan/zoom.
        """
        if self.view_mode == ViewMode.MASONRY:
            super().wheelEvent(event)
            return
        if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
            super().wheelEvent(event)
            return
        delta = event.angleDelta().y()
        if delta > 0:
            self.media_navigator.show_next_media()
        elif delta < 0:
            self.media_navigator.show_prev_media()
        event.accept()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    _closing = False  # guard against recursive closeEvent
    _close_confirmed = False  # quit already confirmed for this close attempt

    def _confirm_quit(self) -> bool:
        """Ask the user to confirm quitting the whole application."""
        from lib.qt_alert import qt_alert
        return qt_alert(self, _("Confirm Quit"), _("Would you like to quit the application?"), kind="askokcancel")

    def on_closing(self) -> None:
        """
        Clean up and close this window.

        Mirrors App.on_closing: secondary windows clean up their own
        resources; the primary window stores all caches, then destroys
        the application.
        """
        # other_open = [
        #     (w.window_id, w.is_secondary(), w.base_dir)
        #     for w in WindowManager.get_open_windows()
        # ]
        # logger.info(
        #     f"on_closing() for window id={self.window_id} "
        #     f"(is_secondary={self.is_secondary()}, base_dir={self.base_dir!r}); "
        #     f"currently registered windows: {other_open}"
        # )
        # Stop all timers — notification timers must be stopped before the
        # window is destroyed so their callbacks cannot fire against a dead object.
        self.notification_ctrl.teardown()
        from Weidr.ui.image.media_chat_window_qt import MediaChatWindow
        MediaChatWindow.close_for(self)
        self.media_navigator.shutdown_early_prevalidation()
        FileTask.shutdown(self)
        self.file_ops_ctrl.stop_file_check_timer()
        self.cache_ctrl.stop_periodic_store()
        # Ensure VLC playback is fully torn down before window destruction.
        self.media_frame.dispose_vlc()

        if not self.is_secondary():
            # Stopped runs are recorded as interrupted, resumable on the next start.
            from Weidr.compare import pipeline_run_service
            pipeline_run_service.shutdown(timeout=3.0)

        self.cache_ctrl.store_info_cache(store_window_state=not self.is_secondary())

        if self.is_secondary():
            try:
                if self.compare_manager.has_compare():
                    self.compare_manager.cancel()
            except Exception as e:
                logger.error(_("Error signalling compare cancellation: {0}").format(e))

            MarkedFiles.remove_marks_for_base_dir(self.base_dir, self.app_actions)
            WindowManager.unregister(self)
            self.file_check_config.end_filecheck()
            self.slideshow_config.end_slideshows()
            self.media_navigator.stop_slideshow_timers()
        else:
            # Primary window: clean up global resources and store all caches
            from Weidr.utils.notification_manager import notification_manager
            notification_manager.cleanup_threads()
            self.store_cache_config.end_store_cache()
            for win in list(WindowManager.get_open_windows()):
                if win is not self:
                    win.cache_ctrl.store_info_cache()

            WindowManager.unregister(self)

    def changeEvent(self, event):
        """Track this window as last-active so requests from long-lived
        secondary windows (file actions, go-to-file, temp canvas) can resolve
        the AppWindow context the user is actually working in."""
        from PySide6.QtCore import QEvent
        if event.type() == QEvent.Type.ActivationChange and self.isActiveWindow():
            WindowManager.notify_window_activated(self)
        super().changeEvent(event)

    def closeEvent(self, event):
        """Qt close event handler."""
        # logger.info(
        #     f"closeEvent() for window id={self.window_id} "
        #     f"(is_secondary={self.is_secondary()}, _closing={self._closing})"
        # )
        if self._closing:
            event.accept()
            return
        # Closing the primary window quits the application (see below), so it
        # gets the same confirmation as Ctrl+Q.
        if not self.is_secondary() and not self._close_confirmed:
            if not self._confirm_quit():
                event.ignore()
                return
            self._close_confirmed = True
        if MarkedFiles.is_performing_action:
            # A marks transfer is running on the main thread.  Cancel it so the
            # loop exits on its next iteration, then re-attempt close once the
            # transfer has finished its cleanup (committed or reverted).
            if not MarkedFiles.is_shutdown_requested:
                MarkedFiles.is_cancelled_action = True
                MarkedFiles.is_shutdown_requested = True
            # QTimer(0) fires as soon as the event loop regains control — i.e.
            # after the transfer loop breaks and unwinds back to Qt.
            QTimer.singleShot(0, self.close)
            event.ignore()
            return
        MarkedFiles.is_shutdown_requested = False
        self._closing = True
        self.on_closing()
        event.accept()
        # If this is the primary window, terminate the entire application
        # so the process doesn't linger after the window is destroyed.
        if not self.is_secondary():
            QApplication.instance().quit()

    def quit(self, event=None) -> None:
        """
        Prompt the user and quit the entire application.

        Mirrors App.quit: finds the primary window, calls on_closing
        on it (which stores all caches), then terminates the app.
        """
        from PySide6.QtWidgets import QApplication

        # logger.info(f"quit() invoked from window id={self.window_id} (is_secondary={self.is_secondary()})")
        if self._confirm_quit():
            logger.warning(_("Exiting application"))
            primary = WindowManager.get_primary()
            if primary:
                # Set the reentrancy guard before the direct call: Qt can
                # still deliver a real closeEvent() to this window later
                # during quit() teardown, in nondeterministic order versus
                # other windows'. Without the guard set first, that second
                # delivery re-runs on_closing(), and its
                # store_info_cache(store_window_state=True) recomputes
                # secondary_base_dirs from WindowManager -- overwriting the
                # correct snapshot below with an incomplete one if another
                # window's closeEvent() already unregistered it.
                primary._closing = True
                primary.on_closing()
            # Kills all windows and exits the event loop.
            QApplication.instance().quit()

