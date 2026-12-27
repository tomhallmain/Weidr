from functools import cached_property
from typing import Callable, Dict, Any, Optional


class AppActions:
    REQUIRED_ACTIONS = {
        "new_window", "get_window", "toast", "_alert", "title_notify", "refresh",
        "refocus", "set_mode", "get_active_media_filepath", "create_media", "show_next_media",
        "play_media", "pause_media", "toggle_media_play_pause", "seek_media", "stop_media",
        "set_media_volume", "get_media_volume", "toggle_media_mute", "set_media_mute", "is_media_muted",
        "get_media_details", "open_move_marks_window", "open_password_admin_window", "open_file_action_sets_window",
         "run_image_generation", "set_marks_from_downstream_related_images",
        "set_base_dir", "get_base_dir", "go_to_file", "go_to_file_by_index", "go_to_page", "delete",
        "hide_current_media", "hide_media", "request_media_blur", "copy_media_path",
        "release_media_canvas", "store_info_cache",
        "_add_buttons_for_mode", "_set_label_state",
        "_set_toggled_view_matches", "refresh_all_compares",
        "start_loading_spinner", "stop_loading_spinner",
        "start_progress_bar", "stop_progress_bar",
        "refresh_masonry",
        "is_compare_running",
        "restore_compare_state_for_undone_move",
        "invalidate_removal_undo_snapshot",
    }
    
    def __init__(self, actions: Dict[str, Callable[..., Any]], master: Optional[object] = None):
        missing = self.REQUIRED_ACTIONS - set(actions.keys())
        if missing:
            raise ValueError(f"Missing required actions: {missing}")
        self._actions = actions
        self._master = master
    
    def __getattr__(self, name):
        if name in self._actions:
            return self._actions[name]
        raise AttributeError(f"Action '{name}' not found")
    
    def alert(
        self,
        title: str,
        message: str,
        kind: str = "info",
        severity: str = "normal",
        master: Optional[object] = None,
        yes_text: Optional[str] = None,
        no_text: Optional[str] = None,
    ) -> None:
        """
        Override the alert method to automatically inject the master parameter.
        If master is explicitly provided, use it; otherwise use the stored master.
        """
        # Use provided master or fall back to stored master
        parent_window = master if master is not None else self._master

        # Call the original alert method with the determined parent window
        return self._alert(
            title, message, kind=kind, severity=severity, master=parent_window,
            yes_text=yes_text, no_text=no_text,
        )

    def warn(self, message: str, time_in_seconds: int = None) -> None:
        """
        Show a warning toast.

        The kind is named rather than a colour: choosing one is the display
        layer's job, and naming it here would mean this module had to know
        about styling.
        """
        # Import here to avoid circular dependency
        from Weidr.utils.config import config

        if time_in_seconds is None:
            time_in_seconds = config.toasts_persist_seconds

        return self.toast(message, time_in_seconds=time_in_seconds, kind="warning")

    def success(self, message: str, time_in_seconds: int = None) -> None:
        """Show a success toast. See warn() on why a kind, not a colour."""
        # Import here to avoid circular dependency
        from Weidr.utils.config import config

        if time_in_seconds is None:
            time_in_seconds = config.toasts_persist_seconds

        return self.toast(message, time_in_seconds=time_in_seconds, kind="success")

    def get_master(self):
        return self._master

    def media_details_window(self):
        return self._actions.get("_media_details_window")

    def set_media_details_window(self, media_details_window):
        self._actions["_media_details_window"] = media_details_window

    def related_images_signals(self):
        """Lazily-created Qt bridge for related-image result reporting.

        The related images window connects to `.result`; Qt handles both the
        thread bridge (queued main-thread delivery for reports emitted from
        worker threads) and connection lifetime (auto-disconnect when the
        receiving window is destroyed) — no manual registration bookkeeping.
        """
        sigs = self._actions.get("_related_images_signals")
        if sigs is None:
            from Weidr.ui.app_window.related_images_events import RelatedImagesResultSignals
            sigs = RelatedImagesResultSignals()
            self._actions["_related_images_signals"] = sigs
        return sigs

    def notify_related_images_result(self, message, action_label=None, data=None) -> None:
        """Report a related-image action outcome, in addition to the
        transient toasts the actions already emit. Emitting with no receivers
        connected is a cheap no-op."""
        self.related_images_signals().result.emit(message, action_label, data)

    def report_related_images(self, message, action_label=None, **data) -> None:
        """Report a related-image action outcome with structured payload data.

        The entry point every related-image action should use. *message* is a
        one-line headline; detail goes in *data* for the window to render,
        not formatted into the message. Keys (all optional):

          found          int   files produced or marked (0 is meaningful)
          outcome        str   why the action ended, when not a plain success:
                               blocked / deferred / no_media / no_files /
                               too_many_files
          source         str   media path the action searched from
          base_dir       str   single target directory
          searched_dirs  list  multi-directory variant, instead of base_dir
          skipped_dirs   list  directories skipped as oversized/unconfirmed
          found_by_dir   dict  per-directory counts, post-deduplication
          files          list  the affected paths
          scanned        int   candidates examined, as a hit-rate denominator
          details        list  further lines, already translated, shown as given
          by_mechanism   dict  which rule claimed each result: metadata /
                               basename / stem (the latter two are heuristics)
          cached         bool  result came from cache, not a fresh scan
          position/total int   place in a cycle the action steps through

        The last three come from the `stats` out-param on the
        files/related_image.py helpers; pass `**stats` straight through.

        Fill the same keys on an action's empty and success branches -- a zero
        breakdown is informative precisely when nothing was found.
        """
        self.notify_related_images_result(message, action_label, data or None)

    @cached_property
    def prevalidation_callbacks(self):
        return self._build_callbacks()

    @cached_property
    def prevalidation_callbacks_with_mark(self):
        from Weidr.files.marked_files import MarkedFiles
        return self._build_callbacks(add_mark_callback=MarkedFiles.add_mark_if_not_present)

    def make_prevalidation_callbacks(self, add_mark_callback):
        """Build an ActionCallbacks bundle with a custom add_mark_callback."""
        return self._build_callbacks(add_mark_callback=add_mark_callback)

    def _build_callbacks(self, add_mark_callback=None):
        from Weidr.compare.action_callbacks import ActionCallbacks
        # hide_media, not hide_current_media: callbacks pass the matched path
        # positionally, and the caller's skip loop already moves past the file.
        return ActionCallbacks(
            hide_callback=self.hide_media,
            notify_callback=self.title_notify,
            add_mark_callback=add_mark_callback,
            blur_callback=self.request_media_blur,
            generate_callback=lambda path, edit_suffix=None, target_dir=None: self.run_image_generation(
                media_path=path, edit_suffix=edit_suffix, suppress_toast=True, target_dir=target_dir
            ),
        )
