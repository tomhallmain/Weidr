from copy import deepcopy
import os
import pprint
from typing import Optional

import numpy as np

from Weidr.compare.compare_args import CompareArgs
from Weidr.compare.compare_result import CompareResult, follow_rename_in_groups
from Weidr.compare.compare_colors import CompareColors
from Weidr.compare.compare_color_histogram import CompareColorHistogram
from Weidr.compare.compare_embeddings_align import CompareEmbeddingAlign
from Weidr.compare.compare_embeddings_clip import CompareEmbeddingClip
from Weidr.compare.compare_embeddings_flava import CompareEmbeddingFlava
from Weidr.compare.compare_embeddings_siglip import CompareEmbeddingSiglip
from Weidr.compare.compare_embeddings_xvlm import CompareEmbeddingXVLM
from Weidr.compare.compare_embeddings_laion import CompareEmbeddingLaion
from Weidr.compare.compare_embeddings_eva_clip import CompareEmbeddingEvaClip
from Weidr.compare.compare_embeddings_metaclip import CompareEmbeddingMetaClip
from Weidr.compare.compare_embeddings_vjepa2 import CompareEmbeddingVJepa2
from Weidr.compare.compare_embeddings_face import CompareEmbeddingFace
from Weidr.compare.compare_embeddings_audio_clap import CompareEmbeddingAudioClap
from Weidr.compare.compare_prompts import ComparePrompts
from Weidr.compare.compare_prompts_exact import ComparePromptsExact
from Weidr.compare.compare_size import CompareSize
from Weidr.compare.group_locations import (
    LocationFilter, LocationPreview, format_location_counts, load_location_filter,
    location_counts, location_key, preview_locations, save_location_filter,
    spans_locations,
)
from Weidr.compare.compare_models import CompareModels
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager, prevalidation_action_skips
from Weidr.files.marked_files import MarkedFiles
from Weidr.utils.audio_media import is_audio_for_display
from Weidr.utils.media_utils import get_image_dimensions
from Weidr.utils.config import config
from Weidr.utils.constants import Mode, CompareMode, Direction, ClassifierActionType, Sort
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename
from Weidr.utils.translations import _
from Weidr.utils.ui_responsiveness import NullResponsiveness
from Weidr.utils.utils import Utils
logger = get_logger("compare_wrapper")


# skip_media's internal marker for a file that disappeared while waiting for
# the prevalidation lock.
_MEDIA_GONE = object()


class RemovalUndoSnapshot:
    """Deep copy of compare group state taken before a move-out removal mutates it.

    Files moved out of the compare base directory are removed from the group
    state and the stored checkpoint, but the move can be undone (Ctrl+Z or the
    file actions window). This snapshot lets the compare-result change be
    undone along with the move. Only one version is kept — each new move-out
    replaces it — and delete flows never create one (deletes are not undoable
    from within the app).
    """

    def __init__(self, removed_files, app_mode, wrapper: 'CompareWrapper',
                 compare_result, checkpoint_existed: bool):
        self.removed_files = list(removed_files)
        self.base_dir = wrapper._compare.base_dir
        self.app_mode = app_mode
        self.files_grouped = deepcopy(wrapper.files_grouped)
        self.file_groups = deepcopy(wrapper.file_groups)
        self.files_matched = list(wrapper.files_matched)
        self.group_indexes = list(wrapper.group_indexes)
        self.all_group_indexes = list(wrapper._all_group_indexes)
        self.location_filter_active = wrapper._location_filter_active
        self.current_group_index = wrapper.current_group_index
        self.current_supergroup_index = wrapper.current_supergroup_index
        self.match_index = wrapper.match_index
        self.max_group_index = wrapper.max_group_index
        self.has_media_matches = wrapper.has_media_matches
        self.checkpoint_existed = checkpoint_existed
        if compare_result is not None:
            self.result_files_grouped = deepcopy(compare_result.files_grouped)
            self.result_file_groups = deepcopy(compare_result.file_groups)
            self.result_supergroups = deepcopy(getattr(compare_result, "supergroups", []))
            self.result_dir_files_hash = list(getattr(compare_result, "_dir_files_hash", []) or [])
        else:
            self.result_files_grouped = None
            self.result_file_groups = None
            self.result_supergroups = None
            self.result_dir_files_hash = None

    def follow_rename(self, rename: PathRename) -> None:
        rename.in_list(self.removed_files)
        rename.in_list(self.files_matched)
        follow_rename_in_groups(rename, self.files_grouped, self.file_groups)
        if self.result_file_groups is not None:
            rename.in_list(self.result_dir_files_hash)
            follow_rename_in_groups(rename, self.result_files_grouped, self.result_file_groups)
        # CompareWrapper.follow_rename deletes the checkpoint; a restore must
        # not write one either.
        self.checkpoint_existed = False


class CompareWrapper:
    def __init__(self, master, compare_mode, app_actions, get_base_dir=None,
                 responsiveness=None):
        self._master = master
        self._compare = None
        self.compare_mode = compare_mode
        self._app_actions = app_actions
        # Supplies the working directory to prevalidation. Injectable so a
        # caller with no window can provide it directly; falling back to
        # app_actions keeps every existing caller unchanged.
        self._get_base_dir_override = get_base_dir
        # Keeps the display alive during long synchronous work. Defaults to
        # doing nothing, so the window must supply the Qt implementation --
        # this class cannot construct it without importing Qt.
        self._responsiveness = responsiveness or NullResponsiveness()

        self.prevalidations_running = config.enable_prevalidations
        self.files_grouped = {}
        self.file_groups = {}
        self.files_matched = []
        self.search_media_path = None
        self.negative_search_media_path = None
        self.has_media_matches = False
        self.current_group = None
        self.current_group_index = 0
        self.current_supergroup_index = 0
        self.match_index = 0
        self.group_indexes = []
        # Every group of the current result in display order. group_indexes is
        # this list narrowed to groups spanning locations while the location
        # filter is active, and equal to it otherwise.
        self._all_group_indexes = []
        self.location_filter = LocationFilter()
        self._location_filter_active = False
        self.max_group_index = 0
        self.hidden_media = []
        self.label_suffix = ""  # appended to every group label (e.g. " (composite)")
        self._removal_undo_snapshot: Optional[RemovalUndoSnapshot] = None

    def _request_repaint(self) -> None:
        """Ask the owning window to repaint.

        A caller with no window passes master=None, and then there is nothing
        to repaint. This is a second route to the UI besides app_actions --
        a direct window reference -- so it needs its own guard.
        """
        if self._master is not None:
            self._master.update()

    def get_base_dir(self):
        """Working directory prevalidation should resolve relative paths against.

        Resolved lazily so a wrapper built without app_actions (as several
        tests do) only fails if something actually asks for the directory.
        """
        if self._get_base_dir_override is not None:
            return self._get_base_dir_override()
        return self._app_actions.get_base_dir()

    def get_list_path(self):
        """Path of the file list the window browses, or None; with a list,
        prevalidation gates by the list instead of a directory. Windows
        and sessions without the action browse no list."""
        try:
            getter = self._app_actions.get_open_list_path
        except AttributeError:
            return None
        list_path = getter()
        return list_path if isinstance(list_path, str) else None

    def get_list_record(self, path):
        """The row of *path* in the file list the window browses, or None."""
        try:
            getter = self._app_actions.get_open_list_record
        except AttributeError:
            return None
        try:
            record = getter(path)
        except Exception:
            logger.debug("File list row lookup failed for %s", path, exc_info=True)
            return None
        return record if isinstance(record, dict) else None

    def clear_compare(self):
        self._compare = None
        self._invalidate_removal_undo_snapshot()

    def share_data_from(self, other: 'CompareWrapper') -> None:
        """Reuse the already-loaded compare instance from a same-mode wrapper.

        Sets self._compare to other's compare object so run() will skip the
        data-loading phase when args are otherwise compatible, avoiding
        redundant disk I/O and GPU inference. Only call when both wrappers
        have the same compare_mode and the same base_dir.
        """
        if other._compare is not None:
            self._compare = other._compare

    def has_compare(self):
        return self._compare is not None

    def cancel(self):
        """Cancel any running compare operation."""
        if self._compare is not None:
            self._compare.cancel()

    def get_args(self):
        if self.has_compare():
            return self._compare.args.clone()
        return CompareArgs()

    def compare(self):
        if self._compare is None:
            raise Exception("No compare object created")
        return self._compare

    def toggle_search_only_return_closest(self):
        config.search_only_return_closest = not config.search_only_return_closest

    def validate_compare_mode(self, required_compare_mode, error_text):
        if type(required_compare_mode) == list:
            if self.compare_mode not in required_compare_mode:
                self._app_actions.alert(_("Invalid mode"), error_text, kind="warning")
                raise Exception(f"Invalid mode: {self.compare_mode}")
        elif required_compare_mode != self.compare_mode:
            self._app_actions.alert(_("Invalid mode"), error_text, kind="warning")
            raise Exception(f"Invalid mode: {self.compare_mode}")

    def current_match(self):
        return self.files_matched[self.match_index]

    def actual_group_index(self):
        return self.group_indexes[self.current_group_index]

    def _get_prev_media(self):
        if self.match_index > 0:
            self.match_index -= 1
        else:
            self.match_index = len(self.files_matched) - 1

        return self.current_match()

    def _get_next_media(self):
        if len(self.files_matched) > self.match_index + 1:
            self.match_index += 1
        else:
            self.match_index = 0

        return self.current_match()

    def show_prev_media(self, show_alert=True):
        if self.files_matched is None:
            return False
        elif len(self.files_matched) == 0:
            if show_alert:
                self._app_actions.alert(_("Search required"), _("No matches found. Search again to find potential matches."))
            return False

        self._app_actions._set_toggled_view_matches()
        prev_media = self._get_prev_media()
        start_media = prev_media
        # Skip media that should be skipped, but break if we've gone through all media
        while self.skip_media(prev_media):
            prev_media = self._get_prev_media()
            if prev_media == start_media:
                # We've gone through all media and they all need to be skipped (TODO: show an alert)
                break
        self._request_repaint()
        self._app_actions.create_media(prev_media)
        return True

    def show_next_media(self, show_alert=True):
        if self.files_matched is None:
            return False
        elif len(self.files_matched) == 0:
            if show_alert:
                self._app_actions.alert(_("Search required"), _("No matches found. Search again to find potential matches."))
            return False

        self._app_actions._set_toggled_view_matches()
        next_file = self._get_next_media()
        start_media = next_file
        # Skip media that should be skipped, but break if we've gone through all media
        while self.skip_media(next_file):
            next_file = self._get_next_media()
            if next_file == start_media:
                # We've gone through all media and they all need to be skipped (TODO: show an alert)
                break
        self._request_repaint()
        self._app_actions.create_media(next_file)
        return True

    def skip_media(self, media_path):
        if media_path in self.hidden_media:
            return True
        if self.prevalidations_running:
            if is_audio_for_display(media_path):
                return False
            lock = ClassifierActionsManager.evaluation_lock
            if ClassifierActionsManager.is_dynamic_prevalidation_media(media_path):
                prevalidation_action = self._run_dynamic_prevalidation_with_spinner(media_path)
            elif lock.acquire(blocking=False):
                try:
                    # The listing can still hold a file that was just moved or
                    # deleted. Evaluating it again would repeat a name-only
                    # match and its MOVE into the occupied target.
                    if not os.path.isfile(media_path):
                        prevalidation_action = _MEDIA_GONE
                    else:
                        prevalidation_action = ClassifierActionsManager.prevalidate_media(
                            media_path,
                            self.get_base_dir,
                            self._app_actions.prevalidation_callbacks_with_mark,
                            get_list_path_func=self.get_list_path,
                            get_record_func=self.get_list_record,
                        )
                finally:
                    lock.release()
                self._responsiveness.yield_to_ui()
            else:
                # Another evaluation holds the lock (a slideshow's early
                # prevalidation, possibly of this same file): wait for it on a
                # worker so the window stays responsive.
                prevalidation_action = self._run_dynamic_prevalidation_with_spinner(media_path)
            if prevalidation_action is _MEDIA_GONE:
                return True
            if prevalidation_action == ClassifierActionType.BLUR:
                self._app_actions.request_media_blur(media_path)
            return prevalidation_action_skips(prevalidation_action)
        return False

    def early_prevalidate(self, media_path, callbacks):
        """Prevalidate *media_path* ahead of the slideshow reaching it (see
        ``Weidr.compare.early_prevalidation``). Runs on a worker thread, so the
        caller supplies *callbacks* safe to call from there; BLUR is applied
        by :meth:`skip_media` on arrival from the cached result."""
        if not self.prevalidations_running or is_audio_for_display(media_path):
            return None
        return ClassifierActionsManager.prevalidate_media(
            media_path,
            self.get_base_dir,
            callbacks,
            early=True,
            get_list_path_func=self.get_list_path,
            get_record_func=self.get_list_record,
        )

    def is_hidden_media(self, media_path) -> bool:
        return media_path in self.hidden_media

    def _run_dynamic_prevalidation_with_spinner(self, media_path):
        """
        Run prevalidation for dynamic media (video/GIF/PDF) off the calling
        thread so the display keeps updating — allowing the spinner badge to
        animate during the (potentially expensive) frame-sampling loop.

        `hide_media` is already wrapped with BlockingQueuedConnection via
        ts(), so it is safe to call from the worker thread while the main-thread
        event loop is running.  `title_notify` uses Qt signals and is likewise
        thread-safe.  `add_mark_if_not_present` writes shared state and must run
        on the main thread; collected paths are applied after the thread joins.

        Also used for any file while another evaluation holds the lock. Returns
        ``_MEDIA_GONE`` when the file no longer exists once the lock is taken
        (an early prevalidation moved or deleted it meanwhile).
        """
        deferred_marks = []

        def _collect_mark(path):
            deferred_marks.append(path)

        app_actions = self._app_actions
        get_base_dir = self.get_base_dir
        get_list_path = self.get_list_path
        get_list_record = self.get_list_record
        callbacks = self._app_actions.make_prevalidation_callbacks(_collect_mark)

        app_actions.start_loading_spinner(force=True)
        try:
            def _evaluate():
                with ClassifierActionsManager.evaluation_lock:
                    if not os.path.isfile(media_path):
                        return _MEDIA_GONE
                    return ClassifierActionsManager.prevalidate_media(
                        media_path,
                        get_base_dir,
                        callbacks,
                        get_list_path_func=get_list_path,
                        get_record_func=get_list_record,
                    )

            result = self._responsiveness.run_off_thread(_evaluate)
        finally:
            app_actions.stop_loading_spinner()
        for path in deferred_marks:
            MarkedFiles.add_mark_if_not_present(path, app_actions=app_actions)
        return result

    def _is_related_by_mode(self, media1: str, media2: str) -> bool:
        if self.compare_mode == CompareMode.COLOR_MATCHING:
            return CompareColors.is_related(media1, media2)
        if self.compare_mode == CompareMode.COLOR_HISTOGRAM:
            return CompareColorHistogram.is_related(media1, media2)
        if self.compare_mode == CompareMode.AUDIO_CLAP_EMBEDDING:
            return CompareEmbeddingAudioClap.is_related(media1, media2)
        return CompareEmbeddingClip.is_related(media1, media2)

    def find_next_unrelated_media(self, file_browser, forward=True):
        found_unrelated_media = False
        previous_media = file_browser.current_file()
        original_media = str(previous_media)
        skip_count = 0
        if previous_media is None or len(previous_media) == 0:
            return
        while not found_unrelated_media:
            next_media = file_browser.next_file() if forward else file_browser.previous_file()
            if not self._is_related_by_mode(previous_media, next_media):
                found_unrelated_media = True
                self._app_actions.create_media(next_media)
                self._app_actions.toast(_("Skipped {0} media.").format(skip_count))
                return
            skip_count += 1
            previous_media = str(next_media)
            if original_media == previous_media:
                # Looped around and couldn't find unrelated media
                self._app_actions.alert(_("No Unrelated Media"), _("No unrelated media found."))
                break

    def show_prev_group(self, event=None, file_browser=None) -> None:
        '''
        While in group mode, navigate to the previous group.
        '''
        if self._in_group_complement_mode():
            return
        if file_browser:
            self.find_next_unrelated_media(file_browser, forward=False)
            return
        if (self.file_groups is None or len(self.group_indexes) == 0):
            self.current_group_index = 0
        elif self.current_group_index == 0:
            self.current_group_index = len(self.group_indexes) - 1
        else:
            self.current_group_index -= 1
        self.set_current_group()

    def show_next_group(self, event=None, file_browser=None) -> None:
        '''
        While in group mode, navigate to the next group.
        '''
        if self._in_group_complement_mode():
            return
        if file_browser:
            self.find_next_unrelated_media(file_browser, forward=True)
            return
        if (self.file_groups is None or len(self.group_indexes) == 0
                or self.current_group_index + 1 == len(self.group_indexes)):
            self.current_group_index = 0
        else:
            self.current_group_index += 1
        self.set_current_group()

    def _in_group_complement_mode(self) -> bool:
        '''
        True while the app is showing GROUP_COMPLEMENT. Group/supergroup
        navigation is meaningless there and would corrupt state: current_group_index /
        group_indexes / file_groups are deliberately left untouched while in
        this mode (see enter_complement_mode), so rebuilding files_matched
        from them via set_current_group() would silently swap the complement
        list out for a real group's members while still showing "Group
        Complement Mode".
        '''
        return getattr(self._master, "mode", None) == Mode.GROUP_COMPLEMENT

    def _get_supergroups(self) -> list:
        '''
        Partition of group_index values into supergroups -- clusters of
        related groups based on group mean-embedding similarity, computed by
        BaseCompareEmbedding.compute_supergroups() and stored on
        compare_result.supergroups (list of lists of group_index). Returns []
        when unavailable: no compare instance yet, compare mode has no
        per-file embedding to average, or fewer than 2 groups survived
        clustering. getattr default also covers a CompareResult unpickled
        from before this feature existed, which won't have the attribute.
        '''
        if self._compare is None:
            return []
        compare_result = getattr(self._compare, "compare_result", None)
        if compare_result is None:
            return []
        return getattr(compare_result, "supergroups", [])

    def show_prev_supergroup(self, event=None) -> None:
        '''While in group mode, navigate to the previous supergroup.'''
        self._show_adjacent_supergroup(forward=False)

    def show_next_supergroup(self, event=None) -> None:
        '''While in group mode, navigate to the next supergroup.'''
        self._show_adjacent_supergroup(forward=True)

    def _show_adjacent_supergroup(self, forward: bool) -> None:
        if self._in_group_complement_mode():
            return
        supergroups = self._get_supergroups()
        if not supergroups:
            self._app_actions.toast(_("No Supergroups Found"))
            return
        step = 1 if forward else -1
        self.current_supergroup_index = (self.current_supergroup_index + step) % len(supergroups)
        # Defensive: supergroups are computed once by compute_supergroups() and not
        # re-clustered after later group-mutating operations (random purge, single-file
        # removal, composite-filter rebuild), so a member group_index may no longer exist
        # in group_indexes -- skip any that don't, and pick whichever surviving candidate
        # sorts first per the existing within-group ordering.
        candidates = [g for g in supergroups[self.current_supergroup_index] if g in self.group_indexes]
        if not candidates:
            self._app_actions.toast(_("Supergroup no longer available"))
            return
        target_group = min(candidates, key=self.group_indexes.index)
        self.current_group_index = self.group_indexes.index(target_group)
        self.set_current_group()

    def random_purge_groups(self, event=None) -> None:
        """Delete all but one randomly-chosen file from every similarity group.

        Presents a confirmation dialog showing the number of files that will be
        deleted.  On confirm, iterates every group, picks one survivor at random,
        and deletes the rest via MarkedFiles.delete_file_static.  Resets group
        state and returns to browse mode when complete.
        """
        import random

        if not self.file_groups:
            self._app_actions.warn(_("No groups available to purge."))
            return

        group_count = len(self.file_groups)
        files_in_groups = sum(len(g) for g in self.file_groups.values())
        files_to_delete = files_in_groups - group_count

        if files_to_delete <= 0:
            self._app_actions.warn(_("All groups already have only one file."))
            return

        message = _(
            "This will permanently delete {delete_count} of {total_count} files "
            "across {group_count} groups, keeping one random file per group.\n\n"
            "This action cannot be undone. Continue?"
        ).format(
            delete_count=files_to_delete,
            total_count=files_in_groups,
            group_count=group_count,
        )
        hidden_group_count = len(self.file_groups) - len(self.group_indexes)
        if self._location_filter_active and hidden_group_count > 0:
            message = _(
                "The location filter is hiding {0} of these groups; they are purged too."
            ).format(hidden_group_count) + "\n\n" + message
        ok = self._app_actions.alert(
            _("Random Purge"),
            message,
            kind="askokcancel",
        )
        if not ok:
            return

        # Snapshot before the loop so live mutations to file_groups don't
        # corrupt iteration.
        groups_snapshot = {
            idx: list(group.keys()) for idx, group in self.file_groups.items()
        }

        deleted = 0
        errors = 0

        self._app_actions.release_media_canvas()
        self._app_actions.start_loading_spinner(force=True)
        self._app_actions.start_progress_bar()
        try:
            for group_num, (group_index, filepaths) in enumerate(
                groups_snapshot.items(), start=1
            ):
                if len(filepaths) <= 1:
                    continue
                qualified = [
                    p for p in filepaths
                    if (dims := get_image_dimensions(p)) is None
                    or (dims[0] >= 120 and dims[1] >= 120)
                ]
                keeper = random.choice(qualified or filepaths)
                for filepath in filepaths:
                    if filepath == keeper:
                        continue
                    try:
                        MarkedFiles.handle_file_removal(filepath)
                        MarkedFiles.delete_file_static(
                            filepath, self._app_actions, toast=False, manual_delete=False
                        )
                        deleted += 1
                    except Exception as exc:
                        errors += 1
                        logger.error(
                            _("Random purge: failed to delete {0}: {1}").format(filepath, exc)
                        )

                self._app_actions._set_label_state(
                    _("Purging: group {current} / {total}").format(
                        current=group_num, total=group_count
                    )
                )
                self._responsiveness.yield_to_ui()
        finally:
            self._app_actions.stop_loading_spinner()
            self._app_actions.stop_progress_bar()

        # Reset group state — same fields cleared by _update_groups_for_removed_file
        # when the last group is removed.
        self.file_groups = {}
        self.files_grouped = {}
        self.group_indexes = []
        self._all_group_indexes = []
        self._location_filter_active = False
        self.files_matched = []
        self.match_index = 0
        self.current_group_index = 0
        self.current_supergroup_index = 0
        self.has_media_matches = False

        compare_result = getattr(self._compare, "compare_result", None) if self._compare else None
        if compare_result is not None:
            compare_result.clear_supergroups()

        self._remove_stored_result()
        self._invalidate_removal_undo_snapshot()
        self._app_actions.set_mode(Mode.BROWSE)
        self._app_actions._set_label_state(_("Set a directory to run comparison."))
        self._app_actions.refresh()

        if errors:
            msg = _(
                "Random purge complete: {deleted} files deleted, {errors} error(s)."
            ).format(deleted=deleted, errors=errors)
        else:
            msg = _(
                "Random purge complete: {deleted} files deleted across {groups} groups."
            ).format(deleted=deleted, groups=group_count)
        self._app_actions.toast(msg, time_in_seconds=8)

    def set_current_group(self, start_match_index=0) -> None:
        '''
        While in group mode, navigate between the groups.
        '''
        if not self._load_current_group(start_match_index=start_match_index):
            return
        self._display_current_match()

    def _load_current_group(self, start_match_index=0) -> bool:
        '''
        Set current_group / match_index / files_matched for the group at
        current_group_index without displaying anything. Returns False (with a
        toast) when there are no groups.
        '''
        if self.file_groups is None or len(self.file_groups) == 0:
            self._app_actions.toast(_("No Groups Found"))
            return False

        if self._drop_stale_location_groups():
            self._app_actions.refresh_masonry()
        actual_group_index = self.actual_group_index()
        self.current_group = self.file_groups[actual_group_index]
        self.match_index = start_match_index
        self.files_matched = self._sorted_group_files(self.current_group)
        return True

    def _display_current_match(self) -> None:
        actual_group_index = self.actual_group_index()
        self._app_actions._set_label_state(group_number=self.current_group_index, size=len(self.files_matched),
                                            suffix=(self.label_suffix
                                                    + self._supergroup_label_suffix(actual_group_index)
                                                    + self._location_label_suffix(actual_group_index)))
        self._request_repaint()
        self._app_actions.create_media(self.current_match())

    def enter_complement_mode(self) -> None:
        '''
        Switch to GROUP_COMPLEMENT mode, showing the files from the current
        compare run that were not placed into any group. file_groups /
        group_indexes / current_group_index are deliberately left untouched so
        return_to_group_mode() can restore the exact group being browsed.
        '''
        grouped_paths = {
            path for group in self.file_groups.values() for path in group
        }
        scanned = self._compare.compare_data.files_found
        ungrouped = {f for f in scanned if f not in grouped_paths}
        if not ungrouped:
            self._app_actions.alert(
                _("No Ungrouped Files"),
                _("Every scanned file was placed into a group."),
            )
            return
        # The complement has no similarity-derived order of its own (unlike a
        # GROUP), so order it by the file browser's active sort (name/date/
        # size/etc.) instead of the compare engine's raw scan order.
        complement = [f for f in self._master.file_browser.get_files() if f in ungrouped]
        # Guard against any ungrouped file the file browser's own filters
        # exclude (e.g. a hidden/type filter difference from what the compare
        # scan covered) -- append it in scan order so it isn't silently lost.
        seen = set(complement)
        complement += [f for f in scanned if f in ungrouped and f not in seen]
        self.files_matched = complement
        self.match_index = 0
        self._app_actions.set_mode(Mode.GROUP_COMPLEMENT, do_update=False)
        self._app_actions._add_buttons_for_mode()
        self._app_actions.create_media(self.files_matched[0])
        self._app_actions.refresh_masonry()
        self._app_actions.toast(_("{0} ungrouped files").format(len(complement)))

    def return_to_group_mode(self) -> None:
        '''
        Leave GROUP_COMPLEMENT mode and restore the group being browsed
        before enter_complement_mode() was called.
        '''
        self._app_actions.set_mode(Mode.GROUP, do_update=False)
        self.set_current_group()
        self._app_actions._add_buttons_for_mode()

    def remove_from_complement(self, filepath: str) -> None:
        '''
        Remove a deleted file from the live GROUP_COMPLEMENT files_matched
        list. There is no group membership to update for ungrouped files, so
        _update_groups_for_removed_file is not involved on this path.
        '''
        if filepath in self.files_matched:
            self.files_matched.remove(filepath)
        if not self.files_matched:
            self._app_actions.alert(
                _("No More Ungrouped Files"),
                _("There are no more ungrouped files remaining."),
            )
            self.return_to_group_mode()
            return
        if self.match_index >= len(self.files_matched):
            self.match_index = 0
        self._app_actions.create_media(self.files_matched[self.match_index])
        self._app_actions.refresh_masonry()

    def show_boundary_match(self, last_file=False) -> None:
        '''
        Home/End within compare results: show the first (or last) match of the
        first (or last) group, honoring skips before anything is displayed
        (config prevalidate_on_direct_media_display). In GROUP_COMPLEMENT mode
        there is no group to jump within -- current_group_index / group_indexes /
        file_groups are deliberately left untouched (see enter_complement_mode)
        -- so this jumps to the boundary of the flat complement list instead,
        without rebuilding files_matched from the real groups.
        '''
        in_complement = self._in_group_complement_mode()
        if not in_complement:
            if len(self.group_indexes) > 0:
                self.current_group_index = len(self.group_indexes) - 1 if last_file else 0
            if not self._load_current_group():
                return
        elif not self.files_matched:
            return
        self.match_index = len(self.files_matched) - 1 if last_file else 0
        if config.prevalidate_on_direct_media_display:
            start_media = self.current_match()
            media = start_media
            while self.skip_media(media):
                media = self._get_prev_media() if last_file else self._get_next_media()
                if media == start_media:
                    self._app_actions.toast(_("All media in the group are skipped"))
                    break
        if in_complement:
            self._app_actions.create_media(self.current_match())
        else:
            self._display_current_match()

    def get_current_supergroup_seed_data(self) -> Optional[dict]:
        '''
        Resolve the supergroup (if any) containing the currently-displayed
        group and return everything needed to save it as an embedding seed:
        the averaged + renormalized centroid vector, member group indexes,
        and provenance. Returns None when not applicable (no compare loaded,
        a non-embedding compare mode, or the current group isn't in a
        "meaningful" supergroup).

        Membership lookup (not current_supergroup_index) for the same reason
        _supergroup_label_suffix uses it: plain group navigation can move
        into a different supergroup without updating that cursor.
        '''
        if self._in_group_complement_mode():
            # group_indexes/file_groups are deliberately stale in this mode
            # (see _in_group_complement_mode's docstring) -- not a reliable
            # source for "the current supergroup".
            return None
        if self._compare is None or not self.group_indexes:
            return None
        if not hasattr(self._compare, "compute_group_centroids"):
            return None  # non-embedding compare mode
        compare_result = getattr(self._compare, "compare_result", None)
        if compare_result is None or not compare_result.has_meaningful_supergroups():
            return None
        actual_group_index = self.actual_group_index()
        supergroups = self._get_supergroups()
        cluster = next((c for c in supergroups if actual_group_index in c), None)
        if cluster is None:
            return None
        centroids = self._compare.compute_group_centroids()
        vectors = [centroids[g] for g in cluster if g in centroids]
        if not vectors:
            return None
        mean = np.mean(vectors, axis=0)
        norm = np.linalg.norm(mean)
        vector = mean / norm if norm > 0 else mean
        member_count = sum(len(compare_result.file_groups.get(g, [])) for g in cluster)
        return {
            "vector": vector,
            "group_indexes": list(cluster),
            "member_count": member_count,
            "compare_mode": self.compare_mode.name,
            "base_dir": getattr(self._compare, "base_dir", None),
        }

    def _supergroup_label_suffix(self, actual_group_index: int) -> str:
        '''
        " | Supergroup X/Y" when actual_group_index belongs to a known
        supergroup, else "". Looked up by membership rather than
        current_supergroup_index, since plain group navigation (Shift+Left/Right)
        can move into a different supergroup without updating that cursor.
        '''
        if not self._compare.compare_result.has_meaningful_supergroups():
            return ""
        supergroups = self._get_supergroups()
        for i, cluster in enumerate(supergroups):
            if actual_group_index in cluster:
                return _(" | Supergroup {0}/{1}").format(i + 1, len(supergroups))
        return ""

    # ------------------------------------------------------------------
    # Location filter: narrows group_indexes to groups whose files sit in
    # two or more locations under the compare's base directory.
    # file_groups keeps every group, so the filter never recomputes anything.
    # ------------------------------------------------------------------
    def _location_base_dir(self) -> Optional[str]:
        return getattr(self._compare, "base_dir", None)

    def _group_spans_locations(self, group_index) -> bool:
        group = self.file_groups.get(group_index)
        return group is not None and spans_locations(
            group, self._location_base_dir(), self.location_filter)

    def is_location_filter_active(self) -> bool:
        '''True while group_indexes is narrowed to groups spanning locations.'''
        return self._location_filter_active

    def _set_group_order(self, group_order) -> None:
        '''Set the display order of every group; group_indexes follows from it.'''
        self._all_group_indexes = list(group_order)
        self._apply_location_view()

    def _apply_location_view(self) -> None:
        '''
        Rebuild group_indexes from _all_group_indexes under location_filter.
        When no group spans locations, every group is shown and the filter
        stays inactive, so a non-empty result always has a group to display.
        '''
        groups = [g for g in self._all_group_indexes if g in self.file_groups]
        self._all_group_indexes = groups
        self.group_indexes = list(groups)
        self._location_filter_active = False
        if not self.location_filter.enabled or not groups or not self._location_base_dir():
            return
        spanning = [g for g in groups if self._group_spans_locations(g)]
        if spanning:
            self.group_indexes = spanning
            self._location_filter_active = True
        else:
            self._app_actions.toast(
                _("No groups span more than one location at {0}; showing all groups.").format(
                    self.location_filter.describe_levels()))

    def _show_all_groups(self) -> None:
        '''Show every group, after the last group spanning locations is gone.'''
        self.group_indexes = [g for g in self._all_group_indexes if g in self.file_groups]
        self._all_group_indexes = list(self.group_indexes)
        self._location_filter_active = False
        self.current_group_index = 0
        self._app_actions.toast(_("No groups spanning locations remain; showing all groups."))

    def _drop_stale_location_groups(self) -> bool:
        '''
        While the location filter is active, drop groups that stopped spanning
        locations after files were moved or deleted. The group at
        current_group_index stays even then, so the group being browsed
        doesn't disappear; it goes once navigation moves the cursor off it.
        Returns True when any group was dropped.
        '''
        if not self._location_filter_active:
            return False
        kept = []
        new_current = 0
        for position, group_index in enumerate(self.group_indexes):
            if position == self.current_group_index and group_index in self.file_groups:
                new_current = len(kept)
                kept.append(group_index)
            elif self._group_spans_locations(group_index):
                kept.append(group_index)
        if len(kept) == len(self.group_indexes):
            return False
        if not kept:
            self._show_all_groups()
            return True
        self.group_indexes = kept
        self.current_group_index = new_current
        return True

    def _location_label_suffix(self, actual_group_index: int) -> str:
        '''The group's locations with file counts, and how many groups are
        shown of all groups, while the location filter is active.'''
        if not self._location_filter_active:
            return ""
        group = self.file_groups.get(actual_group_index, {})
        counts = location_counts(group, self._location_base_dir(), self.location_filter)
        return "\n" + format_location_counts(counts, self.location_filter) + "\n" + _(
            "{0} of {1} groups span locations").format(
                len(self.group_indexes), len(self._all_group_indexes))

    def preview_location_filter(self, location_filter: LocationFilter) -> LocationPreview:
        '''What location_filter would find in the current group results.'''
        groups = [self.file_groups[g] for g in self._all_group_indexes if g in self.file_groups]
        return preview_locations(groups, self._location_base_dir() or "", location_filter)

    def set_location_filter(self, location_filter: LocationFilter) -> None:
        '''
        Apply location_filter to the current group results and remember it
        for the compare's base directory. The group and file on screen stay
        current when they are still shown.
        '''
        self.location_filter = location_filter
        save_location_filter(self._location_base_dir(), location_filter)
        if not self._all_group_indexes:
            return
        current_group = current_file = None
        if 0 <= self.current_group_index < len(self.group_indexes):
            current_group = self.group_indexes[self.current_group_index]
            if 0 <= self.match_index < len(self.files_matched):
                current_file = self.files_matched[self.match_index]
        self._apply_location_view()
        self.current_group_index = (self.group_indexes.index(current_group)
                                    if current_group in self.group_indexes else 0)
        if self._in_group_complement_mode():
            # files_matched is the complement list; return_to_group_mode()
            # loads the group from the rebuilt view.
            return
        if not self._load_current_group():
            return
        if current_file in self.files_matched:
            self.match_index = self.files_matched.index(current_file)
        self._display_current_match()
        self._app_actions.refresh_masonry()

    def remove_file_from_hidden_groups(self, filepath: str) -> bool:
        '''
        Remove a moved or deleted file from a group hidden by the location
        filter, as _update_groups_for_removed_file does for shown groups
        (which it finds through group_indexes): a group left with one file is
        deleted. Returns True when the file was in a hidden group.
        '''
        shown = set(self.group_indexes)
        group_index = next((g for g, group in self.file_groups.items()
                            if g not in shown and filepath in group), None)
        if group_index is None:
            return False
        group = self.file_groups[group_index]
        self.files_grouped = {
            k: v for k, v in self.files_grouped.items() if v[0] != group_index}
        if len(group) < 3:
            del self.file_groups[group_index]
            compare_result = getattr(self._compare, "compare_result", None)
            if compare_result is not None:
                compare_result.prune_stale_supergroups(
                    active_group_indexes=set(self.file_groups.keys()))
        else:
            del group[filepath]
        return True

    def page_down(self, half_length=False):
        paging_length = self._get_paging_length(half_length=half_length)
        test_cursor = self.match_index + paging_length
        if test_cursor >= len(self.files_matched):
            test_cursor = 0
        self.match_index = test_cursor
        return self.current_match()

    def page_up(self, half_length=False):
        paging_length = self._get_paging_length(half_length=half_length)
        test_cursor = self.match_index - paging_length
        if test_cursor < 0:
            test_cursor = -1
        self.match_index = test_cursor
        return self.current_match()

    def _get_paging_length(self, half_length=False):
        divisor = 20 if half_length else 10
        paging_length = int(len(self.files_matched) / divisor)
        if paging_length > 200:
            return 200
        if paging_length == 0:
            return 1
        return paging_length

    def select_series(self, start_media, end_file):
        if start_media not in self.files_matched:
            raise Exception('Start file not in list of matches')
        if end_file not in self.files_matched:
            raise Exception('End file not in list of matches')
        start_index = self.files_matched.index(start_media)
        end_index = self.files_matched.index(end_file)
        if start_index > end_index:
            selected = self.files_matched[end_index:start_index+1]
        else:
            selected = self.files_matched[start_index:end_index+1]
        return selected

    def _requires_new_compare(self, base_dir, is_group=False):
        if self._compare is None:
            return True
        if self._compare.base_dir != base_dir:
            return True
        if self.compare_mode != self._compare.COMPARE_MODE:
            return True
        if is_group:
            result = getattr(self._compare, "compare_result", None)
            applied = getattr(result, "applied_group_sort", None)
            if applied is not None and applied != config.compare_group_sort:
                return True
        return False

    def run(self, args=CompareArgs()):
        get_new_data = True
        self._invalidate_removal_undo_snapshot()
        self.current_group_index = 0
        self.current_group = None
        self.max_group_index = 0
        self.group_indexes = []
        self._all_group_indexes = []
        self._location_filter_active = False
        self.files_matched = []
        self.match_index = 0
        self.search_media_path = args.search_media_path

        if self._requires_new_compare(args.base_dir, is_group=args.not_searching()):
            self._app_actions._set_label_state(Utils._wrap_text_to_fit_length(
                _("Gathering media data... setup may take a while depending on number of files involved."), 30))
            self.new_compare(args)
        else:
            assert self._compare is not None
            get_new_data = self._compare.args._is_new_data_request_required(args)
            self._compare.args = args
            self._compare.sync_search_state()
            self._compare.set_similarity_threshold(args.threshold)
            self._compare.print_settings()

        if self._compare is None:
            raise Exception("No compare object created")
        
        if not self._compare.is_runnable():
            raise Exception(f"Compare object of type {type(self._compare)} is not runnable, please see log and validate configuration.")

        if self._compare.is_run_search:
            self._app_actions.set_mode(Mode.SEARCH, do_update=False)
            self._app_actions._set_toggled_view_matches()
        else:
            if args.mode == Mode.SEARCH:
                res = self._app_actions.alert(_("Confirm group run"),
                                 _("Search mode detected, please confirm switch to group mode before run. Group mode will take longer as all media in the base directory are compared."),
                                 kind="askokcancel")
                if not res:
                    return
            self._app_actions.set_mode(Mode.GROUP, do_update=False)

        if get_new_data:
            self._app_actions.toast(_("Gathering media data for comparison"))
            self._compare.get_files()
            self._compare.get_data()
            filter_stats = self._compare.data_filter_stats
            if filter_stats:
                excluded, total = filter_stats
                self._app_actions.toast(
                    _("Compare filters excluded {0} of {1} files").format(excluded, total))

        if args.not_searching():
            self.run_group(args)
        else:
            self.run_search()

    def new_compare(self, args):
        args.compare_mode = self.compare_mode
        if self.compare_mode == CompareMode.CLIP_EMBEDDING:
            self._compare = CompareEmbeddingClip(args)
        elif self.compare_mode == CompareMode.COLOR_MATCHING:
            self._compare = CompareColors(args, use_thumb=True)
        elif self.compare_mode == CompareMode.COLOR_HISTOGRAM:
            self._compare = CompareColorHistogram(args)
        elif self.compare_mode == CompareMode.SIGLIP_EMBEDDING:
            self._compare = CompareEmbeddingSiglip(args)
        elif self.compare_mode == CompareMode.FLAVA_EMBEDDING:
            self._compare = CompareEmbeddingFlava(args)
        elif self.compare_mode == CompareMode.ALIGN_EMBEDDING:
            self._compare = CompareEmbeddingAlign(args)
        elif self.compare_mode == CompareMode.XVLM_EMBEDDING:
            self._compare = CompareEmbeddingXVLM(args)
        elif self.compare_mode == CompareMode.LAION_EMBEDDING:
            self._compare = CompareEmbeddingLaion(args)
        elif self.compare_mode == CompareMode.EVA_CLIP_EMBEDDING:
            self._compare = CompareEmbeddingEvaClip(args)
        elif self.compare_mode == CompareMode.METACLIP_EMBEDDING:
            self._compare = CompareEmbeddingMetaClip(args)
        elif self.compare_mode == CompareMode.VJEPA2_EMBEDDING:
            self._compare = CompareEmbeddingVJepa2(args)
        elif self.compare_mode == CompareMode.FACE_EMBEDDING:
            self._compare = CompareEmbeddingFace(args)
        elif self.compare_mode == CompareMode.PROMPTS:
            self._compare = ComparePrompts(args)
        elif self.compare_mode == CompareMode.PROMPTS_EXACT:
            self._compare = ComparePromptsExact(args)
        elif self.compare_mode == CompareMode.SIZE:
            self._compare = CompareSize(args)
        elif self.compare_mode == CompareMode.MODELS:
            self._compare = CompareModels(args)
        elif self.compare_mode == CompareMode.AUDIO_CLAP_EMBEDDING:
            self._compare = CompareEmbeddingAudioClap(args)
        else:
            raise Exception(f"Unhandled compare mode: {self.compare_mode}")

    def run_search(self) -> None:
        assert self._compare is not None
        self._app_actions._set_label_state(Utils._wrap_text_to_fit_length(_("Searching media..."), 30))
        self.files_grouped = self._compare.run_search()
        self.file_groups = deepcopy(self.files_grouped)

        if len(self.files_grouped[0]) == 0:
            self.has_media_matches = False
            self._app_actions._set_label_state(_("Set a directory and search file or search text."))
            self._app_actions.alert(_("No Match Found"), _("None of the files match the search filters with current settings."))
            self.group_indexes = []
            self._app_actions.refresh_masonry()
            return

        reverse = self.compare_mode.is_embedding()
        for f in sorted(self.files_grouped[0], key=lambda f: self.files_grouped[0][f], reverse=reverse):
            self.files_matched.append(f)

        self.group_indexes = [0]
        self.current_group_index = 0
        self.max_group_index = 0
        self.match_index = 0
        self.has_media_matches = True
        self._app_actions._set_label_state(Utils._wrap_text_to_fit_length(
            _("{0} possibly related media found.").format(len(self.files_matched)), 30))

        self._app_actions._add_buttons_for_mode()
        self._app_actions.create_media(self.files_matched[self.match_index])
        self._app_actions.refresh_masonry()

    def run_group(self, args=CompareArgs()) -> None:
        assert self._compare is not None
        self._app_actions._set_label_state(Utils._wrap_text_to_fit_length(
            _("Running media comparisons..."), 30))
        self.files_grouped, self.file_groups = self._compare.run(store_checkpoints=args.store_checkpoints)

        if len(self.files_grouped) == 0:
            self.has_media_matches = False
            self._app_actions._set_label_state(_("Set a directory and search file."))
            self._app_actions.alert(_("No Groups Found"), _("None of the files can be grouped with current settings."))
            self.group_indexes = []
            self._app_actions.refresh_masonry()
            return

        self.location_filter = load_location_filter(self._compare.base_dir)
        group_order = self._compare.compare_result.build_sorted_group_indexes(
            self.file_groups, reverse=(config.compare_group_sort == Sort.DESC)
        )
        self.group_indexes = list(group_order)
        self._compare.compare_result.applied_group_sort = config.compare_group_sort
        self.max_group_index = max(self.file_groups.keys())
        self._app_actions._add_buttons_for_mode()
        self.current_group_index = 0

        if args.find_duplicates:
            self.file_groups = {}
            self._set_group_order([])
            duplicates = self._compare.get_probable_duplicates()
            if len(duplicates) == 0:
                self.has_media_matches = False
                self._app_actions._set_label_state(_("Set a directory and search file."))
                self._app_actions.alert(_("No Duplicates Found"), _("None of the files appear to be duplicates based on the current settings."))
                # group_indexes was already cleared above; refresh keeps masonry visible but empty
                self._app_actions.refresh_masonry()
                return
            self._app_actions.set_mode(Mode.DUPLICATES, do_update=True)
            logger.info("Probable duplicates:")
            pprint.pprint(duplicates, width=160)
            duplicate_group_count = 0
            for file1, file2 in duplicates:
                self.file_groups[duplicate_group_count] = {
                    file1: 0,
                    file2: 0
                }
                duplicate_group_count += 1
            self._set_group_order(range(duplicate_group_count))
            self.max_group_index = duplicate_group_count
            self.set_current_group()
            self._app_actions.refresh_masonry()
        else:
            self._set_group_order(group_order)
            has_found_stranded_group_members = False

            while len(self.file_groups[self.actual_group_index()]) == 1:
                has_found_stranded_group_members = True
                self.current_group_index += 1

            self.set_current_group()
            self._app_actions.refresh_masonry()
            if has_found_stranded_group_members:
                self._app_actions.alert(_("Stranded Group Members Found"), _("Some group members were left stranded by the grouping process."))

    def find_file_after_comparison(self, app_mode, search_text="", exact_match=False):
        if not search_text or search_text.strip() == "":
            return None, None
        file_group_map = self._get_file_group_map(app_mode)
        for file, group_indexes in file_group_map.items():
            if search_text == os.path.basename(file):
                return file, group_indexes
        if exact_match:
            return None, None
        search_text = search_text.lower()
        for file, group_indexes in file_group_map.items():
            if os.path.basename(file).lower().startswith(search_text):
                return file, group_indexes
        for file, group_indexes in file_group_map.items():
            if search_text in os.path.basename(file).lower():
                return file, group_indexes
        return None, None

    def _update_groups_for_removed_file(self, app_mode, group_index, match_index, set_group=True, show_next_media=None):
        '''
        After a file has been removed, delete the cached file path for it and
        remove the group if only one file remains in that group.

        NOTE: This would be more complex if there was not a guarantee groups are disjoint.
        '''
        if config.debug:
            logger.debug(f"Updating groups for removed file {match_index} in group {group_index}")
        actual_index = self.group_indexes[group_index]
        if set_group or group_index == self.current_group_index:
            files_matched = self.files_matched
            set_group = True
            if config.debug and app_mode != Mode.SEARCH:
                logger.debug("setting group")
        else:
            files_matched = []
            group = self.file_groups[actual_index]
            for f in self._get_sorted_file_matches(group, app_mode):
                files_matched.append(f)

        if len(files_matched) < 3:
            if app_mode not in (Mode.GROUP, Mode.DUPLICATES):
                return

            # remove this group as it will only have one file
            if app_mode != Mode.SEARCH:
                self.files_grouped = {
                    k: v for k, v in self.files_grouped.items() if v[0] != actual_index}
            del self.file_groups[actual_index]
            del self.group_indexes[group_index]
            self._compare.compare_result.prune_stale_supergroups(active_group_indexes=set(self.file_groups.keys()))
            if group_index < self.current_group_index:
                self.current_group_index -= 1

            if len(self.file_groups) == 0:
                self._app_actions.alert(_("No More Groups"),
                           _("There are no more media groups remaining for this directory and current filter settings."))
                self.current_group_index = 0
                self.current_supergroup_index = 0
                self.files_grouped = {}
                self.file_groups = {}
                self.match_index = 0
                self.files_matched = []
                self.group_indexes = []
                self._all_group_indexes = []
                self._location_filter_active = False
                self._app_actions.set_mode(Mode.BROWSE)
                self._app_actions._set_label_state(_("Set a directory to run comparison."))
                self._app_actions.show_next_media()
                return
            elif not self.group_indexes:
                # The last group shown went; the rest were hidden by the
                # location filter.
                self._show_all_groups()
            elif group_index == len(self.group_indexes):
                self.current_group_index = 0

            if set_group:
                self.set_current_group()
        else:
            filepath = files_matched[match_index]
            # logger.debug(f"Filepath from update_groups: {filepath}")
            if app_mode != Mode.SEARCH:
                self.files_grouped = {
                    k: v for k, v in self.files_grouped.items() if v[0] != actual_index}
            del files_matched[match_index]
            del self.file_groups[actual_index][filepath]

            if set_group:
                if self.match_index == len(self.files_matched):
                    self.match_index = 0
                elif self.match_index > match_index:
                    self.match_index -= 1

                if show_next_media is not None:
                    self._request_repaint()
                    self._app_actions.release_media_canvas()
                    media = self._get_prev_media() if show_next_media == Direction.BACKWARD else self.current_match()
                    self._app_actions.create_media(media)
                elif hasattr(self._app_actions, "restart_slideshow_timer_after_interaction"):
                    # The removed file wasn't the one on screen, so the display
                    # isn't changing -- but give the slideshow interval a fresh
                    # countdown so time spent on the mark/move action doesn't
                    # count against it (see media_navigator.py's method of the
                    # same name for the BROWSE-mode equivalent).
                    self._app_actions.restart_slideshow_timer_after_interaction()

    def follow_rename(self, rename: PathRename) -> None:
        """
        Keep a renamed file in its group or matches, with the same score and
        position.

        The stored checkpoint is deleted: its groups refer to positions in a
        file list sorted by name, which the new name can change.
        """
        rename.in_list(self.hidden_media)
        rename.in_list(self.files_matched)
        follow_rename_in_groups(rename, self.files_grouped, self.file_groups)
        self.search_media_path = rename.apply(self.search_media_path)
        self.negative_search_media_path = rename.apply(self.negative_search_media_path)
        if self._compare is None:
            return
        if self._compare.lists_file(rename):
            # Before the compare follows: a file-list compare's checkpoint
            # name depends on the listed paths.
            self._remove_stored_result()
            if self._removal_undo_snapshot is not None:
                self._removal_undo_snapshot.follow_rename(rename)
        self._compare.follow_rename(rename)

    def update_compare_for_readded_file(self, readded_file):
        self._compare.readd_files([readded_file])

    def _file_in_group_state(self, filepath: str) -> bool:
        if filepath in self.files_matched:
            return True
        return any(filepath in group for group in self.file_groups.values())

    def capture_removal_undo_snapshot(self, removed_files, app_mode) -> None:
        """Snapshot group state before a move-out removal is applied.

        Called only for move-based removals (never deletes), before
        _update_groups_for_removed_file / _sync_result_after_deletion /
        remove_from_groups mutate anything. If the move is later undone,
        maybe_restore_removal_undo_snapshot() reverses the result change.

        Removals that don't touch any file in the current group state are
        ignored so they can't clobber a still-restorable snapshot (e.g. the
        refresh triggered by the file actions window undoing a move whose
        files live outside this compare's base directory).
        """
        if self._compare is None or not removed_files:
            return
        relevant_files = [f for f in removed_files if self._file_in_group_state(f)]
        if not relevant_files:
            return
        compare_result = getattr(self._compare, "compare_result", None)
        checkpoint_existed = os.path.exists(self._checkpoint_path())
        self._removal_undo_snapshot = RemovalUndoSnapshot(
            relevant_files, app_mode, self, compare_result, checkpoint_existed)
        logger.info("Captured compare state snapshot before removal of %s file(s)",
                    len(relevant_files))

    def maybe_restore_removal_undo_snapshot(self) -> Optional[RemovalUndoSnapshot]:
        """Restore pre-removal group state once every snapshot file exists again.

        A move-out that was undone (Ctrl+Z, file actions window, or even a
        manual move back in the OS file manager) puts the files back in the
        base directory; when all of them are present again, the wrapper state,
        CompareResult, and on-disk checkpoint are restored to their pre-move
        values and the files are re-added to the compare data. Returns the
        consumed snapshot when a restore happened, else None.
        """
        snap = self._removal_undo_snapshot
        if snap is None or self._compare is None:
            return None
        if self._compare.base_dir != snap.base_dir:
            self._removal_undo_snapshot = None
            return None
        if not all(os.path.exists(f) for f in snap.removed_files):
            return None
        self._removal_undo_snapshot = None
        try:
            self._compare.readd_files(list(snap.removed_files))
        except Exception as exc:
            logger.error(_("Failed to re-add returned files to compare data: {0}").format(exc))
        self.files_grouped = snap.files_grouped
        self.file_groups = snap.file_groups
        self.files_matched = snap.files_matched
        self.group_indexes = snap.group_indexes
        self._all_group_indexes = snap.all_group_indexes
        self._location_filter_active = snap.location_filter_active
        self.current_group_index = snap.current_group_index
        self.current_supergroup_index = snap.current_supergroup_index
        self.match_index = snap.match_index
        self.max_group_index = snap.max_group_index
        self.has_media_matches = snap.has_media_matches
        try:
            self.current_group = self.file_groups[self.group_indexes[self.current_group_index]]
        except (IndexError, KeyError):
            self.current_group = None
        compare_result = getattr(self._compare, "compare_result", None)
        if compare_result is not None and snap.result_file_groups is not None:
            compare_result.files_grouped = snap.result_files_grouped
            compare_result.file_groups = snap.result_file_groups
            compare_result.supergroups = snap.result_supergroups
            compare_result._dir_files_hash = snap.result_dir_files_hash
            if snap.checkpoint_existed:
                try:
                    compare_result.store()
                except Exception as exc:
                    logger.error(_("Failed to store restored compare result: {0}").format(exc))
        logger.info(
            _("Restored compare state for {0} file(s) moved back to {1}").format(len(snap.removed_files), snap.base_dir)
        )
        return snap

    def _checkpoint_path(self) -> str:
        """On-disk CompareResult checkpoint path for the current compare,
        including its data-filter key."""
        return CompareResult.cache_path(
            self._compare.base_dir,
            getattr(self._compare, "COMPARE_MODE", None),
            getattr(self._compare, "checkpoint_filter_key", None),
        )

    def _invalidate_removal_undo_snapshot(self) -> None:
        self._removal_undo_snapshot = None

    def _sync_result_after_deletion(self, filepath: str) -> None:
        """Update the on-disk CompareResult checkpoint to reflect a deleted file.

        Silently no-ops when no compare object exists, no checkpoint has been
        written to disk, or any part of the update fails.
        """
        if self._compare is None:
            return
        compare_result = getattr(self._compare, "compare_result", None)
        if compare_result is None:
            return
        cache_path = self._checkpoint_path()
        if not os.path.exists(cache_path):
            return

        compare_result.file_groups = {
            idx: dict(group) for idx, group in self.file_groups.items()
        }
        try:
            removed_index = compare_result._dir_files_hash.index(filepath)
            del compare_result._dir_files_hash[removed_index]
        except (ValueError, AttributeError):
            removed_index = None
        if self._compare.is_run_search:
            # Search-mode files_grouped is keyed by filepath with a plain score
            # value (not a (group_index, score) tuple), so just drop the deleted
            # file's own entry rather than indexing into the score with v[0].
            compare_result.files_grouped.pop(filepath, None)
        else:
            # Group-mode keys are indexes into the stored file list, which just
            # lost an entry: drop the deleted file's key and shift later ones
            # down, or a reload would read them against the wrong files (and
            # reject the checkpoint once the last index is out of range).
            active_group_indexes = set(self.file_groups.keys())
            compare_result.files_grouped = {
                (k - 1 if removed_index is not None and k > removed_index else k): v
                for k, v in compare_result.files_grouped.items()
                if k != removed_index and v[0] in active_group_indexes
            }
        compare_result.prune_stale_supergroups()
        try:
            compare_result.store()
        except Exception as exc:
            logger.error(
                _("Failed to update compare result after deletion of {0}: {1}").format(filepath, exc)
            )

    def _remove_stored_result(self) -> None:
        """Delete the on-disk CompareResult checkpoint for this compare session."""
        if self._compare is None:
            return
        cache_path = self._checkpoint_path()
        try:
            if os.path.exists(cache_path):
                os.remove(cache_path)
        except Exception as exc:
            logger.error(_("Failed to remove stored compare result: {0}").format(exc))

    def get_grouped_filepaths(self, app_mode) -> list:
        """Return all comparison files ordered group-by-group.

        Files are ordered by group (in group_indexes order), then by similarity
        score within each group. This flat list is the correct display order for
        the masonry grid in compare mode.
        """
        return list(self._get_file_group_map(app_mode).keys())

    def get_file_group_for_filepath(self, filepath: str, app_mode) -> Optional[tuple]:
        """Return (group_display_idx, file_idx_within_group) for a filepath, or None."""
        return self._get_file_group_map(app_mode).get(filepath)

    def _get_file_group_map(self, app_mode):
        if app_mode == Mode.BROWSE:
            raise Exception("Cannot get file group map in Browse mode")
        group_map = {}
        for group_count in range(len(self.group_indexes)):
            group_index = self.group_indexes[group_count]
            group = self.file_groups[group_index]
            group_file_count = 0
            for f in self._get_sorted_file_matches(group, app_mode):
                group_map[f] = (group_count, group_file_count)
                group_file_count += 1
        return group_map

    def _get_sorted_file_matches(self, group, app_mode):
        return self._sorted_group_files(group, app_mode)

    def _sorted_group_files(self, group, app_mode=None) -> list:
        '''
        A group's files in display order. Both _load_current_group (the
        current group's files_matched) and _get_file_group_map (removal and
        masonry positions) order through here, so a file's position means the
        same in both.
        '''
        if app_mode == Mode.SEARCH and self.compare_mode.is_embedding():
            return sorted(group, key=lambda f: group[f], reverse=True)
        if self._location_filter_active:
            base_dir = self._location_base_dir()
            return sorted(group, key=lambda f: (
                location_key(f, base_dir, self.location_filter), group[f]))
        return sorted(group, key=lambda f: group[f])
