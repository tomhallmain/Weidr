import os
import sys
from contextlib import contextmanager
from typing import Tuple, Optional, Callable

from Weidr.files.file_action import FileAction
from Weidr.files.file_interceptor_rules_manager import FileInterceptorRulesManager
from Weidr.image.frame_cache import FrameCache
from Weidr.image.image_ops import ImageOps
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.config import config
from Weidr.utils.constants import ActionType
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename
from Weidr.utils.translations import _, compare_running_warn, marks_transfer_running_warn
from Weidr.utils.utils import Utils
logger = get_logger("marked_files")


class MarkedFiles():
    file_marks = []
    mark_cursor = -1
    mark_target_dirs = []
    previous_marks = []
    # The FileAction of the transfer that filled previous_marks; its new_files
    # pair index for index with previous_marks. Undo acts on this, not on
    # FileAction.action_history[0], which deletes, image ops and automated
    # moves also write to.
    previous_action = None
    last_moved_image = None
    last_set_target_dir = None
    file_browser = None # a file browser for test_is_in_directory

    # For file operations that take a while because they involve many files, pressing Ctrl+Z while they are
    # running should not attempt to undo the action before the currently running one.
    is_performing_action = False
    is_cancelled_action = False
    # Set by processing_marks(): the marks are worked through outside of a transfer.
    is_processing_marks = False
    # Set by AppWindow.closeEvent when the window is closed during a running transfer.
    # _ask_keep_partial_progress checks this and auto-keeps without showing a dialog.
    is_shutdown_requested = False

    # Track if GIMP was opened in the last action (for delete source file check)
    gimp_opened_in_last_action = False

    # Unable to undo a delete action.
    delete_lock = False
    # Per-target preference: True means this target requires GUI mode
    # (prevents accidental non-GUI quick targeting).
    mark_target_require_gui = {}

    @staticmethod
    def follow_rename(rename: PathRename) -> None:
        """Keep a renamed file's mark at its position, and the records Ctrl+Z
        and Go To Last Moved use pointing at it."""
        if rename.in_list(MarkedFiles.file_marks):
            MarkedFiles.file_marks[:] = list(dict.fromkeys(MarkedFiles.file_marks))
        rename.in_list(MarkedFiles.previous_marks)
        if MarkedFiles.previous_action is not None:
            rename.in_list(MarkedFiles.previous_action.new_files)
        MarkedFiles.last_moved_image = rename.apply(MarkedFiles.last_moved_image)

    @staticmethod
    def is_transfer_running() -> bool:
        """True while a marks move/copy transfer is in progress."""
        return MarkedFiles.is_performing_action

    @staticmethod
    @contextmanager
    def processing_marks():
        """Mark a deletion of the marked files, or several transfers of the
        same marks, as running. Their progress dialog blocks one window only,
        so the others stay usable meanwhile."""
        before = MarkedFiles.is_processing_marks
        MarkedFiles.is_processing_marks = True
        try:
            yield
        finally:
            MarkedFiles.is_processing_marks = before

    @staticmethod
    def guard_mark_mutation(app_actions=None, action_label: Optional[str] = None) -> bool:
        """
        Return True if mark-list mutations are allowed.

        While a transfer runs, mutations are blocked so the snapshot used for
        I/O cannot race with keyboard shortcuts or other windows.
        """
        if not MarkedFiles.is_performing_action:
            return True
        if app_actions is not None:
            app_actions.warn(
                marks_transfer_running_warn(action_label or _("change marks"))
            )
        return False

    @staticmethod
    def load_target_dirs():
        MarkedFiles.set_target_dirs(app_info_cache.get_meta("marked_file_target_dirs", default_val=[]))
        MarkedFiles.set_target_dir_require_gui(
            app_info_cache.get_meta("marked_file_target_require_gui", default_val={})
        )

    @staticmethod
    def set_target_dirs(target_dirs):
        MarkedFiles.mark_target_dirs = target_dirs
        for d in MarkedFiles.mark_target_dirs[:]:
            if not os.path.isdir(d):
                # The external drive this reference is pointing to may not be mounted, might still be valid
                if sys.platform == "win32" and not d.startswith("C:\\"):
                    base_dir = os.path.split("\\")[0] + "\\"
                    if not os.path.isdir(base_dir):
                        continue
                MarkedFiles.mark_target_dirs.remove(d)
                logger.warning(_("Removed stale target directory reference: {0}").format(d))
        MarkedFiles._cleanup_target_dir_require_gui()

    @staticmethod
    def store_target_dirs():
        app_info_cache.set_meta("marked_file_target_dirs", MarkedFiles.mark_target_dirs)
        app_info_cache.set_meta(
            "marked_file_target_require_gui", MarkedFiles.mark_target_require_gui
        )

    @staticmethod
    def _normalize_target_dir(dirpath: Optional[str]) -> str:
        if not dirpath:
            return ""
        return os.path.normcase(os.path.normpath(dirpath))

    @staticmethod
    def set_target_dir_require_gui(target_require_gui) -> None:
        """
        Accept a raw cache payload and keep only valid/known target directories.
        """
        if not isinstance(target_require_gui, dict):
            target_require_gui = {}
        normalized_payload = {}
        for dirpath, is_required in target_require_gui.items():
            if not isinstance(dirpath, str):
                continue
            normalized_payload[MarkedFiles._normalize_target_dir(dirpath)] = bool(is_required)
        MarkedFiles.mark_target_require_gui = normalized_payload
        MarkedFiles._cleanup_target_dir_require_gui()

    @staticmethod
    def _cleanup_target_dir_require_gui() -> None:
        valid_dirs = {
            MarkedFiles._normalize_target_dir(d)
            for d in MarkedFiles.mark_target_dirs
        }
        for dirpath in list(MarkedFiles.mark_target_require_gui.keys()):
            if dirpath not in valid_dirs:
                del MarkedFiles.mark_target_require_gui[dirpath]

    @staticmethod
    def is_target_dir_require_gui(dirpath: Optional[str]) -> bool:
        normalized = MarkedFiles._normalize_target_dir(dirpath)
        if normalized == "":
            return False
        return bool(MarkedFiles.mark_target_require_gui.get(normalized, False))

    @staticmethod
    def set_single_target_require_gui(dirpath: Optional[str], require_gui: bool) -> None:
        normalized = MarkedFiles._normalize_target_dir(dirpath)
        if normalized == "":
            return
        if require_gui:
            MarkedFiles.mark_target_require_gui[normalized] = True
        elif normalized in MarkedFiles.mark_target_require_gui:
            del MarkedFiles.mark_target_require_gui[normalized]

    @staticmethod
    def add_mark_if_not_present(filepath, app_actions=None):
        """
        Add a file to the marks list if it's not already present.
        Returns True if the file was added, False if it was already present.
        """
        if not MarkedFiles.guard_mark_mutation(app_actions, _("add mark")):
            return False
        if filepath not in MarkedFiles.file_marks:
            MarkedFiles.file_marks.append(filepath)
            return True
        return False

    @staticmethod
    def toggle_mark(filepath, app_actions=None) -> bool:
        """Add filepath to the mark list if absent, remove it if present.

        Returns True if the file is now marked, False if it was just removed.
        Raises if marks are locked: a transfer is running (guard_mark_mutation
        already warns via app_actions in that case), or a delete is still
        settling (delete_file_static sets delete_lock; callers that just
        deleted the file being toggled would otherwise race the cursor/group
        updates that follow it).
        """
        if not MarkedFiles.guard_mark_mutation(app_actions, _("toggle mark")):
            raise Exception(_("Marks are locked while a transfer is in progress."))
        if MarkedFiles.delete_lock:
            raise Exception(_("Marks are locked while a delete is settling."))
        if filepath in MarkedFiles.file_marks:
            MarkedFiles.file_marks.remove(filepath)
            if MarkedFiles.mark_cursor >= len(MarkedFiles.file_marks):
                MarkedFiles.mark_cursor = -1
            return False
        MarkedFiles.file_marks.append(filepath)
        return True

    @staticmethod
    def set_marks_from_downstream_related_images(media_path, base_dir, app_actions, action_label=None):
        """Replace the marks with the files in *base_dir* derived from *media_path*.

        Returns (downstream, marks_set). downstream is the files found, or None
        when there are none; marks_set is False when nothing was found or a
        transfer is running (guard_mark_mutation warns via app_actions), and
        the marks are left alone in both cases.
        """
        from Weidr.files.related_image import get_downstream_related_images

        downstream = get_downstream_related_images(
            media_path, base_dir, app_actions, force_refresh=True
        )
        if downstream is None:
            return None, False
        if not MarkedFiles.guard_mark_mutation(app_actions, action_label):
            return downstream, False
        MarkedFiles.file_marks = downstream
        return downstream, True

    @staticmethod
    def advance_mark_cursor(backward=False):
        """Move mark_cursor to the next (or previous) marked file.

        Wraps to the first mark once past the end, and to the last mark once
        before the start (including from the -1 "no mark visited yet"
        sentinel). Raises if there are no marks set.

        Returns (the resolved file, whether the cursor wrapped forward this
        call).
        """
        if len(MarkedFiles.file_marks) == 0:
            raise Exception(_("No marks set."))
        MarkedFiles.mark_cursor += -1 if backward else 1
        wrapped = MarkedFiles.mark_cursor >= len(MarkedFiles.file_marks)
        if wrapped:
            MarkedFiles.mark_cursor = 0
        elif MarkedFiles.mark_cursor < 0:
            MarkedFiles.mark_cursor = len(MarkedFiles.file_marks) - 1
        return MarkedFiles.file_marks[MarkedFiles.mark_cursor], wrapped

    @staticmethod
    def add_series(files, app_actions=None) -> int:
        """Add every file in *files* to the mark list that isn't already
        present. Returns how many were actually added.
        """
        if not MarkedFiles.guard_mark_mutation(app_actions, _("add marks from group")):
            raise Exception(_("Marks are locked while a transfer is in progress."))
        added = 0
        for filepath in files:
            if filepath not in MarkedFiles.file_marks:
                MarkedFiles.file_marks.append(filepath)
                added += 1
        return added

    @staticmethod
    def set_delete_lock(delete_lock=True):
        MarkedFiles.delete_lock = delete_lock

    @staticmethod
    def delete_file_static(
        filepath: str,
        app_actions,
        toast: bool = True,
        manual_delete: bool = True,
        is_directory: bool = False,
    ) -> bool:
        """
        Delete a file or directory from disk, respecting the trash-folder config,
        and record the action in FileAction history. Qt-free: notifications go
        through app_actions, so this is usable by the GUI (FileOpsController
        delegates here) and by a headless agent alike -- one code path, not two.

        Also invalidates any pending removal-undo snapshot via app_actions: a
        delete can't be undone, so a stale snapshot could otherwise restore
        group entries for a file that no longer exists. Headless with no
        compare in progress, this is a no-op.

        Returns True if the file ended up deleted (trashed or removed), False if
        every attempt failed.
        """
        MarkedFiles.set_delete_lock()
        app_actions.invalidate_removal_undo_snapshot()

        if toast and manual_delete:
            item_name = os.path.basename(filepath)
            message = (
                _("Removing directory: {0}") if is_directory else _("Removing file: {0}")
            ).format(item_name)
            app_actions.title_notify(message, action_type=ActionType.REMOVE_FILE)
        else:
            logger.info(f"Removing {'directory' if is_directory else 'file'}: {filepath}")

        rest_path = None
        if not is_directory and not config.delete_instantly and config.trash_folder is not None:
            rest_path = os.path.join(config.trash_folder, os.path.basename(filepath))

        try:
            Utils.remove_path(
                filepath,
                delete_instantly=config.delete_instantly,
                trash_folder=config.trash_folder,
                is_directory=is_directory,
            )
            if not is_directory:
                FileAction.add_delete_action(filepath, rest_path=rest_path, auto=not manual_delete)
            return True
        except Exception as e:
            logger.error(e)
            if config.delete_instantly:
                app_actions.alert(_("Warning"), _("Failed to delete item: {0}").format(str(e)))
                return False
            if config.trash_folder is not None:
                if is_directory:
                    msg = _("Failed to move directory to {0}. Double check the trash folder is set properly in config.json.").format(config.trash_folder)
                else:
                    msg = _("Failed to send file to {0}. Double check the trash folder is set properly in config.json.").format(config.trash_folder)
                app_actions.alert(_("Warning"), msg)
                return False
            if is_directory:
                app_actions.alert(
                    _("Warning"),
                    _("Failed to move directory to the trash. Either pip install send2trash "
                      "or set a specific trash folder in config.json."),
                )
                return False
            app_actions.alert(
                _("Warning"),
                _("Failed to send file to the trash, so it will be deleted. Either pip install "
                  "send2trash or set a specific trash folder in config.json."),
            )
            try:
                Utils.remove_path(filepath, delete_instantly=True, trash_folder=None, is_directory=is_directory)
                if not is_directory:
                    FileAction.add_delete_action(filepath, rest_path=None, auto=not manual_delete)
                return True
            except Exception as e2:
                logger.error(e2)
                app_actions.alert(_("Warning"), _("Failed to delete item: {0}").format(filepath))
                return False

    @staticmethod
    def clear_file_marks(app_actions) -> bool:
        """Empty the mark list. Returns False if a transfer blocked it."""
        if not MarkedFiles.guard_mark_mutation(app_actions, _("clear marks")):
            return False
        MarkedFiles.file_marks = []
        MarkedFiles.mark_cursor = -1
        app_actions.toast(_("Marks cleared."))
        return True

    @staticmethod
    def _paths_match(path_a: Optional[str], path_b: Optional[str]) -> bool:
        if not path_a or not path_b:
            return False
        try:
            if os.path.exists(path_a) and os.path.exists(path_b):
                return os.path.samefile(path_a, path_b)
        except Exception:
            pass
        norm_a = os.path.normcase(os.path.normpath(path_a))
        norm_b = os.path.normcase(os.path.normpath(path_b))
        return norm_a == norm_b

    @staticmethod
    def set_current_marks_from_previous(app_actions) -> None:
        if not MarkedFiles.guard_mark_mutation(
            app_actions, _("restore marks from previous")
        ):
            return
        for f in MarkedFiles.previous_marks:
            if f not in MarkedFiles.file_marks and os.path.exists(f):
                MarkedFiles.file_marks.append(f)
        app_actions.toast(
            _("Set current marks from previous.")
            + "\n"
            + _("Total set: {0}").format(len(MarkedFiles.file_marks))
        )

    @staticmethod
    def run_previous_action(app_actions, current_media=None, ui_class=None, progress_callback=None):
        previous_action = FileAction.get_history_action(start_index=0)
        if previous_action is None:
            return False, False
        if ui_class is None:
            raise Exception("ui_class is required to get the target directory for undo move marked files.")
        return MarkedFiles.move_marks_to_dir_static(app_actions,
                                             target_dir=previous_action.target,
                                             move_func=previous_action.action,
                                             single_image=(len(MarkedFiles.file_marks)==1),
                                             current_media=current_media,
                                             get_target_dir_callback=ui_class.get_target_directory,
                                             progress_callback=progress_callback,
                                             )

    @staticmethod
    def run_penultimate_action(app_actions, current_media=None, ui_class=None, progress_callback=None):
        penultimate_action = FileAction.get_history_action(start_index=1)
        if penultimate_action is None:
            return False, False
        if ui_class is None:
            raise Exception("ui_class is required to get the target directory for undo move marked files.")
        return MarkedFiles.move_marks_to_dir_static(app_actions,
                                             target_dir=penultimate_action.target,
                                             move_func=penultimate_action.action,
                                             single_image=(len(MarkedFiles.file_marks)==1),
                                             current_media=current_media,
                                             get_target_dir_callback=ui_class.get_target_directory,
                                             progress_callback=progress_callback,
                                             )

    @staticmethod
    def run_antepenultimate_action(app_actions, current_media=None, ui_class=None, progress_callback=None):
        antepenultimate_action = FileAction.get_history_action(start_index=2)
        if antepenultimate_action is None:
            return False, False
        if ui_class is None:
            raise Exception("ui_class is required to get the target directory for undo move marked files.")
        return MarkedFiles.move_marks_to_dir_static(app_actions,
                                             target_dir=antepenultimate_action.target,
                                             move_func=antepenultimate_action.action,
                                             single_image=(len(MarkedFiles.file_marks)==1),
                                             current_media=current_media,
                                             get_target_dir_callback=ui_class.get_target_directory,
                                             progress_callback=progress_callback,
                                             )

    @staticmethod
    def run_permanent_action(app_actions, current_media=None, ui_class=None, progress_callback=None):
        if not FileAction.permanent_action:
            app_actions.toast(_("NO_MARK_TARGET_SET"))
            return False, False
        if ui_class is None:
            raise Exception("ui_class is required to get the target directory for undo move marked files.")
        return MarkedFiles.move_marks_to_dir_static(app_actions,
                                             target_dir=FileAction.permanent_action.target,
                                             move_func=FileAction.permanent_action.action,
                                             single_image=(len(MarkedFiles.file_marks)==1),
                                             current_media=current_media,
                                             get_target_dir_callback=ui_class.get_target_directory,
                                             progress_callback=progress_callback,
                                             )

    @staticmethod
    def run_hotkey_action(app_actions, current_media=None, number=-1, shift_key_pressed=False, ui_class=None, progress_callback=None):
        assert number in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
        if number not in FileAction.hotkey_actions:
            app_actions.toast(_("NO_HOTKEY_ACTION_SET").format(number, number))
            return False, False
        if ui_class is None:
            raise Exception("ui_class is required to get the target directory for undo move marked files.")
        file_action = FileAction.hotkey_actions[number]
        return MarkedFiles.move_marks_to_dir_static(app_actions,
                                             target_dir=file_action.target,
                                             move_func=file_action.get_action(do_flip=shift_key_pressed),
                                             single_image=(len(MarkedFiles.file_marks)==1),
                                             current_media=current_media,
                                             get_target_dir_callback=ui_class.get_target_directory,
                                             progress_callback=progress_callback,
                                             )


    @staticmethod
    def _ask_keep_partial_progress(
        app_actions, is_moving: bool, target_dir: str, n_moved: int
    ) -> bool:
        """
        Return True to keep partial progress in place, False to revert everything.

        On app shutdown (is_shutdown_requested=True) the keep path is chosen
        automatically without showing a dialog, to avoid data loss.
        """
        if MarkedFiles.is_shutdown_requested:
            if is_moving:
                message = _("App shutdown during marks transfer; keeping {0} moved file(s).")
            else:
                message = _("App shutdown during marks transfer; keeping {0} copied file(s).")
            logger.warning(message.format(n_moved))
            return True
        action_verb = _("moved") if is_moving else _("copied")
        revert_verb = _("move back") if is_moving else _("delete")
        target_name = Utils.get_relative_dirpath(target_dir, levels=2)
        return bool(
            app_actions.alert(
                _("Transfer Stopped"),
                _(
                    "Stopped after {0} file(s) were {1} to:\n{2}\n\n"
                    "OK — keep the {0} {1} file(s) in place; "
                    "remaining stay marked for a follow-up run.\n"
                    "Cancel — {3} all {0} file(s) back to their original location."
                ).format(n_moved, action_verb, target_name, revert_verb),
                kind="askokcancel",
            )
        )

    @staticmethod
    def _commit_partial_transfer(
        app_actions,
        files_to_move: list,
        exceptions: dict,
        invalid_files: list,
        single_image: bool,
        action: "FileAction",
        target_dir: str,
        is_moving: bool,
    ) -> None:
        """
        Persist partial-transfer state when the user (or shutdown) elects to keep
        the files already moved rather than reverting them.

        * Records the partial action in history so Ctrl+Z can undo only what moved.
        * Leaves every file that was NOT yet moved (or failed) in file_marks so the
          user can run a follow-up transfer for the remainder.
        * Skips invalid (no-longer-existing) source files from the remaining marks.
        """
        n_moved = len(MarkedFiles.previous_marks)
        if n_moved == 0:
            return

        FileAction.update_history(action)
        MarkedFiles.last_set_target_dir = target_dir
        MarkedFiles.delete_lock = False

        moved_set = set(MarkedFiles.previous_marks)
        MarkedFiles.file_marks.clear()
        if not single_image:
            for f in files_to_move:
                if f not in moved_set and f not in invalid_files:
                    MarkedFiles.file_marks.append(f)
        if MarkedFiles.mark_cursor >= len(MarkedFiles.file_marks):
            MarkedFiles.mark_cursor = max(-1, len(MarkedFiles.file_marks) - 1)

        action_part2 = _("Moved") if is_moving else _("Copied")
        target_name = Utils.get_relative_dirpath(target_dir, levels=2)
        action_type = ActionType.MOVE_FILE if is_moving else ActionType.COPY_FILE
        message = _("{0} {1} file(s) to {2}. {3} remain marked.").format(
            action_part2, n_moved, target_name, len(MarkedFiles.file_marks)
        )
        logger.warning(message.replace("\n", " "))
        app_actions.title_notify(message, base_message=target_name, action_type=action_type)

        if is_moving:
            app_actions.refresh(removed_files=list(MarkedFiles.previous_marks))
        else:
            app_actions.refresh()
        app_actions.refocus()

    @staticmethod
    def move_marks_to_dir_static(
        app_actions,
        target_dir=None,
        move_func=Utils.move_file,
        files=None,
        single_image=False,
        current_media=None,
        get_target_dir_callback=None,
        progress_callback: Optional[Callable[[int, int], None]] = None,
    ) -> Tuple[bool, bool]:
        """
        Move or copy the marked files to the target directory.

        get_target_dir_callback is accepted for existing callers; nothing
        reads it.
        """
        is_moving = move_func == Utils.move_file
        if is_moving and app_actions is not None and app_actions.is_compare_running():
            app_actions.warn(compare_running_warn(_("move files")))
            return False, False

        if MarkedFiles.is_performing_action:
            if app_actions is not None:
                app_actions.warn(
                    marks_transfer_running_warn(_("move or copy marked files"))
                )
            return False, False

        files_to_move = list(files) if files is not None else list(MarkedFiles.file_marks)

        MarkedFiles.is_performing_action = True
        MarkedFiles.is_cancelled_action = False
        action_part1 = _("Moving") if is_moving else _("Copying")
        MarkedFiles.previous_marks.clear()
        action = FileAction(move_func, target_dir, files_to_move)
        MarkedFiles.previous_action = action
        try:
            return MarkedFiles._move_marks_to_dir_impl(
                app_actions=app_actions,
                target_dir=target_dir,
                move_func=move_func,
                files_to_move=files_to_move,
                single_image=single_image,
                current_media=current_media,
                progress_callback=progress_callback,
                is_moving=is_moving,
                action=action,
                action_part1=action_part1,
            )
        finally:
            MarkedFiles.is_performing_action = False

    @staticmethod
    def move_file_keeping_marks(app_actions, path: str, target_dir: str,
                                current_media: Optional[str] = None) -> bool:
        """
        Move one file to target_dir as a marks transfer (undoable, logged, and
        dropped from an open file list), leaving the marks and the last target
        directory as they were: a transfer otherwise clears every mark. True
        when the file moved.
        """
        if MarkedFiles.is_performing_action:
            # Warns and returns; the marks belong to the running transfer.
            MarkedFiles.move_marks_to_dir_static(app_actions, target_dir=target_dir, files=[path])
            return False
        kept = [m for m in MarkedFiles.file_marks if not MarkedFiles._paths_match(m, path)]
        cursor = MarkedFiles.mark_cursor
        last_target = MarkedFiles.last_set_target_dir
        action_before = MarkedFiles.previous_action
        try:
            MarkedFiles.move_marks_to_dir_static(
                app_actions, target_dir=target_dir, files=[path], single_image=True,
                current_media=current_media)
        finally:
            MarkedFiles.file_marks[:] = kept
            MarkedFiles.mark_cursor = min(cursor, len(kept) - 1)
            MarkedFiles.last_set_target_dir = last_target
        return (MarkedFiles.previous_action is not action_before
                and path in MarkedFiles.previous_marks)

    @staticmethod
    def _move_marks_to_dir_impl(
        app_actions,
        target_dir,
        move_func,
        files_to_move,
        single_image,
        current_media,
        progress_callback,
        is_moving,
        action,
        action_part1,
    ) -> Tuple[bool, bool]:
        some_files_already_present = False
        if len(files_to_move) > 1:
            logger.warning(
                _("{0} {1} files to directory: {2}").format(action_part1, len(files_to_move), target_dir)
            )
        exceptions = {}
        invalid_files = []
        set_last_moved_file = False
        files_done = 0
        total_files = len(files_to_move)
        for marked_file in files_to_move:
            if MarkedFiles.is_cancelled_action:
                break
            intercept = FileInterceptorRulesManager.apply(
                marked_file, target_dir, is_moving, app_actions
            )
            if intercept.blocked:
                exceptions[marked_file] = (
                    intercept.block_message,
                    os.path.join(target_dir, os.path.basename(marked_file)),
                )
                files_done += 1
                if progress_callback is not None:
                    progress_callback(files_done, total_files)
                continue
            # Resolve source path for SVG: move/copy either the SVG or the generated PNG per config
            source_path = marked_file
            moved_svg_as_png = False
            if intercept.transformed_source:
                # An interceptor transform owns the payload; the SVG substitution
                # below would otherwise replace it with the cached render.
                source_path = intercept.transformed_source
            elif config.enable_svgs and marked_file.lower().endswith(".svg"):
                cached_png = FrameCache.get_cached_path(marked_file)
                if cached_png and os.path.isfile(cached_png):
                    if config.marked_file_svg_move_type == "png":
                        if is_moving and MarkedFiles._paths_match(current_media, marked_file) and app_actions:
                            app_actions.release_media_canvas()
                        source_path = cached_png
                        moved_svg_as_png = True
                    elif is_moving:
                        # Move SVG: release media and remove temp PNG so we don't hold handles
                        if MarkedFiles._paths_match(current_media, marked_file) and app_actions:
                            app_actions.release_media_canvas()
                        FrameCache.remove_from_cache(marked_file, delete_temp_file=True)
            new_filename = os.path.join(target_dir, os.path.basename(source_path))
            if not set_last_moved_file:
                MarkedFiles.last_moved_image = new_filename
                set_last_moved_file = True
            success, result = MarkedFiles._process_single_file_operation(
                marked_file, target_dir, move_func, new_filename, current_media, app_actions,
                overwrite_existing=config.move_marks_overwrite_existing_file,
                source_path=source_path
            )

            if success:
                action.add_file(result)
                MarkedFiles.previous_marks.append(marked_file)
                FileInterceptorRulesManager.cleanup_after_move(
                    intercept, marked_file, app_actions
                )
                if moved_svg_as_png and is_moving:
                    FrameCache.remove_from_cache(marked_file, delete_temp_file=False)
                    if app_actions:
                        try:
                            MarkedFiles.delete_file_static(marked_file, app_actions, toast=False, manual_delete=False)
                        except Exception as e:
                            logger.warning(
                                _("Failed to remove SVG after moving PNG: {0} - {1}").format(marked_file, e)
                            )
            else:
                exceptions[marked_file] = (result, new_filename)  # result is error message
                if not os.path.exists(marked_file):
                    invalid_files.append(marked_file)
            files_done += 1
            if progress_callback is not None:
                progress_callback(files_done, total_files)
        if MarkedFiles.is_cancelled_action:
            MarkedFiles.is_cancelled_action = False
            logger.warning(_("Cancelled {0} to {1}").format(action_part1, target_dir))
            if MarkedFiles.previous_marks:
                if MarkedFiles._ask_keep_partial_progress(
                    app_actions, is_moving, target_dir, len(MarkedFiles.previous_marks)
                ):
                    MarkedFiles._commit_partial_transfer(
                        app_actions, files_to_move, exceptions, invalid_files,
                        single_image, action, target_dir, is_moving,
                    )
                else:
                    # Release session lock before undo; outer finally has not run yet and
                    # undo_move_marks treats is_performing_action as "cancel in-flight".
                    MarkedFiles.is_performing_action = False
                    MarkedFiles.undo_move_marks(app_actions)
            return False, False
        if len(exceptions) < len(files_to_move):
            FileAction.update_history(action)
            action_type = ActionType.MOVE_FILE if is_moving else ActionType.COPY_FILE
            target_dir_name = Utils.get_relative_dirpath(target_dir, levels=2)
            if is_moving:
                message = _("Moved {0} files to {1}").format(len(files_to_move) - len(exceptions), target_dir_name)
            else:
                message = _("Copied {0} files to {1}").format(len(files_to_move) - len(exceptions), target_dir_name)
            logger.warning(message.replace("\n", " "))
            app_actions.title_notify(message, base_message=target_dir_name, action_type=action_type)
            MarkedFiles.delete_lock = False
        exceptions_present = len(exceptions) > 0
        _hash_match_cache, _batch_delete_approved = MarkedFiles._prepare_batch_delete(
            exceptions, invalid_files, is_moving, target_dir, app_actions
        )
        if exceptions_present:
            logger.error(_("Failed to move some files:") if is_moving else _("Failed to copy some files:"))
            names_are_short = False
            matching_files = False
            content_matching_files = False
            # A copy: the content-match branch below deletes handled entries.
            for marked_file, exc_tuple in list(exceptions.items()):
                error_msg = exc_tuple[0]
                target_filepath = exc_tuple[1]
                logger.error(error_msg)
                if marked_file not in invalid_files:
                    if error_msg.startswith("File already exists"):
                        hashes_match = _hash_match_cache.get(
                            marked_file,
                            Utils.calculate_hash(marked_file) == Utils.calculate_hash(target_filepath),
                        )
                        if hashes_match:
                            matching_files = True
                            logger.info(f"File hashes match: {marked_file} <> {target_filepath}")
                            if is_moving and marked_file != target_filepath:
                                deleted = False
                                if _batch_delete_approved is not None:
                                    if _batch_delete_approved:
                                        deleted = MarkedFiles._auto_delete_source_file(marked_file, current_media, app_actions)
                                elif MarkedFiles._check_delete_source_file(marked_file, target_dir, target_filepath, app_actions):
                                    deleted = MarkedFiles._auto_delete_source_file(marked_file, current_media, app_actions)
                                if deleted:
                                    # Gone from the source, so it must not be re-marked
                                    # below as a file that failed to transfer.
                                    invalid_files.append(marked_file)
                        elif ImageOps.compare_image_content_without_exif(marked_file, target_filepath):
                            # Hash comparison failed, but check if image content is identical
                            # (different EXIF data but same visual content)
                            logger.info(f"File hashes differ but image content matches: {marked_file} <> {target_filepath}")
                            logger.info(
                                _(
                                    "Replacing target file with source file (source has more EXIF "
                                    "data)"
                                )
                            )
                            try:
                                # Replace target with source file (source has more information)
                                success, result = MarkedFiles._process_single_file_operation(
                                    marked_file, os.path.dirname(target_filepath), move_func, target_filepath, current_media, app_actions,
                                    overwrite_existing=True
                                )
                                if success:
                                    content_matching_files = True
                                    logger.info(
                                        _("Replaced target file with source: {0}").format(marked_file)
                                    )
                                    # Remove from exceptions since it was successfully handled
                                    del exceptions[marked_file]
                                    # Add to successful operations
                                    action.add_file(target_filepath)
                                    MarkedFiles.previous_marks.append(marked_file)
                                else:
                                    error_text = _("Failed to replace target file with source: {0} - {1}").format(marked_file, result)
                                    logger.warning(error_text)
                                    app_actions.title_notify(error_text)
                            except Exception as e:
                                error_text = _("Failed to replace target file with source: {0} - {1}").format(marked_file, e)
                                logger.warning(error_text)
                                app_actions.title_notify(error_text)
                        elif len(os.path.basename(marked_file)) < 13 and not names_are_short:
                            names_are_short = True
                        if not some_files_already_present:
                            some_files_already_present = True
                            # Copy first file path to clipboard if no matching files
                            if not matching_files:
                                try:
                                    app_actions.copy_media_path(target_filepath)
                                    logger.info(f"Copied first target file path to clipboard: {target_filepath}")
                                except Exception as e:
                                    logger.warning(
                                        _("Failed to copy file path to clipboard: {0}").format(e)
                                    )
            if some_files_already_present:
                if config.clear_marks_with_errors_after_move and not single_image:
                    logger.info(_("Cleared invalid marks by config option"))
                warning = _("Existing filenames match!")
                if matching_files:
                    warning += "\n" + _("WARNING: Exact file match.")
                if content_matching_files:
                    warning += "\n" + _("INFO: Target files with different EXIF data replaced.")
                if names_are_short:
                    warning += "\n" + _("WARNING: Short filenames.")
                app_actions.warn(warning)
        MarkedFiles._apply_file_marks_after_transfer(
            files_to_move, exceptions, invalid_files, single_image
        )
        if len(MarkedFiles.previous_marks) > 0:
            MarkedFiles.last_set_target_dir = target_dir
            if is_moving:
                app_actions.refresh(removed_files=list(MarkedFiles.previous_marks))
                # This move may itself be the undo of an earlier move-out (e.g.
                # the file actions window's Undo moves files back to their
                # original directory); restore compare state if it returned the
                # files of a pending removal-undo snapshot.
                app_actions.restore_compare_state_for_undone_move()
            else:
                app_actions.refresh()
            if not exceptions_present:
                app_actions.refocus()
        return some_files_already_present, exceptions_present

    @staticmethod
    def _apply_file_marks_after_transfer(
        files_to_move: list,
        exceptions: dict,
        invalid_files: list,
        single_image: bool,
    ) -> None:
        """Clear marks for the transferred snapshot and re-add paths that failed to move/copy."""
        MarkedFiles.file_marks.clear()
        if not config.clear_marks_with_errors_after_move and not single_image:
            for marked_file in files_to_move:
                if marked_file in exceptions and marked_file not in invalid_files:
                    MarkedFiles.file_marks.append(marked_file)
        if MarkedFiles.mark_cursor >= len(MarkedFiles.file_marks):
            MarkedFiles.mark_cursor = max(-1, len(MarkedFiles.file_marks) - 1)

    @staticmethod
    def _moved_pairs(action) -> list:
        """(source, new path) for the files this transfer moved: previous_marks
        and action.new_files are appended together, so they pair by index."""
        return list(zip(MarkedFiles.previous_marks, action.new_files))

    @staticmethod
    def undo_move_marks(app_actions, get_destination_dir_callback=None):
        """
        Undo the last marks transfer (MarkedFiles.previous_action): move each
        file back to the directory it was moved from, or remove the copies.
        get_destination_dir_callback(suggested_dir) -> dir instead moves every
        file into the one directory it returns.

        Pairs that fail and can be retried (the file is still in the target)
        stay in previous_marks/previous_action; then raises.
        """
        if MarkedFiles.is_performing_action:
            MarkedFiles.is_cancelled_action = True
            return
        if MarkedFiles.delete_lock:
            app_actions.warn(_("Cannot undo the last marked files move after a file was deleted."))
            return
        action = MarkedFiles.previous_action
        if action is None or not MarkedFiles.previous_marks:
            app_actions.toast(_("No marked files move or copy to undo."))
            return
        is_moving_back = action.action == Utils.move_file
        action_part1 = _("Moving back") if is_moving_back else _("Removing")
        target_dir = action.target
        # previous_marks holds source paths (e.g. foo.svg); new_files holds the
        # paths created in the target (foo.png if the generated PNG was moved).
        # Both are appended together on success; the fallback covers legacy
        # or edge cases where new_files falls short.
        pairs = [
            (source, action.new_files[i] if i < len(action.new_files)
             else os.path.join(target_dir, os.path.basename(source)))
            for i, source in enumerate(MarkedFiles.previous_marks)
        ]
        destination_dir = None
        if is_moving_back and get_destination_dir_callback is not None:
            destination_dir = get_destination_dir_callback(os.path.dirname(pairs[0][0]))
            if not destination_dir or not os.path.isdir(destination_dir):
                raise Exception(f"{action_part1} previously marked files failed: invalid directory {destination_dir}")
        logger.warning(
            _("Undoing action: {0} {1} files from directory:\n{2}").format(action_part1, len(pairs), target_dir)
        )
        exceptions = {}
        destinations = set()
        for source, new_file in pairs:
            try:
                if is_moving_back:
                    destination = destination_dir or os.path.dirname(source)
                    Utils.move_file(new_file, destination, overwrite_existing=config.move_marks_overwrite_existing_file)
                    destinations.add(destination)
                    logger.info(
                        _("Moved back file from {0} to {1}: {2}").format(target_dir, destination, os.path.basename(new_file))
                    )
                else:
                    os.remove(new_file)
                    logger.info(
                        _("Removed file from {0}: {1}").format(target_dir, os.path.basename(new_file))
                    )
            except Exception as e:
                exceptions[source] = str(e)
        n_done = len(pairs) - len(exceptions)
        if n_done > 0:
            if not is_moving_back:
                message = _("Removed {0} files from {1}").format(n_done, target_dir)
            elif len(destinations) == 1:
                message = _("Moved back {0} files from {1} to {2}").format(n_done, target_dir, next(iter(destinations)))
            else:
                message = _("Moved back {0} files from {1} to {2} directories").format(
                    n_done, target_dir, len(destinations))
            app_actions.toast(message)
        retry = [(source, new_file) for source, new_file in pairs
                 if source in exceptions and os.path.exists(new_file)]
        MarkedFiles.previous_marks.clear()
        MarkedFiles.previous_marks.extend(source for source, _new_file in retry)
        # Kept out of FileAction.action_history: it only carries the retry pairs.
        MarkedFiles.previous_action = FileAction(
            action.action, target_dir,
            [source for source, _new_file in retry], [new_file for _source, new_file in retry],
        ) if retry else None
        if exceptions:
            action_part3 = "move" if is_moving_back else "copy"
            raise Exception(f"Failed to {action_part3} some files: {exceptions}")
        # A file list takes back the files moved back to their listed path.
        app_actions.refresh()
        if is_moving_back:
            # Files are back in their original directory; if they were part of
            # an active compare result, restore its pre-move state as well.
            app_actions.restore_compare_state_for_undone_move()

    @staticmethod
    def test_in_directory_static(app_actions, target_dir=None, single_image=False) -> bool:
        """
        Check if the marked files are in the target directory.
        """
        if len(MarkedFiles.file_marks) > 1:
            logger.info(f"Checking if {len(MarkedFiles.file_marks)} files are in directory: {target_dir}")
        found_files = []
        for marked_file in MarkedFiles.file_marks:
            new_filename = os.path.join(target_dir, os.path.basename(marked_file))
            if os.path.isfile(new_filename):
                logger.warning(_("{0} is already present in {1}").format(marked_file, target_dir))
                found_files.append((marked_file, new_filename))
#        MarkedFiles.file_marks.clear() MAYBE use if not config.clear_marks_with_errors_after_move and not single_image
        names_are_short = False
        matching_files = 0
        content_matching_files = 0
        for marked_file, new_filename in found_files:
            if Utils.calculate_hash(marked_file) == Utils.calculate_hash(new_filename):
                matching_files += 1
                logger.info(f"File hashes match: {marked_file} <> {new_filename}")
            elif ImageOps.compare_image_content_without_exif(marked_file, new_filename):
                # Hash comparison failed, but check if image content is identical
                # (different EXIF data but same visual content)
                content_matching_files += 1
                logger.info(f"File hashes differ but image content matches: {marked_file} <> {new_filename}")
            elif len(os.path.basename(marked_file)) < 13 and not names_are_short:
                names_are_short = True
        if len(found_files) > 0:
            # if config.clear_marks_with_errors_after_move and not single_image:
            #     logger.info("Cleared invalid marks by config option")
            warning = _("Existing filenames found!")
            if matching_files == len(MarkedFiles.file_marks):
                warning += "\n" + _("WARNING: All file hashes match.")
            elif matching_files > 0:
                warning += "\n" + _("WARNING: {0} of {1} file hashes match.").format(matching_files, len(MarkedFiles.file_marks))
            if content_matching_files > 0:
                warning += "\n" + _("INFO: {0} files have identical content but different EXIF data.").format(content_matching_files)
            if (matching_files + content_matching_files) == len(MarkedFiles.file_marks):
                warning += "\n" + _("WARNING: All files are either identical or have matching content.")
            if names_are_short:
                warning += "\n" + _("WARNING: Short filenames.")
            app_actions.warn(warning)
#            MarkedFiles.last_set_target_dir = target_dir
        else:
            app_actions.toast(_("No existing filenames found."))
        app_actions.refocus()
        return len(found_files) > 0

    @staticmethod
    def handle_file_removal(filepath):
        if filepath in MarkedFiles.file_marks:
            filepath_index = MarkedFiles.file_marks.index(filepath)
            if filepath_index < MarkedFiles.mark_cursor:
                MarkedFiles.mark_cursor -= 1
            elif filepath_index == len(MarkedFiles.file_marks) - 1:
                MarkedFiles.mark_cursor = 0
            MarkedFiles.file_marks.remove(filepath)

    @staticmethod
    def remove_marks_for_base_dir(base_dir, app_actions):
        if not MarkedFiles.guard_mark_mutation(app_actions, _("remove marks for directory")):
            return
        if len(MarkedFiles.file_marks) > 0 and base_dir and base_dir != "":
            removed_count = 0
            i = 0
            while i < len(MarkedFiles.file_marks):
                marked_file = MarkedFiles.file_marks[i]
                # NOTE we don't necessarily want to remove files that are in subdirectories of the base dir here
                if os.path.dirname(marked_file) == base_dir:
                    MarkedFiles.file_marks.remove(marked_file)
                    removed_count += 1
                    if MarkedFiles.mark_cursor >= len(MarkedFiles.file_marks):
                        MarkedFiles.mark_cursor = 0
                    elif MarkedFiles.mark_cursor > i:
                        MarkedFiles.mark_cursor -= 1
                else:
                    i += 1
            if len(MarkedFiles.file_marks) == 0:
                app_actions.toast(_("Marks cleared."))
            elif removed_count > 0:
                app_actions.toast(_("Removed {0} marks").format(removed_count))

    @staticmethod
    def _prepare_batch_delete(
        exceptions: dict,
        invalid_files: list,
        is_moving: bool,
        target_dir: str,
        app_actions,
    ) -> Tuple[dict, Optional[bool]]:
        """
        Pre-compute hash comparisons for all "File already exists" move exceptions and,
        when multiple source files need deletion, ask once for a batch confirmation.

        Returns:
            hash_match_cache      — {marked_file: hashes_match}; avoids recomputing in the
                                    caller's exception-processing loop.
            batch_delete_approved — True/False when a batch dialog was shown; None when
                                    ≤1 match (caller falls back to per-file confirmation).
        """
        hash_match_cache: dict[str, bool] = {}
        if not is_moving or not exceptions:
            return hash_match_cache, None
        for mf, (err, tgt) in exceptions.items():
            if err.startswith("File already exists") and mf not in invalid_files and mf != tgt:
                hash_match_cache[mf] = Utils.calculate_hash(mf) == Utils.calculate_hash(tgt)
        delete_candidates = [mf for mf, matched in hash_match_cache.items() if matched]
        if len(delete_candidates) <= 1 or MarkedFiles.gimp_opened_in_last_action:
            return hash_match_cache, None
        n = len(delete_candidates)
        batch_approved = bool(
            app_actions.alert(
                _("Delete Sources for Existing Files"),
                _(
                    "{0} files already exist in the target directory with identical content.\n\n"
                    "{1}\n\n"
                    "Delete the source files for all {0}?"
                ).format(n, target_dir),
                kind="askokcancel",
                severity="high" if n > 5 else "normal",
            )
        )
        return hash_match_cache, batch_approved

    @staticmethod
    def _check_delete_source_file(marked_file: str, target_dir: str, target_filepath: str, app_actions) -> bool:
        """
        Check if we should delete the source file after a move operation.
        If the previous action was a COPY to the same directory with the same file,
        this indicates the user likely made a mistake, so we ask for confirmation.
        
        Returns:
            True if we should delete the source file, False if we should not delete.
        """
        # If GIMP was opened in the last action, skip the check (no copy operation occurred)
        if MarkedFiles.gimp_opened_in_last_action:
            MarkedFiles.gimp_opened_in_last_action = False
            return True
        
        should_check = False
        
        if len(FileAction.action_history) == 0:
            MarkedFiles.gimp_opened_in_last_action = False
            return True
        
        previous_action = FileAction.action_history[0]
        if previous_action.target == target_dir:
            # Check if the same file was involved in the previous action
            if (marked_file in previous_action.original_marks or 
                target_filepath in previous_action.new_files):
                should_check = True
        
        if should_check:
            # User likely made a mistake - ask if they want to continue with deletion
            warning_message = _(
                "WARNING: You just copied this file to this directory, and now you're trying to move it here.\n\n"
                "This would delete the original file. If this was a mistake, please cancel this operation.\n\n"
                "File: {0}\n"
                "Target: {1}\n\n"
                "Do you want to continue and delete the source file?"
            ).format(os.path.basename(marked_file), target_dir)
            if app_actions.alert(_("Potential Mistake Detected"), warning_message, kind="askokcancel"):
                # User chose to continue with deletion
                logger.warning(
                    _("User confirmed deletion after copy-then-move detection for {0}").format(marked_file)
                )
                MarkedFiles.gimp_opened_in_last_action = False
                return True
            else:
                # User cancelled - don't delete
                logger.warning(
                    _("User cancelled deletion after copy-then-move detection for {0}").format(marked_file)
                )
                MarkedFiles.gimp_opened_in_last_action = False
                return False
        
        MarkedFiles.gimp_opened_in_last_action = False
        return True

    @staticmethod
    def _auto_delete_source_file(
        marked_file: str,
        current_media: Optional[str] = None,
        app_actions=None,
    ) -> bool:
        """
        Auto-delete the source file after a move operation when the target file already exists.
        This simulates what would have happened if the move had succeeded.

        Returns True if the source was deleted. delete_file_static alerts on a
        failed delete itself.
        """
        deleted = False
        try:
            if MarkedFiles._paths_match(current_media, marked_file):
                app_actions.release_media_canvas()
            deleted = MarkedFiles.delete_file_static(marked_file, app_actions)
            if deleted:
                if marked_file in MarkedFiles.file_marks:
                    MarkedFiles.file_marks.remove(marked_file)
                app_actions.warn(_("Removed marked file from source: {0}").format(marked_file))
        except Exception as e:
            error_text = _("Failed to remove marked file from source: {0} - {1}").format(marked_file, e)
            logger.warning(error_text)
            app_actions.title_notify(error_text)
        return deleted

    @staticmethod
    def _process_single_file_operation(
        marked_file: str,
        target_dir: str,
        move_func: Callable,
        new_filename: str,
        current_media: Optional[str] = None,
        app_actions=None,
        overwrite_existing: bool = False,
        source_path: Optional[str] = None,
    ) -> Tuple[bool, str]:
        """
        Process a single file operation using a thread-safe lock.
        When source_path is set (e.g. for SVG->PNG move), that path is moved/copied instead of marked_file.
        new_filename is ignored; the destination path is computed from source_path.

        Returns:
            Tuple[bool, str]: (success, new_filename)
        """
        actual_source = source_path if source_path is not None else marked_file
        new_filename = os.path.join(target_dir, os.path.basename(actual_source))
        is_moving = move_func == Utils.move_file

        try:
            # Release media canvas BEFORE acquiring the lock.
            # release_media_canvas() calls QApplication.processEvents(), which
            # drains Qt's event queue synchronously on the main thread.  If
            # processEvents() fires the periodic file-check timer while the
            # lock is already held, file_browser._gather_files() tries to
            # re-acquire the same non-re-entrant threading.Lock and the main
            # thread deadlocks with itself.  Moving the canvas release out of
            # the locked section avoids that re-entrancy entirely.
            if is_moving and current_media == marked_file:
                if app_actions:
                    app_actions.release_media_canvas()

            # Use lock to ensure thread-safe file operations
            with Utils.file_operation_lock:
                # Perform the actual file operation on the resolved source
                move_func(
                    actual_source,
                    target_dir,
                    overwrite_existing=overwrite_existing,
                )

            message = _("Moved file to {0}") if is_moving else _("Copied file to {0}")
            logger.info(message.format(new_filename))
            return True, new_filename

        except Exception as e:
            return False, str(e)