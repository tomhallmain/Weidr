"""
Renaming one media file from within the app.

The app knows a file by its path, so everything stored about it (marks,
favorites, notes, page position, overrides, compare results, action history)
moves to the new path together with the file. Derived caches such as
embeddings are left to be recomputed.
"""

from __future__ import annotations

import os
import uuid
from typing import Iterable, List, Optional, Tuple

from Weidr.files import document_positions
from Weidr.files.directory_notes import DirectoryNotes
from Weidr.files.file_action import FileAction
from Weidr.files.file_metadata_cache import file_metadata_cache
from Weidr.files.marked_files import MarkedFiles
from Weidr.files.related_image import forget_cached_relations
from Weidr.image.frame_cache import FrameCache
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils

logger = get_logger("file_rename")

FAVORITES_KEY = "favorites"

# Windows limits a name in UTF-16 units, common Linux file systems in bytes.
MAX_NAME_LENGTH = 255
_FORBIDDEN_CHARACTERS = '<>:"/\\|?*'
_RESERVED_NAMES = frozenset(
    ["CON", "PRN", "AUX", "NUL"]
    + [f"{device}{n}" for device in ("COM", "LPT") for n in range(1, 10)]
)


class RenameError(Exception):
    """The file was not renamed. The message is translated, for the user."""


def name_error(stem: str, extension: str = "") -> Optional[str]:
    """Why *stem* + *extension* can't be a file name, or None if it can. The
    Windows rules apply on every system, so files stay exchangeable."""
    if not stem.strip():
        return _("Please enter a name.")
    if any(c in _FORBIDDEN_CHARACTERS for c in stem):
        return _("The name can't contain any of these characters: {0}").format(
            " ".join(_FORBIDDEN_CHARACTERS))
    if any(ord(c) < 32 or 127 <= ord(c) < 160 for c in stem):
        return _("The name can't contain control characters.")
    if stem.startswith(" "):
        return _("The name can't start with a space.")
    if stem.endswith((" ", ".")):
        return _("The name can't end with a space or a period.")
    if stem.partition(".")[0].rstrip(" ").upper() in _RESERVED_NAMES:
        return _("{0} is a name reserved by Windows.").format(stem)
    name = stem + extension
    if (len(name.encode("utf-16-le", "surrogatepass")) // 2 > MAX_NAME_LENGTH
            or len(name.encode("utf-8", "surrogatepass")) > MAX_NAME_LENGTH):
        return _("The name is too long.")
    return None


def _is_same_file(old_path: str, new_path: str) -> bool:
    """Whether *new_path* exists only because the names differ in case alone
    on a case-insensitive file system."""
    if os.path.basename(old_path).casefold() != os.path.basename(new_path).casefold():
        return False
    try:
        return os.path.samefile(old_path, new_path)
    except OSError:
        return False


def existing_target(old_path: str, new_name: str) -> Optional[str]:
    """What already has the name *new_name* beside *old_path*, spelled as on
    disk, which can differ in case from *new_name*. None when the name is free
    or belongs to *old_path* itself."""
    directory = os.path.dirname(old_path)
    new_path = os.path.join(directory, new_name)
    if not os.path.lexists(new_path) or _is_same_file(old_path, new_path):
        return None
    with os.scandir(directory or ".") as entries:
        names = {entry.name for entry in entries}
    if new_name not in names:
        new_name = next(
            (n for n in names if _is_same_file(os.path.join(directory, n), new_path)), new_name)
    return os.path.join(directory, new_name)


def check_can_rename(path: str) -> None:
    """Raise RenameError if *path* can't be renamed now, e.g. because another
    program has it open. Tried out by renaming it and back, so a file to be
    replaced is only deleted once its replacement can take the name."""
    directory, name = os.path.split(path)
    probe = os.path.join(directory, f".weidr_{uuid.uuid4().hex}{os.path.splitext(name)[1]}")
    _rename_on_disk(path, probe)
    _rename_on_disk(probe, path)


def forget_replaced_file(path: str) -> None:
    """Drop what is stored about a deleted file whose name another file is
    about to take, so that it isn't taken for that file's."""
    from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
    replaced = PathRename(path, path)
    for mark in [m for m in MarkedFiles.file_marks if replaced.matches(m)]:
        MarkedFiles.handle_file_removal(mark)
    document_positions.set_page(path, 0)
    overrides = ClassifierActionsManager.user_prevalidation_overrides
    overrides.difference_update([p for p in overrides if replaced.matches(p)])
    for directory in list(app_info_cache._get_directory_info().keys()):
        for key in (FAVORITES_KEY, DirectoryNotes.MARKED_FILES_KEY):
            paths = app_info_cache.get(directory, key, default_val=None)
            if isinstance(paths, list) and any(replaced.matches(p) for p in paths):
                app_info_cache.set(directory, key, [p for p in paths if not replaced.matches(p)])
        notes = app_info_cache.get(directory, DirectoryNotes.FILE_NOTES_KEY, default_val=None)
        if isinstance(notes, dict) and any(replaced.matches(p) for p in notes):
            app_info_cache.set(directory, DirectoryNotes.FILE_NOTES_KEY,
                               {p: note for p, note in notes.items() if not replaced.matches(p)})


def _rename_on_disk(old_path: str, new_path: str) -> None:
    # os.rename replaces an existing target on Linux and macOS, hence the
    # check directly before it, under the lock the app's file operations share.
    with Utils.file_operation_lock:
        if not os.path.isfile(old_path):
            raise RenameError(_("File not found: {0}").format(old_path))
        if os.path.lexists(new_path) and not _is_same_file(old_path, new_path):
            raise RenameError(
                _("A file named {0} already exists in that directory.").format(os.path.basename(new_path)))
        try:
            os.rename(old_path, new_path)
        except (OSError, ValueError) as e:
            raise RenameError(_("The file could not be renamed: {0}").format(e)) from e


def _follow_in_directory_info(rename: PathRename) -> None:
    """Favorites and directory notes, in every base directory naming the file."""
    for directory in list(app_info_cache._get_directory_info().keys()):
        for key in (FAVORITES_KEY, DirectoryNotes.MARKED_FILES_KEY):
            paths = app_info_cache.get(directory, key, default_val=None)
            if isinstance(paths, list) and any(rename.matches(p) for p in paths):
                app_info_cache.set(directory, key, list(dict.fromkeys(rename.apply(p) for p in paths)))
        notes = app_info_cache.get(directory, DirectoryNotes.FILE_NOTES_KEY, default_val=None)
        if isinstance(notes, dict):
            # A copy, since the cache detects a change by comparing with its own.
            notes = dict(notes)
            if rename.in_dict(notes):
                app_info_cache.set(directory, DirectoryNotes.FILE_NOTES_KEY, notes)


def _follow_prevalidation_overrides(rename: PathRename) -> None:
    # Imported here: compare_wrapper imports this package's marked_files.
    from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
    ClassifierActionsManager.follow_rename(rename)


def _drop_derived_data(rename: PathRename) -> None:
    for path in (rename.old_path, rename.new_path):
        file_metadata_cache.forget(path)
        FrameCache.forget_file(path)
    forget_cached_relations(os.path.dirname(rename.new_path))


def rename_media_file(
    old_path: str,
    new_name: str,
    sessions: Iterable[Tuple[object, object]] = (),
    undone: Optional[FileAction] = None,
) -> FileAction:
    """
    Rename *old_path* to *new_name* in its directory and take over what is
    stored about it. Returns the history entry; raises RenameError with
    nothing changed.

    *sessions* are the (FileBrowser, CompareManager) pairs in use. *undone* is
    the rename action being reversed, if this is an undo. *new_name* isn't
    checked with name_error(), so an undo can restore any name the file had.
    """
    new_path = os.path.join(os.path.dirname(old_path), new_name)
    _rename_on_disk(old_path, new_path)
    logger.info(_("Renamed {0} to {1}").format(old_path, new_name))

    rename = PathRename(old_path, new_path)
    steps: List = [
        _drop_derived_data,
        MarkedFiles.follow_rename,
        _follow_in_directory_info,
        lambda r: document_positions.move_page(r.old_path, r.new_path),
        _follow_prevalidation_overrides,
        lambda r: FileAction.follow_rename(r, undone=undone),
    ]
    for file_browser, compare_manager in sessions:
        steps += [file_browser.follow_rename, compare_manager.follow_rename]
    for step in steps:
        # The file has its new name by now, so one failing step must not
        # keep the others from following.
        try:
            step(rename)
        except Exception:
            logger.exception(_("Could not update everything stored about {0}").format(new_path))
    return FileAction.add_rename_action(old_path, new_path)


def undo_rename(action: FileAction, sessions: Iterable[Tuple[object, object]] = ()) -> FileAction:
    """Give the file of a rename *action* its earlier name back, as a rename
    of its own with the same checks. Never deletes a file."""
    if not action.is_rename_action() or not action.original_marks or not action.new_files:
        raise RenameError(_("This action is not a rename."))
    current_path = action.new_files[0]
    old_name = os.path.basename(action.original_marks[0])
    if os.path.basename(current_path) == old_name:
        raise RenameError(_("The file already has this name: {0}").format(old_name))
    return rename_media_file(current_path, old_name, sessions, undone=action)
