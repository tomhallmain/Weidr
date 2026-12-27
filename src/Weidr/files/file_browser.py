import fnmatch
import glob
import json
import os
from random import choice, randint, shuffle
import re
import threading
from time import sleep
from contextlib import contextmanager
from typing import Dict, Iterable, List, Optional, Tuple

from Weidr.files.file_list_source import FileList, ListSort, order_paths, path_key
from Weidr.files.sortable_file import SortableFile
from Weidr.utils.config import config
from Weidr.utils.constants import Sort, SortBy, Direction
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils
logger = get_logger("file_browser")


def is_slow_file_count(
    file_count: int,
    directory: str,
    threshold: int = 5000,
    is_external: Optional[bool] = None,
) -> bool:
    """Whether *file_count* files in *directory* counts as a slow load.

    The single definition of the size rule, applied both to an already-gathered
    listing (is_slow_total_files) and to a directory not yet loaded (the restore
    pre-flight). The two must not disagree: a directory cleared by one and
    flagged by the other puts a modal back inside a window constructor.

    is_external: pass a cached answer to skip re-stat'ing the path.
    """
    if is_external is None:
        is_external = Utils.is_external_drive(directory)
    factor = 5 if is_external else 1
    return factor * file_count > threshold


def count_matching_files(directory: str, recursive: bool = False) -> int:
    """Count files under *directory* matching config.file_types.

    Not _gather_files(): a size question needs no sorting, no SortableFile
    construction, and no borrowing of a live FileBrowser's mutable state --
    so callers avoid the snapshot/restore that borrowing requires.

    Returns 0 for an unreadable directory, which is not one worth warning about.
    """
    allowed = tuple(ext.lower() for ext in config.file_types)
    count = 0
    try:
        if recursive:
            for _root, _dirs, files in os.walk(directory):
                count += sum(1 for f in files if f.lower().endswith(allowed))
        else:
            with os.scandir(directory) as entries:
                for entry in entries:
                    try:
                        if entry.is_file() and entry.name.lower().endswith(allowed):
                            count += 1
                    except OSError:
                        continue
    except OSError as e:
        logger.debug("count_matching_files failed for %s: %s", directory, e)
        return 0
    return count


class FileBrowser:
    have_confirmed_directories: List[str] = []
    # Files a rename just relocated, path_key(old) -> new path; set only for
    # the refresh that follows it (noting_moves).
    _noted_moves: Dict[str, str] = {}

    @classmethod
    @contextmanager
    def noting_moves(cls, pairs: Iterable[Tuple[str, str]]):
        """
        While active, a refresh of a browser with a list opened by
        enable_file_list() follows these (old, new) renames: the entry keeps
        its place and record under the new path.

        Only renaming a marked file sets this. A file moved (marks transfers,
        pipeline runs, classifier actions) leaves the list like a deleted one:
        its listed path is no longer valid. Only the browser refreshed while
        the note is set follows the rename. Lists set any other way
        (enable_explicit_file_list, the JSON config list) drop renamed files.
        """
        cls._noted_moves = {path_key(old): new for old, new in pairs}
        try:
            yield
        finally:
            cls._noted_moves = {}

    def __init__(self, directory: str = ".", recursive: bool = False,
                 filter: Optional[str] = None, sort_by: SortBy = SortBy.NAME,
                 use_file_paths_json: Optional[bool] = None,
                 file_paths_json_path: Optional[str] = None) -> None:
        self.directory = directory
        self.recursive = recursive
        self.filter = filter
        self._files_cache = {}
        self._files = []
        self.filepaths = []
        # DirEntry per path from the most recent synchronous scan, so
        # SortableFile can take stat data from the enumeration that already
        # produced it. Only populated while _get_sortable_files is driving the
        # scan, and dropped as soon as it has consumed them.
        self._scan_dir_entries: Dict[str, os.DirEntry] = {}
        self._capture_scan_entries = False
        self.sort_by = sort_by
        self.sort = Sort.ASC
        self.file_cursor = -1
        self.cursor_lock = threading.Lock()
        self.checking_files = False
        # Per-instance overrides of the global config defaults -- lets one
        # FileBrowser (e.g. a file-list-only secondary window) browse an
        # explicit file list without affecting any other window. See
        # enable_explicit_file_list().
        self.use_file_paths_json = (
            config.use_file_paths_json if use_file_paths_json is None else use_file_paths_json
        )
        self.file_paths_json_path = (
            config.file_paths_json_path if file_paths_json_path is None else file_paths_json_path
        )
        # The list set by enable_explicit_file_list(); read in place of the JSON file.
        self._explicit_files: Optional[List[str]] = None
        # Entries of _explicit_files dropped because their file was moved or
        # deleted; one whose file is back at that path returns at a refresh.
        self._dropped_listed: List[str] = []
        # A list opened with enable_file_list() (the File List dialog), with its
        # records and its own sort. None for directory browsing and for lists
        # set any other way; everything that depends on it checks it first.
        self._file_list: Optional[FileList] = None
        self._list_sort: Optional[ListSort] = None
        # A renamed file the filter excludes: listed while the cursor is on it,
        # so the displayed file is the one actions apply to.
        self._kept_file: Optional[str] = None
        # Browsing state from before enable_file_list(), restored on leaving.
        self._pre_list_state: Optional[dict] = None
        self._preferred_initial_file: Optional[str] = None
        self.is_incremental_loading = False
        self._incremental_thread: Optional[threading.Thread] = None
        self._incremental_stop_event = threading.Event()
        self._incremental_scanned_dirs = 0
        self._incremental_files_discovered = 0
        self._incremental_batch_size = 200
        self._use_incremental_on_full_refresh = False
        # One-shot arming: incremental loading should run after explicit
        # directory/recurse changes, not on every later refresh.
        self._incremental_refresh_armed = False
        # The preferred-file path seeded verbatim into the last incremental
        # load, if any. Its string form may differ from the scandir-produced
        # entries (see _find_incremental_seed_alias); remembered so find()
        # can resolve it after a full refresh replaces it.
        self._incremental_seed_path: Optional[str] = None
        self._is_external_drive_directory = Utils.is_external_drive(self.directory)

    def has_files(self) -> bool:
        return len(self._files) > 0

    def has_file(self, _file: str) -> bool:
        return _file in self.filepaths

    def count(self) -> int:
        return len(self._files)

    def is_slow_total_files(self, threshold: int = 5000, use_sortable_files: bool = False) -> bool:
        file_count = len(self._files) if use_sortable_files else len(self.filepaths)
        # Defers to the shared rule so this and the bulk pre-flight cannot
        # drift apart, passing the cached drive flag rather than re-stat'ing.
        return is_slow_file_count(
            file_count, self.directory, threshold=threshold,
            is_external=self._is_external_drive_directory,
        )

    def has_confirmed_dir(self) -> bool:
        return self.directory in FileBrowser.have_confirmed_directories

    def set_dir_confirmed(self) -> None:
        if not self.has_confirmed_dir():
            FileBrowser.have_confirmed_directories.append(self.directory)

    def set_filter(self, filter: str) -> None:
        if config.debug:
            logger.debug(f"File browser set filter: {filter}")
        self.filter = filter
        self._kept_file = None

    @staticmethod
    def _parse_filter(raw: str) -> tuple:
        """Split raw filter string into (inclusions, exclusions) term lists.

        Terms are separated by ';'. A term prefixed with '!' is an exclusion;
        the rest are inclusions. Strips whitespace from each term.
        """
        terms = [t.strip() for t in raw.split(";") if t.strip()]
        inclusions = [t for t in terms if not t.startswith("!")]
        exclusions = [t[1:].strip() for t in terms if t.startswith("!") and t[1:].strip()]
        return inclusions, exclusions

    def set_recursive(self, recursive: bool) -> None:
        if config.debug:
            logger.debug(f"File browser set recursive: {recursive}")
        self.recursive = recursive
        self._recompute_incremental_decision()
        self._incremental_refresh_armed = self._use_incremental_on_full_refresh
        self.refresh()

    def is_recursive(self) -> bool:
        return self.recursive

    def get_cursor(self) -> int:
        with self.cursor_lock:
            return self.file_cursor

    def refresh(self, refresh_cursor: bool = True, file_check: bool = False,
                removed_files: List[str] = [], direction: Direction = Direction.FORWARD) -> List[str]:
        if self._file_list is not None and FileBrowser._noted_moves:
            self._follow_noted_moves()
        if self._dropped_listed:
            self._restore_returned_files()
        if self.use_file_paths_json:
            self.update_json_for_removed_files(removed_files)
        if self._kept_file is not None and (
                refresh_cursor or self.current_file() != self._kept_file
                or not os.path.isfile(self._kept_file)):
            self._kept_file = None
        if refresh_cursor:
            with self.cursor_lock:
                self.file_cursor = direction.get_correction(backward_value=1)
        current_file = self.current_file() if file_check else None
        self.filepaths = []
        self._stop_incremental_load()
        if self._should_use_incremental_load(file_check=file_check, removed_files=removed_files):
            self._start_incremental_load()
        else:
            self._get_sortable_files()
        files = self.get_files()
        self.checking_files = len(files) > 0 and len(files) < config.file_check_skip_if_n_files_over # Avoid rechecking in directories with many files
        if file_check and current_file and os.path.isfile(current_file) and current_file in files:
            with self.cursor_lock:
                self.file_cursor = files.index(current_file)
                # Only pre-position with the -1 correction when the removed file was
                # the one at the cursor -- AppWindow.refresh() then follows up with a
                # show_next_media()-family call that applies the compensating +1. If
                # some other file was removed, files.index() above is already the
                # correct, final position; shifting it here would leave the cursor
                # permanently one off, since no follow-up call is coming.
                if current_file in removed_files:
                    self.file_cursor += direction.get_correction()
        elif file_check and current_file and os.path.isfile(current_file):
            # current_file still exists on disk but was filtered out (e.g. its
            # media type was just disabled in configuration) -- fall back to a
            # bounds-safe cursor instead of crashing on files.index().
            with self.cursor_lock:
                if len(files) - 1 < self.file_cursor:
                    self.file_cursor = direction.get_correction()
                else:
                    self.file_cursor += direction.get_correction()
        elif not refresh_cursor:
            with self.cursor_lock:
                if len(files) - 1 < self.file_cursor:
                    self.file_cursor = direction.get_correction()
                # Same reasoning as the branch above: only apply the -1 correction
                # (relying on a subsequent show_next_media()-family +1) when the
                # removed file was the one at the cursor.
                elif current_file in removed_files:
                    self.file_cursor += direction.get_correction()
        return files

    def set_directory(self, directory: str) -> List[str]:
        self._leave_file_list(recompute_incremental=False)
        self.directory = directory
        self._update_drive_characteristics()
        self.checking_files = True
        self._files_cache = {}
        self._preferred_initial_file = None
        self._recompute_incremental_decision()
        self._incremental_refresh_armed = self._use_incremental_on_full_refresh
        logger.info(f"Setting base directory: {directory}")
        return self.refresh()

    def set_directory_with_preferred_file(
        self, directory: str, preferred_file: Optional[str] = None
    ) -> List[str]:
        self._leave_file_list(recompute_incremental=False)
        self.directory = directory
        self._update_drive_characteristics()
        self.checking_files = True
        self._files_cache = {}
        self._preferred_initial_file = preferred_file
        self._recompute_incremental_decision()
        self._incremental_refresh_armed = self._use_incremental_on_full_refresh
        logger.info(f"Setting base directory: {directory}")
        return self.refresh()

    def get_sort_by(self) -> SortBy:
        return self.sort_by

    def set_sort_by(self, sort_by: SortBy) -> List[str]:
        # A file attribute sort, or its direction (set_sort), replaces an open
        # list's sort; set_list_sort changes the list sort.
        self._list_sort = None
        self.sort_by = sort_by
        if self.sort_by == SortBy.RANDOMIZE:
            self.sort = Sort.RANDOM
        self.refresh()
        return self.get_files()

    def set_sort(self, sort: Sort) -> List[str]:
        self._list_sort = None
        self.sort = sort
        return self.get_files()

    def current_file(self) -> Optional[str]:
        if self.has_files():
            try:
                cursor = 0
                with self.cursor_lock:
                    cursor = self.file_cursor
                if cursor < 0:
                    # -1 is a deliberate pre-position sentinel (set just before a
                    # next_file() call that increments it to land on index 0), not
                    # a real position -- resolve it the same way next_file() would
                    # rather than let Python's negative indexing wrap to the last file.
                    cursor = 0
                return self.get_files()[cursor]
            except Exception:
                with self.cursor_lock:
                    self.file_cursor = 0
                    return self.get_files()[self.file_cursor]
        else:
            return None

    def previous_file(self) -> str:
        files = self.get_files()
        if len(files) == 0:
            recursive_str = "" if self.recursive else _(" (try setting recursive to True)")
            raise Exception(_("No files found for current browsing settings.") + recursive_str)
        with self.cursor_lock:
            # current_file() resolves the -1 pre-position sentinel to index 0,
            # so stepping back from it wraps to the last file, same as from 0.
            if self.file_cursor <= 0:
                self.file_cursor = len(files) - 1
            else:
                self.file_cursor -= 1
            return files[self.file_cursor]

    def next_file(self) -> str:
        files = self.get_files()
        if len(files) == 0:
            recursive_str = "" if self.recursive else _(" (try setting recursive to True)")
            raise Exception(_("No files found for current browsing settings.") + recursive_str)
        with self.cursor_lock:
            if len(files) > self.file_cursor + 1:
                self.file_cursor += 1
            else:
                self.file_cursor = 0
        return files[self.file_cursor]

    def last_file(self) -> str:
        files = self.get_files()
        if len(files) == 0:
            recursive_str = "" if self.recursive else _(" (try setting recursive to True)")
            raise Exception(_("No files found for current browsing settings.") + recursive_str)
        with self.cursor_lock:
            self.file_cursor = len(files) - 1
        return files[self.file_cursor]

    def load_file_paths_json(self) -> List[str]:
        if self._explicit_files is not None:
            return list(self._explicit_files)
        logger.info(f"Loading external file paths from JSON: {self.file_paths_json_path}")
        try:
            with open(self.file_paths_json_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logger.error(
                _("Failed to load file paths JSON from {0}: {1}").format(self.file_paths_json_path, e)
            )
            raise

    def _follow_noted_moves(self) -> None:
        """Rename the open list's entries for files moved to an existing new path."""
        moves = {k: new for k, new in FileBrowser._noted_moves.items() if os.path.isfile(new)}
        applied = self._file_list.rename_paths(moves)
        if not applied or self._explicit_files is None:
            return
        renamed = {path_key(old): new for old, new in applied}
        self._explicit_files = [renamed.get(path_key(f), f) for f in self._explicit_files]

    def follow_rename(self, rename: PathRename) -> None:
        """
        Take over a file the app renamed, without rescanning: it is sorted
        under its new name (an open list keeps its place and record), and the
        cursor stays on the file it is on. A random order is kept as it is.
        """
        if self._file_list is not None:
            old_key, taken_key = path_key(rename.old_path), path_key(rename.new_path)
            keys = [path_key(p) for p in self._file_list.paths]
            if old_key in keys and taken_key in keys and old_key != taken_key:
                # The entry of the file that had this name before.
                self._file_list.paths[:] = [
                    p for p, key in zip(self._file_list.paths, keys) if key != taken_key]
            self._file_list.rename_paths({old_key: rename.new_path})
        if self._explicit_files is not None:
            rename.in_list(self._explicit_files)
            new_key = path_key(rename.new_path)
            self._dropped_listed = [f for f in self._dropped_listed if path_key(f) != new_key]
        elif self.use_file_paths_json:
            self._rename_in_json(rename)

        index = next((i for i, sf in enumerate(self._files) if rename.matches(sf.full_file_path)), None)
        if index is None:
            return
        cursor_file = rename.apply(self.current_file())
        old_entry = self._files[index].full_file_path
        new_entry = rename.with_new_name(old_entry)
        self._files_cache.pop(old_entry, None)
        renamed = SortableFile(new_entry)
        self._files_cache[new_entry] = renamed
        self._files[index] = renamed
        if self.sort == Sort.RANDOM and self._list_sort is None:
            rename.in_list(self.filepaths)
        else:
            self.filepaths = self.get_sorted_files(self._files)
        with self.cursor_lock:
            # -1 is a pre-position for the next step, not a file.
            if self.file_cursor >= 0 and cursor_file in self.filepaths:
                self.file_cursor = self.filepaths.index(cursor_file)

        self._kept_file = None
        if cursor_file == new_entry and self._filter_excludes(new_entry):
            self._kept_file = new_entry

    def _filter_excludes(self, path: str) -> bool:
        """Whether a scan with the current filter leaves the listed *path* out."""
        if not self.filter:
            return False
        files: List[str] = []
        self._gather_files(files)
        return path not in files

    def _rename_in_json(self, rename: PathRename) -> None:
        files = self.load_file_paths_json()
        if rename.in_list(files):
            with open(self.file_paths_json_path, "w") as f:
                json.dump(files, f, indent=4)

    def is_kept_despite_filter(self) -> bool:
        """Whether the current file was renamed to a name the filter excludes."""
        return self._kept_file is not None and self.current_file() == self._kept_file

    def forget_file_info(self, paths: Iterable[str]) -> None:
        """Read the *paths*' metadata again at the next refresh."""
        for path in paths:
            self._files_cache.pop(path, None)

    def update_json_for_removed_files(self, removed_file_paths: List[str] = []) -> None:
        if len(removed_file_paths) == 0:
            return

        if self._explicit_files is not None:
            self._drop_listed(set(removed_file_paths))
            return

        files = list(self.get_files())
        for removed_filepath in removed_file_paths:
            files.remove(removed_filepath)

        with open(self.file_paths_json_path,"w") as f:
            json.dump(files, f, indent=4)
            logger.info(f"JSON file updated: {self.file_paths_json_path}")

    def forget_listed_files(self, paths: Iterable[str]) -> bool:
        """Drop the *paths* that no longer exist from an explicit file list,
        whose entries a refresh does not rescan from disk. The browsed files
        change at the next refresh. Returns whether an entry was dropped;
        always False when browsing a directory."""
        if self._explicit_files is None:
            return False
        return self._drop_listed({p for p in paths if not os.path.exists(p)})

    def _drop_listed(self, paths: set) -> bool:
        """Drop *paths* from the explicit list, remembering them for
        _restore_returned_files. Returns whether an entry was dropped."""
        dropped = [f for f in self._explicit_files if f in paths]
        if not dropped:
            return False
        self._explicit_files = [f for f in self._explicit_files if f not in paths]
        self._dropped_listed.extend(f for f in dropped if f not in self._dropped_listed)
        return True

    def _restore_returned_files(self) -> None:
        """Put dropped entries whose file exists again back into the list
        (e.g. a move undone), where the list order sorts them."""
        returned = [f for f in self._dropped_listed if os.path.isfile(f)]
        if not returned or self._explicit_files is None:
            return
        self._dropped_listed = [f for f in self._dropped_listed if f not in returned]
        self._explicit_files.extend(returned)

    def enable_explicit_file_list(self, files: List[str]) -> List[str]:
        """
        Switch this browser to an explicit, caller-supplied file list instead
        of scanning self.directory -- e.g. a secondary window opened from
        FileActionsWindow's "Search in New Window", which has no real base_dir
        to browse.

        Activates use_file_paths_json mode: a pre-PySide6-port feature
        (predates this app's Tkinter -> Qt migration) that already correctly
        skips every directory-exists / incremental-load check elsewhere in
        this class -- it just never had a per-window activation path or UI
        hook, only a single global config toggle nothing in the app ever set.
        This is the first caller to activate it per-instance rather than
        globally, which is why use_file_paths_json / file_paths_json_path
        needed to become real per-instance attributes (see __init__) instead
        of a couple of stray direct `config.*` reads.

        The list is kept on this instance, not written to a JSON file: it
        lives only as long as the window, and each window keeps its own.
        """
        self._explicit_files = list(files)
        self._dropped_listed = []
        self.use_file_paths_json = True
        self._files_cache = {}
        self.checking_files = True
        self._recompute_incremental_decision()
        self._incremental_refresh_armed = self._use_incremental_on_full_refresh
        return self.refresh()

    def listed_files(self) -> Optional[List[str]]:
        """The files browsed from an explicit list (a File List dialog list,
        a "Search in New Window" window) that exist; None when browsing a
        directory or the config's JSON list."""
        if self._explicit_files is None:
            return None
        return [f for f in self.get_files() if os.path.isfile(f)]

    @property
    def file_list(self) -> Optional[FileList]:
        """The list opened with enable_file_list(), if one is open."""
        return self._file_list

    @property
    def list_sort(self) -> Optional[ListSort]:
        """The open list's sort; None when sort_by orders the list instead."""
        return self._list_sort

    def list_setup(self) -> Optional[dict]:
        """The open list's file_list_settings.list_state, or None when no list
        was opened with enable_file_list()."""
        if self._file_list is None:
            return None
        from Weidr.files.file_list_settings import list_state
        return list_state(self._file_list, self._list_sort)

    def enable_file_list(self, file_list: FileList,
                         list_sort: Optional[ListSort] = ListSort()) -> List[str]:
        """
        Browse a loaded FileList (the File List dialog's lists), keeping its
        records. list_sort orders the files (default: list order); None sorts
        them by sort_by like any other files. Replacing an open list keeps the
        state saved when the first one opened, so leaving returns to that.
        """
        if self._file_list is None:
            self._pre_list_state = {
                "use_file_paths_json": self.use_file_paths_json,
                "explicit_files": (None if self._explicit_files is None
                                   else list(self._explicit_files)),
                "current_file": self.current_file(),
            }
        self._file_list = file_list
        self._list_sort = list_sort
        return self.enable_explicit_file_list(file_list.paths)

    def disable_file_list(self) -> List[str]:
        """
        Leave a list opened with enable_file_list(): browse as before it
        opened, at the file that was current then if it's still there. Does
        nothing for lists set any other way.
        """
        if self._file_list is None:
            return self.get_files()
        previous_file = (self._pre_list_state or {}).get("current_file")
        self._leave_file_list()
        files = self.refresh()
        if previous_file in files:
            self.go_to_file(previous_file)
        return files

    def _leave_file_list(self, recompute_incremental: bool = True) -> None:
        """Restore the state saved by enable_file_list(), without refreshing."""
        if self._file_list is None:
            return
        state = self._pre_list_state or {}
        self.use_file_paths_json = state.get("use_file_paths_json", config.use_file_paths_json)
        self._explicit_files = state.get("explicit_files")
        self._dropped_listed = []
        self._file_list = None
        self._list_sort = None
        self._pre_list_state = None
        self._files_cache = {}
        self.checking_files = True
        if recompute_incremental:
            self._recompute_incremental_decision()
            self._incremental_refresh_armed = self._use_incremental_on_full_refresh

    def set_list_sort(self, list_sort: Optional[ListSort]) -> List[str]:
        """Change the open list's sort (None: sort by sort_by)."""
        if self._file_list is None:
            return self.get_files()
        self._list_sort = list_sort
        return self.refresh()

    def record_for(self, path: str) -> Optional[Dict[str, str]]:
        """The open list's record for path, if it has one."""
        if self._file_list is None:
            return None
        return self._file_list.record_for(path)

    def get_index_details(self):
        files = self.get_files()
        if self._file_list is not None and self._list_sort is not None:
            direction = Sort.DESC if self._list_sort.descending else Sort.ASC
            return _("FILE_BROWSER_INDEX_DETAILS").format(
                self.file_cursor+1, len(files), self._list_sort.describe(), direction.get_text())
        return _("FILE_BROWSER_INDEX_DETAILS").format(self.file_cursor+1, len(files), self.sort_by.get_text(), self.sort.get_text())

    def go_to_file(self, filepath: str) -> None:
        files = self.get_files()
        if filepath in files:
            self.file_cursor = files.index(filepath)

    @staticmethod
    def _path_key(path: str) -> str:
        return os.path.normcase(os.path.normpath(os.path.abspath(path)))

    def listed_path(self, path: str) -> Optional[str]:
        """The entry of the file list that is the file *path*, whatever string
        form either uses, or None when the file isn't listed."""
        key = FileBrowser._path_key(path)
        for f in self.get_files():
            if FileBrowser._path_key(f) == key:
                return f
        return None

    def filtered_out_path(self, search_text: str) -> Optional[str]:
        """The existing file *search_text* names, when the file filter is the
        only reason it is missing from the file list; otherwise None.

        "Only reason" means the scan without the filter would list it: same
        file-type rule, inside the directory (any depth when recursive, with
        no symlinked directory on the way, as the scan doesn't follow them),
        or in the explicit file list. None while an incremental load is
        running, since the list is incomplete then.
        """
        if self.is_incremental_loading:
            return None
        inclusions, exclusions = FileBrowser._parse_filter(self.filter or "")
        if not inclusions and not exclusions:
            return None
        directory = None if self.use_file_paths_json else self.directory
        resolved = Utils.get_valid_file(directory, search_text)
        if not resolved or not os.path.isfile(resolved) or os.path.islink(resolved):
            return None
        if not self._listed_without_filter(resolved):
            return None
        if self.listed_path(resolved) is not None:
            return None
        return resolved

    def _listed_without_filter(self, path: str) -> bool:
        allowed_extensions = config.file_types
        if self.use_file_paths_json:
            key = FileBrowser._path_key(path)
            return any(
                FileBrowser._path_key(f) == key
                and any(f.lower().endswith(ext) for ext in allowed_extensions)
                for f in self.load_file_paths_json()
            )
        if os.path.splitext(path)[1].lower() not in allowed_extensions:
            return False
        root = FileBrowser._path_key(self.directory)
        parent = FileBrowser._path_key(os.path.dirname(os.path.abspath(path)))
        if parent == root:
            return True
        if not self.recursive or not parent.startswith(root.rstrip(os.sep) + os.sep):
            return False
        current = os.path.dirname(os.path.abspath(path))
        while FileBrowser._path_key(current) != root:
            if os.path.islink(current):
                return False
            current = os.path.dirname(current)
        return True

    def go_to_index(self, index: int) -> Optional[str]:
        """
        Go to file at the specified index (1-based).
        Returns the file path if successful, None if index is invalid.
        """
        files = self.get_files()
        if len(files) == 0:
            raise Exception(_("No files found for current browsing settings."))
        
        # Convert 1-based index to 0-based
        if index < 1:
            raise ValueError(_("Index must be 1 or greater."))
        
        zero_based_index = index - 1
        if zero_based_index >= len(files):
            raise ValueError(_("Index {0} is out of range. There are {1} files.").format(index, len(files)))
        
        with self.cursor_lock:
            self.file_cursor = zero_based_index
        
        return files[self.file_cursor]

    def random_file(self) -> str:
        files = self.get_files()
        random_file = choice(files)
        self.file_cursor = files.index(random_file)
        return random_file

    def select_series(self, start_file: str, end_file: str) -> List[str]:
        files = self.get_files()
        selected = []
        if start_file in files and end_file in files:
            start_index = files.index(start_file)
            end_index = files.index(end_file)
            if start_index > end_index:
                selected.extend(files[end_index:start_index+1])
            else:
                selected.extend(files[start_index:end_index+1])
        return selected

    def find(self, search_text: Optional[str] = None, retry_with_delay: int = 0,
             exact_match: bool = False, closest_sort_by: Optional[SortBy] = None) -> Optional[str]:
        if not search_text or search_text.strip() == "":
            raise Exception(_("Search text provided to file_browser.find() was invalid."))
        files = self.get_files_with_retry(retry_with_delay)
        # First try to match filename
        if search_text in files:
            self.file_cursor = files.index(search_text)
            if config.debug:
                logger.debug(f"Index of {search_text}: {self.file_cursor}")
            return search_text
        filenames = [os.path.basename(f) for f in files]
        if search_text in filenames:
            self.file_cursor = filenames.index(search_text)
            if config.debug:
                logger.debug(f"Index of {search_text}: {self.file_cursor}")
            return files[self.file_cursor]
        if exact_match and closest_sort_by is None:
            return self._find_incremental_seed_alias(search_text, files)
        search_text = search_text.lower()
        # If that fails, match string to the start of file name
        for i in range(len(filenames)):
            filename = filenames[i]
            if filename.lower().startswith(search_text):
                if config.debug:
                    logger.debug(f"Index of {filename}: {i}")
                self.file_cursor = i
                return files[self.file_cursor]
        # Finally try to match string anywhere within file name
        for i in range(len(filenames)):
            filename = files[i]
            if search_text in filename:
                if config.debug:
                    logger.debug(f"Index of {filename}: {i}")
                self.file_cursor = i
                return files[self.file_cursor]
        
        # If no match found and closest_sort_by is specified, find the closest file based on specified sorting
        if closest_sort_by is not None and len(files) > 0:
            return self._find_closest_file_by_position(search_text, files, closest_sort_by)
        
        return None

    def _find_incremental_seed_alias(self, search_text: str, files: List[str]) -> Optional[str]:
        """Resolve a full-path search that misses only because of a string-form
        mismatch with the last incremental-load seed.

        The preferred-file seed is inserted into the file list verbatim (e.g.
        ``base_dir + "/" + basename`` from Utils.get_valid_file) and gets
        displayed, so media/prev-media paths can hold that form; a later full
        refresh rebuilds the list purely from scandir's entry.path form, and
        exact string matching then fails for the same file (Backspace after an
        incremental load opening a temp canvas instead of navigating).

        Deliberately scoped for large directories: unless *search_text* is
        that one seed path (a single normpath comparison), this does nothing —
        genuine not-found lookups don't pay an O(n) normalized scan.
        """
        seed = self._incremental_seed_path
        if not seed:
            return None
        target = os.path.normcase(os.path.normpath(search_text))
        if target != os.path.normcase(os.path.normpath(seed)):
            return None
        for i, f in enumerate(files):
            if os.path.normcase(os.path.normpath(f)) == target:
                self.file_cursor = i
                return f
        return None

    def _find_closest_file_by_position(self, search_text: str, files: List[str], closest_sort_by: SortBy) -> Optional[str]:
        """
        Find the closest file to the search text based on positional distance in a sorted list.
        This finds files that would be positioned closest to the search text in the specified sort order.
        """
        if not files:
            return None
        
        if config.debug:
            logger.debug(f"Finding closest file by position: {search_text}, closest sort by: {closest_sort_by}")
        
        # Create a properly sorted list for the requested sort type
        sorted_files = self._get_sorted_files_for_sort_type(files, closest_sort_by)
        if not sorted_files:
            return None
        
        # Route to appropriate handler based on sort type
        if closest_sort_by in [SortBy.NAME, SortBy.FULL_PATH]:
            return self._find_closest_by_name(search_text, sorted_files, files)
        elif closest_sort_by in [SortBy.CREATION_TIME, SortBy.MODIFY_TIME]:
            return self._find_closest_by_time(search_text, sorted_files, files, closest_sort_by)
        elif closest_sort_by == SortBy.SIZE:
            return self._find_closest_by_size(search_text, sorted_files, files)
        elif closest_sort_by == SortBy.TYPE:
            return self._find_closest_by_type(search_text, sorted_files, files)
        elif closest_sort_by == SortBy.NAME_LENGTH:
            return self._find_closest_by_name_length(search_text, sorted_files, files)
        elif closest_sort_by in [SortBy.IMAGE_PIXELS, SortBy.IMAGE_HEIGHT, SortBy.IMAGE_WIDTH]:
            return self._find_closest_by_image_property(search_text, sorted_files, files, closest_sort_by)
        elif closest_sort_by == SortBy.RELATED_IMAGE:
            return self._find_closest_by_related_image(search_text, sorted_files, files)
        elif closest_sort_by == SortBy.RANDOMIZE:
            return self._find_closest_by_random(search_text, sorted_files, files)
        elif closest_sort_by == SortBy.SUFFIX:
            return self._find_closest_by_suffix(search_text, sorted_files, files)
        else:
            # Unknown sort type, return first file
            return self._handle_find_closest_failure_message(sorted_files, files, "unknown sort type", f"sort type {closest_sort_by}")

    def _get_sorted_files_for_sort_type(self, files: List[str], sort_by: SortBy) -> List[SortableFile]:
        """
        Create a properly sorted list of SortableFile objects for the specified sort type.
        This ensures we're working with the correct sort order for closest file finding
        and avoids re-creating SortableFile objects.
        """
        try:
            # Create a temporary file browser with the specified sorting.
            # Must inherit file-list mode too, or a file-list browser (no
            # real self.directory to glob-scan) would silently come back
            # empty here.
            temp_browser = FileBrowser(
                directory=self.directory,
                recursive=self.recursive,
                filter=self.filter,
                sort_by=sort_by,
                use_file_paths_json=self.use_file_paths_json,
                file_paths_json_path=self.file_paths_json_path,
            )
            temp_browser._explicit_files = self._explicit_files
            temp_browser._files = self._files.copy()  # Use the same file cache
            temp_browser._get_sortable_files()
            # Return SortableFile objects to avoid re-creating them in _find_closest methods
            return temp_browser.get_sorted_files(temp_browser._files, return_sortable_files=True)
        except Exception as e:
            if config.debug:
                logger.debug(f"Error creating sorted files for {sort_by}: {e}")
            # Fallback: convert file paths to SortableFile objects
            return [SortableFile(f) for f in files]

    def _handle_find_closest_failure_message(self, sort_by_or_description: str, message: str) -> None:
        """Unified method to return None when no closer match is found."""
        if config.debug:
            logger.debug(f"Closest file by {sort_by_or_description}: {message}, no match found")
        return None

    def _alphanumeric_key(self, text: str) -> List:
        """Convert text to alphanumeric key for comparison, matching the logic in Utils.alphanumeric_sort."""
        def convert(text): return int(text) if text.isdigit() else text
        return [convert(c) for c in re.split('([0-9]+)', text.lower())]

    def _find_closest_by_name(self, search_text: str, sorted_files: List[SortableFile], original_files: List[str]) -> Optional[str]:
        """
        Simple name-based closest file finder.
        Finds the file whose name would be closest alphabetically to the search text.
        Uses alphanumeric comparison to match the sorting logic.
        """
        search_text_key = self._alphanumeric_key(os.path.basename(search_text))
        
        # Find the position where search_text would fit alphabetically using alphanumeric comparison
        for sortable_file in sorted_files:
            filename_key = self._alphanumeric_key(sortable_file.basename)
            if filename_key >= search_text_key:
                closest_file = sortable_file.full_file_path
                # Map back to original file index
                self.file_cursor = original_files.index(closest_file)
                if config.debug:
                    logger.debug(f"Closest file by name: position {self.file_cursor}")
                return closest_file
        
        return self._handle_find_closest_failure_message("name", "no match")

    def _find_closest_by_time(self, search_text: str, sorted_files: List[SortableFile], original_files: List[str], sort_by: SortBy) -> Optional[str]:
        """Find closest file by creation or modification time."""
        # Get the time value of the file if it exists
        try:
            search_sortable = SortableFile(search_text)
            if sort_by == SortBy.CREATION_TIME:
                target_time = search_sortable.ctime
            else:  # MODIFY_TIME
                target_time = search_sortable.mtime
            
            # Find the closest file by time
            closest_file = None
            closest_time_diff = float('inf')
            for sortable_file in sorted_files:
                try:
                    if sort_by == SortBy.CREATION_TIME:
                        file_time = sortable_file.ctime
                    else:  # MODIFY_TIME
                        file_time = sortable_file.mtime
                    
                    time_diff = abs((file_time - target_time).total_seconds())
                    if time_diff < closest_time_diff:
                        closest_time_diff = time_diff
                        closest_file = sortable_file.full_file_path
                except Exception:
                    continue
            
            if closest_file:
                self.file_cursor = original_files.index(closest_file)
                if config.debug:
                    logger.debug(f"Closest file by time: position {self.file_cursor}")
                return closest_file
        except Exception as e:
            if config.debug:
                logger.debug(f"Error finding closest file by time: {e}")
            pass  # Fall through to return first file
        
        return self._handle_find_closest_failure_message(sort_by.get_text(), "non-numeric search")

    def _find_closest_by_size(self, search_text: str, sorted_files: List[SortableFile], original_files: List[str]) -> Optional[str]:
        """Find closest file by size."""
        try:
            target_size = int(search_text)
            closest_file = None
            closest_size_diff = float('inf')
            
            for sortable_file in sorted_files:
                try:
                    file_size = sortable_file.size
                    size_diff = abs(file_size - target_size)
                    if size_diff < closest_size_diff:
                        closest_size_diff = size_diff
                        closest_file = sortable_file.full_file_path
                except Exception:
                    continue
            
            if closest_file:
                self.file_cursor = original_files.index(closest_file)
                if config.debug:
                    logger.debug(f"Closest file by size: position {self.file_cursor}")
                return closest_file
        except ValueError:
            pass  # Search text is not numeric
        
        # Fallback: return first file
        return self._handle_find_closest_failure_message("size", "non-numeric search")

    def _find_closest_by_type(self, search_text: str, sorted_files: List[SortableFile], original_files: List[str]) -> Optional[str]:
        """Find closest file by file type/extension."""
        _unused, search_ext = os.path.splitext(search_text)
        search_text_lower = search_ext.lower()
        
        # Try to find files with matching extension
        for sortable_file in sorted_files:
            if sortable_file.extension.lower() == search_text_lower:
                closest_file = sortable_file.full_file_path
                self.file_cursor = original_files.index(closest_file)
                if config.debug:
                    logger.debug(f"Closest file by type: position {self.file_cursor}")
                return closest_file
        
        # Fallback: return first file
        return self._handle_find_closest_failure_message("type", "no match")

    def _find_closest_by_suffix(self, search_text: str, sorted_files: List[SortableFile], original_files: List[str]) -> Optional[str]:
        """Find closest file by filename suffix (the variant marker after the base stem)."""
        search_sortable = SortableFile(search_text)
        search_suffix = search_sortable.get_suffix().lower()

        # Try to find files with matching suffix
        for sortable_file in sorted_files:
            if sortable_file.get_suffix().lower() == search_suffix:
                closest_file = sortable_file.full_file_path
                self.file_cursor = original_files.index(closest_file)
                if config.debug:
                    logger.debug(f"Closest file by suffix: position {self.file_cursor}")
                return closest_file

        # Fallback: return first file
        return self._handle_find_closest_failure_message("suffix", "no match")

    def _find_closest_by_name_length(self, search_text: str, sorted_files: List[SortableFile], original_files: List[str]) -> Optional[str]:
        """Find closest file by name length."""
        try:
            target_length = len(os.path.basename(search_text))
            closest_file = None
            closest_length_diff = float('inf')
            
            for sortable_file in sorted_files:
                length_diff = abs(sortable_file.name_length - target_length)
                if length_diff < closest_length_diff:
                    closest_length_diff = length_diff
                    closest_file = sortable_file.full_file_path
            
            if closest_file:
                self.file_cursor = original_files.index(closest_file)
                if config.debug:
                    logger.debug(f"Closest file by name length: position {self.file_cursor}")
                return closest_file
        except Exception:
            pass
        
        # Fallback: return first file
        return self._handle_find_closest_failure_message("name length", "error")

    def _find_closest_by_image_property(self, search_text: str, sorted_files: List[SortableFile], original_files: List[str], sort_by: SortBy) -> Optional[str]:
        """Find closest file by image properties (pixels, height, width)."""
        try:
            target_value = int(search_text)
            closest_file = None
            closest_diff = float('inf')
            
            for sortable_file in sorted_files:
                try:
                    # Get the appropriate image property
                    if sort_by == SortBy.IMAGE_PIXELS:
                        current_value = sortable_file.get_image_pixels()
                    elif sort_by == SortBy.IMAGE_HEIGHT:
                        current_value = sortable_file.get_image_height()
                    else:  # IMAGE_WIDTH
                        current_value = sortable_file.get_image_width()
                    
                    if current_value is not None:
                        diff = abs(current_value - target_value)
                        if diff < closest_diff:
                            closest_diff = diff
                            closest_file = sortable_file.full_file_path
                except Exception:
                    continue
            
            if closest_file:
                self.file_cursor = original_files.index(closest_file)
                if config.debug:
                    logger.debug(f"Closest file by {sort_by.get_text()}: position {self.file_cursor}")
                return closest_file
        except ValueError:
            pass  # Search text is not numeric
        
        return self._handle_find_closest_failure_message(sort_by.get_text(), "non-numeric search")

    def _find_closest_by_related_image(self, search_text: str, sorted_files: List[SortableFile], original_files: List[str]) -> Optional[str]:
        """Find closest file by related image."""
        basename_lookup = {sf.basename: sf for sf in sorted_files}
        try:
            sortable_file = SortableFile(search_text)
            target_related_path = sortable_file.get_origin_image_or_self(basename_lookup)
            target_key = self._alphanumeric_key(target_related_path)
        except Exception:
            return self._handle_find_closest_failure_message("related image", "error getting related image")

        for i, sortable_file in enumerate(sorted_files):
            try:
                file_related_path = sortable_file.get_origin_image_or_self(basename_lookup)
                file_key = self._alphanumeric_key(file_related_path)
                if file_key >= target_key:
                    closest_file = sortable_file.full_file_path
                    self.file_cursor = original_files.index(closest_file)
                    if config.debug:
                        logger.debug(f"Closest file by related image: position {self.file_cursor}")
                    return closest_file
            except Exception:
                continue

        return self._handle_find_closest_failure_message("related image", "no match")

    def _find_closest_by_random(self, search_text: str, sorted_files: List[SortableFile], original_files: List[str]) -> str:
        """Find closest file for random sorting."""
        # For random sorting, just return a random file
        random_index = randint(0, len(sorted_files) - 1)
        closest_file = sorted_files[random_index].full_file_path
        self.file_cursor = original_files.index(closest_file)
        if config.debug:
            logger.debug(f"Closest file by random: position {self.file_cursor}")
        return closest_file

    def page_down(self, half_length: bool = False) -> str:
        paging_length = self._get_paging_length(half_length=half_length)
        test_cursor = self.file_cursor + paging_length
        if test_cursor > len(self._files):
            test_cursor = 1
        with self.cursor_lock:
            self.file_cursor = test_cursor - 1
        return self.next_file()

    def page_up(self, half_length: bool = False) -> str:
        paging_length = self._get_paging_length(half_length=half_length)
        test_cursor = self.file_cursor - paging_length
        if test_cursor < 0:
            test_cursor = -1
        with self.cursor_lock:
            self.file_cursor = test_cursor + 1
        return self.previous_file()

    def _get_paging_length(self, half_length: bool = False) -> int:
        divisor = 20 if half_length else 10
        paging_length = int(len(self._files) / divisor)
        if paging_length > 200:
            return 200
        if paging_length == 0:
            return 1
        return paging_length

    def _get_sortable_files(self) -> List[SortableFile]:
        self._files = []
        if not self.use_file_paths_json and not os.path.exists(self.directory):
            return self._files

        files = []
        self._scan_dir_entries = {}
        self._capture_scan_entries = True
        try:
            self._gather_files(files)
        finally:
            self._capture_scan_entries = False
        if self._kept_file is not None and self._kept_file not in files:
            files.append(self._kept_file)

        # NOTE using a cache may result in incorrect sorting on refresh if files were renamed to the same as a previous file
        def cache_fileinfo(f):
            sortable_file = SortableFile(f, dir_entry=self._scan_dir_entries.get(f))
            self._files_cache[f] = sortable_file
            return sortable_file
        try:
            self._files = [self._files_cache[f] if f in self._files_cache else cache_fileinfo(f) for f in files]
        finally:
            self._scan_dir_entries = {}
        return self._files

    def get_files(self) -> List[str]:
        if self.filepaths is None or len(self.filepaths) == 0:
            self.filepaths = self.get_sorted_files(self._files)
        return self.filepaths

    def get_incremental_progress_text(self) -> str:
        if not self.is_incremental_loading:
            return ""
        return _(
            "Loading directory... {0} files currently available (scanned {1} folders; total unknown)"
        ).format(len(self.filepaths), self._incremental_scanned_dirs)

    def _should_use_incremental_load(
        self, *, file_check: bool, removed_files: List[str]
    ) -> bool:
        if file_check or len(removed_files) > 0:
            return False
        if self.use_file_paths_json:
            return False
        return self._use_incremental_on_full_refresh and self._incremental_refresh_armed

    def _recompute_incremental_decision(self, threshold: int = 5000) -> None:
        if self.use_file_paths_json or not os.path.isdir(self.directory):
            self._use_incremental_on_full_refresh = False
            return
        probe_files: List[str] = []
        self._gather_files(probe_files)
        # External drives are slower overall; keep incremental batches smaller
        # so files appear earlier while scanning.
        self._incremental_batch_size = 100 if self._is_external_drive_directory else 250
        self._use_incremental_on_full_refresh = is_slow_file_count(
            len(probe_files), self.directory, threshold=threshold,
            is_external=self._is_external_drive_directory,
        )

    def _update_drive_characteristics(self) -> None:
        self._is_external_drive_directory = Utils.is_external_drive(self.directory)

    def _stop_incremental_load(self) -> None:
        if self._incremental_thread is not None and self._incremental_thread.is_alive():
            self._incremental_stop_event.set()
        self._incremental_thread = None
        self._incremental_stop_event = threading.Event()
        self.is_incremental_loading = False
        self._incremental_scanned_dirs = 0
        self._incremental_files_discovered = 0

    def _start_incremental_load(self) -> None:
        self._incremental_refresh_armed = False
        self.is_incremental_loading = True
        self._incremental_scanned_dirs = 0
        self._incremental_files_discovered = 0
        self._files = []
        self.filepaths = []

        seed = self._preferred_initial_file
        self._preferred_initial_file = None
        self._incremental_seed_path = None
        if seed and os.path.isfile(seed):
            ext = os.path.splitext(seed)[1].lower()
            if ext in set(config.file_types):
                sf = self._files_cache.get(seed) or SortableFile(seed)
                self._files_cache[seed] = sf
                self._files = [sf]
                self.filepaths = self.get_sorted_files(list(self._files))
                self._incremental_seed_path = seed

        thread = threading.Thread(
            target=self._incremental_load_worker,
            name="file_browser_incremental_load",
            daemon=True,
        )
        self._incremental_thread = thread
        thread.start()

    def _incremental_load_worker(self) -> None:
        """
        Scan and merge files in batches for large directories.

        Important behavior note:
        during incremental load, `get_files()` returns a sorted view of the
        currently discovered subset, not the final complete directory set.
        Until loading completes, "first/last" reflects that subset only.
        """
        allowed_extensions = set(config.file_types)
        batch: List[Tuple[str, Optional[os.DirEntry]]] = []
        to_scan = [self.directory]
        seen_paths = set(self.filepaths)
        # The seed path was inserted verbatim and may differ in string form
        # from scandir's entry.path for the same file; compare normalized so
        # the seed file isn't added a second time. Basename pre-check keeps
        # the normpath cost off the common per-file path.
        seed = self._incremental_seed_path
        seed_basename = os.path.basename(seed) if seed else None
        norm_seed = os.path.normcase(os.path.normpath(seed)) if seed else None
        stop_event = self._incremental_stop_event
        while to_scan and not stop_event.is_set():
            current_dir = to_scan.pop()
            self._incremental_scanned_dirs += 1
            try:
                with os.scandir(current_dir) as entries:
                    for entry in entries:
                        if stop_event.is_set():
                            break
                        if self.recursive and entry.is_dir(follow_symlinks=False):
                            to_scan.append(entry.path)
                        elif entry.is_file(follow_symlinks=False):
                            ext = os.path.splitext(entry.name)[1].lower()
                            if ext in allowed_extensions and entry.path not in seen_paths:
                                if (seed_basename is not None
                                        and entry.name == seed_basename
                                        and os.path.normcase(os.path.normpath(entry.path)) == norm_seed):
                                    continue
                                batch.append((entry.path, entry))
                                seen_paths.add(entry.path)
                                self._incremental_files_discovered += 1
                                if len(batch) >= self._incremental_batch_size:
                                    self._merge_incremental_batch(batch)
                                    batch = []
            except PermissionError:
                continue
            except OSError:
                continue

        if batch and not stop_event.is_set():
            self._merge_incremental_batch(batch)
        self.is_incremental_loading = False

    def _merge_incremental_batch(self, batch: List[Tuple[str, Optional[os.DirEntry]]]) -> None:
        if len(batch) == 0:
            return
        for path, dir_entry in batch:
            if path in self._files_cache:
                sf = self._files_cache[path]
            else:
                sf = SortableFile(path, dir_entry=dir_entry)
                self._files_cache[path] = sf
            self._files.append(sf)
        self.filepaths = self.get_sorted_files(list(self._files))

    def get_files_sorted_for_operation(
        self, sort_by: SortBy, sort: Sort = Sort.ASC
    ) -> List[str]:
        """
        Return files in a caller-requested sort order without changing the
        browser's persistent sort settings.

        Uses cached SortableFile instances, so time-based sorts can reuse
        existing stat-derived metadata.

        The returned paths are exactly the browser's current file list: when
        ``self.recursive`` is True, that list includes files in subfolders
        (same scope as navigation); each path keeps its directory.
        """
        if len(self._files) == 0:
            return []

        original_sort_by = self.sort_by
        original_sort = self.sort
        try:
            self.sort_by = sort_by
            self.sort = sort
            return list(self.get_sorted_files(list(self._files)))
        finally:
            self.sort_by = original_sort_by
            self.sort = original_sort

    def get_files_with_retry(self, retry_with_delay: int = 0) -> List[str]:
        files = self.get_files()
        if len(files) == 0 and retry_with_delay > 0:
            if retry_with_delay > 3:
                return files
            logger.warning(
                _("No files found, sleeping for {0} seconds and trying again...").format(retry_with_delay)
            )
            sleep(retry_with_delay)
            return self.get_files_with_retry(retry_with_delay=retry_with_delay+1)
        return files

    def get_sorted_files(self, sortable_files: List[SortableFile], return_sortable_files: bool = False):
        if self._file_list is not None and self._list_sort is not None:
            sortable_files = self._sorted_by_list(sortable_files)
        elif self.sort == Sort.RANDOM:
            sortable_files = list(sortable_files)
            shuffle(sortable_files)  # TODO technically should be caching the random sort state somehow
        else:
            reverse = self.sort == Sort.DESC

            if self.sort_by == SortBy.FULL_PATH:
                sortable_files.sort(key=lambda sf: sf.full_file_path.lower(), reverse=reverse)
            elif self.sort_by == SortBy.NAME:
                sortable_files = Utils.alphanumeric_sort(sortable_files, text_lambda=lambda sf: sf.basename.lower(), reverse=reverse)
            elif self.sort_by == SortBy.CREATION_TIME:
                sortable_files.sort(key=lambda sf: sf.ctime, reverse=reverse)
            elif self.sort_by == SortBy.MODIFY_TIME:
                sortable_files.sort(key=lambda sf: sf.mtime, reverse=reverse)
            elif self.sort_by == SortBy.TYPE:
                # Sort by full path first, then by extension
                sortable_files.sort(key=lambda sf: sf.full_file_path.lower(), reverse=reverse)
                sortable_files.sort(key=lambda sf: sf.extension.lower(), reverse=reverse)
            elif self.sort_by == SortBy.SIZE:
                # Sort by full path first, then by size
                sortable_files.sort(key=lambda sf: sf.full_file_path.lower(), reverse=reverse)
                sortable_files.sort(key=lambda sf: sf.size, reverse=reverse)
            elif self.sort_by == SortBy.NAME_LENGTH:
                # Sort by full path first, then by name length
                sortable_files.sort(key=lambda sf: sf.full_file_path.lower(), reverse=reverse)
                sortable_files.sort(key=lambda sf: sf.name_length, reverse=reverse)
            elif self.sort_by == SortBy.IMAGE_PIXELS:
                # Sort by full path first, then by total pixels
                sortable_files.sort(key=lambda sf: sf.full_file_path.lower(), reverse=reverse)
                sortable_files.sort(key=lambda sf: sf.get_image_pixels(), reverse=reverse)
            elif self.sort_by == SortBy.IMAGE_HEIGHT:
                # Sort by full path first, then by height
                sortable_files.sort(key=lambda sf: sf.full_file_path.lower(), reverse=reverse)
                sortable_files.sort(key=lambda sf: sf.get_image_height(), reverse=reverse)
            elif self.sort_by == SortBy.IMAGE_WIDTH:
                # Sort by full path first, then by width
                sortable_files.sort(key=lambda sf: sf.full_file_path.lower(), reverse=reverse)
                sortable_files.sort(key=lambda sf: sf.get_image_width(), reverse=reverse)
            elif self.sort_by == SortBy.RELATED_IMAGE:
                basename_lookup = {sf.basename: sf for sf in sortable_files}
                sortable_files.sort(key=lambda sf: (sf.get_origin_image_or_self(basename_lookup), sf.basename.lower()), reverse=reverse)
            elif self.sort_by == SortBy.SUFFIX:
                # Sort by full path first, then by basename, then by suffix
                sortable_files.sort(key=lambda sf: sf.full_file_path.lower(), reverse=reverse)
                sortable_files.sort(key=lambda sf: sf.basename.lower(), reverse=reverse)
                sortable_files.sort(key=lambda sf: sf.get_suffix().lower(), reverse=reverse)

        # Return either SortableFile objects or filepaths
        if return_sortable_files:
            return sortable_files
        else:
            # Extract the file path only
            filepaths = [sf.full_file_path for sf in sortable_files]
            return filepaths

    def _sorted_by_list(self, sortable_files: List[SortableFile]) -> List[SortableFile]:
        """sortable_files in the open list's sort order. Files gathered from
        the list carry the list's own path strings; path_key covers any other
        form, and a file not in the list goes last."""
        order = order_paths(self._file_list, self._list_sort)
        positions = {p: i for i, p in enumerate(order)}
        key_positions = None
        end = len(order)

        def position(sf: SortableFile) -> int:
            nonlocal key_positions
            found = positions.get(sf.full_file_path)
            if found is not None:
                return found
            if key_positions is None:
                key_positions = {path_key(p): i for i, p in enumerate(order)}
            return key_positions.get(path_key(sf.full_file_path), end)

        return sorted(sortable_files, key=position)

    def _gather_files(self, files: Optional[List[str]] = None) -> None:
        allowed_extensions = config.file_types
        if files is None:  # This is not the standard use case, only used in methods where we don't care about sorting
            self.filepaths.clear()
            files = self.filepaths

        inclusions, exclusions = FileBrowser._parse_filter(self.filter or "")

        if inclusions:
            if self.use_file_paths_json:
                filepaths = self.load_file_paths_json()
                candidate_files = [f for f in filepaths if any(re.search(term, f) for term in inclusions)]
                if exclusions:
                    candidate_files = [f for f in candidate_files if not any(re.search(term, f) for term in exclusions)]
            else:
                seen: set = set()
                candidate_files = []
                for term in inclusions:
                    pattern = "**/" + term if self.recursive else term
                    if "*" not in pattern or (pattern.startswith("**") and not pattern.endswith("*")):
                        pattern += "*"
                    recursive = self.recursive or term.startswith("**/")
                    for f in glob.glob(os.path.join(self.directory, pattern), recursive=recursive):
                        if f not in seen:
                            seen.add(f)
                            candidate_files.append(f)
                if exclusions:
                    candidate_files = [f for f in candidate_files if not any(fnmatch.fnmatch(os.path.basename(f), term) for term in exclusions)]
            for f in candidate_files:
                for ext in allowed_extensions:
                    if f.lower().endswith(ext):
                        files.append(f)
        elif exclusions:
            # No inclusions — gather full file set then subtract exclusions.
            if self.use_file_paths_json:
                filepaths = self.load_file_paths_json()
                for f in filepaths:
                    if any(re.search(term, f) for term in exclusions):
                        continue
                    for ext in allowed_extensions:
                        if f.lower().endswith(ext):
                            files.append(f)
            else:
                pattern = "**/*" if self.recursive else "*"
                candidate_files = glob.glob(os.path.join(self.directory, pattern), recursive=self.recursive)
                candidate_files = [f for f in candidate_files if not any(fnmatch.fnmatch(os.path.basename(f), term) for term in exclusions)]
                for f in candidate_files:
                    for ext in allowed_extensions:
                        if f.lower().endswith(ext):
                            files.append(f)
        elif self.use_file_paths_json:
            filepaths = self.load_file_paths_json()
            _pat = "**/" if self.recursive else ""
            for ext in allowed_extensions:
                if self.use_file_paths_json:
                    files.extend([f for f in filepaths if f.lower().endswith(ext)])
                else:
                    files.extend(glob.glob(os.path.join(self.directory, _pat + "*" + ext), recursive=self.recursive))
        else:
            with Utils.file_operation_lock:
                to_scan = [self.directory]
                while to_scan:
                    current_dir = to_scan.pop()
                    try:
                        with os.scandir(current_dir) as it:
                            for entry in it:
                                if entry.is_dir(follow_symlinks=False) and self.recursive:
                                    to_scan.append(entry.path)
                                elif entry.is_file(follow_symlinks=False):
                                    ext = os.path.splitext(entry.name)[1].lower()
                                    if ext in allowed_extensions:
                                        files.append(entry.path)
                                        if self._capture_scan_entries:
                                            self._scan_dir_entries[entry.path] = entry
                    except PermissionError:
                        logger.warning(_("Permission denied: {0}").format(current_dir))

    def count_files_by_type_in_directory(self, recursive: bool = True) -> Dict[str, int]:
        """
        Count ALL files by type in a specified directory, including unsupported file types.
        This is used for delete confirmation to show users exactly what they're deleting.
        
        Args:
            directory_path: Path to the directory to scan
            recursive: Whether to scan subdirectories recursively
            
        Returns:
            Dictionary mapping file extensions to counts, plus 'total' and 'subdirectories' keys
        """
        if not os.path.exists(self.directory) or not os.path.isdir(self.directory):
            return {}
            
        file_counts = {}
        total_count = 0
        subdirectory_count = 0
        
        try:
            with Utils.file_operation_lock:
                to_scan = [self.directory]
                while to_scan:
                    current_dir = to_scan.pop()
                    try:
                        with os.scandir(current_dir) as it:
                            for entry in it:
                                if entry.is_dir(follow_symlinks=False) and recursive:
                                    to_scan.append(entry.path)
                                    subdirectory_count += 1
                                elif entry.is_file(follow_symlinks=False):
                                    ext = os.path.splitext(entry.name)[1].lower()
                                    if ext == "":  # Files with no extension
                                        ext = "(no extension)"
                                    file_counts[ext] = file_counts.get(ext, 0) + 1
                                    total_count += 1
                    except PermissionError:
                        logger.warning(_("Permission denied: {0}").format(current_dir))
        except Exception as e:
            logger.error(_("Error counting files in directory {0}: {1}").format(self.directory, e))
            return {}
            
        file_counts['__total'] = total_count
        file_counts['__subdirectories'] = subdirectory_count
        return file_counts

    def get_file_type_summary_for_directory(self, recursive: bool = True) -> str:
        """
        Get a human-readable summary of ALL file types in a directory.
        This shows users exactly what they're about to delete.
        
        Args:
            directory_path: Path to the directory to scan
            recursive: Whether to scan subdirectories recursively
            
        Returns:
            Formatted string showing file type counts and subdirectory count
        """
        file_counts = self.count_files_by_type_in_directory(recursive)
        
        if not file_counts or file_counts.get('__total', 0) == 0:
            return _("No files found")

        total = file_counts.pop('__total', 0)
        subdirectories = file_counts.pop('__subdirectories', 0)
        
        # Sort by count (descending) and then by extension
        sorted_counts = sorted(file_counts.items(), key=lambda x: (-x[1], x[0]))
        
        # Build the summary string
        summary_parts = []
        for ext, count in sorted_counts:
            if count == 1:
                summary_parts.append(_("{0}: {1} file").format(ext, count))
            else:
                summary_parts.append(_("{0}: {1} files").format(ext, count))
                
        summary = "\n".join(summary_parts)
        # Add totals
        if subdirectories > 0:
            summary += "\n\n" + _("Subdirectories") + f": {subdirectories}"
        
        summary += "\n" + _("Total files") + f": {total}"
        
        return summary
