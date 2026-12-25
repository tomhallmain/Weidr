"""
The File List dialog's logic: describing what a window is browsing, the list
being set up (file, path column, sort, load result) and the settings
remembered between sessions. Qt-free, so it is tested without the dialog.
"""
from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

from Weidr.files.file_list_source import (
    FileList,
    FileListError,
    FolderSwap,
    ListSort,
    Table,
    build_file_list,
    column_previews,
    distinct_values,
    is_tabular,
    path_key,
    read_table,
)
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("file_list_settings")

RECENT_LISTS_KEY = "file_list_recent"
LIST_SETTINGS_KEY = "file_list_settings"
# The lists open in each window when the session was last stored, to reopen at startup.
OPEN_LISTS_KEY = "open_file_lists"
# Every list setup opened from the dialog (list_state() entries), newest
# first, offered for reopening as-is in the Recent Directories window.
SAVED_SETUPS_KEY = "file_list_saved_setups"
MAX_RECENT_LISTS = 10
MAX_SAVED_SETUPS = 20


def _cache(cache):
    if cache is not None:
        return cache
    from Weidr.utils.app_info_cache import app_info_cache
    return app_info_cache


# ----------------------------------------------------------------------
# Window state
# ----------------------------------------------------------------------
def describe_browser_state(file_browser, base_dir: Optional[str]) -> str:
    """What the window is browsing, for the top of the dialog."""
    file_list = file_browser.file_list
    if file_list is not None:
        count = len(file_browser.get_files())
        name = os.path.basename(file_list.list_path)
        if file_list.filter_column is not None:
            return _("Browsing list {0} (column {1}, rows where {2} = {3}, {4} files)").format(
                name, file_list.path_column, file_list.filter_column,
                file_list.filter_value, count)
        if file_list.path_column:
            return _("Browsing list {0} (column {1}, {2} files)").format(
                name, file_list.path_column, count)
        return _("Browsing list {0} ({1} files)").format(name, count)
    if file_browser.use_file_paths_json:
        return _("Browsing a list of {0} files").format(len(file_browser.get_files()))
    if base_dir:
        return _("Browsing directory {0}").format(base_dir)
    return _("No directory or list is open.")


def can_leave_list(file_browser, base_dir: Optional[str]) -> bool:
    """List mode can be turned off for a list opened through the dialog, in a
    window with a directory to return to."""
    return file_browser.file_list is not None and bool(base_dir)


def leave_list_note(file_browser, base_dir: Optional[str]) -> str:
    """Why list mode can't be turned off here, or "" when it can."""
    if file_browser.file_list is None and file_browser.use_file_paths_json:
        return _("This window's list was not opened here and stays open.")
    if file_browser.file_list is not None and not base_dir:
        return _("This window has no directory to return to; choose one in Recent "
                 "Directories to leave the list.")
    return ""


# ----------------------------------------------------------------------
# Remembered settings
# ----------------------------------------------------------------------
def settings_key(list_path: str, columns: List[str]) -> str:
    """Per list file and header row: a regenerated CSV with the same columns
    keeps its settings; a changed header starts from the defaults."""
    return path_key(list_path) + "|" + "\x1f".join(columns)


def recent_lists(cache=None) -> List[str]:
    stored = _cache(cache).get_meta(RECENT_LISTS_KEY, default_val=[]) or []
    return [p for p in stored if isinstance(p, str)]


def load_list_settings(list_path: str, columns: List[str], cache=None) -> Dict[str, Any]:
    stored = _cache(cache).get_meta(LIST_SETTINGS_KEY, default_val={}) or {}
    entry = stored.get(settings_key(list_path, columns))
    return dict(entry) if isinstance(entry, dict) else {}


def remember_list(list_path: str, columns: List[str], path_column: Optional[str],
                  list_sort: Optional[ListSort], cache=None,
                  row_filter: Optional[Tuple[str, str]] = None,
                  folder_swap: Optional[FolderSwap] = None) -> None:
    """Move list_path to the front of the recent lists and store its settings."""
    cache = _cache(cache)
    key = path_key(list_path)
    recent = [p for p in recent_lists(cache) if path_key(p) != key]
    cache.set_meta(RECENT_LISTS_KEY, ([list_path] + recent)[:MAX_RECENT_LISTS])

    stored = dict(cache.get_meta(LIST_SETTINGS_KEY, default_val={}) or {})
    sort = list_sort or ListSort()
    stored[settings_key(list_path, columns)] = {
        "path_column": path_column,
        "sort_column": sort.column,
        "descending": sort.descending,
        "filter_column": row_filter[0] if row_filter else None,
        "filter_value": row_filter[1] if row_filter else None,
        **_folder_swap_entry(folder_swap),
    }
    cache.set_meta(LIST_SETTINGS_KEY, stored)


def _folder_swap_entry(folder_swap: Optional[FolderSwap]) -> Dict[str, Optional[str]]:
    return {"folder_swap_from": folder_swap.from_column if folder_swap else None,
            "folder_swap_to": folder_swap.to_column if folder_swap else None}


def folder_swap_from(entry: Dict[str, Any], columns: List[str]) -> Optional[FolderSwap]:
    """The FolderSwap stored in entry (remember_list or list_state), or None
    when none is stored or either column is no longer in columns."""
    from_column, to_column = entry.get("folder_swap_from"), entry.get("folder_swap_to")
    if from_column in columns and to_column in columns and from_column != to_column:
        return FolderSwap(from_column, to_column)
    return None


# ----------------------------------------------------------------------
# Lists reopened at startup
# ----------------------------------------------------------------------
def list_state(file_list: FileList, list_sort: Optional[ListSort]) -> Dict[str, Any]:
    """What reopen_list needs to load file_list again. Moves made while it was
    open aren't kept: the list file still names the old paths, so a moved file
    counts as missing when the list is reopened."""
    return {
        "list_path": file_list.list_path,
        "path_column": file_list.path_column,
        "filter_column": file_list.filter_column,
        "filter_value": file_list.filter_value,
        "list_sort": None if list_sort is None else {
            "column": list_sort.column, "descending": list_sort.descending},
        **_folder_swap_entry(file_list.folder_swap),
    }


def saved_open_lists(cache=None) -> List[Dict[str, Any]]:
    """The open lists stored with the window state: list_state() entries plus
    secondary (bool) and base_dir of the window that had them."""
    stored = _cache(cache).get_meta(OPEN_LISTS_KEY, default_val=[]) or []
    return [entry for entry in stored if isinstance(entry, dict)]


def reopen_list(state: Dict[str, Any], allowed_extensions
                ) -> Optional[Tuple[FileList, Optional[ListSort]]]:
    """Load a list saved by list_state, or None (logged) when it no longer
    loads or has no files to browse."""
    list_path = state.get("list_path") if isinstance(state, dict) else None
    if not isinstance(list_path, str):
        return None
    try:
        file_list = build_file_list(
            list_path, allowed_extensions, path_column=state.get("path_column"),
            filter_column=state.get("filter_column"), filter_value=state.get("filter_value"),
            follow_moved_paths=False)
    except (FileListError, OSError) as e:
        logger.warning(_("Could not reopen the file list {0}: {1}").format(list_path, e))
        return None
    if not file_list.paths:
        logger.warning(_("Could not reopen the file list {0}: no files to browse.").format(list_path))
        return None
    file_list.folder_swap = folder_swap_from(state, file_list.columns)
    sort = state.get("list_sort")
    list_sort = None
    if isinstance(sort, dict):
        column = sort.get("column")
        list_sort = ListSort(column if column in file_list.columns else None,
                             bool(sort.get("descending", False)))
    return file_list, list_sort


# ----------------------------------------------------------------------
# Saved list setups
# ----------------------------------------------------------------------
def _setup_identity(state: Dict[str, Any]) -> Tuple:
    """Two setups are the same when they open the same files in the same order."""
    sort = state.get("list_sort") or {}
    return (path_key(state["list_path"]), state.get("path_column"),
            state.get("filter_column"), state.get("filter_value"),
            sort.get("column"), bool(sort.get("descending", False)))


def saved_setups(cache=None) -> List[Dict[str, Any]]:
    stored = _cache(cache).get_meta(SAVED_SETUPS_KEY, default_val=[]) or []
    return [entry for entry in stored
            if isinstance(entry, dict) and isinstance(entry.get("list_path"), str)]


def save_setup(state: Dict[str, Any], cache=None) -> None:
    """Put state (a list_state() entry) first in the saved setups, keeping at
    most MAX_SAVED_SETUPS."""
    identity = _setup_identity(state)
    others = [s for s in saved_setups(cache) if _setup_identity(s) != identity]
    _cache(cache).set_meta(SAVED_SETUPS_KEY, ([dict(state)] + others)[:MAX_SAVED_SETUPS])


def remove_setup(state: Dict[str, Any], cache=None) -> None:
    identity = _setup_identity(state)
    _cache(cache).set_meta(
        SAVED_SETUPS_KEY, [s for s in saved_setups(cache) if _setup_identity(s) != identity])


def clear_setups(cache=None) -> None:
    _cache(cache).set_meta(SAVED_SETUPS_KEY, [])


def describe_setup(state: Dict[str, Any]) -> str:
    """One line naming the list file and whatever narrows or orders it."""
    parts = [os.path.basename(state["list_path"])]
    if state.get("path_column"):
        parts.append(_("column {0}").format(state["path_column"]))
    if state.get("filter_column") is not None:
        parts.append(_("rows where {0} = {1}").format(
            state["filter_column"], state.get("filter_value")))
    sort = state.get("list_sort") or {}
    if sort.get("column") is not None:
        if sort.get("descending"):
            parts.append(_("sorted by {0}, descending").format(sort["column"]))
        else:
            parts.append(_("sorted by {0}").format(sort["column"]))
    elif sort.get("descending"):
        parts.append(_("list order reversed"))
    if state.get("folder_swap_from") and state.get("folder_swap_to"):
        parts.append(_("moves from folder {0} to {1}").format(
            state["folder_swap_from"], state["folder_swap_to"]))
    return " — ".join(parts)


def open_saved_setup(state: Dict[str, Any], allowed_extensions, cache=None
                     ) -> Optional[Tuple[FileList, Optional[ListSort]]]:
    """Load a saved setup and record it as the newest saved setup and recent
    list, or None (logged) when it no longer loads."""
    loaded = reopen_list(state, allowed_extensions)
    if loaded is None:
        return None
    file_list, list_sort = loaded
    row_filter = ((file_list.filter_column, file_list.filter_value)
                  if file_list.filter_column is not None else None)
    remember_list(file_list.list_path, file_list.columns, file_list.path_column,
                  list_sort, cache, row_filter=row_filter, folder_swap=file_list.folder_swap)
    # Reopening can drop a sort column the list no longer has, so the setup
    # saved now can differ from state.
    remove_setup(state, cache)
    save_setup(list_state(file_list, list_sort), cache)
    return file_list, list_sort


# ----------------------------------------------------------------------
# The list being set up
# ----------------------------------------------------------------------
class FileListDraft:
    """
    The dialog's working list: load a file, then change the path column or
    sort; file_list holds the result of the last successful load. A CSV/TSV
    is read once per load; changing the path column rebuilds from that table.
    """

    def __init__(self, allowed_extensions, cache=None):
        self._allowed = tuple(allowed_extensions)
        self._cache = cache
        self.list_path: Optional[str] = None
        self.table: Optional[Table] = None
        self.file_list: Optional[FileList] = None
        self.list_sort: ListSort = ListSort()
        # (column, value): only rows with that value in that column; None for all rows.
        self.row_filter: Optional[Tuple[str, str]] = None
        # Set on each file_list built (FileList.folder_swap).
        self.folder_swap: Optional[FolderSwap] = None
        self.error: Optional[str] = None

    @property
    def is_tabular(self) -> bool:
        return self.table is not None

    @property
    def columns(self) -> List[str]:
        return list(self.table.columns) if self.table is not None else []

    @property
    def path_column(self) -> Optional[str]:
        return self.file_list.path_column if self.file_list is not None else None

    def previews(self) -> Dict[str, List[str]]:
        return column_previews(self.table) if self.table is not None else {}

    def load(self, list_path: str, path_column: Optional[str] = None,
             list_sort: Optional[ListSort] = None,
             row_filter: Optional[Tuple[Optional[str], Optional[str]]] = None,
             folder_swap: Optional[Tuple[Optional[str], Optional[str]]] = None) -> bool:
        """
        Read list_path. Without path_column / list_sort / row_filter /
        folder_swap, the settings remembered for this file and header are
        used, else the defaults; row_filter=(None, None) means no filter and
        folder_swap=(None, None) no folder columns. False, with error set,
        when the file can't be read.
        """
        self.list_path = list_path
        self.table = None
        self.file_list = None
        self.row_filter = None
        self.folder_swap = None
        self.error = None
        if not list_path or not os.path.isfile(list_path):
            self.error = _("The list file {0} does not exist.").format(list_path)
            return False
        try:
            if is_tabular(list_path):
                self.table = read_table(list_path)
            remembered = load_list_settings(list_path, self.columns, self._cache)
            if path_column is None:
                column = remembered.get("path_column")
                path_column = column if column in self.columns else None
            if list_sort is None:
                sort_column = remembered.get("sort_column")
                if sort_column is not None and sort_column not in self.columns:
                    sort_column = None
                list_sort = ListSort(sort_column, bool(remembered.get("descending", False)))
            self.list_sort = list_sort
            if row_filter is None:
                row_filter = (remembered.get("filter_column"), remembered.get("filter_value"))
            filter_column, filter_value = row_filter
            if filter_column in self.columns and filter_value is not None:
                self.row_filter = (filter_column, filter_value)
            if folder_swap is None:
                self.folder_swap = folder_swap_from(remembered, self.columns)
            else:
                self.folder_swap = folder_swap_from(
                    {"folder_swap_from": folder_swap[0], "folder_swap_to": folder_swap[1]},
                    self.columns)
            self.file_list = build_file_list(list_path, self._allowed, path_column=path_column,
                                             table=self.table, follow_moved_paths=False,
                                             **self._filter_args())
            self.file_list.folder_swap = self.folder_swap
        except FileListError as e:
            self.error = str(e)
            self.file_list = None
            return False
        return True

    def _filter_args(self) -> Dict[str, Optional[str]]:
        if self.row_filter is None:
            return {}
        return {"filter_column": self.row_filter[0], "filter_value": self.row_filter[1]}

    def _rebuild(self, path_column: Optional[str]) -> bool:
        if self.table is None or self.list_path is None:
            return False
        try:
            self.file_list = build_file_list(self.list_path, self._allowed, path_column=path_column,
                                             table=self.table, follow_moved_paths=False,
                                             **self._filter_args())
            self.file_list.folder_swap = self.folder_swap
            self.error = None
        except FileListError as e:
            self.error = str(e)
            self.file_list = None
            return False
        return True

    def set_path_column(self, column: str) -> bool:
        return self._rebuild(column)

    def set_filter(self, column: Optional[str], value: Optional[str]) -> bool:
        """Only rows whose column equals value; column None for every row."""
        if self.table is None:
            return False
        if column is None or column not in self.columns or value is None:
            self.row_filter = None
        else:
            self.row_filter = (column, value)
        return self._rebuild(self.path_column)

    def filter_values(self, column: str) -> List[Tuple[str, int]]:
        """column's distinct values with their row counts, most rows first."""
        if self.table is None or column not in self.columns:
            return []
        return distinct_values(self.table, column)

    def set_folder_swap(self, from_column: Optional[str], to_column: Optional[str]) -> None:
        """Folder columns for moving files (FolderSwap); None when either
        column is None or unknown, or both are the same."""
        self.folder_swap = folder_swap_from(
            {"folder_swap_from": from_column, "folder_swap_to": to_column}, self.columns)
        if self.file_list is not None:
            self.file_list.folder_swap = self.folder_swap

    def set_sort(self, column: Optional[str], descending: bool) -> None:
        if column is not None and column not in self.columns:
            column = None
        self.list_sort = ListSort(column, descending)

    def summary(self) -> str:
        if self.error:
            return self.error
        if self.file_list is None:
            return _("Choose a list file.")
        if self.row_filter is not None:
            return _("Only rows where {0} = {1}.").format(*self.row_filter) + " " + \
                self.file_list.summary()
        return self.file_list.summary()

    def open_refusal(self) -> Optional[str]:
        """Why the list can't be opened, or None when it can."""
        if self.error:
            return self.error
        if self.file_list is None:
            return _("Choose a list file.")
        if not self.file_list.paths:
            return _("The list has no existing files of a supported type to browse.")
        return None

    def remember(self) -> None:
        if self.list_path is None or self.file_list is None:
            return
        remember_list(self.list_path, self.columns, self.file_list.path_column,
                      self.list_sort, self._cache, row_filter=self.row_filter,
                      folder_swap=self.folder_swap)
        save_setup(list_state(self.file_list, self.list_sort), self._cache)
