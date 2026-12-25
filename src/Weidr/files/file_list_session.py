"""File list operations of an MCP session (extensions/mcp_server.py), shared
by the live-window and the headless session: loading a list the way the File
List dialog does, and reporting a browser's list, a file's record and an
export as plain data.

Messages here go to an MCP client as tool errors or data, so they are
English like the rest of the tool surface.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional

from Weidr.files.file_list_settings import FileListDraft, can_leave_list, describe_browser_state
from Weidr.files.file_list_source import FileList, ListSort, export_file_list, record_fields

# Most missing or unsupported paths a load summary lists; the counts are
# always complete.
MAX_LISTED_PATHS = 500


def load_list(list_path: str, allowed_extensions, *, path_column: Optional[str] = None,
              filter_column: Optional[str] = None, filter_value: Optional[str] = None,
              sort_column: Optional[str] = None, descending: Optional[bool] = None,
              cache=None) -> FileListDraft:
    """A FileListDraft of *list_path*, ready to open. Settings left None use
    the ones remembered for the list file and header, else the defaults
    (list order, no filter). Raises ValueError with the reason when the
    list can't be read, a named column doesn't exist or no file is left to
    browse."""
    if not list_path:
        raise ValueError("list_path is required")
    list_path = os.path.abspath(os.path.expanduser(list_path))
    if (filter_column is None) != (filter_value is None):
        raise ValueError("filter_column and filter_value go together")
    draft = FileListDraft(allowed_extensions, cache)
    row_filter = (filter_column, filter_value) if filter_column is not None else None
    if not draft.load(list_path, path_column=path_column, row_filter=row_filter):
        raise ValueError(draft.error or f"cannot read {list_path}")
    for name, column in (("filter_column", filter_column), ("sort_column", sort_column)):
        if column is not None and column not in draft.columns:
            raise ValueError(f"{name} {column!r} is not a column of the list "
                             f"(columns: {', '.join(draft.columns) or 'none'})")
    if sort_column is not None:
        draft.set_sort(sort_column, bool(descending))
    elif descending is not None:
        draft.set_sort(draft.list_sort.column, bool(descending))
    refusal = draft.open_refusal()
    if refusal:
        raise ValueError(refusal)
    return draft


def _capped(paths) -> Dict[str, Any]:
    paths = list(paths)
    return {"count": len(paths), "paths": paths[:MAX_LISTED_PATHS],
            "truncated": len(paths) > MAX_LISTED_PATHS}


def _sort_data(list_sort: Optional[ListSort]) -> Optional[Dict[str, Any]]:
    if list_sort is None:
        return None
    return {"column": list_sort.column, "descending": list_sort.descending}


def _filter_data(file_list: FileList) -> Optional[Dict[str, str]]:
    if file_list.filter_column is None:
        return None
    return {"column": file_list.filter_column, "value": file_list.filter_value}


def load_summary(draft: FileListDraft) -> Dict[str, Any]:
    """What open_file_list reports about the list it opened."""
    file_list = draft.file_list
    return {
        "list_path": file_list.list_path,
        "rows": file_list.row_count,
        "files": len(file_list.paths),
        "missing": _capped(file_list.missing),
        "duplicates": file_list.duplicate_count,
        "empty": file_list.empty_count,
        "unsupported": _capped(file_list.unsupported),
        "columns": list(file_list.columns),
        "path_column": file_list.path_column,
        "filter": _filter_data(file_list),
        "sort": _sort_data(draft.list_sort),
    }


def browser_state(file_browser, base_dir: Optional[str]) -> Dict[str, Any]:
    """What *file_browser* is browsing (get_file_list)."""
    file_list = file_browser.file_list
    state: Dict[str, Any] = {
        "description": describe_browser_state(file_browser, base_dir),
        "base_dir": base_dir,
        "file_count": len(file_browser.get_files()),
    }
    if file_list is not None:
        state.update({
            "kind": "file_list",
            "list_path": file_list.list_path,
            "columns": list(file_list.columns),
            "path_column": file_list.path_column,
            "filter": _filter_data(file_list),
            "sort": _sort_data(file_browser.list_sort),
            "can_close": can_leave_list(file_browser, base_dir),
        })
    elif file_browser.use_file_paths_json:
        state["kind"] = "configured_list"
    else:
        state["kind"] = "directory"
    return state


def file_record(file_browser, path: Optional[str]) -> Optional[Dict[str, Any]]:
    """The record of *path* (default: the current file) in the browser's
    list; None without a list or when the file has no row."""
    file_list = file_browser.file_list
    if file_list is None:
        return None
    path = path or file_browser.current_file()
    if not path or file_list.record_for(path) is None:
        return None
    data: Dict[str, Any] = {
        "list_path": file_list.list_path,
        "path_column": file_list.path_column,
        "path": path,
        "record": {f.column: f.value for f in record_fields(file_list, path)},
    }
    moved_from = file_list.moved_from_path(path)
    if moved_from:
        data["moved_from"] = moved_from
    return data


def close_refusal(file_browser, base_dir: Optional[str]) -> Optional[str]:
    """Why close_file_list is refused, or None when the list can be left."""
    if can_leave_list(file_browser, base_dir):
        return None
    if file_browser.file_list is not None:
        return "this session has no directory to return to; set_base_dir leaves the list"
    if file_browser.use_file_paths_json:
        return "this list was not opened with open_file_list and stays open"
    return "no file list is open"


def export_browsed(file_browser, out_path: str) -> Dict[str, Any]:
    """Write the files browsed now, with their records, to the CSV *out_path*
    (as the dialog's Export list)."""
    file_list = file_browser.file_list
    if file_list is None:
        raise ValueError("no file list is open")
    if not out_path:
        raise ValueError("out_path is required")
    out_path = os.path.abspath(os.path.expanduser(out_path))
    try:
        rows = export_file_list(file_list, file_browser.get_files(), out_path)
    except OSError as e:
        raise ValueError(f"cannot write {out_path}: {e}") from e
    return {"out_path": out_path, "rows": rows}
