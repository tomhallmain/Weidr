"""The MCP file list tools against a live AppWindow: MCPServerExtension.dispatch
-> QtWindowMCPSession -> the window's open_file_list / close_file_list actions
and its FileBrowser."""
from __future__ import annotations

import pytest

from extensions.mcp_server import MCPServerExtension, MCPToolError
from files.marked_files import MarkedFiles
from tests.ui.app_window_fixtures import make_png
from ui.app_window.mcp_session_qt import QtWindowMCPSession


@pytest.fixture
def listed(tmp_path):
    """Two PNGs outside the window's directory and a CSV listing them as z, y."""
    folder = tmp_path / "listed"
    folder.mkdir()
    y, z = str(folder / "y.png"), str(folder / "z.png")
    make_png(y)
    make_png(z)
    csv_path = tmp_path / "lists" / "list.csv"
    csv_path.parent.mkdir()
    csv_path.write_text(f"path,label\n{z},cat\n{y},dog\n", encoding="utf-8", newline="")
    return {"csv": str(csv_path), "y": y, "z": z, "tmp": tmp_path}


def _server(win):
    session = QtWindowMCPSession(win)
    return MCPServerExtension(session_resolver=lambda: session, host="localhost", port=6100, token="")


def test_open_walk_record_close(window_with_dir, listed, qtbot):
    win, media_dir = window_with_dir
    directory_files = list(win.file_browser.get_files())
    ext = _server(win)

    summary = ext.dispatch("open_file_list", {"list_path": listed["csv"], "path_column": "path"})
    assert (summary["files"], summary["path_column"]) == (2, "path")
    assert win.file_browser.get_files() == [listed["z"], listed["y"]]
    qtbot.waitUntil(lambda: win.media_path == listed["z"], timeout=2000)
    assert ext.dispatch("get_index") == {"index": 1, "count": 2}
    assert ext.dispatch("next_file")["path"] == listed["y"]

    assert ext.dispatch("get_file_record", {})["record"]["record"] == {"label": "dog"}
    assert ext.dispatch("get_file_record", {"path": listed["z"]})["record"]["record"] == {"label": "cat"}
    state = ext.dispatch("get_file_list", {})
    assert state["kind"] == "file_list" and state["can_close"] is True

    assert ext.dispatch("close_file_list", {})["kind"] == "directory"
    assert win.file_browser.file_list is None
    assert win.file_browser.get_files() == directory_files
    assert win.get_base_dir() == media_dir
    with pytest.raises(MCPToolError):
        ext.dispatch("close_file_list", {})


def test_open_refusal_leaves_the_window_alone(window_with_dir, listed):
    win, _media_dir = window_with_dir
    ext = _server(win)
    with pytest.raises(MCPToolError):
        ext.dispatch("open_file_list", {"list_path": listed["csv"], "sort_column": "nope"})
    assert win.file_browser.file_list is None


def test_moved_mark_keeps_its_place_and_record(window_with_dir, listed):
    win, _media_dir = window_with_dir
    ext = _server(win)
    ext.dispatch("open_file_list", {"list_path": listed["csv"], "path_column": "path"})
    target = listed["tmp"] / "sorted"
    target.mkdir()
    MarkedFiles.file_marks.clear()
    MarkedFiles.add_mark_if_not_present(listed["z"], win.app_actions)

    ext.dispatch("move_marks", {"target_dir": str(target)})

    new_z = str(target / "z.png")
    assert win.file_browser.get_files() == [new_z, listed["y"]]
    record = ext.dispatch("get_file_record", {"path": new_z})["record"]
    assert record["record"] == {"label": "cat"} and record["moved_from"] == listed["z"]


def test_export(window_with_dir, listed):
    win, _media_dir = window_with_dir
    ext = _server(win)
    ext.dispatch("open_file_list", {"list_path": listed["csv"], "path_column": "path"})
    out = listed["tmp"] / "export.csv"
    assert ext.dispatch("export_file_list", {"out_path": str(out)})["rows"] == 2
    assert out.read_text(encoding="utf-8").splitlines()[0] == "current_path,path,label"
