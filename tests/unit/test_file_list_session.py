"""files/file_list_session.py: loading a file list for an MCP session the
way the File List dialog does, and reporting a browser's list, a file's
record, closing and exporting as plain data."""

from __future__ import annotations

import csv
import os

import pytest
from PIL import Image

from Weidr.files import file_list_session as fls
from Weidr.files.file_browser import FileBrowser
from Weidr.files.file_list_settings import remember_list
from Weidr.files.file_list_source import ListSort

EXTS = (".png",)


class _FakeCache:
    def __init__(self):
        self.meta = {}

    def get_meta(self, key, default_val=None):
        return self.meta.get(key, default_val)

    def set_meta(self, key, value):
        self.meta[key] = value


def _png(path):
    Image.new("RGB", (4, 4)).save(path, format="PNG")
    return str(path)


@pytest.fixture
def listed(tmp_path):
    folder = tmp_path / "media"
    folder.mkdir()
    a, b, c = (_png(folder / n) for n in ("a.png", "b.png", "c.png"))
    gone = str(folder / "gone.png")
    list_path = tmp_path / "list.csv"
    with open(list_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "label", "score"])
        writer.writerows([[b, "dog", "2"], [a, "cat", "3"], [c, "cat", "1"], [gone, "cat", "9"]])
    return {"list_path": str(list_path), "a": a, "b": b, "c": c, "gone": gone, "folder": str(folder)}


def _load(listed, cache=None, **kwargs):
    return fls.load_list(listed["list_path"], EXTS, cache=cache or _FakeCache(), path_column="file", **kwargs)


# -- load_list / load_summary ---------------------------------------------------

def test_load_in_list_order_with_summary(listed):
    draft = _load(listed)
    summary = fls.load_summary(draft)
    assert draft.file_list.paths == [listed["b"], listed["a"], listed["c"]]
    assert (summary["rows"], summary["files"]) == (4, 3)
    assert summary["missing"] == {"count": 1, "paths": [listed["gone"]], "truncated": False}
    assert summary["path_column"] == "file"
    assert summary["filter"] is None
    assert summary["sort"] == {"column": None, "descending": False}
    assert summary["columns"] == ["file", "label", "score"]


def test_filter_and_sort(listed):
    draft = _load(listed, filter_column="label", filter_value="cat", sort_column="score", descending=True)
    assert set(draft.file_list.paths) == {listed["a"], listed["c"]}
    summary = fls.load_summary(draft)
    assert summary["filter"] == {"column": "label", "value": "cat"}
    assert summary["sort"] == {"column": "score", "descending": True}


def test_omitted_settings_use_the_remembered_ones(listed):
    cache = _FakeCache()
    remember_list(listed["list_path"], ["file", "label", "score"], "file", ListSort("score", True),
                  cache, row_filter=("label", "cat"))
    draft = fls.load_list(listed["list_path"], EXTS, cache=cache)
    assert draft.file_list.filter_column == "label"
    assert draft.list_sort == ListSort("score", True)


def test_missing_paths_are_capped(listed, monkeypatch):
    monkeypatch.setattr(fls, "MAX_LISTED_PATHS", 0)
    summary = fls.load_summary(_load(listed))
    assert summary["missing"] == {"count": 1, "paths": [], "truncated": True}


@pytest.mark.parametrize("kwargs, message", [
    (dict(filter_column="nope", filter_value="x"), "filter_column 'nope'"),
    (dict(sort_column="nope"), "sort_column 'nope'"),
    (dict(filter_column="label"), "go together"),
])
def test_refusals(listed, kwargs, message):
    with pytest.raises(ValueError, match=message):
        _load(listed, **kwargs)


def test_unknown_path_column_and_missing_file_are_refused(listed, tmp_path):
    with pytest.raises(ValueError):
        fls.load_list(listed["list_path"], EXTS, cache=_FakeCache(), path_column="nope")
    with pytest.raises(ValueError):
        fls.load_list(str(tmp_path / "none.csv"), EXTS, cache=_FakeCache())


def test_list_without_existing_files_is_refused(listed):
    with pytest.raises(ValueError):
        _load(listed, filter_column="label", filter_value="bird")


# -- Browser state, records, close, export ------------------------------------------

@pytest.fixture
def browser(listed):
    fb = FileBrowser(listed["folder"])
    fb.set_directory(listed["folder"])
    draft = _load(listed)
    fb.enable_file_list(draft.file_list, draft.list_sort)
    return fb


def test_browser_state(listed, browser):
    state = fls.browser_state(browser, listed["folder"])
    assert state["kind"] == "file_list" and state["list_path"] == listed["list_path"]
    assert state["file_count"] == 3 and state["can_close"] is True
    browser.disable_file_list()
    assert fls.browser_state(browser, listed["folder"])["kind"] == "directory"


def test_file_record_and_moves(listed, browser, tmp_path):
    record = fls.file_record(browser, listed["a"])
    assert record["record"] == {"label": "cat", "score": "3"}
    assert "moved_from" not in record
    assert fls.file_record(browser, os.path.join(listed["folder"], "other.png")) is None

    target = tmp_path / "moved"
    target.mkdir()
    new_a = str(target / "a.png")
    os.replace(listed["a"], new_a)
    with FileBrowser.noting_moves([(listed["a"], new_a)]):
        browser.refresh(removed_files=[listed["a"]])
    moved = fls.file_record(browser, new_a)
    assert moved["record"]["label"] == "cat" and moved["moved_from"] == listed["a"]


def test_record_defaults_to_the_current_file(listed, browser):
    assert fls.file_record(browser, None)["path"] == browser.current_file()


def test_close_refusal(listed, browser):
    assert fls.close_refusal(browser, listed["folder"]) is None
    assert "no directory" in fls.close_refusal(browser, None)
    browser.disable_file_list()
    assert fls.close_refusal(browser, listed["folder"]) == "no file list is open"
    assert fls.file_record(browser, listed["a"]) is None


def test_export(listed, browser, tmp_path):
    out = tmp_path / "out.csv"
    assert fls.export_browsed(browser, str(out)) == {"out_path": str(out), "rows": 3}
    with open(out, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows[0] == ["current_path", "file", "label", "score"]
    assert [r[0] for r in rows[1:]] == browser.get_files()
    browser.disable_file_list()
    with pytest.raises(ValueError, match="no file list is open"):
        fls.export_browsed(browser, str(out))
