"""Unit tests for files.file_list_settings: the File List dialog's logic
(window state text, leaving list mode, the draft list, remembered settings)."""
from __future__ import annotations

import os

import pytest
from PIL import Image

from files.file_browser import FileBrowser
from files.file_list_settings import (
    MAX_RECENT_LISTS,
    FileListDraft,
    can_leave_list,
    describe_browser_state,
    leave_list_note,
    list_state,
    load_list_settings,
    recent_lists,
    remember_list,
    reopen_list,
    saved_open_lists,
)
from files.file_list_source import ListSort, build_file_list
from utils.translations import _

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
def lists(tmp_path):
    """data/a.png, data/b.png; list.csv (path, alt, score) and list.json."""
    data = tmp_path / "data"
    data.mkdir()
    a = _png(data / "a.png")
    b = _png(data / "b.png")
    csv_path = tmp_path / "list.csv"
    csv_path.write_text(f"path,alt,score\n{b},{a},2\n{a},{a},1\n",
                        encoding="utf-8", newline="")
    json_path = tmp_path / "list.json"
    json_path.write_text(f'["{a}"]'.replace("\\", "\\\\"), encoding="utf-8")
    return {"a": a, "b": b, "csv": str(csv_path), "json": str(json_path),
            "dir": str(tmp_path)}


class TestBrowserState:
    def test_directory(self, lists):
        fb = FileBrowser(lists["dir"])
        assert describe_browser_state(fb, lists["dir"]) == \
            _("Browsing directory {0}").format(lists["dir"])
        assert not can_leave_list(fb, lists["dir"])
        assert leave_list_note(fb, lists["dir"]) == ""

    def test_nothing_open(self):
        fb = FileBrowser(".")
        assert describe_browser_state(fb, None) == _("No directory or list is open.")

    def test_dialog_list_with_column(self, lists):
        fb = FileBrowser(lists["dir"])
        fb.enable_file_list(build_file_list(lists["csv"], EXTS))
        assert describe_browser_state(fb, lists["dir"]) == \
            _("Browsing list {0} (column {1}, {2} files)").format("list.csv", "path", 2)
        assert can_leave_list(fb, lists["dir"])

    def test_dialog_json_list(self, lists):
        fb = FileBrowser(lists["dir"])
        fb.enable_file_list(build_file_list(lists["json"], EXTS))
        assert describe_browser_state(fb, lists["dir"]) == \
            _("Browsing list {0} ({1} files)").format("list.json", 1)

    def test_dialog_list_without_a_directory_cannot_be_left_here(self, lists):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(lists["csv"], EXTS))
        assert not can_leave_list(fb, None)
        assert leave_list_note(fb, None) == _(
            "This window has no directory to return to; choose one in Recent "
            "Directories to leave the list.")

    def test_list_from_elsewhere(self, lists):
        fb = FileBrowser(".")
        fb.enable_explicit_file_list([lists["a"], lists["b"]])
        assert describe_browser_state(fb, None) == _("Browsing a list of {0} files").format(2)
        assert not can_leave_list(fb, None)
        assert leave_list_note(fb, None) == \
            _("This window's list was not opened here and stays open.")


class TestRememberedSettings:
    def test_recent_lists_most_recent_first_without_repeats(self):
        cache = _FakeCache()
        for name in ("one.csv", "two.csv", "one.csv"):
            remember_list(os.path.abspath(name), ["path"], "path", None, cache)
        assert recent_lists(cache) == [os.path.abspath("one.csv"), os.path.abspath("two.csv")]

    def test_recent_lists_are_capped(self):
        cache = _FakeCache()
        for i in range(MAX_RECENT_LISTS + 3):
            remember_list(os.path.abspath(f"l{i}.csv"), [], None, None, cache)
        assert len(recent_lists(cache)) == MAX_RECENT_LISTS

    def test_settings_are_per_file_and_header(self):
        cache = _FakeCache()
        path = os.path.abspath("l.csv")
        remember_list(path, ["path", "score"], "path", ListSort("score", True), cache)

        assert load_list_settings(path, ["path", "score"], cache) == {
            "path_column": "path", "sort_column": "score", "descending": True,
            "filter_column": None, "filter_value": None}
        assert load_list_settings(path, ["path", "other"], cache) == {}

    def test_uses_the_app_info_cache_by_default(self, tmp_path):
        path = str(tmp_path / "l.csv")
        remember_list(path, ["path"], "path", None)
        assert recent_lists() == [path]


class TestFileListDraft:
    def test_load_csv_with_defaults(self, lists):
        draft = FileListDraft(EXTS, cache=_FakeCache())
        assert draft.load(lists["csv"])
        assert draft.is_tabular
        assert draft.columns == ["path", "alt", "score"]
        assert draft.path_column == "path"
        assert draft.file_list.paths == [lists["b"], lists["a"]]
        assert draft.list_sort == ListSort()
        assert draft.summary() == draft.file_list.summary()
        assert draft.open_refusal() is None

    def test_load_uses_remembered_settings(self, lists):
        cache = _FakeCache()
        remember_list(lists["csv"], ["path", "alt", "score"], "alt",
                      ListSort("score", True), cache)
        draft = FileListDraft(EXTS, cache=cache)
        draft.load(lists["csv"])
        assert draft.path_column == "alt"
        assert draft.list_sort == ListSort("score", True)

    def test_remembered_columns_that_no_longer_exist_are_ignored(self, lists):
        cache = _FakeCache()
        from files.file_list_settings import LIST_SETTINGS_KEY, settings_key
        cache.meta[LIST_SETTINGS_KEY] = {
            settings_key(lists["csv"], ["path", "alt", "score"]):
                {"path_column": "gone", "sort_column": "gone", "descending": True}}
        draft = FileListDraft(EXTS, cache=cache)
        draft.load(lists["csv"])
        assert draft.path_column == "path"
        assert draft.list_sort == ListSort(None, True)

    def test_explicit_column_and_sort_override_remembered(self, lists):
        cache = _FakeCache()
        remember_list(lists["csv"], ["path", "alt", "score"], "alt", ListSort("score"), cache)
        draft = FileListDraft(EXTS, cache=cache)
        draft.load(lists["csv"], path_column="path", list_sort=ListSort())
        assert draft.path_column == "path"
        assert draft.list_sort == ListSort()

    def test_set_path_column_rebuilds_from_the_table(self, lists):
        draft = FileListDraft(EXTS, cache=_FakeCache())
        draft.load(lists["csv"])
        assert draft.set_path_column("alt")
        assert draft.file_list.paths == [lists["a"]]
        assert draft.file_list.duplicate_count == 1

    def test_set_sort_ignores_unknown_columns(self, lists):
        draft = FileListDraft(EXTS, cache=_FakeCache())
        draft.load(lists["csv"])
        draft.set_sort("score", True)
        assert draft.list_sort == ListSort("score", True)
        draft.set_sort("nope", False)
        assert draft.list_sort == ListSort()

    def test_json_list_has_no_columns(self, lists):
        draft = FileListDraft(EXTS, cache=_FakeCache())
        assert draft.load(lists["json"])
        assert not draft.is_tabular
        assert draft.columns == []
        assert draft.previews() == {}
        assert draft.file_list.paths == [lists["a"]]

    def test_missing_file_is_an_error(self, tmp_path):
        draft = FileListDraft(EXTS, cache=_FakeCache())
        missing = str(tmp_path / "nope.csv")
        assert not draft.load(missing)
        assert draft.error == _("The list file {0} does not exist.").format(missing)
        assert draft.open_refusal() == draft.error

    def test_unreadable_list_is_an_error(self, tmp_path):
        empty = tmp_path / "empty.csv"
        empty.write_text("", encoding="utf-8")
        draft = FileListDraft(EXTS, cache=_FakeCache())
        assert not draft.load(str(empty))
        assert draft.file_list is None
        assert draft.summary() == draft.error

    def test_nothing_to_browse_is_refused(self, tmp_path):
        csv_path = tmp_path / "l.csv"
        csv_path.write_text(f"path\n{tmp_path / 'gone.png'}\n", encoding="utf-8", newline="")
        draft = FileListDraft(EXTS, cache=_FakeCache())
        assert draft.load(str(csv_path))
        assert draft.open_refusal() == \
            _("The list has no existing files of a supported type to browse.")

    def test_no_file_chosen(self):
        draft = FileListDraft(EXTS, cache=_FakeCache())
        assert draft.summary() == _("Choose a list file.")
        assert draft.open_refusal() == _("Choose a list file.")

    def test_remember_stores_the_current_choice(self, lists):
        cache = _FakeCache()
        draft = FileListDraft(EXTS, cache=cache)
        draft.load(lists["csv"])
        draft.set_path_column("alt")
        draft.set_sort("score", True)
        draft.remember()
        assert recent_lists(cache) == [lists["csv"]]
        assert load_list_settings(lists["csv"], draft.columns, cache) == {
            "path_column": "alt", "sort_column": "score", "descending": True,
            "filter_column": None, "filter_value": None}


class TestRowFilter:
    @pytest.fixture
    def labelled(self, tmp_path):
        data = tmp_path / "data"
        data.mkdir()
        paths = [_png(data / f"{n}.png") for n in ("a", "b", "c")]
        csv_path = tmp_path / "list.csv"
        csv_path.write_text(
            "path,label\n" + "".join(f"{p},{lbl}\n" for p, lbl in zip(paths, ("cat", "dog", "cat"))),
            encoding="utf-8", newline="")
        return str(csv_path), paths

    def test_filter_values_and_set_filter(self, labelled):
        csv_path, (a, b, c) = labelled
        draft = FileListDraft(EXTS, cache=_FakeCache())
        draft.load(csv_path)
        assert draft.filter_values("label") == [("cat", 2), ("dog", 1)]

        assert draft.set_filter("label", "cat")
        assert draft.row_filter == ("label", "cat")
        assert draft.file_list.paths == [a, c]
        assert draft.summary() == _("Only rows where {0} = {1}.").format("label", "cat") + \
            " " + draft.file_list.summary()

        draft.set_filter(None, None)
        assert draft.row_filter is None
        assert draft.file_list.paths == [a, b, c]

    def test_filter_survives_a_path_column_change(self, labelled):
        csv_path, (a, _b, c) = labelled
        draft = FileListDraft(EXTS, cache=_FakeCache())
        draft.load(csv_path)
        draft.set_filter("label", "cat")
        draft.set_path_column("path")
        assert draft.file_list.paths == [a, c]

    def test_filter_is_remembered_and_can_be_overridden(self, labelled):
        csv_path, (a, b, c) = labelled
        cache = _FakeCache()
        draft = FileListDraft(EXTS, cache=cache)
        draft.load(csv_path)
        draft.set_filter("label", "dog")
        draft.remember()

        again = FileListDraft(EXTS, cache=cache)
        again.load(csv_path)
        assert again.row_filter == ("label", "dog")
        assert again.file_list.paths == [b]

        unfiltered = FileListDraft(EXTS, cache=cache)
        unfiltered.load(csv_path, row_filter=(None, None))
        assert unfiltered.row_filter is None
        assert unfiltered.file_list.paths == [a, b, c]

    def test_browser_state_names_the_filter(self, labelled, tmp_path):
        csv_path, _paths = labelled
        draft = FileListDraft(EXTS, cache=_FakeCache())
        draft.load(csv_path)
        draft.set_filter("label", "cat")
        fb = FileBrowser(str(tmp_path))
        fb.enable_file_list(draft.file_list)
        assert describe_browser_state(fb, str(tmp_path)) == _(
            "Browsing list {0} (column {1}, rows where {2} = {3}, {4} files)").format(
            "list.csv", "path", "label", "cat", 2)


class TestReopenList:
    def test_round_trip_with_column_filter_and_sort(self, lists):
        fl = build_file_list(lists["csv"], EXTS, path_column="path",
                             filter_column="score", filter_value="2")
        state = list_state(fl, ListSort("score", True))

        reopened, list_sort = reopen_list(state, EXTS)

        assert reopened.paths == [lists["b"]]
        assert (reopened.filter_column, reopened.filter_value) == ("score", "2")
        assert list_sort == ListSort("score", True)

    def test_file_attribute_sort_is_kept_as_none(self, lists):
        state = list_state(build_file_list(lists["json"], EXTS), None)
        reopened, list_sort = reopen_list(state, EXTS)
        assert reopened.paths == [lists["a"]]
        assert list_sort is None

    def test_missing_or_empty_lists_are_not_reopened(self, lists, tmp_path):
        state = list_state(build_file_list(lists["csv"], EXTS), ListSort())
        state["list_path"] = str(tmp_path / "gone.csv")
        assert reopen_list(state, EXTS) is None

        os.remove(lists["a"])
        os.remove(lists["b"])
        assert reopen_list(list_state(build_file_list(lists["csv"], EXTS), None), EXTS) is None
        assert reopen_list({"nonsense": 1}, EXTS) is None

    def test_sort_column_no_longer_in_the_list(self, lists):
        state = list_state(build_file_list(lists["csv"], EXTS), ListSort("gone", True))
        assert reopen_list(state, EXTS)[1] == ListSort(None, True)

    def test_saved_open_lists_skips_malformed_entries(self):
        from files.file_list_settings import OPEN_LISTS_KEY
        cache = _FakeCache()
        cache.meta[OPEN_LISTS_KEY] = [{"list_path": "x"}, "junk", None]
        assert saved_open_lists(cache) == [{"list_path": "x"}]

