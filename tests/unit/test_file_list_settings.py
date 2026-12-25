"""Unit tests for Weidr.files.file_list_settings: the File List dialog's logic
(window state text, leaving list mode, the draft list, remembered settings)."""
from __future__ import annotations

import os

import pytest
from PIL import Image

from Weidr.files.file_browser import FileBrowser
from Weidr.files.file_list_settings import (
    MAX_RECENT_LISTS,
    MAX_SAVED_SETUPS,
    SAVED_SETUPS_KEY,
    FileListDraft,
    can_leave_list,
    clear_setups,
    describe_setup,
    describe_browser_state,
    leave_list_note,
    list_state,
    load_list_settings,
    recent_lists,
    open_saved_setup,
    remember_list,
    remove_setup,
    reopen_list,
    save_setup,
    saved_open_lists,
    saved_setups,
)
from Weidr.files.file_list_source import FolderSwap, ListSort, build_file_list
from Weidr.utils.translations import _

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
            "filter_column": None, "filter_value": None,
            "folder_swap_from": None, "folder_swap_to": None}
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
        from Weidr.files.file_list_settings import LIST_SETTINGS_KEY, settings_key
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
            "filter_column": None, "filter_value": None,
            "folder_swap_from": None, "folder_swap_to": None}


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
        from Weidr.files.file_list_settings import OPEN_LISTS_KEY
        cache = _FakeCache()
        cache.meta[OPEN_LISTS_KEY] = [{"list_path": "x"}, "junk", None]
        assert saved_open_lists(cache) == [{"list_path": "x"}]



def _state(list_path, path_column=None, filter_column=None, filter_value=None,
           sort_column=None, descending=False):
    return {"list_path": list_path, "path_column": path_column,
            "filter_column": filter_column, "filter_value": filter_value,
            "list_sort": {"column": sort_column, "descending": descending}}


class TestSavedSetups:
    def test_newest_first_and_the_same_setup_is_not_repeated(self, tmp_path):
        cache = _FakeCache()
        a = _state(str(tmp_path / "a.csv"), "path")
        b = _state(str(tmp_path / "b.csv"), "path")
        save_setup(a, cache)
        save_setup(b, cache)
        save_setup(dict(a), cache)
        assert saved_setups(cache) == [a, b]

    def test_one_file_with_different_filters_is_two_setups(self, tmp_path):
        cache = _FakeCache()
        path = str(tmp_path / "a.csv")
        cats = _state(path, "path", "label", "cat")
        dogs = _state(path, "path", "label", "dog")
        save_setup(cats, cache)
        save_setup(dogs, cache)
        assert saved_setups(cache) == [dogs, cats]

    def test_sort_none_and_list_order_are_the_same_setup(self, tmp_path):
        cache = _FakeCache()
        path = str(tmp_path / "a.csv")
        save_setup(dict(_state(path), list_sort=None), cache)
        save_setup(_state(path), cache)
        assert len(saved_setups(cache)) == 1

    def test_capped(self, tmp_path):
        cache = _FakeCache()
        for i in range(MAX_SAVED_SETUPS + 3):
            save_setup(_state(str(tmp_path / f"l{i}.csv")), cache)
        stored = saved_setups(cache)
        assert len(stored) == MAX_SAVED_SETUPS
        assert stored[0]["list_path"] == str(tmp_path / f"l{MAX_SAVED_SETUPS + 2}.csv")

    def test_remove_and_clear(self, tmp_path):
        cache = _FakeCache()
        a = _state(str(tmp_path / "a.csv"))
        b = _state(str(tmp_path / "b.csv"))
        save_setup(a, cache)
        save_setup(b, cache)
        remove_setup(dict(a), cache)
        assert saved_setups(cache) == [b]
        clear_setups(cache)
        assert saved_setups(cache) == []

    def test_malformed_entries_are_skipped(self):
        cache = _FakeCache()
        cache.meta[SAVED_SETUPS_KEY] = [{"list_path": "x"}, {"list_path": 3}, "junk", None]
        assert saved_setups(cache) == [{"list_path": "x"}]

    def test_draft_remember_saves_the_setup(self, lists):
        cache = _FakeCache()
        draft = FileListDraft(EXTS, cache=cache)
        draft.load(lists["csv"])
        draft.set_path_column("alt")
        draft.set_sort("score", True)
        draft.remember()
        assert saved_setups(cache) == [list_state(draft.file_list, ListSort("score", True))]

    def test_describe(self):
        assert describe_setup(_state("/x/list.json")) == "list.json"
        assert describe_setup(_state("/x/l.csv", "path", "label", "cat", "score", True)) == \
            " — ".join([
                "l.csv",
                _("column {0}").format("path"),
                _("rows where {0} = {1}").format("label", "cat"),
                _("sorted by {0}, descending").format("score"),
            ])
        assert describe_setup(_state("/x/l.csv", descending=True)) == \
            "l.csv — " + _("list order reversed")


class TestOpenSavedSetup:
    def test_opens_it_and_moves_it_first(self, lists):
        cache = _FakeCache()
        fl = build_file_list(lists["csv"], EXTS, path_column="path",
                             filter_column="score", filter_value="2")
        state = list_state(fl, ListSort("score", True))
        save_setup(state, cache)
        other = list_state(build_file_list(lists["json"], EXTS), ListSort())
        save_setup(other, cache)

        file_list, list_sort = open_saved_setup(state, EXTS, cache)

        assert file_list.paths == [lists["b"]]
        assert list_sort == ListSort("score", True)
        assert saved_setups(cache) == [state, other]
        assert recent_lists(cache)[0] == lists["csv"]

    def test_a_dropped_sort_column_replaces_the_old_entry(self, lists):
        cache = _FakeCache()
        state = list_state(build_file_list(lists["csv"], EXTS), ListSort("gone", True))
        save_setup(state, cache)

        open_saved_setup(state, EXTS, cache)

        stored = saved_setups(cache)
        assert len(stored) == 1
        assert stored[0]["list_sort"] == {"column": None, "descending": True}

    def test_a_list_that_no_longer_loads_is_none_and_kept(self, lists, tmp_path):
        cache = _FakeCache()
        state = _state(str(tmp_path / "gone.csv"))
        save_setup(state, cache)
        assert open_saved_setup(state, EXTS, cache) is None
        assert saved_setups(cache) == [state]


class TestFolderSwap:
    """The list's folder columns (FolderSwap): set in the draft, remembered per
    list, and kept in list_state for reopening."""

    def test_set_on_the_draft_and_its_list(self, lists):
        draft = FileListDraft(EXTS, cache=_FakeCache())
        draft.load(lists["csv"])
        assert draft.folder_swap is None and draft.file_list.folder_swap is None

        draft.set_folder_swap("alt", "score")

        assert draft.folder_swap == FolderSwap("alt", "score")
        assert draft.file_list.folder_swap == FolderSwap("alt", "score")

    def test_kept_when_the_list_is_rebuilt(self, lists):
        draft = FileListDraft(EXTS, cache=_FakeCache())
        draft.load(lists["csv"])
        draft.set_folder_swap("alt", "score")
        draft.set_filter("score", "2")
        assert draft.file_list.folder_swap == FolderSwap("alt", "score")

    @pytest.mark.parametrize("from_column, to_column", [
        (None, "score"), ("alt", None), ("alt", "alt"), ("alt", "gone")])
    def test_incomplete_or_unknown_columns_mean_none(self, lists, from_column, to_column):
        draft = FileListDraft(EXTS, cache=_FakeCache())
        draft.load(lists["csv"])
        draft.set_folder_swap(from_column, to_column)
        assert draft.folder_swap is None and draft.file_list.folder_swap is None

    def test_remembered_for_the_list(self, lists):
        cache = _FakeCache()
        draft = FileListDraft(EXTS, cache=cache)
        draft.load(lists["csv"])
        draft.set_folder_swap("alt", "score")
        draft.remember()

        again = FileListDraft(EXTS, cache=cache)
        again.load(lists["csv"])
        assert again.file_list.folder_swap == FolderSwap("alt", "score")

    def test_explicit_none_overrides_remembered(self, lists):
        cache = _FakeCache()
        remember_list(lists["csv"], ["path", "alt", "score"], "path", None, cache,
                      folder_swap=FolderSwap("alt", "score"))
        draft = FileListDraft(EXTS, cache=cache)
        draft.load(lists["csv"], folder_swap=(None, None))
        assert draft.folder_swap is None

    def test_reopen_round_trip(self, lists):
        fl = build_file_list(lists["csv"], EXTS)
        fl.folder_swap = FolderSwap("alt", "score")
        reopened, _sort = reopen_list(list_state(fl, None), EXTS)
        assert reopened.folder_swap == FolderSwap("alt", "score")

    def test_reopen_without_one(self, lists):
        reopened, _sort = reopen_list(list_state(build_file_list(lists["csv"], EXTS), None), EXTS)
        assert reopened.folder_swap is None

    def test_described_in_the_setup(self, lists):
        fl = build_file_list(lists["csv"], EXTS, path_column="path")
        fl.folder_swap = FolderSwap("alt", "score")
        assert describe_setup(list_state(fl, None)) == " — ".join([
            "list.csv", _("column {0}").format("path"),
            _("moves from folder {0} to {1}").format("alt", "score")])
