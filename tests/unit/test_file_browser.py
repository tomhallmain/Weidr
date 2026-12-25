"""Unit tests for files/file_browser.py — gather, extensions, recursive, sort."""

from datetime import datetime
import os
import time

import pytest
from PIL import Image

from Weidr.files.file_browser import FileBrowser
from Weidr.files.file_list_source import ListSort, build_file_list
from Weidr.files.sortable_file import SortableFile
from Weidr.utils.config import config
from Weidr.utils.constants import Sort, SortBy
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils


def _make_png(path: str) -> None:
    Image.new("RGB", (4, 4), (128, 128, 128)).save(path, format="PNG")


def _touch(path: str, mtime: float) -> None:
    os.utime(path, (mtime, mtime))


@pytest.fixture
def browser_tree(tmp_path, monkeypatch):
    """Root + nested PNGs, a .txt file, and a .jpg excluded by file_types."""
    monkeypatch.setattr(config, "file_types", [".png"])
    root = tmp_path
    nested = root / "nested"
    nested.mkdir()
    _make_png(root / "aaa.png")
    _make_png(root / "zzz.png")
    _make_png(nested / "mid.png")
    (root / "readme.txt").write_text("skip", encoding="utf-8")
    Image.new("RGB", (4, 4), (200, 200, 200)).save(root / "other.jpg", format="JPEG")
    return str(root)


@pytest.fixture(autouse=True)
def _clear_confirmed_dirs():
    FileBrowser.have_confirmed_directories.clear()
    yield
    FileBrowser.have_confirmed_directories.clear()


class TestFileBrowserGather:
    def test_non_recursive_lists_top_level_only(self, browser_tree):
        fb = FileBrowser(browser_tree, recursive=False)
        fb.set_directory(browser_tree)
        names = [os.path.basename(p) for p in fb.get_files()]
        assert names == ["aaa.png", "zzz.png"]

    def test_recursive_includes_subdirectory(self, browser_tree):
        fb = FileBrowser(browser_tree, recursive=False)
        fb.set_recursive(True)
        names = [os.path.basename(p) for p in fb.get_files()]
        assert names == ["aaa.png", "mid.png", "zzz.png"]

    def test_extension_gating_excludes_non_configured_types(self, browser_tree):
        fb = FileBrowser(browser_tree, recursive=True)
        fb.set_directory(browser_tree)
        paths = fb.get_files()
        assert all(p.lower().endswith(".png") for p in paths)
        assert not any(p.endswith("readme.txt") for p in paths)
        assert not any(p.endswith("other.jpg") for p in paths)

    def test_set_filter_limits_glob_matches(self, browser_tree):
        fb = FileBrowser(browser_tree, recursive=True)
        fb.set_filter("aaa")
        fb.refresh()
        assert fb.count() == 1
        assert os.path.basename(fb.get_files()[0]) == "aaa.png"


class TestParseFilter:
    def test_empty_string(self):
        assert FileBrowser._parse_filter("") == ([], [])

    def test_single_inclusion(self):
        assert FileBrowser._parse_filter("2024") == (["2024"], [])

    def test_multiple_inclusions(self):
        assert FileBrowser._parse_filter("2024;vacation") == (["2024", "vacation"], [])

    def test_single_exclusion(self):
        assert FileBrowser._parse_filter("!_edit") == ([], ["_edit"])

    def test_multiple_exclusions(self):
        assert FileBrowser._parse_filter("!_edit;!_proxy") == ([], ["_edit", "_proxy"])

    def test_mixed_inclusion_and_exclusion(self):
        assert FileBrowser._parse_filter("2024;!_edit") == (["2024"], ["_edit"])

    def test_whitespace_around_terms_is_stripped(self):
        assert FileBrowser._parse_filter(" 2024 ; vacation ") == (["2024", "vacation"], [])

    def test_whitespace_after_bang_is_stripped(self):
        assert FileBrowser._parse_filter("! _edit") == ([], ["_edit"])

    def test_bare_bang_is_ignored(self):
        assert FileBrowser._parse_filter("!") == ([], [])

    def test_empty_tokens_from_adjacent_semicolons_are_ignored(self):
        assert FileBrowser._parse_filter("a;;b") == (["a", "b"], [])

    def test_only_semicolons(self):
        assert FileBrowser._parse_filter(";;") == ([], [])


@pytest.fixture
def filter_tree(tmp_path, monkeypatch):
    """Tree with files spread across named subdirectories for filter testing."""
    monkeypatch.setattr(config, "file_types", [".png"])
    root = tmp_path
    for d in ("cats", "vacation", "cats_edit"):
        (root / d).mkdir()
    _make_png(root / "aaa.png")
    _make_png(root / "zzz.png")
    _make_png(root / "cats" / "cats_file.png")
    _make_png(root / "vacation" / "vacation_file.png")
    _make_png(root / "cats_edit" / "cats_edit_file.png")
    return str(root)


class TestFileBrowserFilter:
    def _names(self, fb):
        return {os.path.basename(p) for p in fb.get_files()}

    def test_single_inclusion_unchanged(self, filter_tree):
        fb = FileBrowser(filter_tree, recursive=True)
        fb.set_filter("cats")
        fb.refresh()
        assert self._names(fb) == {"cats_file.png", "cats_edit_file.png"}

    def test_multi_inclusion_unions_results(self, filter_tree):
        fb = FileBrowser(filter_tree, recursive=True)
        fb.set_filter("cats;vacation")
        fb.refresh()
        assert self._names(fb) == {"cats_file.png", "cats_edit_file.png", "vacation_file.png"}

    def test_duplicate_inclusion_terms_deduplicate(self, filter_tree):
        fb = FileBrowser(filter_tree, recursive=True)
        fb.set_filter("cats;cats")
        fb.refresh()
        assert self._names(fb) == {"cats_file.png", "cats_edit_file.png"}

    def test_exclusion_only_top_level(self, filter_tree):
        fb = FileBrowser(filter_tree, recursive=False)
        fb.set_filter("!*zzz*")
        fb.refresh()
        assert self._names(fb) == {"aaa.png"}

    def test_exclusion_only_recursive(self, filter_tree):
        fb = FileBrowser(filter_tree, recursive=True)
        fb.set_filter("!*cats*")
        fb.refresh()
        assert self._names(fb) == {"aaa.png", "zzz.png", "vacation_file.png"}

    def test_inclusion_with_exclusion(self, filter_tree):
        fb = FileBrowser(filter_tree, recursive=True)
        fb.set_filter("cats;!*_edit*")
        fb.refresh()
        assert self._names(fb) == {"cats_file.png"}

    def test_multi_inclusion_with_exclusion(self, filter_tree):
        fb = FileBrowser(filter_tree, recursive=True)
        fb.set_filter("cats;vacation;!*_edit*")
        fb.refresh()
        assert self._names(fb) == {"cats_file.png", "vacation_file.png"}

    def test_empty_filter_clears_to_full_set(self, filter_tree):
        fb = FileBrowser(filter_tree, recursive=False)
        fb.set_filter("")
        fb.refresh()
        assert self._names(fb) == {"aaa.png", "zzz.png"}

    def test_bare_bang_is_noop(self, filter_tree):
        fb = FileBrowser(filter_tree, recursive=True)
        fb.set_filter("!")
        fb.refresh()
        assert self._names(fb) == {"aaa.png", "zzz.png", "cats_file.png", "vacation_file.png", "cats_edit_file.png"}


class TestFilteredOutPath:
    """filtered_out_path: an existing file the filter alone keeps out of the list."""

    def _browser(self, root, filter_text, recursive=False):
        fb = FileBrowser(root, recursive=recursive)
        fb.set_filter(filter_text)
        fb.refresh()
        return fb

    def test_file_excluded_by_inclusion_filter(self, filter_tree):
        fb = self._browser(filter_tree, "aaa")
        target = os.path.join(filter_tree, "zzz.png")
        assert fb.filtered_out_path(target) == target

    def test_file_excluded_by_exclusion_filter(self, filter_tree):
        fb = self._browser(filter_tree, "!*zzz*")
        target = os.path.join(filter_tree, "zzz.png")
        assert fb.filtered_out_path(target) == target

    def test_name_relative_to_the_directory_resolves(self, filter_tree):
        fb = self._browser(filter_tree, "aaa")
        assert fb.filtered_out_path("zzz.png") is not None

    def test_listed_file_is_not_filtered_out(self, filter_tree):
        fb = self._browser(filter_tree, "aaa")
        assert fb.filtered_out_path(os.path.join(filter_tree, "aaa.png")) is None

    def test_listed_file_in_another_string_form_is_not_filtered_out(self, filter_tree):
        fb = self._browser(filter_tree, "aaa")
        other_form = os.path.join(filter_tree, "cats", "..", "aaa.png")
        assert fb.filtered_out_path(other_form) is None

    def test_no_filter_means_nothing_is_filtered_out(self, filter_tree):
        fb = self._browser(filter_tree, None)
        _make_png(os.path.join(filter_tree, "new.png"))  # on disk, not yet listed
        assert fb.filtered_out_path(os.path.join(filter_tree, "new.png")) is None

    def test_whitespace_only_filter_counts_as_none(self, filter_tree):
        fb = self._browser(filter_tree, " ; ")
        _make_png(os.path.join(filter_tree, "new.png"))
        assert fb.filtered_out_path(os.path.join(filter_tree, "new.png")) is None

    def test_missing_file_is_not_filtered_out(self, filter_tree):
        fb = self._browser(filter_tree, "aaa")
        assert fb.filtered_out_path(os.path.join(filter_tree, "nope.png")) is None

    def test_disallowed_file_type_is_not_filtered_out(self, filter_tree):
        (Image.new("RGB", (4, 4))).save(os.path.join(filter_tree, "photo.jpg"), format="JPEG")
        fb = self._browser(filter_tree, "aaa")
        assert fb.filtered_out_path(os.path.join(filter_tree, "photo.jpg")) is None

    def test_subdirectory_file_needs_recursive_browsing(self, filter_tree):
        target = os.path.join(filter_tree, "vacation", "vacation_file.png")
        assert self._browser(filter_tree, "aaa").filtered_out_path(target) is None
        assert self._browser(filter_tree, "cats", recursive=True).filtered_out_path(target) == target

    def test_file_outside_the_directory_is_not_filtered_out(self, filter_tree, tmp_path_factory):
        outside = tmp_path_factory.mktemp("outside")
        target = os.path.join(str(outside), "zzz.png")
        _make_png(target)
        fb = self._browser(filter_tree, "aaa", recursive=True)
        assert fb.filtered_out_path(target) is None

    def test_none_while_an_incremental_load_runs(self, filter_tree):
        fb = self._browser(filter_tree, "aaa")
        fb.is_incremental_loading = True
        try:
            assert fb.filtered_out_path(os.path.join(filter_tree, "zzz.png")) is None
        finally:
            fb.is_incremental_loading = False

    def test_explicit_file_list(self, filter_tree):
        aaa = os.path.join(filter_tree, "aaa.png")
        zzz = os.path.join(filter_tree, "zzz.png")
        fb = FileBrowser(filter_tree)
        fb.set_filter("aaa")
        fb.enable_explicit_file_list([aaa])
        assert fb.filtered_out_path(zzz) is None  # not in the list at all
        fb.enable_explicit_file_list([aaa, zzz])
        assert fb.filtered_out_path(zzz) == zzz

    def test_listed_path_matches_any_string_form(self, filter_tree):
        fb = self._browser(filter_tree, None)
        listed = fb.listed_path(os.path.join(filter_tree, "cats", "..", "aaa.png"))
        assert listed in fb.get_files()
        assert os.path.basename(listed) == "aaa.png"


class TestIsInvalidFileFilter:
    """Tests for the multi-pattern filter logic in Utils.is_invalid_file().

    Matching is against the basename and uses the same glob semantics as
    FileBrowser._gather_files (see TestFileBrowserFilter above), since both
    read the same sidebar filter field and must agree on what it means.
    Paths here put the matching keyword in a directory component too, to
    confirm the directory name alone is never enough to match.
    """

    def test_multi_inclusion_first_term_matches(self):
        assert Utils.is_invalid_file("/some/cats/cats_file.jpg", 1, False, "cats;vacation") is False

    def test_multi_inclusion_second_term_matches(self):
        assert Utils.is_invalid_file("/some/vacation/vacation_file.jpg", 1, False, "cats;vacation") is False

    def test_multi_inclusion_no_term_matches(self):
        assert Utils.is_invalid_file("/some/dogs/dogs_file.jpg", 1, False, "cats;vacation") is True

    def test_bare_inclusion_term_is_prefix_only(self):
        # Auto-star only appends a trailing '*' -- "cats" means "starts with
        # cats", not "contains cats anywhere".
        assert Utils.is_invalid_file("/some/dir/my_cats_file.jpg", 1, False, "cats") is True

    def test_exclusion_bare_term_requires_exact_basename_match(self):
        # Exclusions are NOT auto-starred (unlike inclusions) -- this matches
        # FileBrowser's own tests, which always spell exclusions with
        # explicit '*' (e.g. "!*zzz*"). A bare "!_edit" only excludes a file
        # literally named "_edit", so it's effectively a no-op here.
        assert Utils.is_invalid_file("/some/cats/cats_edit_file.jpg", 1, False, "!_edit") is False

    def test_exclusion_with_wildcards_excludes_matching_basename(self):
        assert Utils.is_invalid_file("/some/cats/cats_edit_file.jpg", 1, False, "!*_edit*") is True

    def test_exclusion_with_wildcards_does_not_exclude_non_matching(self):
        assert Utils.is_invalid_file("/some/cats/cats_file.jpg", 1, False, "!*_edit*") is False

    def test_inclusion_matches_exclusion_does_not(self):
        assert Utils.is_invalid_file("/some/cats/cats_file.jpg", 1, False, "cats;!*_edit*") is False

    def test_inclusion_matches_exclusion_also_matches(self):
        assert Utils.is_invalid_file("/some/cats/cats_edit_file.jpg", 1, False, "cats;!*_edit*") is True

    def test_inclusion_does_not_match_with_exclusion(self):
        assert Utils.is_invalid_file("/some/dogs/dogs_file.jpg", 1, False, "cats;!*_edit*") is True

    def test_bare_bang_acts_as_no_filter(self):
        assert Utils.is_invalid_file("/some/file.jpg", 1, False, "!") is False

    def test_glob_wildcard_inclusion_matches_suffix_pattern(self):
        # Regression case: a filter like "*_d.*" must be treated as a real
        # glob pattern (matching a "_d" suffix before the extension), not a
        # literal substring that can never appear in a real filename.
        assert Utils.is_invalid_file("/some/dir/photo_d.png", 1, False, "*_d.*") is False
        assert Utils.is_invalid_file("/some/dir/photo_x.png", 1, False, "*_d.*") is True


class TestFileBrowserSort:
    def test_sort_by_name_ascending(self, browser_tree):
        fb = FileBrowser(browser_tree, recursive=True)
        fb.set_sort_by(SortBy.NAME)
        names = [os.path.basename(p) for p in fb.get_files()]
        assert names == ["aaa.png", "mid.png", "zzz.png"]

    def test_sort_by_modify_time_ascending(self, browser_tree):
        root = browser_tree
        old = os.path.join(root, "aaa.png")
        new = os.path.join(root, "zzz.png")
        base = time.time() - 1000
        _touch(old, base)
        _touch(new, base + 500)

        fb = FileBrowser(root, recursive=False)
        fb.set_sort_by(SortBy.MODIFY_TIME)
        files = fb.get_files()
        assert files[0] == old
        assert files[-1] == new

    def test_descending_name_order_via_operation_sort(self, browser_tree):
        fb = FileBrowser(browser_tree, recursive=True)
        fb.set_directory(browser_tree)
        desc = fb.get_files_sorted_for_operation(SortBy.NAME, Sort.DESC)
        names = [os.path.basename(p) for p in desc]
        assert names == ["zzz.png", "mid.png", "aaa.png"]

    def test_sort_by_suffix_groups_variants_and_orders_by_basename(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "file_types", [".png"])
        _make_png(str(tmp_path / "image.png"))
        _make_png(str(tmp_path / "photo_edit.png"))
        _make_png(str(tmp_path / "image_v2.png"))
        _make_png(str(tmp_path / "photo_v2.png"))

        fb = FileBrowser(str(tmp_path), recursive=False)
        fb.set_sort_by(SortBy.SUFFIX)
        names = [os.path.basename(p) for p in fb.get_files()]
        # No-suffix group ("") sorts first, then "_edit", then "_v2" group ordered by basename.
        assert names == ["image.png", "photo_edit.png", "image_v2.png", "photo_v2.png"]


class TestFileBrowserSortRelatedImage:
    """RELATED_IMAGE sort: basename keys and basename tiebreaker."""

    @pytest.fixture(autouse=True)
    def _patch_file_types(self, monkeypatch):
        monkeypatch.setattr(config, "file_types", [".png"])

    def _patch_related(self, monkeypatch, related_map):
        from Weidr.image.image_data_extractor import image_data_extractor as extractor
        monkeypatch.setattr(
            extractor,
            "get_related_image_path",
            lambda path, node_id="LoadImage": related_map.get(path),
        )

    def test_no_related_image_sorts_by_basename_not_full_path(self, tmp_path, monkeypatch):
        # Place files so that full-path order contradicts basename order.
        z_dir = tmp_path / "z_dir"
        a_dir = tmp_path / "a_dir"
        z_dir.mkdir()
        a_dir.mkdir()
        aaa = z_dir / "aaa.png"  # basename "aaa" but lives under z_dir
        zzz = a_dir / "zzz.png"  # basename "zzz" but lives under a_dir
        _make_png(str(aaa))
        _make_png(str(zzz))
        self._patch_related(monkeypatch, {})

        fb = FileBrowser(str(tmp_path), recursive=True)
        fb.set_sort_by(SortBy.RELATED_IMAGE)
        names = [os.path.basename(p) for p in fb.get_files()]
        # Basename order: aaa < zzz.  Full-path order would be reversed (a_dir < z_dir).
        assert names == ["aaa.png", "zzz.png"]

    def test_media_and_related_image_are_adjacent(self, tmp_path, monkeypatch):
        cover = tmp_path / "cover.png"
        media = tmp_path / "media.png"
        other = tmp_path / "aaa_other.png"
        for p in (cover, media, other):
            _make_png(str(p))
        self._patch_related(monkeypatch, {str(media): str(cover)})

        fb = FileBrowser(str(tmp_path), recursive=False)
        fb.set_sort_by(SortBy.RELATED_IMAGE)
        names = [os.path.basename(p) for p in fb.get_files()]
        # "aaa_other" sorts first; cover and media share key "cover.png" and must be adjacent.
        assert names[0] == "aaa_other.png"
        assert set(names[1:]) == {"cover.png", "media.png"}

    def test_basename_tiebreaker_ascending(self, tmp_path, monkeypatch):
        cover = tmp_path / "cover.png"
        media = tmp_path / "media.png"
        _make_png(str(media))
        _make_png(str(cover))
        self._patch_related(monkeypatch, {str(media): str(cover)})

        fb = FileBrowser(str(tmp_path), recursive=False)
        fb.set_sort_by(SortBy.RELATED_IMAGE)
        names = [os.path.basename(p) for p in fb.get_files()]
        # Both share key "cover.png"; ascending basename puts "cover.png" first.
        assert names == ["cover.png", "media.png"]

    def test_basename_tiebreaker_descending(self, tmp_path, monkeypatch):
        cover = tmp_path / "cover.png"
        media = tmp_path / "media.png"
        _make_png(str(media))
        _make_png(str(cover))
        self._patch_related(monkeypatch, {str(media): str(cover)})

        fb = FileBrowser(str(tmp_path), recursive=False)
        fb.sort = Sort.DESC
        fb.set_sort_by(SortBy.RELATED_IMAGE)
        names = [os.path.basename(p) for p in fb.get_files()]
        # Descending basename puts "media.png" first.
        assert names == ["media.png", "cover.png"]


class TestIncrementalSeedAlias:
    """find() must resolve the incremental-load seed path after a full refresh
    replaced its verbatim string form with scandir's entry.path form.

    Regression: Backspace right after an incremental load opened the previous
    media in a temp canvas because find(prev_media_path, exact_match=True)
    string-missed the same file (seed form was e.g. base_dir + "/" + basename
    while the regathered list holds scandir-form paths).
    """

    def _browser_with_alias_seed(self, tmp_path, monkeypatch):
        monkeypatch.setattr(config, "file_types", [".png"])
        _make_png(tmp_path / "aaa.png")
        _make_png(tmp_path / "bbb.png")
        _make_png(tmp_path / "ccc.png")
        fb = FileBrowser(str(tmp_path), recursive=False)
        fb.set_directory(str(tmp_path))
        # Seed form differs from the canonical list entries (doubled
        # separator, as produced by naive base_dir + "/" + basename joins).
        alias = str(tmp_path) + os.sep + os.sep + "bbb.png"
        fb._incremental_seed_path = alias
        return fb, alias

    def test_seed_alias_resolves_to_canonical_path(self, tmp_path, monkeypatch):
        fb, alias = self._browser_with_alias_seed(tmp_path, monkeypatch)
        files = fb.get_files()
        assert alias not in files  # exact string match would miss
        found = fb.find(search_text=alias, exact_match=True)
        assert found is not None
        assert found in files
        assert os.path.basename(found) == "bbb.png"
        assert fb.file_cursor == files.index(found)

    def test_non_seed_full_path_miss_still_returns_none(self, tmp_path, monkeypatch):
        """Scoping: an arbitrary not-found path must not trigger the scan."""
        fb, _alias = self._browser_with_alias_seed(tmp_path, monkeypatch)
        missing = str(tmp_path) + os.sep + os.sep + "aaa.png"  # aliased, but not the seed
        assert fb.find(search_text=missing, exact_match=True) is None

    def test_no_seed_recorded_returns_none(self, tmp_path, monkeypatch):
        fb, alias = self._browser_with_alias_seed(tmp_path, monkeypatch)
        fb._incremental_seed_path = None
        assert fb.find(search_text=alias, exact_match=True) is None

    def test_exact_form_match_still_works_without_scan(self, tmp_path, monkeypatch):
        fb, _alias = self._browser_with_alias_seed(tmp_path, monkeypatch)
        files = fb.get_files()
        assert fb.find(search_text=files[0], exact_match=True) == files[0]


class TestExplicitFileList:
    """FileBrowser.enable_explicit_file_list() -- a per-window explicit file
    list to browse instead of scanning a directory (e.g. FileActionsWindow's
    "Search in New Window", which has no single directory to scan). Activates
    use_file_paths_json, a feature that predates this app's Tkinter -> PySide6
    port and already correctly skips every directory-exists / incremental-load
    check elsewhere in this class -- it just previously only had a single
    global config toggle with no per-instance activation path or UI hook."""

    def test_enable_explicit_file_list_browses_the_given_files(self, tmp_path):
        _make_png(tmp_path / "b.png")
        _make_png(tmp_path / "a.png")
        files = [str(tmp_path / "b.png"), str(tmp_path / "a.png")]

        fb = FileBrowser(directory=".", sort_by=SortBy.NAME)
        result = fb.enable_explicit_file_list(files)

        assert fb.use_file_paths_json is True
        assert set(result) == set(files)
        # NAME sort still applies, like any other browsing mode.
        assert [os.path.basename(f) for f in fb.get_files()] == ["a.png", "b.png"]

    def test_listed_files_are_the_browsed_files(self, tmp_path):
        """The corpus a compare in this window runs over."""
        a, b = str(tmp_path / "a.png"), str(tmp_path / "b.png")
        _make_png(a)
        _make_png(b)
        fb = FileBrowser(directory=str(tmp_path))
        assert fb.listed_files() is None
        fb.enable_explicit_file_list([b, str(tmp_path / "missing.png")])
        assert fb.listed_files() == [b]

    def test_forget_listed_files_drops_only_missing_entries(self, tmp_path):
        a, b = str(tmp_path / "a.png"), str(tmp_path / "b.png")
        _make_png(a)
        _make_png(b)
        fb = FileBrowser(directory=str(tmp_path), sort_by=SortBy.NAME)
        fb.enable_explicit_file_list([a, b])
        assert fb.forget_listed_files([a]) is False  # still on disk
        os.remove(a)
        assert fb.forget_listed_files([a]) is True
        fb.refresh()
        assert fb.get_files() == [b]

    def test_forget_listed_files_ignores_a_directory(self, tmp_path):
        fb = FileBrowser(directory=str(tmp_path))
        assert fb.forget_listed_files([str(tmp_path / "gone.png")]) is False

    def test_json_config_list_is_not_listed(self, tmp_path):
        fb = FileBrowser(directory=str(tmp_path), use_file_paths_json=True)
        assert fb.listed_files() is None

    def test_writes_no_file_list_to_disk(self, tmp_path, monkeypatch):
        """The list lives on the instance, so nothing is left behind to clean up."""
        a = str(tmp_path / "a.png")
        b = str(tmp_path / "b.png")
        _make_png(a)
        _make_png(b)
        written = []
        real_open = open

        def recording_open(path, mode="r", *args, **kwargs):
            if any(flag in mode for flag in "wax"):
                written.append(path)
            return real_open(path, mode, *args, **kwargs)

        monkeypatch.setattr("builtins.open", recording_open)
        fb = FileBrowser(directory=".")
        fb.enable_explicit_file_list([a, b])
        fb.refresh(removed_files=[a])

        assert written == []

    def test_works_with_no_real_directory(self, tmp_path):
        """The whole point: self.directory need not exist at all."""
        _make_png(tmp_path / "only.png")
        files = [str(tmp_path / "only.png")]
        fb = FileBrowser(directory="/definitely/does/not/exist")
        fb.enable_explicit_file_list(files)

        assert fb.has_files()
        assert fb.current_file() == files[0]
        assert fb.next_file() == files[0]  # only one file -- wraps to itself
        assert fb.previous_file() == files[0]

    def test_per_instance_flag_does_not_leak_to_other_browsers(self, tmp_path, browser_tree):
        _make_png(tmp_path / "only.png")
        fb_explicit = FileBrowser(directory=".")
        fb_explicit.enable_explicit_file_list([str(tmp_path / "only.png")])

        fb_normal = FileBrowser(browser_tree, recursive=False)
        fb_normal.set_directory(browser_tree)

        assert fb_explicit.use_file_paths_json is True
        assert fb_normal.use_file_paths_json is False
        assert os.path.basename(fb_normal.get_files()[0]) == "aaa.png"

    def test_refresh_drops_removed_files_from_the_list(self, tmp_path, monkeypatch):
        """update_json_for_removed_files (via refresh()) must be gated by
        self.use_file_paths_json, not the global config flag -- otherwise a
        per-instance-only file-list browser would never drop a removal
        even though it's actively in file-list mode."""
        monkeypatch.setattr(config, "use_file_paths_json", False)
        a = str(tmp_path / "a.png")
        b = str(tmp_path / "b.png")
        _make_png(a)
        _make_png(b)

        fb = FileBrowser(directory=".")
        fb.enable_explicit_file_list([a, b])

        fb.refresh(removed_files=[a])

        assert fb.load_file_paths_json() == [b]
        assert fb.get_files() == [b]

    def test_closest_sort_lookup_inherits_file_list_mode(self, tmp_path):
        """_get_sorted_files_for_sort_type()'s temp FileBrowser must inherit
        use_file_paths_json / file_paths_json_path -- otherwise find() with a
        closest_sort_by fallback would come back empty for a file-list
        browser, since its self.directory has no real files to glob-scan."""
        a = str(tmp_path / "a.png")
        b = str(tmp_path / "b.png")
        _make_png(a)
        _make_png(b)
        fb = FileBrowser(directory="/definitely/does/not/exist", sort_by=SortBy.NAME)
        fb.enable_explicit_file_list([a, b])

        sorted_files = fb._get_sorted_files_for_sort_type(fb.get_files(), SortBy.CREATION_TIME)

        assert {sf.full_file_path for sf in sorted_files} == {a, b}


class TestDialogFileList:
    """FileBrowser.enable_file_list(): a loaded FileList (the File List
    dialog's lists) with records, its own sort and a way back out."""

    @pytest.fixture
    def listed(self, tmp_path):
        """A directory with x.png and y.png, and a CSV listing three other PNGs
        in non-alphabetical order with a numeric score column."""
        base = tmp_path / "base"
        base.mkdir()
        _make_png(base / "x.png")
        _make_png(base / "y.png")
        data = tmp_path / "data"
        data.mkdir()
        for name in ("b.png", "c.png", "a.png"):
            _make_png(data / name)
        csv_path = tmp_path / "list.csv"
        csv_path.write_text(
            "path,score\n"
            f"{data / 'b.png'},2\n{data / 'c.png'},10\n{data / 'a.png'},1\n",
            encoding="utf-8", newline="")
        file_list = build_file_list(str(csv_path), (".png",))
        return str(base), file_list

    @staticmethod
    def _names(files):
        return [os.path.basename(f) for f in files]

    def test_browses_in_list_order_with_records(self, listed):
        base, file_list = listed
        fb = FileBrowser(base, sort_by=SortBy.NAME)
        fb.set_directory(base)

        files = fb.enable_file_list(file_list)

        assert self._names(files) == ["b.png", "c.png", "a.png"]
        assert fb.file_list is file_list
        assert fb.list_sort == ListSort()
        assert fb.record_for(files[1]) == {"path": files[1], "score": "10"}
        assert fb.get_index_details() == _("FILE_BROWSER_INDEX_DETAILS").format(
            fb.file_cursor + 1, 3, _("list order"), Sort.ASC.get_text())

    def test_list_setup_names_the_open_list(self, listed):
        """What a compare history entry records about the list."""
        base, file_list = listed
        fb = FileBrowser(base)
        assert fb.list_setup() is None

        fb.enable_file_list(file_list, ListSort(column="score", descending=True))
        setup = fb.list_setup()
        assert setup["list_path"] == file_list.list_path
        assert setup["list_sort"] == {"column": "score", "descending": True}

        fb.disable_file_list()
        assert fb.list_setup() is None

    def test_column_sort_and_reverse_list_order(self, listed):
        base, file_list = listed
        fb = FileBrowser(base)

        files = fb.enable_file_list(file_list, ListSort(column="score", descending=True))
        assert self._names(files) == ["c.png", "b.png", "a.png"]

        files = fb.set_list_sort(ListSort(descending=True))
        assert self._names(files) == ["a.png", "c.png", "b.png"]

    def test_list_sort_none_sorts_by_sort_by(self, listed):
        base, file_list = listed
        fb = FileBrowser(base, sort_by=SortBy.NAME)

        files = fb.enable_file_list(file_list, list_sort=None)

        assert self._names(files) == ["a.png", "b.png", "c.png"]
        assert fb.get_index_details() == _("FILE_BROWSER_INDEX_DETAILS").format(
            fb.file_cursor + 1, 3, SortBy.NAME.get_text(), fb.sort.get_text())

    @pytest.mark.parametrize("change", ["sort_by", "sort"])
    def test_sidebar_sort_replaces_the_list_sort(self, listed, change):
        base, file_list = listed
        fb = FileBrowser(base, sort_by=SortBy.NAME)
        fb.enable_file_list(file_list)

        if change == "sort_by":
            fb.set_sort_by(SortBy.NAME)
        else:
            fb.set_sort(Sort.ASC)
        fb.refresh()

        assert fb.list_sort is None
        assert fb.file_list is file_list
        assert self._names(fb.get_files()) == ["a.png", "b.png", "c.png"]

    def test_disable_returns_to_the_directory_at_the_previous_file(self, listed):
        base, file_list = listed
        fb = FileBrowser(base, sort_by=SortBy.NAME)
        fb.set_directory(base)
        fb.go_to_file(os.path.join(base, "y.png"))
        fb.enable_file_list(file_list)
        fb.next_file()

        files = fb.disable_file_list()

        assert self._names(files) == ["x.png", "y.png"]
        assert os.path.basename(fb.current_file()) == "y.png"
        assert fb.use_file_paths_json is False
        assert fb.file_list is None and fb.list_sort is None
        assert fb.record_for(files[0]) is None

    def test_disable_restores_an_earlier_explicit_list(self, listed, tmp_path):
        """A "Search in New Window" window that opens a dialog list returns to
        its own list on leaving it."""
        base, file_list = listed
        own = str(tmp_path / "own.png")
        _make_png(own)
        fb = FileBrowser(directory=".")
        fb.enable_explicit_file_list([own])
        fb.enable_file_list(file_list)

        assert fb.disable_file_list() == [own]
        assert fb.use_file_paths_json is True

    def test_replacing_a_list_keeps_the_state_from_before_the_first(self, listed, tmp_path):
        base, file_list = listed
        other_csv = tmp_path / "other.csv"
        other_csv.write_text(f"path\n{file_list.paths[0]}\n", encoding="utf-8", newline="")
        other = build_file_list(str(other_csv), (".png",))
        fb = FileBrowser(base, sort_by=SortBy.NAME)
        fb.set_directory(base)
        fb.enable_file_list(file_list)

        assert fb.enable_file_list(other) == other.paths
        assert self._names(fb.disable_file_list()) == ["x.png", "y.png"]

    def test_disable_without_a_dialog_list_changes_nothing(self, tmp_path):
        only = str(tmp_path / "only.png")
        _make_png(only)
        fb = FileBrowser(directory=".")
        fb.enable_explicit_file_list([only])

        assert fb.disable_file_list() == [only]
        assert fb.use_file_paths_json is True

    def test_set_directory_leaves_a_dialog_list(self, listed):
        base, file_list = listed
        fb = FileBrowser(base, sort_by=SortBy.NAME)
        fb.enable_file_list(file_list)

        files = fb.set_directory(base)

        assert self._names(files) == ["x.png", "y.png"]
        assert fb.file_list is None
        assert fb.use_file_paths_json is False

    def test_set_directory_keeps_an_explicit_list(self, listed, tmp_path):
        """Lists not opened through enable_file_list keep today's behaviour."""
        base, _file_list = listed
        only = str(tmp_path / "only.png")
        _make_png(only)
        fb = FileBrowser(directory=".")
        fb.enable_explicit_file_list([only])

        assert fb.set_directory(base) == [only]

    def test_removed_file_leaves_the_list_and_others_keep_records(self, listed):
        base, file_list = listed
        fb = FileBrowser(base)
        files = fb.enable_file_list(file_list)

        remaining = fb.refresh(removed_files=[files[0]])

        assert self._names(remaining) == ["c.png", "a.png"]
        assert fb.record_for(remaining[0])["score"] == "10"

    def test_closest_sort_lookup_uses_sort_by_not_the_list_sort(self, listed):
        base, file_list = listed
        fb = FileBrowser(base, sort_by=SortBy.NAME)
        fb.enable_file_list(file_list)

        sorted_files = fb._get_sorted_files_for_sort_type(fb.get_files(), SortBy.NAME)

        assert self._names(sf.full_file_path for sf in sorted_files) == ["a.png", "b.png", "c.png"]


def _png_entries(directory):
    with os.scandir(directory) as it:
        return [e for e in it if e.is_file() and e.name.endswith(".png")]


class TestScanStatReuse:
    """The scan already holds a DirEntry per file, so SortableFile takes its
    stat data from there rather than looking the same path up again.

    Windows fills a DirEntry from the directory enumeration, so this drops the
    per-file stat syscall outright; elsewhere it is the same call either way.
    What is asserted here holds on both: the DirEntry is handed over, and the
    metadata that comes back matches a plain stat.
    """

    @staticmethod
    def _record_constructions(monkeypatch):
        """Replace file_browser's SortableFile with a recording wrapper.

        file_browser binds the name at module level, so patching it there
        intercepts every construction the browser makes.
        """
        import Weidr.files.file_browser as fb_mod

        real = fb_mod.SortableFile
        calls = []

        def _recorder(path, dir_entry=None):
            calls.append((path, dir_entry))
            return real(path, dir_entry=dir_entry)

        monkeypatch.setattr(fb_mod, "SortableFile", _recorder)
        return calls

    def test_a_scanned_file_carries_its_dir_entry(self, browser_tree, monkeypatch):
        calls = self._record_constructions(monkeypatch)

        fb = FileBrowser(browser_tree, recursive=False)
        fb.set_directory(browser_tree)

        assert calls, "no SortableFile was constructed"
        for path, dir_entry in calls:
            assert dir_entry is not None, f"no DirEntry supplied for {path}"
            assert dir_entry.path == path

    def test_metadata_matches_a_plain_stat(self, browser_tree):
        fb = FileBrowser(browser_tree, recursive=False)
        fb.set_directory(browser_tree)

        assert fb._files
        for sortable in fb._files:
            stat_obj = os.stat(sortable.full_file_path)
            assert sortable.size == stat_obj.st_size
            assert sortable.mtime.timestamp() == pytest.approx(stat_obj.st_mtime)

    def test_the_entries_are_dropped_after_the_load(self, browser_tree):
        """Holding a DirEntry per file past the load would keep the whole
        directory listing alive for as long as the browser."""
        fb = FileBrowser(browser_tree, recursive=True)
        fb.set_directory(browser_tree)

        assert fb._scan_dir_entries == {}
        assert fb._capture_scan_entries is False

    def test_a_cached_file_is_not_rebuilt_on_refresh(self, browser_tree, monkeypatch):
        """The within-session cache still short-circuits construction, so a
        file already loaded is not stat'd again by either route."""
        fb = FileBrowser(browser_tree, recursive=False)
        fb.set_directory(browser_tree)

        calls = self._record_constructions(monkeypatch)
        fb.refresh()

        assert calls == []

    def test_a_filtered_load_still_works_without_dir_entries(
        self, browser_tree, monkeypatch
    ):
        """The filter branches resolve paths by glob, which yields no DirEntry;
        those constructions fall back to a plain stat."""
        calls = self._record_constructions(monkeypatch)

        fb = FileBrowser(browser_tree, recursive=False)
        fb.set_filter("aaa")
        fb.refresh()

        assert [os.path.basename(p) for p in fb.get_files()] == ["aaa.png"]
        assert calls and all(dir_entry is None for _path, dir_entry in calls)
        assert fb._files[0].size == os.stat(fb._files[0].full_file_path).st_size


class TestIncrementalBatchStatReuse:
    def test_a_batch_carries_the_dir_entry_for_each_path(self, browser_tree):
        fb = FileBrowser(browser_tree, recursive=False)
        fb._files = []
        fb._files_cache = {}
        entries = _png_entries(browser_tree)

        fb._merge_incremental_batch([(e.path, e) for e in entries])

        assert len(fb._files) == len(entries)
        for sortable in fb._files:
            assert sortable.size == os.stat(sortable.full_file_path).st_size

    def test_a_path_already_cached_is_reused(self, browser_tree):
        fb = FileBrowser(browser_tree, recursive=False)
        fb._files = []
        fb._files_cache = {}
        entry = next(e for e in _png_entries(browser_tree) if e.name == "aaa.png")

        fb._merge_incremental_batch([(entry.path, entry)])
        first = fb._files[0]
        fb._files = []
        fb._merge_incremental_batch([(entry.path, entry)])

        assert fb._files[0] is first


class TestSortableFileDirEntry:
    def test_a_dir_entry_and_a_bare_path_agree(self, browser_tree):
        entry = next(e for e in _png_entries(browser_tree) if e.name == "aaa.png")

        from_entry = SortableFile(entry.path, dir_entry=entry)
        from_path = SortableFile(entry.path)

        assert from_entry.size == from_path.size
        assert from_entry.mtime == from_path.mtime
        assert from_entry.ctime == from_path.ctime
        assert from_entry == from_path

    def test_a_dir_entry_whose_stat_fails_falls_back_to_zero(self, browser_tree):
        """A file deleted between enumeration and construction must not abort
        the whole load."""

        class _BrokenEntry:
            def __init__(self, path):
                self.path = path

            def stat(self):
                raise OSError("gone")

        target = os.path.join(browser_tree, "aaa.png")
        sortable = SortableFile(target, dir_entry=_BrokenEntry(target))

        assert sortable.size == 0
        assert sortable.mtime == datetime.fromtimestamp(0)
        assert sortable.ctime == datetime.fromtimestamp(0)

    def test_every_attribute_the_bare_path_sets_is_still_set(self, browser_tree):
        """suffix in particular is consulted lazily by get_suffix()."""
        entry = next(e for e in _png_entries(browser_tree) if e.name == "aaa.png")

        sortable = SortableFile(entry.path, dir_entry=entry)

        assert sortable.suffix is None
        assert sortable.get_suffix() == ""
        assert sortable.basename == "aaa.png"
        assert sortable.extension == ".png"
        assert sortable.related_image_path is None
        assert sortable.tags == []
