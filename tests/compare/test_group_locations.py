"""
Unit tests for Weidr.compare.group_locations: location keys under a base directory,
spanning checks, location counts and their label, the LocationFilter setting
and its per-directory persistence.
"""
from __future__ import annotations

import os

import pytest

from Weidr.compare import group_locations
from Weidr.compare.group_locations import (
    LocationFilter,
    format_location_counts,
    load_location_filter,
    location_counts,
    location_key,
    location_label,
    location_of,
    preview_locations,
    save_location_filter,
    spans_locations,
)
from Weidr.utils.translations import _


LEVELS_1_1 = LocationFilter(enabled=True, start_level=1, end_level=1)
LEVELS_2_2 = LocationFilter(enabled=True, start_level=2, end_level=2)
LEVELS_1_2 = LocationFilter(enabled=True, start_level=1, end_level=2)
LEVELS_ALL = LocationFilter(enabled=True, start_level=1, end_level=None)


@pytest.fixture
def base(tmp_path):
    return str(tmp_path / "base")


def _p(base, *parts):
    return os.path.join(base, *parts)


class TestLocationOf:
    @pytest.mark.parametrize("location_filter, expected", [
        (LEVELS_1_1, "A"),
        (LEVELS_2_2, "B"),
        (LEVELS_1_2, "A/B"),
        (LEVELS_ALL, "A/B/C"),
        (LocationFilter(start_level=2, end_level=None), "B/C"),
    ])
    def test_level_ranges(self, base, location_filter, expected):
        path = _p(base, "A", "B", "C", "file.jpg")
        assert location_of(path, base, location_filter) == expected

    def test_file_directly_in_base_has_empty_location(self, base):
        assert location_of(_p(base, "file.jpg"), base, LEVELS_1_1) == ""

    def test_shallower_file_gets_shorter_key(self, base):
        path = _p(base, "A", "file.jpg")
        assert location_of(path, base, LEVELS_1_2) == "A"
        assert location_of(path, base, LEVELS_2_2) == ""

    def test_redundant_separators_and_dot_segments_are_normalized(self, base):
        messy = base + os.sep + "A" + os.sep + os.sep + "." + os.sep + "B" + os.sep + "f.jpg"
        assert location_of(messy, base, LEVELS_1_2) == "A/B"

    def test_base_dir_with_trailing_separator(self, base):
        path = _p(base, "A", "f.jpg")
        assert location_of(path, base + os.sep, LEVELS_1_1) == "A"

    def test_file_outside_base_is_its_own_location(self, tmp_path, base):
        outside = str(tmp_path / "elsewhere" / "f.jpg")
        inside = _p(base, "A", "f.jpg")
        assert location_of(outside, base, LEVELS_1_1) == os.path.normpath(
            str(tmp_path / "elsewhere"))
        assert spans_locations([outside, inside], base, LEVELS_1_1)

    def test_outside_folders_ignore_the_levels(self, tmp_path, base):
        """A file-list compare's base directory is a cache directory, so all
        its files are outside it: each folder is a location at any levels."""
        one = str(tmp_path / "x" / "deep" / "1.jpg")
        two = str(tmp_path / "y" / "deep" / "2.jpg")
        assert location_of(one, base, LEVELS_2_2) == os.path.normpath(str(tmp_path / "x" / "deep"))
        assert spans_locations([one, two], base, LEVELS_2_2)
        assert not spans_locations([one, str(tmp_path / "x" / "deep" / "3.jpg")], base, LEVELS_2_2)


class TestLocationKeyCase:
    def test_keys_compare_through_normcase(self, base, monkeypatch):
        """On a case-insensitive OS (normcase folds case), 'A' and 'a' are one
        location; patched here so the test runs the same on every OS."""
        monkeypatch.setattr(os.path, "normcase", lambda s: s.lower())
        upper = _p(base, "A", "1.jpg")
        lower = _p(base, "a", "2.jpg")
        assert location_key(upper, base, LEVELS_1_1) == location_key(lower, base, LEVELS_1_1)
        assert not spans_locations([upper, lower], base, LEVELS_1_1)
        # Shown as first seen.
        assert location_counts([upper, lower], base, LEVELS_1_1) == [("A", 2)]


class TestSpansLocations:
    def test_two_locations_span(self, base):
        assert spans_locations([_p(base, "A", "1.jpg"), _p(base, "D", "2.jpg")], base, LEVELS_1_1)

    def test_one_location_does_not_span(self, base):
        files = [_p(base, "A", "x", "1.jpg"), _p(base, "A", "y", "2.jpg")]
        assert not spans_locations(files, base, LEVELS_1_1)
        assert spans_locations(files, base, LEVELS_2_2)

    def test_single_file_and_empty_do_not_span(self, base):
        assert not spans_locations([_p(base, "A", "1.jpg")], base, LEVELS_1_1)
        assert not spans_locations([], base, LEVELS_1_1)

    def test_base_and_subfolder_span(self, base):
        assert spans_locations([_p(base, "1.jpg"), _p(base, "A", "2.jpg")], base, LEVELS_1_1)


class TestLocationCountsAndLabels:
    def test_counts_most_files_first_then_name(self, base):
        files = [_p(base, "D", "1.jpg"), _p(base, "A", "2.jpg"),
                 _p(base, "A", "3.jpg"), _p(base, "B", "4.jpg")]
        assert location_counts(files, base, LEVELS_1_1) == [("A", 2), ("B", 1), ("D", 1)]

    def test_format(self, base):
        assert format_location_counts([("A", 2), ("D", 1)], LEVELS_1_1) == "A ×2 · D ×1"

    def test_empty_location_labels(self):
        assert location_label("", LEVELS_1_1) == _("(base)")
        assert location_label("", LEVELS_2_2) == _("(no level {0} folder)").format(2)
        assert location_label("A/B", LEVELS_1_2) == "A/B"
        assert format_location_counts([("", 1)], LEVELS_1_1) == _("(base)") + " ×1"


class TestPreviewLocations:
    def test_counts_locations_and_spanning_groups(self, base):
        groups = [
            [_p(base, "A", "x", "1.jpg"), _p(base, "D", "x", "2.jpg")],
            [_p(base, "A", "x", "3.jpg"), _p(base, "A", "y", "4.jpg")],
        ]
        preview = preview_locations(groups, base, LEVELS_1_1)
        assert preview.total_groups == 2
        assert preview.spanning_groups == 1
        assert preview.locations == [("A", 3), ("D", 1)]

    def test_accepts_group_dicts(self, base):
        groups = [{_p(base, "A", "1.jpg"): 0.1, _p(base, "D", "2.jpg"): 0.2}]
        assert preview_locations(groups, base, LEVELS_1_1).spanning_groups == 1


class TestLocationFilter:
    def test_default_is_disabled_level_one(self):
        assert LocationFilter() == LocationFilter(enabled=False, start_level=1, end_level=1)

    def test_rejects_invalid_ranges(self):
        with pytest.raises(ValueError):
            LocationFilter(start_level=0)
        with pytest.raises(ValueError):
            LocationFilter(start_level=3, end_level=2)

    @pytest.mark.parametrize("location_filter", [LEVELS_1_2, LEVELS_ALL, LocationFilter()])
    def test_dict_round_trip(self, location_filter):
        assert LocationFilter.from_dict(location_filter.to_dict()) == location_filter

    @pytest.mark.parametrize("data", [None, "x", {"start_level": "a"},
                                      {"start_level": 3, "end_level": 1}])
    def test_unreadable_dict_gives_default(self, data):
        assert LocationFilter.from_dict(data) == LocationFilter()

    def test_describe_levels(self):
        assert LEVELS_1_2.describe_levels() == _("levels {0}–{1}").format(1, 2)
        assert LEVELS_ALL.describe_levels() == _("levels {0}–all").format(1)


class TestPersistence:
    def test_round_trip_per_base_directory(self, tmp_path):
        first, second = str(tmp_path / "one"), str(tmp_path / "two")
        save_location_filter(first, LEVELS_2_2)
        save_location_filter(second, LEVELS_ALL)
        assert load_location_filter(first) == LEVELS_2_2
        assert load_location_filter(second) == LEVELS_ALL

    def test_directory_key_is_normalized(self, tmp_path):
        directory = str(tmp_path / "three")
        save_location_filter(directory + os.sep, LEVELS_1_2)
        assert load_location_filter(directory) == LEVELS_1_2

    def test_unknown_directory_and_no_directory_give_default(self, tmp_path):
        assert load_location_filter(str(tmp_path / "never_saved")) == LocationFilter()
        assert load_location_filter(None) == LocationFilter()
        save_location_filter(None, LEVELS_1_2)  # no-op, no error

    def test_stored_under_its_cache_key(self, tmp_path):
        from Weidr.utils.app_info_cache import app_info_cache
        directory = str(tmp_path / "four")
        save_location_filter(directory, LEVELS_1_2)
        assert app_info_cache.get(directory, group_locations.LOCATION_FILTER_CACHE_KEY) == \
            LEVELS_1_2.to_dict()
