"""
CompareWrapper's location filter: group results narrowed to groups whose files
span two or more locations under the compare's base directory.

Fixture tree (paths only; nothing is read from disk):
<base>/A/x/…, <base>/A/y/…, <base>/D/x/…
"""
from __future__ import annotations

import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from Weidr.compare.compare_args import CompareArgs
from Weidr.compare.compare_result import CompareResult
from Weidr.compare.compare_wrapper import CompareWrapper, RemovalUndoSnapshot
from Weidr.compare.group_locations import (
    LocationFilter, format_location_counts, load_location_filter, location_counts,
    save_location_filter,
)
from Weidr.utils.constants import CompareMode, Mode
from Weidr.utils.translations import _


LEVELS_1_1 = LocationFilter(enabled=True, start_level=1, end_level=1)
LEVELS_2_2 = LocationFilter(enabled=True, start_level=2, end_level=2)
LEVELS_1_2 = LocationFilter(enabled=True, start_level=1, end_level=2)


@pytest.fixture
def base(tmp_path):
    return str(tmp_path / "base")


def _p(base, *parts):
    return os.path.join(base, *parts)


def _groups(base):
    """
    0: A/x + D/x            -- spans at 1-1 and 1-2
    1: A/x + A/y            -- spans at 2-2 and 1-2
    2: A/x + A/x            -- never spans
    3: D/x + D/x + A/y      -- spans at every range
    """
    return {
        0: {_p(base, "A", "x", "g0a.jpg"): 0.1, _p(base, "D", "x", "g0d.jpg"): 0.2},
        1: {_p(base, "A", "x", "g1x.jpg"): 0.1, _p(base, "A", "y", "g1y.jpg"): 0.2},
        2: {_p(base, "A", "x", "g2a.jpg"): 0.1, _p(base, "A", "x", "g2b.jpg"): 0.2},
        3: {_p(base, "D", "x", "g3a.jpg"): 0.1, _p(base, "D", "x", "g3b.jpg"): 0.3,
            _p(base, "A", "y", "g3c.jpg"): 0.2},
    }


def _make_wrapper(base, file_groups=None, location_filter=LocationFilter(), order=None):
    wrapper = CompareWrapper(master=MagicMock(), compare_mode=CompareMode.CLIP_EMBEDDING,
                             app_actions=MagicMock())
    wrapper._compare = SimpleNamespace(base_dir=base, compare_result=CompareResult())
    wrapper.file_groups = _groups(base) if file_groups is None else file_groups
    wrapper.location_filter = location_filter
    wrapper._set_group_order(sorted(wrapper.file_groups) if order is None else order)
    return wrapper


def _label_suffix(wrapper):
    return wrapper._app_actions._set_label_state.call_args.kwargs["suffix"]


class TestFilteredView:
    def test_disabled_filter_shows_every_group(self, base):
        wrapper = _make_wrapper(base)
        assert wrapper.group_indexes == [0, 1, 2, 3]
        assert not wrapper.is_location_filter_active()

    def test_levels_1_1_show_groups_under_both_a_and_d(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        assert wrapper.group_indexes == [0, 3]
        assert wrapper.is_location_filter_active()

    def test_levels_2_2_show_groups_under_x_and_y_whatever_the_top_folder(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_2_2)
        assert wrapper.group_indexes == [1, 3]

    def test_levels_1_2_show_any_combination_of_a_x_a_y_d_x(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_2)
        assert wrapper.group_indexes == [0, 1, 3]

    def test_keeps_the_display_order(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1, order=[3, 2, 1, 0])
        assert wrapper.group_indexes == [3, 0]

    def test_no_spanning_group_shows_every_group_with_a_toast(self, base):
        groups = {2: _groups(base)[2]}
        wrapper = _make_wrapper(base, file_groups=groups, location_filter=LEVELS_1_1)
        assert wrapper.group_indexes == [2]
        assert not wrapper.is_location_filter_active()
        wrapper._app_actions.toast.assert_called_once_with(
            _("No groups span more than one location at {0}; showing all groups.").format(
                LEVELS_1_1.describe_levels()))

    def test_preview(self, base):
        wrapper = _make_wrapper(base)
        preview = wrapper.preview_location_filter(LEVELS_1_2)
        assert (preview.spanning_groups, preview.total_groups) == (3, 4)
        assert dict(preview.locations) == {"A/x": 4, "A/y": 2, "D/x": 3}


class TestLabelAndFileOrder:
    def test_label_lists_locations_and_groups_shown(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        wrapper.current_group_index = 1  # group 3
        wrapper.set_current_group()
        expected_locations = format_location_counts(
            location_counts(_groups(base)[3], base, LEVELS_1_1), LEVELS_1_1)
        assert expected_locations == "D ×2 · A ×1"
        suffix = _label_suffix(wrapper)
        assert expected_locations in suffix
        assert _("{0} of {1} groups span locations").format(2, 4) in suffix

    def test_no_location_label_without_the_filter(self, base):
        wrapper = _make_wrapper(base)
        wrapper.set_current_group()
        assert _label_suffix(wrapper) == ""

    def test_files_ordered_by_location_then_score(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        wrapper.current_group_index = 1  # group 3
        wrapper.set_current_group()
        expected = [_p(base, "A", "y", "g3c.jpg"), _p(base, "D", "x", "g3a.jpg"),
                    _p(base, "D", "x", "g3b.jpg")]
        assert wrapper.files_matched == expected
        # Removal and the masonry grid position files through this ordering.
        assert wrapper._get_sorted_file_matches(wrapper.file_groups[3], Mode.GROUP) == expected

    def test_files_ordered_by_score_without_the_filter(self, base):
        wrapper = _make_wrapper(base, order=[3, 0, 1, 2])
        wrapper.set_current_group()
        assert wrapper.files_matched == [_p(base, "D", "x", "g3a.jpg"),
                                         _p(base, "A", "y", "g3c.jpg"),
                                         _p(base, "D", "x", "g3b.jpg")]


class TestSetLocationFilter:
    def test_turning_off_restores_every_group_and_keeps_the_current_one(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        wrapper.current_group_index = 1  # group 3
        wrapper.set_current_group()
        wrapper.match_index = wrapper.files_matched.index(_p(base, "D", "x", "g3b.jpg"))

        wrapper.set_location_filter(LocationFilter(enabled=False))

        assert wrapper.group_indexes == [0, 1, 2, 3]
        assert wrapper.actual_group_index() == 3
        assert wrapper.current_match() == _p(base, "D", "x", "g3b.jpg")
        wrapper._app_actions.refresh_masonry.assert_called()

    def test_turning_on_moves_to_the_first_group_when_the_current_one_is_hidden(self, base):
        wrapper = _make_wrapper(base)
        wrapper.current_group_index = 2  # group 2, which never spans
        wrapper.set_current_group()
        wrapper.set_location_filter(LEVELS_1_1)
        assert wrapper.group_indexes == [0, 3]
        assert wrapper.current_group_index == 0

    def test_setting_persists_per_base_directory(self, base, tmp_path):
        wrapper = _make_wrapper(base)
        wrapper.set_location_filter(LEVELS_2_2)
        assert load_location_filter(base) == LEVELS_2_2
        assert load_location_filter(str(tmp_path / "other")) == LocationFilter()

    def test_without_group_results_only_the_setting_changes(self, base):
        wrapper = _make_wrapper(base, file_groups={})
        wrapper.set_location_filter(LEVELS_1_1)
        assert wrapper.location_filter == LEVELS_1_1
        wrapper._app_actions.create_media.assert_not_called()


class TestStayUntilNavigation:
    def _wrapper_with_three_file_group(self, base):
        groups = _groups(base)
        groups[0][_p(base, "A", "x", "g0b.jpg")] = 0.3
        wrapper = _make_wrapper(base, file_groups=groups, location_filter=LEVELS_1_1)
        wrapper.set_current_group()  # group 0, position 0
        return wrapper

    def _remove_d_file_from_group_0(self, base, wrapper):
        match_index = wrapper.files_matched.index(_p(base, "D", "x", "g0d.jpg"))
        wrapper._update_groups_for_removed_file(Mode.GROUP, 0, match_index)

    def test_group_that_stops_spanning_stays_current(self, base):
        wrapper = self._wrapper_with_three_file_group(base)
        self._remove_d_file_from_group_0(base, wrapper)
        assert wrapper.group_indexes == [0, 3]
        assert wrapper.actual_group_index() == 0
        assert len(wrapper.files_matched) == 2

    def test_it_is_gone_after_moving_to_the_next_group(self, base):
        wrapper = self._wrapper_with_three_file_group(base)
        self._remove_d_file_from_group_0(base, wrapper)
        wrapper.show_next_group()
        assert wrapper.group_indexes == [3]
        assert wrapper.actual_group_index() == 3

    def test_it_is_gone_after_moving_to_the_previous_group(self, base):
        groups = _groups(base)
        groups[1][_p(base, "A", "x", "g1z.jpg")] = 0.3
        wrapper = _make_wrapper(base, file_groups=groups, location_filter=LEVELS_1_2)
        assert wrapper.group_indexes == [0, 1, 3]
        wrapper.current_group_index = 1  # group 1
        wrapper.set_current_group()
        # Group 1 stops spanning: its only A/y file moves away.
        match_index = wrapper.files_matched.index(_p(base, "A", "y", "g1y.jpg"))
        wrapper._update_groups_for_removed_file(Mode.GROUP, 1, match_index)
        assert wrapper.group_indexes == [0, 1, 3]

        wrapper.show_prev_group()
        assert wrapper.group_indexes == [0, 3]
        assert wrapper.actual_group_index() == 0

    def test_masonry_is_refreshed_when_a_group_drops_out(self, base):
        wrapper = self._wrapper_with_three_file_group(base)
        self._remove_d_file_from_group_0(base, wrapper)
        wrapper._app_actions.refresh_masonry.reset_mock()
        wrapper.show_next_group()
        wrapper._app_actions.refresh_masonry.assert_called_once()

    def test_falls_back_to_every_group_when_none_spans_any_more(self, base):
        groups = _groups(base)
        groups[0][_p(base, "A", "x", "g0b.jpg")] = 0.3
        wrapper = _make_wrapper(base, file_groups={0: groups[0], 2: groups[2]},
                                location_filter=LEVELS_1_1)
        wrapper.set_current_group()
        self._remove_d_file_from_group_0(base, wrapper)
        wrapper.current_group_index = 5  # out of range: no current group to keep
        assert wrapper._drop_stale_location_groups()
        assert wrapper.group_indexes == [0, 2]
        assert not wrapper.is_location_filter_active()


class TestRemovalBookkeeping:
    def test_removing_the_last_group_shown_wraps_to_the_first(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        # Group 3 down to two files, D/x and A/y: removing one deletes it.
        del wrapper.file_groups[3][_p(base, "D", "x", "g3b.jpg")]
        wrapper.current_group_index = 1
        wrapper.set_current_group()
        wrapper._update_groups_for_removed_file(Mode.GROUP, 1, 0)
        assert wrapper.group_indexes == [0]
        assert wrapper.current_group_index == 0
        assert wrapper.actual_group_index() == 0

    def test_removing_the_only_group_shown_shows_the_hidden_ones(self, base):
        groups = _groups(base)
        wrapper = _make_wrapper(base, file_groups={0: groups[0], 2: groups[2]},
                                location_filter=LEVELS_1_1)
        wrapper.set_current_group()
        wrapper._update_groups_for_removed_file(Mode.GROUP, 0, 0)
        assert wrapper.group_indexes == [2]
        assert wrapper.actual_group_index() == 2
        assert not wrapper.is_location_filter_active()
        wrapper._app_actions.toast.assert_called_with(
            _("No groups spanning locations remain; showing all groups."))


class TestHiddenGroupRemoval:
    def test_two_file_hidden_group_is_deleted(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        assert wrapper.remove_file_from_hidden_groups(_p(base, "A", "x", "g2a.jpg"))
        assert 2 not in wrapper.file_groups
        wrapper.set_location_filter(LocationFilter())
        assert wrapper.group_indexes == [0, 1, 3]

    def test_larger_hidden_group_loses_only_the_file(self, base):
        groups = _groups(base)
        groups[2][_p(base, "A", "x", "g2c.jpg")] = 0.3
        wrapper = _make_wrapper(base, file_groups=groups, location_filter=LEVELS_1_1)
        assert wrapper.remove_file_from_hidden_groups(_p(base, "A", "x", "g2a.jpg"))
        assert set(wrapper.file_groups[2]) == {_p(base, "A", "x", "g2b.jpg"),
                                               _p(base, "A", "x", "g2c.jpg")}

    def test_files_in_shown_groups_or_no_group_are_left_alone(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        assert not wrapper.remove_file_from_hidden_groups(_p(base, "A", "x", "g0a.jpg"))
        assert not wrapper.remove_file_from_hidden_groups(_p(base, "Z", "nowhere.jpg"))
        assert wrapper.file_groups == _groups(base)

    def test_supergroups_are_pruned(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        wrapper._compare.compare_result.supergroups = [[0, 2], [1, 3]]
        wrapper.remove_file_from_hidden_groups(_p(base, "A", "x", "g2a.jpg"))
        assert wrapper._compare.compare_result.supergroups == [[0], [1, 3]]


class TestRandomPurgeMessage:
    def _alert_message(self, wrapper):
        wrapper._app_actions.alert.return_value = False
        wrapper.random_purge_groups()
        return wrapper._app_actions.alert.call_args.args[1]

    def test_names_the_hidden_groups(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        message = self._alert_message(wrapper)
        assert message.startswith(
            _("The location filter is hiding {0} of these groups; they are purged too.").format(2))

    def test_no_note_without_the_filter(self, base):
        wrapper = _make_wrapper(base)
        assert self._alert_message(wrapper) == _(
            "This will permanently delete {delete_count} of {total_count} files "
            "across {group_count} groups, keeping one random file per group.\n\n"
            "This action cannot be undone. Continue?"
        ).format(delete_count=5, total_count=9, group_count=4)


class TestRunGroup:
    def _stub_compare(self, base, file_groups, duplicates=()):
        compare_result = CompareResult()
        files_grouped = {i: (g, 0.0) for i, g in enumerate(file_groups)}
        return SimpleNamespace(
            base_dir=base,
            compare_result=compare_result,
            run=lambda store_checkpoints=False: (files_grouped, file_groups),
            get_probable_duplicates=lambda: list(duplicates),
        )

    def test_applies_the_filter_saved_for_the_base_directory(self, base):
        save_location_filter(base, LEVELS_2_2)
        wrapper = CompareWrapper(master=MagicMock(), compare_mode=CompareMode.CLIP_EMBEDDING,
                                 app_actions=MagicMock())
        wrapper._compare = self._stub_compare(base, _groups(base))
        wrapper.run_group(CompareArgs(base_dir=base, store_checkpoints=False))
        assert wrapper.location_filter == LEVELS_2_2
        assert sorted(wrapper.group_indexes) == [1, 3]
        assert sorted(wrapper._all_group_indexes) == [0, 1, 2, 3]
        assert wrapper.actual_group_index() in (1, 3)

    def test_duplicates_keep_pairs_in_different_locations(self, base):
        save_location_filter(base, LEVELS_1_1)
        wrapper = CompareWrapper(master=MagicMock(), compare_mode=CompareMode.CLIP_EMBEDDING,
                                 app_actions=MagicMock())
        duplicates = [
            (_p(base, "A", "x", "1.jpg"), _p(base, "A", "y", "1.jpg")),
            (_p(base, "A", "x", "2.jpg"), _p(base, "D", "x", "2.jpg")),
        ]
        wrapper._compare = self._stub_compare(base, _groups(base), duplicates)
        wrapper.run_group(CompareArgs(base_dir=base, find_duplicates=True,
                                      store_checkpoints=False))
        assert wrapper.group_indexes == [1]
        assert wrapper._all_group_indexes == [0, 1]
        assert wrapper.is_location_filter_active()
        # The groups discarded for duplicates never toast "no spanning groups".
        wrapper._app_actions.toast.assert_not_called()

    def test_new_run_clears_the_view(self, base):
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        wrapper._requires_new_compare = lambda *a, **k: False
        wrapper._compare.args = SimpleNamespace(_is_new_data_request_required=lambda a: False)
        wrapper._compare.sync_search_state = lambda: None
        wrapper._compare.set_similarity_threshold = lambda t: None
        wrapper._compare.print_settings = lambda: None
        wrapper._compare.is_runnable = lambda: False
        with pytest.raises(Exception):
            wrapper.run(CompareArgs(base_dir=base))
        assert wrapper._all_group_indexes == []
        assert not wrapper.is_location_filter_active()


class TestUndoSnapshot:
    def test_restores_the_filtered_view(self, base, tmp_path):
        moved = tmp_path / "moved.jpg"
        moved.write_bytes(b"")
        wrapper = _make_wrapper(base, location_filter=LEVELS_1_1)
        wrapper._compare.readd_files = lambda files: None
        wrapper._removal_undo_snapshot = RemovalUndoSnapshot(
            [str(moved)], Mode.GROUP, wrapper, compare_result=None, checkpoint_existed=False)
        wrapper.group_indexes = []
        wrapper._all_group_indexes = []
        wrapper._location_filter_active = False

        assert wrapper.maybe_restore_removal_undo_snapshot() is not None
        assert wrapper.group_indexes == [0, 3]
        assert wrapper._all_group_indexes == [0, 1, 2, 3]
        assert wrapper.is_location_filter_active()
