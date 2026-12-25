"""Profiles with file lists, and prevalidation while browsing a file list: a
profile-scoped rule applies to the lists of its profile, MOVE rules targeting
the file's own directory are skipped, directories_to_exclude does not apply,
and results are cached per list for the session only."""

from __future__ import annotations

import os

import pytest

from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_action import Prevalidation
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.files.directory_profile import DirectoryProfile
from Weidr.utils.constants import ClassifierActionType

LIST = os.path.abspath("/lists/review.csv")
OTHER_LIST = os.path.abspath("/lists/other.csv")
MEDIA = os.path.abspath("/photos/a.jpg")


@pytest.fixture(autouse=True)
def _initialized(monkeypatch):
    """Gating is only consulted after lazy init; skip it (it loads models)."""
    monkeypatch.setattr(ClassifierActionsManager, "_prevalidations_initialized", True)


def _register(name="p", dirs=(), lists=()) -> DirectoryProfile:
    profile = DirectoryProfile(name, list(dirs), list(lists))
    assert DirectoryProfile.add_profile(profile)
    return profile


def _rule(name, profile_name=None, action=None, target="") -> Prevalidation:
    pv = (Prevalidation(name=name, action=action, action_modifier=target) if action is not None
          else Prevalidation(name=name))
    ClassifierActionsManager.prevalidations.append(pv)
    if profile_name is not None:
        pv.update_profile_instance(profile_name=profile_name)
    return pv


def _in_list(pv, list_path=LIST, media=MEDIA) -> bool:
    return pv in ClassifierActionsManager.applicable_prevalidations(media, None, list_path=list_path)


# ---------------------------------------------------------------------------
# DirectoryProfile.file_lists
# ---------------------------------------------------------------------------

class TestProfileFileLists:
    def test_round_trip(self):
        profile = DirectoryProfile("p", ["/a"], [LIST])
        loaded = DirectoryProfile.from_dict(profile.to_dict())
        assert loaded.file_lists == [LIST]
        assert loaded == profile

    def test_stored_profile_without_lists_loads_with_none(self):
        loaded = DirectoryProfile.from_dict({"name": "p", "directories": ["/a"]})
        assert loaded.file_lists == []

    def test_profile_without_lists_serializes_as_before(self):
        """The dict is part of the prevalidation policy signature."""
        assert DirectoryProfile("p", ["/a"]).to_dict() == {"name": "p", "directories": ["/a"]}

    def test_duplicates_and_junk_are_dropped_on_load(self):
        loaded = DirectoryProfile.from_dict(
            {"name": "p", "file_lists": [LIST, LIST + os.sep + os.pardir + os.sep + "review.csv", "", 3]})
        assert loaded.file_lists == [LIST]

    def test_membership_compares_normalized_paths(self):
        profile = DirectoryProfile("p", [], [LIST])
        assert profile.contains_file_list(os.path.join(os.path.dirname(LIST), ".", "review.csv"))
        assert not profile.contains_file_list(OTHER_LIST)
        assert not profile.contains_file_list(None)

    def test_lists_count_for_equality(self):
        assert DirectoryProfile("p", ["/a"], [LIST]) != DirectoryProfile("p", ["/a"], [OTHER_LIST])
        assert hash(DirectoryProfile("p", ["/a"], [LIST])) == hash(DirectoryProfile("p", ["/a"], [LIST]))

    def test_update_profile_copies_the_lists(self):
        _register("p", ["/a"])
        assert DirectoryProfile.update_profile("p", DirectoryProfile("p", ["/a"], [LIST]))
        assert DirectoryProfile.get_profile_by_name("p").file_lists == [LIST]


# ---------------------------------------------------------------------------
# Gating while browsing a list
# ---------------------------------------------------------------------------

class TestListGating:
    def test_profile_rule_applies_to_a_list_of_its_profile(self):
        _register("p", lists=[LIST])
        pv = _rule("pv", "p")
        assert _in_list(pv)
        assert not _in_list(pv, OTHER_LIST)

    def test_profile_directories_do_not_count_in_a_list(self):
        _register("p", dirs=[os.path.dirname(MEDIA)])
        assert not _in_list(_rule("pv", "p"))

    def test_profile_lists_do_not_count_in_a_directory(self):
        _register("p", lists=[LIST])
        pv = _rule("pv", "p")
        media_dir = os.path.dirname(MEDIA)
        assert pv not in ClassifierActionsManager.applicable_prevalidations(MEDIA, media_dir)

    def test_global_rule_applies_to_any_list(self):
        assert _in_list(_rule("pv"))

    def test_missing_profile_applies_to_no_list(self):
        assert not _in_list(_rule("pv", "Missing"))

    def test_move_into_the_files_own_directory_is_skipped(self):
        same = _rule("same", action=ClassifierActionType.MOVE, target=os.path.dirname(MEDIA) + os.sep)
        elsewhere = _rule("elsewhere", action=ClassifierActionType.MOVE, target=os.path.abspath("/sorted"))
        assert not _in_list(same)
        assert _in_list(elsewhere)

    def test_move_into_the_browsing_windows_directory_applies_to_list_files(self):
        """In a list context only the file's own folder counts: a rule moving
        into the window's directory moves listed files from elsewhere there."""
        window_dir = os.path.abspath("/window")
        into_window = _rule("into_window", action=ClassifierActionType.MOVE, target=window_dir)
        assert into_window not in ClassifierActionsManager.applicable_prevalidations(
            os.path.join(window_dir, "b.jpg"), window_dir)
        assert _in_list(into_window)

    def test_profile_pipeline_applies_to_a_list_of_its_profile(self, monkeypatch):
        from Weidr.compare.classifier_pipeline import ClassifierPipelines

        profile = _register("p", lists=[LIST])

        class _Pipeline:
            is_active = True
            profile_name = "p"

            def __init__(self):
                self.profile = profile

            def media_type_allowed(self, _path):
                return True

        pipeline = _Pipeline()
        monkeypatch.setattr(ClassifierPipelines, "get_prevalidation_pipelines",
                            staticmethod(lambda: [pipeline]))
        assert ClassifierActionsManager.applicable_prevalidation_pipelines(
            MEDIA, None, list_path=LIST) == [pipeline]
        assert ClassifierActionsManager.applicable_prevalidation_pipelines(
            MEDIA, None, list_path=OTHER_LIST) == []


# ---------------------------------------------------------------------------
# prevalidate_media in the list context
# ---------------------------------------------------------------------------

class TestPrevalidateListedMedia:
    @pytest.fixture
    def runs(self, monkeypatch):
        """Each rule run is recorded as (rule, base_directory) and hides the file."""
        from Weidr.compare.classifier_pipeline import ClassifierPipelines

        calls = []

        def _run(self, media_path, callbacks, base_directory=None, dry_run=False):
            calls.append((self.name, base_directory))
            return ClassifierActionType.HIDE

        monkeypatch.setattr(Prevalidation, "run_on_media_path", _run)
        monkeypatch.setattr(ClassifierPipelines, "get_prevalidation_pipelines", staticmethod(lambda: []))
        return calls

    def _prevalidate(self, list_path=LIST, base_dir="/window"):
        return ClassifierActionsManager.prevalidate_media(
            MEDIA, lambda: base_dir, ActionCallbacks(), get_list_path_func=lambda: list_path)

    def test_runs_with_the_files_directory_as_base(self, runs):
        _rule("pv")
        assert self._prevalidate() is ClassifierActionType.HIDE
        assert runs == [("pv", os.path.dirname(MEDIA))]

    def test_excluded_directories_do_not_apply(self, runs, monkeypatch):
        monkeypatch.setattr(ClassifierActionsManager, "directories_to_exclude",
                            ["/window", os.path.dirname(MEDIA)])
        _rule("pv")
        assert self._prevalidate() is ClassifierActionType.HIDE
        assert len(runs) == 1

    def test_result_is_cached_per_list_and_not_in_the_buckets(self, runs, monkeypatch):
        import Weidr.compare.classifier_actions_manager as manager_module

        monkeypatch.setattr(manager_module, "get_file_bucket_for_media",
                            lambda path: pytest.fail("the list context used a file bucket"))
        _rule("pv")
        self._prevalidate()
        self._prevalidate()
        assert len(runs) == 1
        self._prevalidate(OTHER_LIST)
        assert len(runs) == 2
        assert MEDIA not in ClassifierActionsManager.prevalidated_cache

    def test_invalidation_clears_the_list_results(self, runs):
        _rule("pv")
        self._prevalidate()
        ClassifierActionsManager.invalidate_list_context_cache(reason="test")
        self._prevalidate()
        assert len(runs) == 2

    def test_no_list_keeps_the_directory_context(self, runs, tmp_path):
        media = tmp_path / "a.jpg"
        media.write_bytes(b"x")  # the directory context's file bucket stats it
        _rule("pv")
        ClassifierActionsManager.prevalidate_media(
            str(media), lambda: "/window", ActionCallbacks(), get_list_path_func=lambda: None)
        assert runs == [("pv", "/window")]
        assert ClassifierActionsManager.list_prevalidated_cache == {}

    def test_rule_changes_scoped_to_a_list_only_profile_clear_the_list_results(self, runs):
        """Such a rule's directory scope is empty; its list results must still go."""
        _rule("pv")
        for invalidate in (
            lambda: ClassifierActionsManager.invalidate_for_removal(set(), reason="test"),
            lambda: ClassifierActionsManager.invalidate_for_policy_save(set(), set(), reason="test"),
            lambda: ClassifierActionsManager.invalidate_for_profile_edit(set(), set(), reason="test"),
        ):
            self._prevalidate()
            assert ClassifierActionsManager.list_prevalidated_cache
            invalidate()
            assert ClassifierActionsManager.list_prevalidated_cache == {}
