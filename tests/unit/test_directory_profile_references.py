"""Directory-profile scoping of prevalidations: references stay bound across
profile renames, removals and re-creation, a named profile that doesn't exist
scopes a rule to no directory (fail closed), and directories match by
normalized path.

Gating reads the profile object a prevalidation holds; DirectoryProfile change
listeners keep that object current, so no test here should need a lookup by
name for gating to be right.
"""

from __future__ import annotations

import os

import pytest

from Weidr.compare.classifier_action import Prevalidation
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.files.directory_profile import (
    PROFILE_ADDED,
    PROFILE_REMOVED,
    PROFILE_RENAMED,
    DirectoryProfile,
)

# DirectoryProfile.directory_profiles and ClassifierActionsManager.prevalidations
# are reset by the root conftest's reset_app_globals fixture.


@pytest.fixture(autouse=True)
def _initialized(monkeypatch):
    """Gating is only consulted after lazy init; skip it (it loads models)."""
    monkeypatch.setattr(ClassifierActionsManager, "_prevalidations_initialized", True)


@pytest.fixture
def evicted(monkeypatch):
    calls: list[set] = []
    monkeypatch.setattr(
        ClassifierActionsManager, "invalidate_for_directories",
        lambda dirs, **kw: calls.append(set(dirs)),
    )
    return calls


def _register(name: str, dirs: list[str]) -> DirectoryProfile:
    profile = DirectoryProfile(name, list(dirs))
    assert DirectoryProfile.add_profile(profile)
    return profile


def _scoped_prevalidation(name: str, profile_name: str | None) -> Prevalidation:
    pv = Prevalidation(name=name)
    ClassifierActionsManager.prevalidations.append(pv)
    if profile_name is not None:
        pv.update_profile_instance(profile_name=profile_name)
    return pv


def _applies(pv: Prevalidation, base_dir: str) -> bool:
    return pv in ClassifierActionsManager.applicable_prevalidations(
        os.path.join(base_dir, "a.jpg"), base_dir
    )


# ---------------------------------------------------------------------------
# Directory matching
# ---------------------------------------------------------------------------

class TestDirectoryMatching:
    def test_trailing_separator_and_redundant_parts_match(self):
        profile = DirectoryProfile("p", ["/data/photos/"])
        assert profile.contains_directory("/data/photos")
        assert profile.contains_directory("/data//photos")
        assert profile.contains_directory("/data/./photos")
        assert not profile.contains_directory("/data/photos/sub")

    @pytest.mark.skipif(os.name != "nt", reason="separators and case only vary on Windows")
    def test_windows_separator_and_case_variants_match(self):
        profile = DirectoryProfile("p", ["E:/Media/Photos"])
        assert profile.contains_directory("e:\\media\\photos")
        assert profile.contains_directory("E:/Media\\Photos\\")

    def test_empty_or_missing_directory_never_matches(self):
        profile = DirectoryProfile("p", ["/data"])
        assert not profile.contains_directory("")
        assert not profile.contains_directory(None)

    def test_in_place_list_edits_are_seen(self):
        """The profile editor mutates ``directories`` in place."""
        profile = DirectoryProfile("p", ["/a"])
        assert profile.contains_directory("/a")
        profile.directories.append("/b")
        assert profile.contains_directory("/b")
        del profile.directories[0]
        assert not profile.contains_directory("/a")
        profile.directories.clear()
        assert not profile.contains_directory("/b")

    def test_index_of_directory_uses_normalized_form(self):
        profile = DirectoryProfile("p", ["/a", "/b/"])
        assert profile.index_of_directory("/b") == 1
        assert profile.index_of_directory("/c") == -1

    def test_dedupe_keeps_first_spelling(self):
        assert DirectoryProfile.dedupe_directories(["/a/", "/a", "/b", "/a/./"]) == ["/a/", "/b"]

    def test_from_dict_drops_duplicate_spellings(self):
        profile = DirectoryProfile.from_dict({"name": "p", "directories": ["/a", "/a/", "/b"]})
        assert profile.directories == ["/a", "/b"]

    def test_removing_the_entry_stops_gating_for_every_spelling(self):
        """Removing a directory's entry stops gating for every spelling of
        that directory."""
        profile = _register("p", ["/data/photos/"])
        pv = _scoped_prevalidation("pv", "p")
        assert _applies(pv, "/data/photos")

        del profile.directories[profile.index_of_directory("/data/photos")]
        assert not _applies(pv, "/data/photos")


# ---------------------------------------------------------------------------
# Fail closed
# ---------------------------------------------------------------------------

class TestFailClosed:
    def test_missing_profile_matches_no_directory(self):
        _register("other", ["/data"])
        scoped = _scoped_prevalidation("scoped", "Missing")
        unscoped = _scoped_prevalidation("unscoped", None)

        assert scoped.profile is None
        assert scoped.profile_name == "Missing"
        assert not _applies(scoped, "/data")
        assert _applies(unscoped, "/data")

    def test_missing_profile_is_shown_in_the_display_text(self):
        from Weidr.utils.translations import _

        scoped = _scoped_prevalidation("scoped", "Missing")
        assert scoped.is_profile_unresolved()
        assert _("profile not found: {0}").format("Missing") in str(scoped)

    def test_resolved_profile_is_not_flagged(self):
        _register("p", ["/data"])
        pv = _scoped_prevalidation("pv", "p")
        assert not pv.is_profile_unresolved()

    def test_no_base_dir_admits_only_unscoped_rules(self):
        """A window without a base directory runs no profile-scoped rule."""
        _register("p", ["/data"])
        resolved = _scoped_prevalidation("resolved", "p")
        missing = _scoped_prevalidation("missing", "Missing")
        unscoped = _scoped_prevalidation("unscoped", None)
        applicable = ClassifierActionsManager.applicable_prevalidations("/x/a.jpg", None)
        assert unscoped in applicable
        assert resolved not in applicable
        assert missing not in applicable

    def test_unresolved_scope_is_detected(self):
        """advise_media considers every rule when there is no base directory,
        except one scoped to a profile that doesn't exist."""
        profile = _register("p", ["/data"])
        resolved = _scoped_prevalidation("resolved", "p")
        missing = _scoped_prevalidation("missing", "Missing")
        unscoped = _scoped_prevalidation("unscoped", None)
        assert ClassifierActionsManager.profile_scope_unresolved(missing)
        assert not ClassifierActionsManager.profile_scope_unresolved(resolved)
        assert not ClassifierActionsManager.profile_scope_unresolved(unscoped)
        DirectoryProfile.remove_profile(profile)
        assert ClassifierActionsManager.profile_scope_unresolved(resolved)

    def test_move_warning_check_ignores_missing_profile(self):
        """has_move_prevalidation_for_base_dir resolves by name before lazy
        init; a name that doesn't resolve must not count as global."""
        from Weidr.utils.constants import ClassifierActionType

        pv = Prevalidation(name="mover", action=ClassifierActionType.MOVE, action_modifier="/target")
        pv.profile_name = "Missing"
        ClassifierActionsManager.prevalidations.append(pv)
        assert not ClassifierActionsManager.has_move_prevalidation_for_base_dir("/data")

    def test_scope_dirs_of_missing_profile_are_empty(self):
        scoped = _scoped_prevalidation("scoped", "Missing")
        assert ClassifierActionsManager.get_profile_scope_dirs(scoped) == set()

    def test_blank_selection_clears_the_profile(self):
        """The prevalidation editor passes "" for its blank option."""
        _register("p", ["/data"])
        pv = _scoped_prevalidation("pv", "p")
        pv.update_profile_instance(profile_name="")
        assert pv.profile is None
        assert pv.profile_name is None
        assert _applies(pv, "/elsewhere")

    def test_none_keeps_the_profile(self):
        profile = _register("p", ["/data"])
        pv = _scoped_prevalidation("pv", "p")
        pv.update_profile_instance()
        assert pv.profile is profile


# ---------------------------------------------------------------------------
# Rename
# ---------------------------------------------------------------------------

class TestRename:
    def test_rename_moves_profile_name_with_the_profile(self, evicted):
        profile = _register("Old", ["/data"])
        pv = _scoped_prevalidation("pv", "Old")

        assert DirectoryProfile.update_profile("Old", DirectoryProfile("New", ["/data"]))

        assert profile.name == "New"
        assert pv.profile is profile
        assert pv.profile_name == "New"
        assert evicted == []  # the scope did not change

    def test_rename_survives_re_resolution(self):
        """A restart (or a lazy-init reset) re-resolves by profile_name, which
        must find the renamed profile."""
        _register("Old", ["/data"])
        pv = _scoped_prevalidation("pv", "Old")
        DirectoryProfile.update_profile("Old", DirectoryProfile("New", ["/data"]))

        pv.profile = None  # as loaded from storage
        pv.update_profile_instance()

        assert pv.profile is DirectoryProfile.get_profile_by_name("New")
        assert _applies(pv, "/data")
        assert not _applies(pv, "/elsewhere")

    def test_rename_with_directory_change_applies_both(self):
        profile = _register("Old", ["/a", "/b"])
        pv = _scoped_prevalidation("pv", "Old")

        DirectoryProfile.update_profile("Old", DirectoryProfile("New", ["/a"]))

        assert profile.directories == ["/a"]
        assert _applies(pv, "/a")
        assert not _applies(pv, "/b")

    def test_rename_to_taken_name_is_refused(self):
        _register("A", ["/a"])
        _register("B", ["/b"])
        assert not DirectoryProfile.update_profile("A", DirectoryProfile("B", ["/a"]))
        assert DirectoryProfile.get_profile_by_name("A") is not None

    def test_unknown_profile_is_refused(self):
        assert not DirectoryProfile.update_profile("Nope", DirectoryProfile("X", []))


# ---------------------------------------------------------------------------
# Removal and re-creation
# ---------------------------------------------------------------------------

class TestRemoval:
    def test_removal_fails_closed_and_evicts_its_directories(self, evicted):
        profile = _register("p", ["/a", "/b"])
        pv = _scoped_prevalidation("pv", "p")

        assert ClassifierActionsManager.remove_profile("p")

        assert profile.removed
        assert pv.profile is None
        assert pv.profile_name == "p"
        assert not _applies(pv, "/a")
        assert not _applies(pv, "/elsewhere")
        assert evicted == [{"/a", "/b"}]

    def test_re_resolution_after_removal_stays_closed(self):
        _register("p", ["/a"])
        pv = _scoped_prevalidation("pv", "p")
        ClassifierActionsManager.remove_profile("p")

        pv.update_profile_instance()
        assert not _applies(pv, "/a")
        assert not _applies(pv, "/elsewhere")

    def test_holder_of_a_removed_object_is_not_kept_on_it(self):
        """Even a holder the listener did not reach can't keep gating on a
        removed profile."""
        profile = _register("p", ["/a"])
        pv = Prevalidation(name="unlisted")
        pv.profile, pv.profile_name = profile, "p"
        DirectoryProfile.remove_profile(profile)

        assert not ClassifierActionsManager.profile_scope_allows(
            pv, DirectoryProfile.normalize_directory("/a"))
        pv.update_profile_instance()
        assert pv.profile is None and pv.profile_name == "p"

    def test_recreated_profile_rebinds_and_its_edits_apply(self, evicted):
        """After remove + re-add under the same name, prevalidations gate on
        the new profile, so edits to it take effect."""
        _register("p", ["/a"])
        pv = _scoped_prevalidation("pv", "p")
        ClassifierActionsManager.remove_profile("p")

        recreated = _register("p", ["/b", "/c"])
        assert pv.profile is recreated
        assert _applies(pv, "/b")
        assert not _applies(pv, "/a")

        recreated.directories.remove("/b")
        assert not _applies(pv, "/b")
        assert _applies(pv, "/c")
        assert evicted[-1] == {"/b", "/c"}

    def test_unrelated_profile_changes_leave_references_alone(self, evicted):
        profile = _register("p", ["/a"])
        pv = _scoped_prevalidation("pv", "p")

        other = _register("other", ["/x"])
        DirectoryProfile.update_profile("other", DirectoryProfile("renamed", ["/x"]))
        DirectoryProfile.remove_profile(other)

        assert pv.profile is profile
        assert pv.profile_name == "p"
        assert evicted == []


# ---------------------------------------------------------------------------
# Change notification
# ---------------------------------------------------------------------------

class TestChangeNotification:
    def test_events_reach_listeners(self, monkeypatch):
        events = []
        monkeypatch.setattr(DirectoryProfile, "_change_listeners", [
            lambda event, profile, old_name: events.append((event, profile.name, old_name)),
        ])
        profile = DirectoryProfile("p", ["/a"])
        DirectoryProfile.add_profile(profile)
        DirectoryProfile.update_profile("p", DirectoryProfile("q", ["/a"]))
        DirectoryProfile.update_profile("q", DirectoryProfile("q", ["/b"]))  # no rename
        DirectoryProfile.remove_profile(profile)

        assert events == [
            (PROFILE_ADDED, "p", None),
            (PROFILE_RENAMED, "q", "p"),
            (PROFILE_REMOVED, "q", None),
        ]

    def test_failing_listener_does_not_block_the_change(self, monkeypatch):
        def boom(*_args):
            raise RuntimeError("listener failure")

        seen = []
        monkeypatch.setattr(DirectoryProfile, "_change_listeners", [
            boom, lambda event, profile, old_name: seen.append(event),
        ])
        profile = DirectoryProfile("p", [])
        assert DirectoryProfile.add_profile(profile)
        assert DirectoryProfile.get_profile_by_name("p") is profile
        assert seen == [PROFILE_ADDED]

    def test_remove_of_unregistered_profile_is_a_no_op(self):
        assert not DirectoryProfile.remove_profile(DirectoryProfile("ghost", []))


# ---------------------------------------------------------------------------
# Cache economy
# ---------------------------------------------------------------------------

class TestCacheEconomy:
    """Profile changes evict only what they affect, and keep the policy
    signature memo current so the disk cache survives the next start."""

    def test_rename_evicts_nothing_and_refreshes_the_signature(self, evicted):
        from lib.file_invalidation_cache import get_signature_memo, set_signature_memo

        _register("Old", ["/data"])
        _scoped_prevalidation("pv", "Old")
        before = ClassifierActionsManager.get_prevalidation_signature()

        DirectoryProfile.update_profile("Old", DirectoryProfile("New", ["/data"]))

        assert evicted == []
        assert get_signature_memo() is None
        assert ClassifierActionsManager.get_prevalidation_signature() != before
        set_signature_memo(None)

    def test_unreferenced_profile_change_only_refreshes_the_signature(self, evicted):
        from lib.file_invalidation_cache import get_signature_memo, set_signature_memo

        set_signature_memo("stale")
        _register("unused", ["/x"])
        assert get_signature_memo() is None

        set_signature_memo("stale")
        DirectoryProfile.update_profile("unused", DirectoryProfile("renamed", ["/x"]))
        assert get_signature_memo() is None

        set_signature_memo("stale")
        ClassifierActionsManager.remove_profile("renamed")
        assert get_signature_memo() is None
        assert evicted == []

    def test_changes_never_clear_the_whole_cache(self, monkeypatch, evicted):
        cleared = []
        monkeypatch.setattr(
            ClassifierActionsManager, "clear_prevalidation_result_cache",
            lambda: cleared.append(1),
        )
        _register("p", ["/a"])
        _scoped_prevalidation("pv", "p")
        DirectoryProfile.update_profile("p", DirectoryProfile("q", ["/a"]))
        ClassifierActionsManager.remove_profile("q")
        _register("q", ["/b"])

        assert cleared == []
        assert evicted == [{"/a"}, {"/b"}]

