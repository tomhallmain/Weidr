"""A pipeline batch run started on a directory profile stops scanning a
directory once it is removed from that profile (or the profile is removed),
including partway through the directory. Directories the profile did not
hold when the run started -- a resumed run's recorded ones -- are not
checked.

The pipelines are inactive, so run_pipeline_with_context does no evaluation;
it is wrapped only to change the profile at a chosen point in the run.
"""

from __future__ import annotations

import pytest
from PIL import Image

import Weidr.compare.classifier_pipeline_runner as runner
from Weidr.compare import classifier_pipeline_batch as pipeline_batch
from Weidr.compare.classifier_pipeline import ClassifierPipeline
from Weidr.files.directory_profile import DirectoryProfile


def _png(path) -> None:
    Image.new("RGB", (4, 4), (128, 128, 128)).save(path, format="PNG")


@pytest.fixture
def two_dirs(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    a.mkdir()
    b.mkdir()
    for i in range(3):
        _png(a / f"a{i}.png")
    for i in range(2):
        _png(b / f"b{i}.png")
    return str(a), str(b)


def _pipeline():
    p = ClassifierPipeline(name="ScopeRun", is_active=False)
    p.nodes = []
    return p


def _after_first_file(monkeypatch, change):
    """Run *change* once, right after the first file is evaluated."""
    original = runner.run_pipeline_with_context
    calls = {"n": 0}

    def wrapped(*args, **kwargs):
        result = original(*args, **kwargs)
        calls["n"] += 1
        if calls["n"] == 1:
            change()
        return result

    monkeypatch.setattr(runner, "run_pipeline_with_context", wrapped)
    return calls


def _run(dirs, profile_name):
    return pipeline_batch.run_pipeline_over_directories(
        _pipeline(), list(dirs), profile_name=profile_name, write_dump=False,
    )


def test_directory_removed_mid_run_is_not_scanned_further(monkeypatch, two_dirs):
    a, b = two_dirs
    profile = DirectoryProfile("Scope", [a, b])
    DirectoryProfile.add_profile(profile)
    _after_first_file(monkeypatch, lambda: profile.directories.remove(a))

    outcome = _run([a, b], "Scope")

    # One file of a/ before the removal, then all of b/.
    assert outcome.stats.files_evaluated == 1 + 2


def test_directory_removed_before_its_turn_is_skipped(monkeypatch, two_dirs):
    a, b = two_dirs
    profile = DirectoryProfile("Scope", [a, b])
    DirectoryProfile.add_profile(profile)
    _after_first_file(monkeypatch, lambda: profile.directories.remove(b))

    outcome = _run([a, b], "Scope")

    assert outcome.stats.files_evaluated == 3
    assert b not in outcome.stats.files_by_directory


def test_removed_profile_stops_the_run(monkeypatch, two_dirs):
    a, b = two_dirs
    profile = DirectoryProfile("Scope", [a, b])
    DirectoryProfile.add_profile(profile)
    _after_first_file(monkeypatch, lambda: DirectoryProfile.remove_profile(profile))

    outcome = _run([a, b], "Scope")

    assert outcome.stats.files_evaluated == 1


def test_renamed_profile_keeps_the_run_going(monkeypatch, two_dirs):
    a, b = two_dirs
    DirectoryProfile.add_profile(DirectoryProfile("Scope", [a, b]))
    _after_first_file(
        monkeypatch,
        lambda: DirectoryProfile.update_profile("Scope", DirectoryProfile("Renamed", [a, b])),
    )

    outcome = _run([a, b], "Scope")

    assert outcome.stats.files_evaluated == 5


def test_directories_not_in_the_profile_at_start_are_not_checked(two_dirs):
    """A resumed run keeps the directories it recorded, which the user
    confirmed even though the profile no longer lists them."""
    a, b = two_dirs
    DirectoryProfile.add_profile(DirectoryProfile("Scope", [a]))

    outcome = _run([a, b], "Scope")

    assert outcome.stats.files_evaluated == 5


def test_run_without_a_registered_profile_is_unchanged(two_dirs):
    a, b = two_dirs
    outcome = _run([a, b], "NotRegistered")
    assert outcome.stats.files_evaluated == 5
