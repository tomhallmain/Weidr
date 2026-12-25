"""DirectoryProfileWindow: renaming a profile through the editor reaches
DirectoryProfile.update_profile (which announces the rename to prevalidations
referencing it), and directory duplicate checks compare normalized paths.
"""

from __future__ import annotations

import pytest

from Weidr.compare.classifier_action import Prevalidation
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.files.directory_profile import DirectoryProfile
from Weidr.ui.compare.directory_profile_window_qt import DirectoryProfileWindow


class _FakeActions:
    def __getattr__(self, name):
        return lambda *args, **kwargs: None


@pytest.fixture(autouse=True)
def _reset_window_singleton():
    DirectoryProfileWindow._instance = None
    yield
    DirectoryProfileWindow._instance = None


def _open_editor(qtbot, profile: DirectoryProfile, callback=lambda *a: None) -> DirectoryProfileWindow:
    win = DirectoryProfileWindow(None, _FakeActions(), callback, profile)
    qtbot.addWidget(win)
    return win


def test_rename_updates_the_profile_and_its_prevalidations(qtbot):
    profile = DirectoryProfile("Old", ["/data"])
    DirectoryProfile.add_profile(profile)
    pv = Prevalidation(name="pv")
    ClassifierActionsManager.prevalidations.append(pv)
    pv.update_profile_instance(profile_name="Old")
    refreshed = []

    win = _open_editor(qtbot, profile, lambda *a: refreshed.append(1))
    win._name_edit.setText("New")
    win._finalize_profile()

    assert DirectoryProfile.get_profile_by_name("New") is profile
    assert DirectoryProfile.get_profile_by_name("Old") is None
    assert pv.profile is profile
    assert pv.profile_name == "New"
    assert refreshed == [1]


def test_add_directory_rejects_another_spelling_of_a_listed_directory(qtbot, tmp_path, monkeypatch):
    directory = tmp_path / "photos"
    directory.mkdir()
    profile = DirectoryProfile("p", [str(directory)])
    DirectoryProfile.add_profile(profile)

    win = _open_editor(qtbot, profile)
    monkeypatch.setattr(win, "_browse_directory", lambda *a, **kw: str(directory) + "/")
    win._add_directory()

    assert profile.directories == [str(directory)]


def test_add_subdirectories_skips_listed_directories(qtbot, tmp_path, monkeypatch):
    parent = tmp_path / "parent"
    (parent / "a").mkdir(parents=True)
    (parent / "b").mkdir()
    profile = DirectoryProfile("p", [str(parent / "a") + "/"])
    DirectoryProfile.add_profile(profile)

    win = _open_editor(qtbot, profile)
    monkeypatch.setattr(win, "_browse_directory", lambda *a, **kw: str(parent))
    win._add_subdirectories()

    assert len(profile.directories) == 2
    assert profile.contains_directory(str(parent / "b"))
