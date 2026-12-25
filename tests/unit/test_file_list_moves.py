"""A file moved out of its listed path leaves the browsed list; undoing the
move brings the entry back. FileBrowser.noting_moves, set only around the
refresh after a rename, makes the entry follow the file instead."""

import os
from unittest.mock import MagicMock

import pytest
from PIL import Image

from Weidr.files.file_action import FileAction
from Weidr.files.file_browser import FileBrowser
from Weidr.files.file_list_source import build_file_list
from Weidr.files.marked_files import MarkedFiles
from Weidr.utils.config import config
from Weidr.utils.utils import Utils


@pytest.fixture(autouse=True)
def _isolated_marks_state(monkeypatch):
    saved = {
        "file_marks": MarkedFiles.file_marks[:],
        "mark_cursor": MarkedFiles.mark_cursor,
        "previous_marks": MarkedFiles.previous_marks[:],
        "previous_action": MarkedFiles.previous_action,
        "last_set_target_dir": MarkedFiles.last_set_target_dir,
        "delete_lock": MarkedFiles.delete_lock,
        "action_history": FileAction.action_history[:],
    }
    monkeypatch.setattr(config, "move_marks_overwrite_existing_file", False)
    MarkedFiles.is_performing_action = False
    MarkedFiles.delete_lock = False
    yield
    MarkedFiles.file_marks = saved["file_marks"]
    MarkedFiles.mark_cursor = saved["mark_cursor"]
    MarkedFiles.previous_marks = saved["previous_marks"]
    MarkedFiles.previous_action = saved["previous_action"]
    MarkedFiles.last_set_target_dir = saved["last_set_target_dir"]
    MarkedFiles.delete_lock = saved["delete_lock"]
    FileAction.action_history = saved["action_history"]
    FileBrowser._noted_moves = {}


def _png(path):
    Image.new("RGB", (4, 4)).save(path, format="PNG")
    return str(path)


@pytest.fixture
def listed(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    target = tmp_path / "dst"
    target.mkdir()
    a = _png(src / "a.png")
    b = _png(src / "b.png")
    csv_path = tmp_path / "list.csv"
    csv_path.write_text(f"path,label\n{a},cat\n{b},dog\n", encoding="utf-8", newline="")
    return {"a": a, "b": b, "target": str(target), "csv": str(csv_path)}


def _app_actions_for(fb, base_dir):
    """A stand-in app_actions whose refresh drives the real browser."""
    aa = MagicMock()
    aa.is_compare_running.return_value = False
    aa.get_base_dir.return_value = base_dir
    aa.refresh.side_effect = lambda removed_files=(), **_kw: fb.refresh(
        removed_files=list(removed_files))
    return aa


def _move(aa, files, target):
    MarkedFiles.file_marks = list(files)
    MarkedFiles.move_marks_to_dir_static(aa, target_dir=target, move_func=Utils.move_file)


class TestMarksMove:
    def test_moved_file_leaves_the_list(self, listed):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        aa = _app_actions_for(fb, os.path.dirname(listed["a"]))

        _move(aa, [listed["a"]], listed["target"])

        moved = os.path.join(listed["target"], "a.png")
        assert fb.get_files() == [listed["b"]]
        assert fb.record_for(moved) is None
        assert fb.file_list.moved_from_path(moved) is None

    def test_undo_puts_the_entry_back(self, listed):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        aa = _app_actions_for(fb, os.path.dirname(listed["a"]))
        _move(aa, [listed["a"]], listed["target"])

        MarkedFiles.undo_move_marks(aa)

        assert fb.get_files() == [listed["a"], listed["b"]]
        assert fb.record_for(listed["a"])["label"] == "cat"

    def test_undo_into_another_directory_does_not_bring_it_back(self, listed, tmp_path):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        aa = _app_actions_for(fb, os.path.dirname(listed["a"]))
        _move(aa, [listed["a"]], listed["target"])
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()

        MarkedFiles.undo_move_marks(aa, get_destination_dir_callback=lambda _d: str(elsewhere))

        assert fb.get_files() == [listed["b"]]

    def test_copied_file_stays(self, listed):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        aa = _app_actions_for(fb, os.path.dirname(listed["a"]))
        MarkedFiles.file_marks = [listed["a"]]

        MarkedFiles.move_marks_to_dir_static(aa, target_dir=listed["target"], move_func=Utils.copy_file)

        assert fb.get_files() == [listed["a"], listed["b"]]

    def test_explicit_lists_drop_moved_files(self, listed):
        fb = FileBrowser(".")
        fb.enable_explicit_file_list([listed["a"], listed["b"]])
        aa = _app_actions_for(fb, os.path.dirname(listed["a"]))

        _move(aa, [listed["a"]], listed["target"])

        assert fb.get_files() == [listed["b"]]


class TestMoveFileKeepingMarks:
    """MarkedFiles.move_file_keeping_marks: the single-file move behind the
    file list's folder columns."""

    def test_moves_the_file_out_of_the_list(self, listed):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        aa = _app_actions_for(fb, os.path.dirname(listed["a"]))

        assert MarkedFiles.move_file_keeping_marks(aa, listed["a"], listed["target"])

        assert os.path.isfile(os.path.join(listed["target"], "a.png"))
        assert fb.get_files() == [listed["b"]]

    def test_other_marks_and_last_target_are_kept(self, listed, tmp_path):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        aa = _app_actions_for(fb, os.path.dirname(listed["a"]))
        MarkedFiles.file_marks = [listed["a"], listed["b"]]
        MarkedFiles.mark_cursor = 1
        MarkedFiles.last_set_target_dir = str(tmp_path)

        MarkedFiles.move_file_keeping_marks(aa, listed["a"], listed["target"])

        assert MarkedFiles.file_marks == [listed["b"]]
        assert MarkedFiles.mark_cursor == 0
        assert MarkedFiles.last_set_target_dir == str(tmp_path)

    def test_undo_moves_it_back(self, listed):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        aa = _app_actions_for(fb, os.path.dirname(listed["a"]))
        MarkedFiles.move_file_keeping_marks(aa, listed["a"], listed["target"])

        MarkedFiles.undo_move_marks(aa)

        assert fb.get_files() == [listed["a"], listed["b"]]
        assert fb.record_for(listed["a"])["label"] == "cat"

    def test_not_moved_while_a_compare_runs(self, listed):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        aa = _app_actions_for(fb, os.path.dirname(listed["a"]))
        aa.is_compare_running.return_value = True
        MarkedFiles.file_marks = [listed["b"]]

        assert not MarkedFiles.move_file_keeping_marks(aa, listed["a"], listed["target"])

        assert os.path.isfile(listed["a"])
        assert MarkedFiles.file_marks == [listed["b"]]


class TestNotingMoves:
    def test_a_noted_rename_keeps_the_entry_and_record(self, listed):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        renamed = os.path.join(os.path.dirname(listed["a"]), "a2.png")
        os.rename(listed["a"], renamed)

        with FileBrowser.noting_moves([(listed["a"], renamed)]):
            files = fb.refresh(removed_files=[listed["a"]])

        assert files == [renamed, listed["b"]]
        assert fb.record_for(renamed)["label"] == "cat"

    def test_a_move_to_a_missing_path_is_a_removal(self, listed):
        fb = FileBrowser(".")
        fb.enable_file_list(build_file_list(listed["csv"], config.file_types))
        os.remove(listed["a"])

        with FileBrowser.noting_moves([(listed["a"], os.path.join(listed["target"], "a.png"))]):
            files = fb.refresh(removed_files=[listed["a"]])

        assert files == [listed["b"]]

    def test_note_is_cleared_even_on_error(self, listed):
        with pytest.raises(RuntimeError):
            with FileBrowser.noting_moves([(listed["a"], listed["b"])]):
                assert FileBrowser._noted_moves
                raise RuntimeError
        assert FileBrowser._noted_moves == {}
