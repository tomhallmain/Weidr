"""Renaming a media file: name rules, no overwriting, and what follows the file."""

import os

import pytest
from PIL import Image

from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.files import document_positions, file_rename
from Weidr.files.directory_notes import DirectoryNotes
from Weidr.files.file_action import FileAction
from Weidr.files.file_rename import (
    RenameError, check_can_rename, existing_target, forget_replaced_file, name_error,
    rename_media_file, undo_rename,
)
from Weidr.files.marked_files import MarkedFiles
from Weidr.image.frame_cache import FrameCache
from Weidr.utils.constants import FileActionKind
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils
from tests.helpers import isolated_app_info_cache


@pytest.fixture(autouse=True)
def _clean_state():
    history = FileAction.action_history[:]
    overrides = set(ClassifierActionsManager.user_prevalidation_overrides)
    FileAction.action_history.clear()
    yield
    FileAction.action_history[:] = history
    ClassifierActionsManager.user_prevalidation_overrides.clear()
    ClassifierActionsManager.user_prevalidation_overrides.update(overrides)
    MarkedFiles.last_moved_image = None


@pytest.fixture
def media(tmp_path):
    directory = tmp_path / "media"
    directory.mkdir()

    def make(name, content=b"data"):
        path = directory / name
        path.write_bytes(content)
        return str(path)
    return make


class TestNameError:
    @pytest.mark.parametrize("stem", [
        "", "   ", "a/b", "a\\b", "a:b", "a*b", "a?b", 'a"b', "a<b", "a>b", "a|b",
        "a\tb", "a\x00b", "a\x7fb", " a", "a ", "a.", "CON", "con", "nul.old", "COM1", "lpt9",
    ])
    def test_rejected(self, stem):
        assert name_error(stem, ".png")

    @pytest.mark.parametrize("stem", ["a", "Bild 1", "a.b", ".hidden", "Größe_日本", "CONSOLE", "COM10"])
    def test_accepted(self, stem):
        assert name_error(stem, ".png") is None

    def test_length_counts_the_extension(self):
        assert name_error("a" * 251, ".png") is None
        assert name_error("a" * 252, ".png")

    def test_length_in_bytes(self):
        assert name_error("ä" * 126, ".png")


class TestRenameOnDisk:
    def test_renames_in_the_same_directory(self, media):
        old = media("a.png")
        action = rename_media_file(old, "b.png")
        new = os.path.join(os.path.dirname(old), "b.png")
        assert os.listdir(os.path.dirname(old)) == ["b.png"]
        assert (action.original_marks, action.new_files) == ([old], [new])

    def test_existing_target_is_not_overwritten(self, media):
        old, taken = media("a.png", b"a"), media("b.png", b"b")
        MarkedFiles.file_marks = [old]
        with pytest.raises(RenameError):
            rename_media_file(old, "b.png")
        assert open(old, "rb").read() == b"a"
        assert open(taken, "rb").read() == b"b"
        assert MarkedFiles.file_marks == [old]
        assert FileAction.action_history == []

    def test_case_only_change(self, media):
        old = media("a.png")
        rename_media_file(old, "A.png")
        assert os.listdir(os.path.dirname(old)) == ["A.png"]

    def test_failed_rename_changes_no_reference(self, media, monkeypatch):
        old = media("a.png")
        MarkedFiles.file_marks = [old]
        document_positions.set_page(old, 4)

        def _refuse(*_args):
            raise PermissionError("in use")
        monkeypatch.setattr(file_rename.os, "rename", _refuse)
        with pytest.raises(RenameError):
            rename_media_file(old, "b.png")
        assert MarkedFiles.file_marks == [old]
        assert document_positions.get_page(old) == 4
        assert FileAction.action_history == []

    def test_missing_file(self, media):
        old = media("a.png")
        os.remove(old)
        with pytest.raises(RenameError):
            rename_media_file(old, "b.png")


class TestReplacing:
    def test_existing_target(self, media):
        old, taken = media("a.png"), media("b.png")
        assert existing_target(old, "b.png") == taken
        assert existing_target(old, "c.png") is None
        assert existing_target(old, "a.png") is None

    def test_existing_target_is_spelled_as_on_disk(self, media):
        old, taken = media("a.png"), media("b.png")
        if not os.path.exists(os.path.join(os.path.dirname(old), "B.png")):
            pytest.skip("case-sensitive file system")
        assert existing_target(old, "B.png") == taken

    def test_check_leaves_the_file_as_it_is(self, media):
        old = media("a.png", b"a")
        check_can_rename(old)
        assert os.listdir(os.path.dirname(old)) == ["a.png"]
        assert open(old, "rb").read() == b"a"

    def test_nothing_of_the_replaced_file_is_inherited(self, media):
        old, taken = media("a.pdf"), media("b.pdf")
        directory = os.path.dirname(old)
        cache = isolated_app_info_cache()
        cache.set(directory, "favorites", [taken])
        DirectoryNotes.set_file_note(directory, taken, "note")
        document_positions.set_page(taken, 5)
        ClassifierActionsManager.record_prevalidation_override(taken)
        MarkedFiles.file_marks = [taken]
        os.remove(taken)
        forget_replaced_file(taken)
        rename_media_file(old, "b.pdf")
        assert cache.get(directory, "favorites") == []
        assert DirectoryNotes.get_all_file_notes(directory) == {}
        assert document_positions.get_page(taken) == 0
        assert taken not in ClassifierActionsManager.user_prevalidation_overrides
        assert MarkedFiles.file_marks == []


class TestStoredReferences:
    def _renamed(self, old, name="b.png"):
        rename_media_file(old, name)
        return os.path.join(os.path.dirname(old), name)

    def test_mark_keeps_its_position(self, media):
        first, old, last = media("1.png"), media("a.png"), media("3.png")
        MarkedFiles.file_marks = [first, old, last]
        new = self._renamed(old)
        assert MarkedFiles.file_marks == [first, new, last]

    def test_favorites_and_notes_in_every_base_directory(self, media):
        old = media("a.png")
        directory = os.path.dirname(old)
        cache = isolated_app_info_cache()
        base_dirs = [directory, os.path.dirname(directory)]
        for base_dir in base_dirs:
            cache.set(base_dir, "favorites", ["/x.png", old, "/y.png"])
            DirectoryNotes.add_marked_file(base_dir, old)
            DirectoryNotes.set_file_note(base_dir, old, "note")
        new = self._renamed(old)
        for base_dir in base_dirs:
            assert cache.get(base_dir, "favorites") == ["/x.png", new, "/y.png"]
            assert DirectoryNotes.get_marked_files(base_dir) == [new]
            assert DirectoryNotes.get_all_file_notes(base_dir) == {new: "note"}

    def test_page_position(self, media):
        old = media("a.pdf")
        document_positions.set_page(old, 7)
        new = self._renamed(old, "b.pdf")
        assert document_positions.get_page(new) == 7
        assert document_positions.get_page(old) == 0

    def test_page_of_an_earlier_file_with_the_new_name_is_dropped(self, media):
        old = media("a.pdf")
        document_positions.set_page(os.path.join(os.path.dirname(old), "b.pdf"), 9)
        new = self._renamed(old, "b.pdf")
        assert document_positions.get_page(new) == 0

    def test_prevalidation_override(self, media):
        old = media("a.png")
        ClassifierActionsManager.record_prevalidation_override(old)
        new = self._renamed(old)
        assert new in ClassifierActionsManager.user_prevalidation_overrides
        assert old not in ClassifierActionsManager.user_prevalidation_overrides

    def test_result_of_an_earlier_action(self, media):
        old = media("a.png")
        copy = FileAction(Utils.copy_file, os.path.dirname(old), ["/in/a.png"], [old])
        FileAction.action_history.append(copy)
        new = self._renamed(old)
        assert copy.new_files == [new]

    def test_one_failing_store_does_not_stop_the_others(self, media, monkeypatch):
        old = media("a.png")
        FileAction.action_history.append(FileAction(Utils.copy_file, "/x", ["/in/a.png"], [old]))

        def _fail(*_args):
            raise RuntimeError("broken")
        monkeypatch.setattr(document_positions, "move_page", _fail)
        new = self._renamed(old)
        assert FileAction.action_history[-1].new_files == [new]


def test_pdf_taking_over_a_used_name_shows_its_own_pages(tmp_path):
    pytest.importorskip("pypdfium2")
    first, second = str(tmp_path / "a.pdf"), str(tmp_path / "b.pdf")
    Image.new("RGB", (40, 40), (255, 0, 0)).save(first)
    Image.new("RGB", (40, 40), (0, 0, 255)).save(second)

    def _is_red():
        with Image.open(FrameCache.get_pdf_page(first, 0)) as page:
            red, _green, blue = page.convert("RGB").getpixel((page.width // 2, page.height // 2))
        return red > blue

    assert _is_red()
    rename_media_file(first, "c.pdf")
    rename_media_file(second, "a.pdf")
    assert not _is_red()


class TestHistory:
    def test_entry_survives_storing(self, media):
        action = rename_media_file(media("a.png"), "b.png")
        action.reference_files.append("/data/c.png")
        restored = FileAction.from_dict(action.to_dict())
        assert restored.is_rename_action()
        assert restored.action_kind() == FileActionKind.RENAME
        assert not restored.is_move_action()
        assert restored.original_marks == action.original_marks
        assert restored.new_files == action.new_files
        assert restored.reference_files == ["/data/c.png"]

    def test_repeating_the_previous_action_skips_a_rename(self, media):
        move = FileAction(Utils.move_file, "/out", ["/in/x.png"], ["/out/x.png"])
        FileAction.action_history.append(move)
        rename_media_file(media("a.png"), "b.png")
        assert FileAction.get_history_action(start_index=0) is move

    def test_does_not_count_as_recently_actioned(self, media):
        action = rename_media_file(media("a.png"), "b.png")
        assert not FileAction.was_recently_actioned(action.new_files[0])

    def test_statistics(self, media):
        action = rename_media_file(media("a.png"), "b.png")
        counts = FileAction.get_action_statistics()[action.target]
        assert (counts["renamed"], counts["copied"], counts["total"]) == (1, 0, 1)

    def test_csv_export(self, media, tmp_path):
        action = rename_media_file(media("a.png"), "b.png")
        path = tmp_path / "history.csv"
        assert FileAction.export_history_csv(str(path)) == 1
        text = path.read_text(encoding="utf-8")
        assert "rename,rename_file" in text
        assert action.original_marks[0] in text and action.new_files[0] in text


class TestUndo:
    def test_restores_name_and_references(self, media):
        old = media("a.png")
        MarkedFiles.file_marks = [old]
        action = rename_media_file(old, "b.png")
        undo_rename(action)
        assert os.listdir(os.path.dirname(old)) == ["a.png"]
        assert MarkedFiles.file_marks == [old]

    def test_taken_name_deletes_nothing(self, media):
        old = media("a.png", b"first")
        action = rename_media_file(old, "b.png")
        media("a.png", b"second")
        with pytest.raises(RenameError):
            undo_rename(action)
        assert open(old, "rb").read() == b"second"
        assert open(action.new_files[0], "rb").read() == b"first"

    def test_second_undo_is_refused(self, media):
        old = media("a.png")
        action = rename_media_file(old, "b.png")
        undo_rename(action)
        with pytest.raises(RenameError):
            undo_rename(action)
        assert os.listdir(os.path.dirname(old)) == ["a.png"]

    def test_the_undo_can_be_undone(self, media):
        old = media("a.png")
        undone = undo_rename(rename_media_file(old, "b.png"))
        undo_rename(undone)
        assert os.listdir(os.path.dirname(old)) == ["b.png"]
