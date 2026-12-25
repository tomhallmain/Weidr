"""Unit tests for FileAction history persistence and delete entries."""

from datetime import datetime

import pytest

from Weidr.files.file_action import FileAction, _delete_file_sentinel
from Weidr.utils.constants import FileActionKind
from Weidr.utils.utils import Utils


@pytest.fixture(autouse=True)
def _clear_file_action_history():
    saved = FileAction.action_history[:]
    FileAction.action_history.clear()
    yield
    FileAction.action_history.clear()
    FileAction.action_history.extend(saved)


def _move_entry(target: str = "/data/out") -> FileAction:
    return FileAction(
        Utils.move_file,
        target,
        original_marks=["/data/in/photo.jpg"],
        new_files=[f"{target}/photo.jpg"],
        auto=False,
        timestamp=datetime(2025, 6, 1, 12, 0, 0),
    )


def _copy_entry(target: str = "/data/copy_dest") -> FileAction:
    return FileAction(
        Utils.copy_file,
        target,
        original_marks=["/data/in/doc.png"],
        new_files=[f"{target}/doc.png"],
        auto=False,
        timestamp=datetime(2025, 6, 1, 13, 0, 0),
    )


def _delete_entry(source_dir: str = "/data/in") -> FileAction:
    deleted = f"{source_dir}/gone.jpg"
    FileAction.add_delete_action(deleted, auto=False)
    return FileAction.action_history[0]


class TestFileActionSerialization:
    def test_move_roundtrip_to_dict_and_back(self):
        entry = _move_entry()
        restored = FileAction.from_dict(entry.to_dict())

        assert restored.action == Utils.move_file
        assert restored.target == entry.target
        assert restored.original_marks == entry.original_marks
        assert restored.new_files == entry.new_files
        assert restored.auto is False
        assert restored.timestamp == entry.timestamp
        assert restored.action_kind() == FileActionKind.MOVE

    def test_copy_roundtrip_to_dict_and_back(self):
        entry = _copy_entry()
        restored = FileAction.from_dict(entry.to_dict())

        assert restored.action == Utils.copy_file
        assert restored.action_kind() == FileActionKind.COPY
        assert restored.new_files == entry.new_files

    def test_delete_roundtrip_to_dict_and_back(self):
        entry = _delete_entry()
        blob = entry.to_dict()

        assert blob["action"] == "delete_file"
        restored = FileAction.from_dict(blob)

        assert restored.is_delete_action()
        assert restored.action is _delete_file_sentinel
        assert restored.original_marks == entry.original_marks
        assert restored.action_kind() == FileActionKind.DELETE
        assert restored.relevant_files == entry.original_marks

    def test_store_and_load_actions_via_app_info_cache(self):
        import Weidr.files.file_action as fa_module
        from tests.helpers import isolated_app_info_cache

        cache = isolated_app_info_cache()
        fa_module.app_info_cache = cache

        FileAction.action_history.clear()
        FileAction.action_history.extend([_move_entry(), _copy_entry()])
        FileAction.add_delete_action("/data/in/gone.jpg", auto=False)
        FileAction.store_actions()

        FileAction.action_history.clear()
        FileAction.load_actions()

        assert len(FileAction.action_history) == 3
        kinds = {a.action_kind() for a in FileAction.action_history}
        assert kinds == {FileActionKind.MOVE, FileActionKind.COPY, FileActionKind.DELETE}

        stored = cache.get_meta("file_actions", default_val=[])
        assert len(stored) == 3
        assert any(item["action"] == "delete_file" for item in stored)


class TestFileActionHistoryQueries:
    def test_get_history_action_skips_deletes_by_default(self):
        FileAction.action_history.extend([_delete_entry(), _move_entry()])

        action = FileAction.get_history_action(start_index=0, include_deletes=False)

        assert action is not None
        assert action.action_kind() == FileActionKind.MOVE

    def test_get_history_action_can_include_deletes(self):
        deleted = _delete_entry()
        FileAction.action_history.append(_move_entry())

        action = FileAction.get_history_action(start_index=0, include_deletes=True)

        assert action == deleted
        assert action.is_delete_action()

    def test_get_action_statistics_counts_deletes(self):
        FileAction.action_history.append(_move_entry())
        FileAction.add_delete_action("/data/in/gone.jpg", auto=False)

        stats = FileAction.get_action_statistics(today_only=False, kind=FileActionKind.DELETE)

        assert len(stats) == 1
        target_dir = next(iter(stats))
        assert stats[target_dir]["deleted"] == 1
        assert stats[target_dir]["moved"] == 0


class TestExportHistoryCsv:
    def _rows(self, path):
        import csv
        with open(path, newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def test_one_row_per_file_oldest_first(self, tmp_path):
        older = _move_entry("/data/out")
        newer = _copy_entry("/data/copy_dest")
        FileAction.action_history.extend([newer, older])  # history is newest first

        path = tmp_path / "history.csv"
        assert FileAction.export_history_csv(str(path)) == 2

        rows = self._rows(path)
        assert [r["kind"] for r in rows] == ["move", "copy"]
        assert rows[0] == {
            "timestamp": "2025-06-01T12:00:00",
            "kind": "move",
            "action": "move_file",
            "auto": "False",
            "target": "/data/out",
            "source": "/data/in/photo.jpg",
            "destination": "/data/out/photo.jpg",
        }

    def test_multi_file_action_pairs_by_position(self, tmp_path):
        FileAction.action_history.append(FileAction(
            Utils.move_file, "/out", original_marks=["/in/a.jpg", "/in/b.jpg"],
            new_files=["/out/a.jpg", "/out/b.jpg"], auto=True))
        path = tmp_path / "history.csv"
        FileAction.export_history_csv(str(path))
        rows = self._rows(path)
        assert [(r["source"], r["destination"]) for r in rows] == [
            ("/in/a.jpg", "/out/a.jpg"), ("/in/b.jpg", "/out/b.jpg")]
        assert all(r["auto"] == "True" for r in rows)
        assert all(r["timestamp"] for r in rows)

    def test_unequal_lists_keep_every_path(self, tmp_path):
        FileAction.action_history.append(FileAction(
            Utils.move_file, "/out", original_marks=["/in/a.jpg", "/in/b.jpg"],
            new_files=["/out/a.jpg"]))
        path = tmp_path / "history.csv"
        assert FileAction.export_history_csv(str(path)) == 2
        assert [(r["source"], r["destination"]) for r in self._rows(path)] == [
            ("/in/a.jpg", "/out/a.jpg"), ("/in/b.jpg", "")]

    def test_delete_with_and_without_trash_path(self, tmp_path):
        FileAction.add_delete_action("/in/gone.jpg")
        FileAction.add_delete_action("/in/kept.jpg", rest_path="/trash/kept.jpg")
        path = tmp_path / "history.csv"
        FileAction.export_history_csv(str(path))
        rows = self._rows(path)
        assert [(r["kind"], r["source"], r["destination"]) for r in rows] == [
            ("delete", "/in/gone.jpg", ""), ("delete", "/in/kept.jpg", "/trash/kept.jpg")]

    def test_single_source_pairs_with_each_result(self, tmp_path):
        FileAction.action_history.append(FileAction(
            Utils.copy_file, "/out", original_marks=["/in/a.jpg"],
            new_files=["/out/a_1.jpg", "/out/a_2.jpg"]))
        path = tmp_path / "history.csv"
        FileAction.export_history_csv(str(path))
        assert [(r["source"], r["destination"]) for r in self._rows(path)] == [
            ("/in/a.jpg", "/out/a_1.jpg"), ("/in/a.jpg", "/out/a_2.jpg")]

    def test_empty_history_writes_only_the_header(self, tmp_path):
        path = tmp_path / "history.csv"
        assert FileAction.export_history_csv(str(path)) == 0
        assert path.read_text(encoding="utf-8").strip() == ",".join(FileAction.EXPORT_COLUMNS)
