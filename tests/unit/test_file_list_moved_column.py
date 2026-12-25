"""A run's moves recorded in the list file: record_moves_in_list writes the new
paths into the column moved_path_column(path column), build_file_list reads
the files from there, and a batch run over a list writes its moves when the
pipeline records them."""

import codecs
import os
from types import SimpleNamespace

import pytest
from PIL import Image

from Weidr.compare import classifier_pipeline_batch as pipeline_batch
from Weidr.compare import classifier_pipeline_runner as runner
from Weidr.compare.classifier_pipeline import ClassifierPipeline
from Weidr.compare.pipeline_file_list_run import FileListSnapshot
from Weidr.files.file_list_source import (
    FileListError,
    build_file_list,
    default_path_column,
    moved_path_column,
    path_key,
    read_table,
    record_moves_in_list,
)

EXTS = (".png",)
MOVED = moved_path_column("path")


@pytest.fixture
def listed(tmp_path):
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    dst.mkdir()
    a, b = src / "a.png", src / "b.png"
    for path in (a, b):
        Image.new("RGB", (4, 4)).save(path, format="PNG")
    csv_path = tmp_path / "list.csv"
    csv_path.write_text(f"path,label\n{a},cat\n{b},dog\n", encoding="utf-8", newline="")
    return SimpleNamespace(a=str(a), b=str(b), dst=dst, csv=str(csv_path))


def _move(path, dst):
    new = os.path.join(str(dst), os.path.basename(path))
    os.replace(path, new)
    return new


def test_column_name_names_the_path_column():
    assert moved_path_column("path") == "weidr_current_path:path"


class TestRecord:
    def test_adds_the_column_and_keeps_the_path_column(self, listed):
        new_a = _move(listed.a, listed.dst)
        assert record_moves_in_list(listed.csv, "path", [(listed.a, new_a)]) == 1
        table = read_table(listed.csv)
        assert table.columns == ["path", "label", MOVED]
        assert table.rows[0] == {"path": listed.a, "label": "cat", MOVED: os.path.normpath(new_a)}
        assert table.rows[1] == {"path": listed.b, "label": "dog", MOVED: ""}

    def test_second_run_reuses_the_column(self, listed, tmp_path):
        new_a = _move(listed.a, listed.dst)
        record_moves_in_list(listed.csv, "path", [(listed.a, new_a)])
        later = tmp_path / "later"
        later.mkdir()
        newer_a = _move(new_a, later)
        assert record_moves_in_list(listed.csv, "path", [(new_a, newer_a)]) == 1
        table = read_table(listed.csv)
        assert table.columns == ["path", "label", MOVED]
        assert table.rows[0]["path"] == listed.a
        assert table.rows[0][MOVED] == os.path.normpath(newer_a)

    def test_moved_twice_in_one_run_gets_the_last_path(self, listed, tmp_path):
        mid = _move(listed.a, listed.dst)
        (tmp_path / "end").mkdir()
        end = _move(mid, tmp_path / "end")
        record_moves_in_list(listed.csv, "path", [(listed.a, mid), (mid, end)])
        assert read_table(listed.csv).rows[0][MOVED] == os.path.normpath(end)

    def test_moved_back_clears_the_cell(self, listed):
        new_a = _move(listed.a, listed.dst)
        record_moves_in_list(listed.csv, "path", [(listed.a, new_a)])
        back = _move(new_a, os.path.dirname(listed.a))
        assert record_moves_in_list(listed.csv, "path", [(new_a, back)]) == 1
        assert read_table(listed.csv).rows[0][MOVED] == ""

    def test_nothing_to_record_leaves_the_file_alone(self, listed):
        before = open(listed.csv, "rb").read()
        assert record_moves_in_list(listed.csv, "path", [("/elsewhere/z.png", "/new/z.png")]) == 0
        assert open(listed.csv, "rb").read() == before

    def test_keeps_bom_delimiter_line_ending_and_header(self, tmp_path, listed):
        p = tmp_path / "semi.csv"
        p.write_bytes(codecs.BOM_UTF8 + f"path ;label;label\r\n{listed.a};cat;x\r\n".encode("utf-8"))
        new_a = _move(listed.a, listed.dst)
        assert record_moves_in_list(str(p), "path", [(listed.a, new_a)]) == 1
        raw = p.read_bytes()
        assert raw.startswith(codecs.BOM_UTF8)
        lines = raw[len(codecs.BOM_UTF8):].decode("utf-8").split("\r\n")
        assert lines[0] == f"path ;label;label;{MOVED}"
        assert lines[1] == f"{listed.a};cat;x;{os.path.normpath(new_a)}"

    def test_cells_past_the_header_stay_after_the_new_column(self, tmp_path, listed):
        p = tmp_path / "long.csv"
        p.write_text(f"path\n{listed.a},extra\n", encoding="utf-8", newline="")
        new_a = _move(listed.a, listed.dst)
        record_moves_in_list(str(p), "path", [(listed.a, new_a)])
        assert p.read_text(encoding="utf-8").splitlines()[1] == f"{listed.a},{os.path.normpath(new_a)},extra"

    def test_missing_path_column_is_an_error(self, listed):
        with pytest.raises(FileListError):
            record_moves_in_list(listed.csv, "nope", [(listed.a, "/new/a.png")])

    def test_json_list_is_not_written(self, tmp_path, listed):
        p = tmp_path / "l.json"
        p.write_text(f'["{listed.a}"]', encoding="utf-8")
        assert record_moves_in_list(str(p), "path", [(listed.a, "/new/a.png")]) == 0


class TestLoad:
    def test_moved_file_is_found_at_its_new_path(self, listed):
        new_a = _move(listed.a, listed.dst)
        record_moves_in_list(listed.csv, "path", [(listed.a, new_a)])
        file_list = build_file_list(listed.csv, EXTS)
        assert file_list.path_column == "path"
        assert file_list.paths == [os.path.normpath(new_a), listed.b]
        assert not file_list.missing
        assert file_list.moved_from_path(new_a) == listed.a
        assert file_list.record_for(new_a)["label"] == "cat"

    def test_browsing_reads_only_the_path_column(self, listed):
        from Weidr.files.file_list_settings import FileListDraft, reopen_list

        new_a = _move(listed.a, listed.dst)
        record_moves_in_list(listed.csv, "path", [(listed.a, new_a)])
        file_list = build_file_list(listed.csv, EXTS, follow_moved_paths=False)
        assert file_list.paths == [listed.b]
        assert file_list.missing == [listed.a]
        assert file_list.moved_from == {}

        draft = FileListDraft(EXTS)
        assert draft.load(listed.csv, path_column="path")
        assert draft.file_list.paths == [listed.b]
        reopened, _sort = reopen_list({"list_path": listed.csv, "path_column": "path"}, EXTS)
        assert reopened.paths == [listed.b]

    def test_snapshot_origins_are_the_listed_paths(self, listed):
        new_a = _move(listed.a, listed.dst)
        record_moves_in_list(listed.csv, "path", [(listed.a, new_a)])
        snapshot = FileListSnapshot.of(build_file_list(listed.csv, EXTS))
        assert snapshot.origins == (listed.a, listed.b)

    def test_moved_column_is_not_the_default_path_column(self, listed, tmp_path):
        new_a = _move(listed.a, listed.dst)
        p = tmp_path / "first.csv"
        p.write_text(f"{MOVED},path\n{new_a},{listed.a}\n", encoding="utf-8", newline="")
        assert default_path_column(read_table(str(p)), str(tmp_path)) == "path"

    def test_following_a_move_updates_the_loaded_record(self, listed):
        first = _move(listed.a, listed.dst)
        record_moves_in_list(listed.csv, "path", [(listed.a, first)])
        file_list = build_file_list(listed.csv, EXTS)
        back = _move(first, os.path.dirname(listed.a))
        file_list.rename_paths({path_key(first): back})
        assert file_list.record_for(back)[MOVED] == ""
        assert file_list.moved_from_path(back) is None


class TestBatchRun:
    @pytest.fixture
    def moving_runner(self, monkeypatch, listed):
        moved = {}

        def record(pipeline, image_path, callbacks, **kwargs):
            if image_path == listed.a:
                moved["a"] = _move(listed.a, listed.dst)
                callbacks.moved_callback(listed.a, moved["a"])
            return SimpleNamespace(action=None, unanswered=False, evaluated=True, context=None)

        monkeypatch.setattr(runner, "run_pipeline_with_context", record)
        return moved

    def _run(self, listed, **pipeline_kwargs):
        pipeline = ClassifierPipeline(name="Moves", is_active=False, **pipeline_kwargs)
        pipeline.nodes = []
        snapshot = FileListSnapshot.of(build_file_list(listed.csv, EXTS))
        return pipeline_batch.run_pipeline_over_file_list(pipeline, snapshot, write_dump=False)

    def test_run_records_its_moves(self, listed, moving_runner):
        self._run(listed)
        row = read_table(listed.csv).rows[0]
        assert row["path"] == listed.a
        assert row[MOVED] == os.path.normpath(moving_runner["a"])

    def test_switched_off_leaves_the_list_alone(self, listed, moving_runner):
        before = open(listed.csv, "rb").read()
        self._run(listed, record_moves_in_list=False)
        assert open(listed.csv, "rb").read() == before


class TestPipelineSetting:
    def test_on_by_default_and_not_written(self):
        p = ClassifierPipeline(name="p")
        assert p.record_moves_in_list is True
        assert "record_moves_in_list" not in p.to_dict()

    def test_off_round_trips(self):
        p = ClassifierPipeline(name="p", record_moves_in_list=False)
        assert ClassifierPipeline.from_dict(p.to_dict()).record_moves_in_list is False
