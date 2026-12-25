"""Unit tests for Weidr.files.file_list_source: reading CSV/TSV/JSON file lists,
choosing the path column, records, load counts and ordering by a column."""
from __future__ import annotations

import json
import os

import pytest

from Weidr.files.file_browser import FileBrowser
from Weidr.files.file_list_source import (
    FileList,
    FileListError,
    FolderSwap,
    ListSort,
    build_file_list,
    column_previews,
    default_path_column,
    distinct_values,
    export_file_list,
    order_by_column,
    order_paths,
    path_key,
    plan_folder_swap,
    read_table,
    record_fields,
    record_tooltip,
)
from Weidr.utils.translations import _

EXTS = (".jpg", ".png")


@pytest.fixture
def media(tmp_path):
    """Existing images under tmp_path/data, including awkward names."""
    data = tmp_path / "data"
    (data / "sub").mkdir(parents=True)
    names = ["a.jpg", "b.jpg", "c.png", "with, comma.jpg", "ünïcode.jpg", "it's.jpg"]
    for name in names:
        (data / name).write_bytes(b"")
    (data / "sub" / "d.jpg").write_bytes(b"")
    (data / "notes.txt").write_text("x")
    return data


def _write(path, text, encoding="utf-8"):
    path.write_text(text, encoding=encoding, newline="")
    return str(path)


class TestReadTable:
    def test_header_and_rows(self, tmp_path):
        p = _write(tmp_path / "l.csv", "path,label\n/x/a.jpg,cat\n/x/b.jpg,dog\n")
        table = read_table(p)
        assert table.columns == ["path", "label"]
        assert table.rows == [{"path": "/x/a.jpg", "label": "cat"},
                              {"path": "/x/b.jpg", "label": "dog"}]

    def test_bom_does_not_reach_the_first_column_name(self, tmp_path):
        p = _write(tmp_path / "l.csv", "﻿path,label\n/x/a.jpg,cat\n")
        assert read_table(p).columns == ["path", "label"]

    def test_quoted_fields_with_delimiters_quotes_and_newlines(self, tmp_path):
        p = _write(tmp_path / "l.csv",
                   'path,note\n"/x/with, comma.jpg","line one\nline two"\n'
                   '"/x/quote"".jpg",plain\n')
        rows = read_table(p).rows
        assert rows[0] == {"path": "/x/with, comma.jpg", "note": "line one\nline two"}
        assert rows[1]["path"] == '/x/quote".jpg'

    def test_tsv_uses_tabs(self, tmp_path):
        p = _write(tmp_path / "l.tsv", "path\tlabel\n/x/a, b.jpg\tcat\n")
        assert read_table(p).rows == [{"path": "/x/a, b.jpg", "label": "cat"}]

    def test_delimiter_comes_from_the_header_line(self, tmp_path):
        p = _write(tmp_path / "l.csv", 'a;b,c;d\n"x;y";z\n')
        assert read_table(p).columns == ["a", "b,c", "d"]

    def test_semicolon_delimiter_is_detected(self, tmp_path):
        p = _write(tmp_path / "l.csv", "path;label\n/x/a.jpg;cat\n/x/b.jpg;dog\n")
        assert read_table(p).columns == ["path", "label"]

    def test_single_column_falls_back_to_comma(self, tmp_path):
        p = _write(tmp_path / "l.csv", "path\n/x/a.jpg\n/x/b.jpg\n")
        assert read_table(p).rows == [{"path": "/x/a.jpg"}, {"path": "/x/b.jpg"}]

    def test_short_rows_padded_blank_rows_skipped_repeated_names_suffixed(self, tmp_path):
        p = _write(tmp_path / "l.csv", "path,label,label\n/x/a.jpg\n\n/x/b.jpg,1,2,extra\n")
        table = read_table(p)
        assert table.columns == ["path", "label", "label (2)"]
        assert table.rows == [{"path": "/x/a.jpg", "label": "", "label (2)": ""},
                              {"path": "/x/b.jpg", "label": "1", "label (2)": "2"}]

    def test_empty_and_non_utf8_files_raise(self, tmp_path):
        with pytest.raises(FileListError):
            read_table(_write(tmp_path / "empty.csv", ""))
        bad = tmp_path / "bad.csv"
        bad.write_bytes("path\n/x/\xe9.jpg\n".encode("latin-1"))
        with pytest.raises(FileListError):
            read_table(str(bad))


class TestColumns:
    def test_previews(self, tmp_path):
        p = _write(tmp_path / "l.csv", "path,label\n/a,\n/b,cat\n/c,dog\n/d,eel\n/e,fox\n")
        assert column_previews(read_table(p), limit=3) == {
            "path": ["/a", "/b", "/c"], "label": ["cat", "dog", "eel"]}

    def test_default_column_is_the_first_with_mostly_existing_files(self, media, tmp_path):
        p = _write(tmp_path / "l.csv",
                   f"label,missing,original\ncat,/nope/a.jpg,{media / 'a.jpg'}\n"
                   f"dog,/nope/b.jpg,{media / 'b.jpg'}\n")
        assert default_path_column(read_table(p), str(tmp_path)) == "original"

    def test_default_column_falls_back_to_the_first(self, tmp_path):
        p = _write(tmp_path / "l.csv", "label,other\ncat,x\n")
        assert default_path_column(read_table(p), str(tmp_path)) == "label"


class TestBuildFileList:
    def test_csv_list_in_row_order_with_records(self, media, tmp_path):
        p = _write(tmp_path / "l.csv",
                   f"path,label\n{media / 'c.png'},x\n{media / 'a.jpg'},y\n")
        file_list = build_file_list(p, EXTS, path_column="path")
        assert file_list.paths == [str(media / "c.png"), str(media / "a.jpg")]
        assert file_list.record_for(str(media / "a.jpg")) == {
            "path": str(media / "a.jpg"), "label": "y"}
        assert file_list.has_records
        assert file_list.path_column == "path"

    def test_awkward_names_load(self, media, tmp_path):
        # A '"' in a file name is covered by TestReadTable; Windows forbids it on disk.
        names = ["with, comma.jpg", "ünïcode.jpg", "it's.jpg"]
        body = "".join('"' + str(media / n).replace('"', '""') + '"\n' for n in names)
        p = _write(tmp_path / "l.csv", "﻿path\n" + body)
        assert build_file_list(p, EXTS).paths == [str(media / n) for n in names]

    def test_relative_paths_resolve_against_the_list_folder(self, media):
        p = _write(media / "l.csv", "path\na.jpg\nsub/d.jpg\n")
        assert build_file_list(p, EXTS).paths == [str(media / "a.jpg"),
                                                  str(media / "sub" / "d.jpg")]

    def test_skipped_rows_are_counted(self, media, tmp_path):
        p = _write(tmp_path / "l.csv",
                   f"path,label\n{media / 'a.jpg'},1\n,2\n{media / 'missing.jpg'},3\n"
                   f"{media / 'notes.txt'},4\n{media}/./a.jpg,5\n{media / 'b.jpg'},6\n")
        file_list = build_file_list(p, EXTS)
        assert file_list.paths == [str(media / "a.jpg"), str(media / "b.jpg")]
        assert file_list.row_count == 6
        assert file_list.empty_count == 1
        assert file_list.missing == [str(media / "missing.jpg")]
        assert file_list.unsupported == [str(media / "notes.txt")]
        assert file_list.duplicate_count == 1
        # The first row naming a file keeps its record.
        assert file_list.record_for(str(media / "a.jpg"))["label"] == "1"

    def test_choosing_another_column_keeps_the_same_records(self, media, tmp_path):
        p = _write(tmp_path / "l.csv",
                   f"original,copy,label\n{media / 'a.jpg'},{media / 'c.png'},cat\n")
        by_original = build_file_list(p, EXTS, path_column="original")
        by_copy = build_file_list(p, EXTS, path_column="copy")
        assert by_copy.paths == [str(media / "c.png")]
        assert by_copy.record_for(str(media / "c.png")) == \
            by_original.record_for(str(media / "a.jpg"))

    def test_unknown_column_raises(self, media, tmp_path):
        p = _write(tmp_path / "l.csv", f"path\n{media / 'a.jpg'}\n")
        with pytest.raises(FileListError):
            build_file_list(p, EXTS, path_column="nope")

    def test_row_filter(self, media, tmp_path):
        p = _write(tmp_path / "l.csv",
                   f"path,label\n{media / 'a.jpg'},cat\n{media / 'b.jpg'},dog\n")
        file_list = build_file_list(p, EXTS, filter_column="label", filter_value="dog")
        assert file_list.paths == [str(media / "b.jpg")]
        assert file_list.row_count == 1
        assert (file_list.filter_column, file_list.filter_value) == ("label", "dog")

    def test_row_filter_on_an_unknown_column(self, media, tmp_path):
        p = _write(tmp_path / "l.csv", f"path\n{media / 'a.jpg'}\n")
        with pytest.raises(FileListError):
            build_file_list(p, EXTS, filter_column="nope", filter_value="x")

    def test_json_list_has_no_records(self, media, tmp_path):
        p = tmp_path / "l.json"
        p.write_text(json.dumps([str(media / "b.jpg"), str(media / "a.jpg")]), encoding="utf-8")
        file_list = build_file_list(str(p), EXTS)
        assert file_list.paths == [str(media / "b.jpg"), str(media / "a.jpg")]
        assert not file_list.has_records
        assert file_list.record_for(str(media / "a.jpg")) is None

    def test_json_that_is_not_a_path_array_raises(self, tmp_path):
        p = tmp_path / "l.json"
        p.write_text(json.dumps({"a": 1}), encoding="utf-8")
        with pytest.raises(FileListError):
            build_file_list(str(p), EXTS)

    def test_record_lookup_ignores_the_string_form(self, media, tmp_path):
        p = _write(tmp_path / "l.csv", f"path\n{media / 'a.jpg'}\n")
        file_list = build_file_list(p, EXTS)
        assert file_list.record_for(str(media) + os.sep + "." + os.sep + "a.jpg") is not None


class TestOrderByColumn:
    def _list(self, values):
        paths = [f"/x/{i}.jpg" for i in range(len(values))]
        return FileList(list_path="l.csv", columns=["v"], paths=paths,
                        records={path_key(p): {"v": v} for p, v in zip(paths, values)})

    def _order(self, values, descending=False):
        file_list = self._list(values)
        order = order_by_column(file_list, "v", descending)
        return [file_list.records[path_key(p)]["v"] for p in order]

    def test_numeric_when_every_value_is_a_number(self):
        assert self._order(["0.1", "0.95", "0.5"], descending=True) == ["0.95", "0.5", "0.1"]
        assert self._order(["10", "9", "1e2"]) == ["9", "10", "1e2"]

    def test_natural_text_order_otherwise(self):
        assert self._order(["img10", "img2", "Img1"]) == ["Img1", "img2", "img10"]
        assert self._order(["0.5", "n/a", "0.1"]) == ["0.1", "0.5", "n/a"]

    def test_empty_values_last_in_both_directions(self):
        assert self._order(["2", "", "1"]) == ["1", "2", ""]
        assert self._order(["2", "", "1"], descending=True) == ["2", "1", ""]

    def test_ties_keep_list_order(self):
        file_list = self._list(["1", "1", "0"])
        assert order_by_column(file_list, "v", descending=True) == [
            "/x/0.jpg", "/x/1.jpg", "/x/2.jpg"]


def test_distinct_values(tmp_path):
    p = _write(tmp_path / "l.csv", "path,label\n/a,cat\n/b,dog\n/c,cat\n")
    assert distinct_values(read_table(p), "label") == [("cat", 2), ("dog", 1)]


def test_path_key_matches_file_browser(tmp_path):
    for path in [str(tmp_path / "A" / "b.jpg"), str(tmp_path) + os.sep + "." + os.sep + "c.jpg"]:
        assert path_key(path) == FileBrowser._path_key(path)


class TestOrderPaths:
    def _list(self, tmp_path, media):
        p = _write(tmp_path / "l.csv",
                   "path,score\n"
                   f"{media / 'b.jpg'},2\n{media / 'a.jpg'},10\n{media / 'c.png'},1\n")
        return build_file_list(p, EXTS)

    def test_list_order_and_reversed(self, tmp_path, media):
        fl = self._list(tmp_path, media)
        assert order_paths(fl, ListSort()) == fl.paths
        assert order_paths(fl, ListSort(descending=True)) == fl.paths[::-1]

    def test_by_column(self, tmp_path, media):
        fl = self._list(tmp_path, media)
        ordered = order_paths(fl, ListSort(column="score", descending=True))
        assert [os.path.basename(p) for p in ordered] == ["a.jpg", "b.jpg", "c.png"]

    def test_describe(self):
        assert ListSort().describe() == _("list order")
        assert ListSort(column="score").describe() == _("column {0}").format("score")


class TestRecordFields:
    def test_other_columns_in_order_with_file_paths_resolved(self, tmp_path, media):
        p = _write(tmp_path / "l.csv",
                   "label,path,source,score\n"
                   f"cat,{media / 'a.jpg'},data/b.jpg,0.5\n")
        fl = build_file_list(p, EXTS, path_column="path")

        fields = record_fields(fl, str(media / "a.jpg"))

        assert [f.column for f in fields] == ["label", "source", "score"]
        assert [f.value for f in fields] == ["cat", "data/b.jpg", "0.5"]
        assert fields[0].file_path is None
        assert fields[1].file_path == os.path.normpath(str(media / "b.jpg"))
        assert fields[2].file_path is None

    def test_no_record(self, tmp_path, media):
        p = _write(tmp_path / "l.json", json.dumps([str(media / "a.jpg")]))
        fl = build_file_list(p, EXTS)
        assert record_fields(fl, str(media / "a.jpg")) == []


class TestRenamePaths:
    def test_entry_keeps_position_and_record(self, tmp_path, media):
        p = _write(tmp_path / "l.csv",
                   f"path,label\n{media / 'a.jpg'},cat\n{media / 'b.jpg'},dog\n")
        fl = build_file_list(p, EXTS)
        old = fl.paths[0]
        new = str(tmp_path / "moved" / "a.jpg")

        assert fl.rename_paths({path_key(old): new}) == [(old, new)]

        assert fl.paths[0] == new
        assert fl.record_for(new)["label"] == "cat"
        assert fl.record_for(old) is None
        assert fl.moved_from_path(new) == old

    def test_moving_on_keeps_the_listed_path_and_moving_back_clears_it(self, tmp_path, media):
        p = _write(tmp_path / "l.csv", f"path\n{media / 'a.jpg'}\n")
        fl = build_file_list(p, EXTS)
        listed = fl.paths[0]
        first = str(tmp_path / "one" / "a.jpg")
        second = str(tmp_path / "two" / "a.jpg")

        fl.rename_paths({path_key(listed): first})
        fl.rename_paths({path_key(first): second})
        assert fl.moved_from_path(second) == listed

        fl.rename_paths({path_key(second): listed})
        assert fl.moved_from == {}

    def test_unknown_paths_are_ignored(self, tmp_path, media):
        p = _write(tmp_path / "l.csv", f"path\n{media / 'a.jpg'}\n")
        fl = build_file_list(p, EXTS)
        assert fl.rename_paths({path_key(str(tmp_path / "x.jpg")): "y"}) == []


class TestExportFileList:
    def _read(self, path):
        import csv
        with open(path, encoding="utf-8", newline="") as f:
            return list(csv.reader(f))

    def test_current_paths_then_the_records(self, tmp_path, media):
        p = _write(tmp_path / "l.csv",
                   f"path,label\n{media / 'a.jpg'},\"cat, big\"\n{media / 'b.jpg'},dog\n")
        fl = build_file_list(p, EXTS)
        moved = str(tmp_path / "moved.jpg")
        fl.rename_paths({path_key(fl.paths[0]): moved})
        out = str(tmp_path / "out.csv")

        assert export_file_list(fl, [fl.paths[1], moved], out) == 2

        assert self._read(out) == [
            ["current_path", "path", "label"],
            [str(media / "b.jpg"), str(media / "b.jpg"), "dog"],
            [moved, str(media / "a.jpg"), "cat, big"],
        ]

    def test_json_list_and_name_clash(self, tmp_path, media):
        p = _write(tmp_path / "l.csv", f"current_path\n{media / 'a.jpg'}\n")
        fl = build_file_list(p, EXTS)
        out = str(tmp_path / "out.csv")
        export_file_list(fl, fl.paths, out)
        assert self._read(out)[0] == ["current_path (2)", "current_path"]

        j = _write(tmp_path / "l.json", json.dumps([str(media / "a.jpg")]))
        jl = build_file_list(j, EXTS)
        export_file_list(jl, jl.paths, out)
        assert self._read(out) == [["current_path"], [str(media / "a.jpg")]]


class TestRecordTooltip:
    def test_path_then_fields(self, tmp_path, media):
        long = "x" * 200
        p = _write(tmp_path / "l.csv",
                   f"path,label,note\n{media / 'a.jpg'},cat,{long}\n")
        fl = build_file_list(p, EXTS)
        path = fl.paths[0]

        lines = record_tooltip(fl, path, max_value_chars=10).split("\n")

        assert lines == [path, "label: cat", "note: " + "x" * 9 + "\u2026"]

    def test_field_cap_and_no_record(self, tmp_path, media):
        p = _write(tmp_path / "l.csv", f"path,a,b,c\n{media / 'a.jpg'},1,2,3\n")
        fl = build_file_list(p, EXTS)
        path = fl.paths[0]
        assert record_tooltip(fl, path, max_fields=2).split("\n") == [path, "a: 1", "b: 2", "\u2026"]
        assert record_tooltip(fl, str(media / "b.jpg")) == str(media / "b.jpg")


class TestPlanFolderSwap:
    @pytest.fixture
    def tree(self, tmp_path):
        """models/data/{A,B}/CONVERTED, with x.jpg under A; a list naming it with
        true_label A and predicted_label B."""
        data = tmp_path / "models" / "data"
        for label in ("A", "B"):
            (data / label / "CONVERTED").mkdir(parents=True)
        x = data / "A" / "CONVERTED" / "x.jpg"
        x.write_bytes(b"")
        return {"data": data, "x": str(x), "tmp": tmp_path}

    def _list(self, tree, true_label="A", predicted="B", swap=("true_label", "predicted_label")):
        csv_path = tree["tmp"] / "list.csv"
        _write(csv_path, f"path,true_label,predicted_label\n{tree['x']},{true_label},{predicted}\n")
        file_list = build_file_list(str(csv_path), EXTS)
        file_list.folder_swap = FolderSwap(*swap) if swap else None
        return file_list

    def test_swaps_the_folder_keeping_the_ones_below(self, tree):
        plan = plan_folder_swap(self._list(tree), tree["x"])
        assert plan.refusal is None
        assert plan.target_dir == str(tree["data"] / "B" / "CONVERTED")

    def test_value_is_stripped(self, tree):
        plan = plan_folder_swap(self._list(tree, true_label=" A ", predicted="B "), tree["x"])
        assert plan.target_dir == str(tree["data"] / "B" / "CONVERTED")

    def test_without_folder_columns(self, tree):
        plan = plan_folder_swap(self._list(tree, swap=None), tree["x"])
        assert plan.target_dir is None
        assert plan.refusal == _("No folder columns are set for this list.")

    def test_file_without_a_row(self, tree):
        other = tree["data"] / "A" / "y.jpg"
        other.write_bytes(b"")
        plan = plan_folder_swap(self._list(tree), str(other))
        assert plan.refusal == _("{0} has no row in the file list.").format(str(other))

    def test_empty_value(self, tree):
        plan = plan_folder_swap(self._list(tree, predicted=""), tree["x"])
        assert plan.refusal == _("The row has no value in column {0}.").format("predicted_label")

    @pytest.mark.parametrize("value", ["..", "B/C", "B" + os.sep + "C"])
    def test_value_that_is_not_a_folder_name(self, tree, value):
        plan = plan_folder_swap(self._list(tree, predicted=value), tree["x"])
        assert plan.refusal == _("{0} in column {1} is not a folder name.").format(
            value, "predicted_label")

    def test_same_values(self, tree):
        plan = plan_folder_swap(self._list(tree, predicted="A"), tree["x"])
        assert plan.refusal == _("Columns {0} and {1} both name the folder {2}.").format(
            "true_label", "predicted_label", "A")

    def test_no_folder_with_the_from_value(self, tree):
        plan = plan_folder_swap(self._list(tree, true_label="C"), tree["x"])
        assert plan.refusal == _("No folder named {0} in the path of {1}.").format("C", tree["x"])

    def test_the_file_name_is_not_a_folder(self, tree):
        plan = plan_folder_swap(self._list(tree, true_label="x.jpg"), tree["x"])
        assert plan.refusal == _("No folder named {0} in the path of {1}.").format(
            "x.jpg", tree["x"])

    def test_more_than_one_folder_with_the_from_value(self, tree):
        nested = tree["data"] / "A" / "A"
        nested.mkdir()
        x = nested / "x.jpg"
        x.write_bytes(b"")
        tree["x"] = str(x)
        plan = plan_folder_swap(self._list(tree), tree["x"])
        assert plan.refusal == _("More than one folder named {0} in the path of {1}.").format(
            "A", tree["x"])

    def test_missing_target_folder(self, tree):
        plan = plan_folder_swap(self._list(tree, predicted="D"), tree["x"])
        target = str(tree["data"] / "D" / "CONVERTED")
        assert plan.refusal == _("The folder {0} does not exist.").format(target)
