"""
File lists loaded from a JSON array of paths or a CSV/TSV table, for browsing
a list of files in place of a directory.

A CSV/TSV list keeps each listed file's row (its record), so the other columns
stay available while browsing: the column the paths came from is chosen by
the user, and any column can order the list.
"""
from __future__ import annotations

import codecs
import csv
import io
import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from Weidr.utils.translations import _


TABULAR_EXTENSIONS = (".csv", ".tsv", ".tab")
_DELIMITER_CANDIDATES = ",;\t|"


# Header of the column a run writes a moved file's new path into, followed by
# the name of the path column it belongs to. Not translated: it is how a later
# run and a later load find the column again.
MOVED_PATH_PREFIX = "weidr_current_path:"


def moved_path_column(path_column: str) -> str:
    """Header of the column holding the new paths of files listed in *path_column*."""
    return MOVED_PATH_PREFIX + path_column


def is_moved_path_column(column: str) -> bool:
    return column.startswith(MOVED_PATH_PREFIX)


class FileListError(ValueError):
    """A list file that can't be read as a file list; the message is translated."""


def path_key(path: str) -> str:
    """Comparison form of a path; the same normalization as FileBrowser._path_key."""
    return os.path.normcase(os.path.normpath(os.path.abspath(path)))


def is_tabular(list_path: str) -> bool:
    return os.path.splitext(list_path)[1].lower() in TABULAR_EXTENSIONS


@dataclass
class Table:
    columns: List[str]
    rows: List[Dict[str, str]]


def read_table(list_path: str) -> Table:
    """Read a CSV/TSV file whose first row is the header. UTF-8 with or without
    BOM; quoted fields may hold delimiters and newlines. The delimiter is a tab
    for .tsv/.tab, otherwise the candidate appearing most often in the header
    line (comma when none does). Repeated
    column names get a numeric suffix; short rows are padded with ""."""
    try:
        with open(list_path, "r", encoding="utf-8-sig", newline="") as f:
            header_line = f.readline()
            f.seek(0)
            reader = csv.reader(f, delimiter=_delimiter_for(list_path, header_line))
            header = next(reader, None)
            if not header:
                raise FileListError(_("The list file {0} is empty.").format(list_path))
            columns = _unique_columns(header)
            rows = []
            for values in reader:
                if not any(v.strip() for v in values):
                    continue
                values = list(values[:len(columns)]) + [""] * (len(columns) - len(values))
                rows.append(dict(zip(columns, values)))
    except UnicodeDecodeError:
        raise FileListError(_("The list file {0} is not UTF-8 text.").format(list_path))
    except csv.Error as e:
        raise FileListError(_("The list file {0} could not be read: {1}").format(list_path, e))
    return Table(columns=columns, rows=rows)


def _delimiter_for(list_path: str, header_line: str) -> str:
    if os.path.splitext(list_path)[1].lower() in (".tsv", ".tab"):
        return "\t"
    counts = {d: header_line.count(d) for d in _DELIMITER_CANDIDATES}
    best = max(counts, key=counts.get)
    return best if counts[best] else ","


def _unique_columns(header: Sequence[str]) -> List[str]:
    columns: List[str] = []
    for name in header:
        name = name.strip()
        candidate, n = name, 2
        while candidate in columns:
            candidate = f"{name} ({n})"
            n += 1
        columns.append(candidate)
    return columns


def read_json_list(list_path: str) -> List[str]:
    """Read a JSON array of path strings."""
    try:
        with open(list_path, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise FileListError(_("The list file {0} could not be read: {1}").format(list_path, e))
    if not isinstance(data, list) or not all(isinstance(p, str) for p in data):
        raise FileListError(_("The list file {0} is not a JSON array of paths.").format(list_path))
    return data


def resolve_path(value: str, list_dir: str) -> str:
    """Absolute, normalized form of a listed path; relative paths are taken
    against the list file's folder."""
    value = value.strip()
    if not os.path.isabs(value):
        value = os.path.join(list_dir, value)
    return os.path.normpath(os.path.abspath(value))


def column_previews(table: Table, limit: int = 3) -> Dict[str, List[str]]:
    """The first few non-empty values of each column."""
    previews: Dict[str, List[str]] = {c: [] for c in table.columns}
    for row in table.rows:
        for column, values in previews.items():
            if len(values) < limit and row[column].strip():
                values.append(row[column])
        if all(len(v) >= limit for v in previews.values()):
            break
    return previews


def default_path_column(table: Table, list_dir: str, sample_size: int = 20) -> Optional[str]:
    """The first column in which most sampled non-empty values are existing
    files, otherwise the first column. Columns of moved paths are skipped:
    they belong to the path column they are named after."""
    columns = [c for c in table.columns if not is_moved_path_column(c)] or table.columns
    if not columns:
        return None
    sample = table.rows[:sample_size]
    for column in columns:
        values = [row[column] for row in sample if row[column].strip()]
        existing = sum(1 for v in values if os.path.isfile(resolve_path(v, list_dir)))
        if values and existing * 2 > len(values):
            return column
    return columns[0]


@dataclass(frozen=True)
class FolderSwap:
    """
    Two record columns naming folders: moving a listed file swaps the folder
    in its path named by from_column's value for the one named by to_column's
    value, keeping the folders below it. With from_column a given label and
    to_column a predicted one, data/A/CONVERTED/x.png with A -> B moves to
    data/B/CONVERTED.
    """
    from_column: str
    to_column: str


@dataclass
class FileList:
    """The files of a list to browse, in list order, with their records."""
    list_path: str
    columns: List[str] = field(default_factory=list)
    path_column: Optional[str] = None
    paths: List[str] = field(default_factory=list)
    records: Dict[str, Dict[str, str]] = field(default_factory=dict)
    row_count: int = 0
    empty_count: int = 0
    duplicate_count: int = 0
    unsupported: List[str] = field(default_factory=list)
    missing: List[str] = field(default_factory=list)
    # path_key of a moved file's current path -> the path the list gave it.
    moved_from: Dict[str, str] = field(default_factory=dict)
    # The row filter it was built with (only rows whose filter_column equals
    # filter_value), if any.
    filter_column: Optional[str] = None
    filter_value: Optional[str] = None
    # Set after loading (FileListDraft, reopen_list); not part of the load.
    folder_swap: Optional[FolderSwap] = None

    @property
    def has_records(self) -> bool:
        return bool(self.columns)

    def record_for(self, path: str) -> Optional[Dict[str, str]]:
        return self.records.get(path_key(path))

    def moved_from_path(self, path: str) -> Optional[str]:
        """The listed path of a file that has since been moved to path."""
        return self.moved_from.get(path_key(path))

    def rename_paths(self, moves: Dict[str, str]) -> List[Tuple[str, str]]:
        """
        Follow moved files: moves maps path_key(old path) -> new path. Each
        listed entry found keeps its position and record under the new path.
        Returns the (old, new) pairs applied.
        """
        applied = []
        for i, old in enumerate(self.paths):
            old_key = path_key(old)
            new = moves.get(old_key)
            if new is None:
                continue
            new_key = path_key(new)
            self.paths[i] = new
            if old_key in self.records:
                self.records[new_key] = self.records.pop(old_key)
            original = self.moved_from.pop(old_key, old)
            self._note_moved_path(self.records.get(new_key), original, new)
            if path_key(original) != new_key:
                self.moved_from[new_key] = original
            applied.append((old, new))
        return applied

    def _note_moved_path(self, record: Optional[Dict[str, str]], original: str, new: str) -> None:
        """Set *record*'s moved path, when the list has that column, as
        record_moves_in_list writes it to the list file."""
        if record is None or not self.path_column:
            return
        column = moved_path_column(self.path_column)
        if column in self.columns:
            record[column] = "" if path_key(original) == path_key(new) else os.path.normpath(os.path.abspath(new))

    def list_positions(self) -> Dict[str, int]:
        """path_key -> position in list order."""
        return {path_key(p): i for i, p in enumerate(self.paths)}

    def summary(self) -> str:
        return _("{0} rows: {1} files found, {2} missing, {3} duplicates, "
                 "{4} empty, {5} of an unsupported type").format(
            self.row_count, len(self.paths), len(self.missing), self.duplicate_count,
            self.empty_count, len(self.unsupported))


def build_file_list(list_path: str, allowed_extensions: Iterable[str],
                    path_column: Optional[str] = None, table: Optional[Table] = None,
                    filter_column: Optional[str] = None,
                    filter_value: Optional[str] = None,
                    follow_moved_paths: bool = True) -> FileList:
    """
    Load a list file into the files to browse. For a CSV/TSV list, paths come
    from path_column (default: default_path_column) and each file keeps its
    row; a table already read can be passed to avoid reading it again. With
    filter_column, only rows whose value there equals filter_value are used.
    With follow_moved_paths, a row whose moved-path column (moved_path_column
    of the path column, filled by a pipeline run) is filled lists the file at
    that path, with the path column's value as the path it was moved from: a
    run over the list finds the files it moved. Without it only the path
    column counts, as when browsing the list.
    Rows are skipped, and counted, when the path cell is empty, the path
    repeats an earlier row's file, its type isn't in allowed_extensions, or
    the file doesn't exist.
    """
    list_dir = os.path.dirname(os.path.abspath(list_path))
    allowed = tuple(e.lower() for e in allowed_extensions)
    result = FileList(list_path=list_path)
    moved_column = None

    if is_tabular(list_path):
        table = table if table is not None else read_table(list_path)
        column = path_column or default_path_column(table, list_dir)
        if column not in table.columns:
            raise FileListError(_("The list file has no column {0}.").format(column))
        result.columns = list(table.columns)
        result.path_column = column
        if (follow_moved_paths and not is_moved_path_column(column)
                and moved_path_column(column) in table.columns):
            moved_column = moved_path_column(column)
        if filter_column is not None:
            if filter_column not in table.columns:
                raise FileListError(_("The list file has no column {0}.").format(filter_column))
            result.filter_column = filter_column
            result.filter_value = filter_value
        rows: List[Tuple[str, Optional[Dict[str, str]]]] = [
            (row[column], row) for row in table.rows
            if filter_column is None or row.get(filter_column) == filter_value]
    else:
        rows = [(p, None) for p in read_json_list(list_path)]

    seen = set()
    result.row_count = len(rows)
    for value, row in rows:
        if not value.strip():
            result.empty_count += 1
            continue
        listed = path = resolve_path(value, list_dir)
        moved_value = row.get(moved_column, "") if moved_column and row is not None else ""
        if moved_value.strip():
            path = resolve_path(moved_value, list_dir)
        key = path_key(path)
        if key in seen:
            result.duplicate_count += 1
            continue
        seen.add(key)
        if key != path_key(listed):
            result.moved_from[key] = listed
        if not path.lower().endswith(allowed):
            result.unsupported.append(path)
        elif not os.path.isfile(path):
            result.missing.append(path)
        else:
            result.paths.append(path)
            if row is not None:
                result.records[key] = row
    return result


def _natural_key(text: str) -> tuple:
    return tuple((0, int(part), "") if part.isdigit() else (1, 0, part)
                 for part in re.split(r"(\d+)", text.casefold()) if part)


def _number(value: str) -> Optional[float]:
    try:
        number = float(value)
    except ValueError:
        return None
    return number if math.isfinite(number) else None


def order_by_column(file_list: FileList, column: str, descending: bool = False) -> List[str]:
    """
    The list's paths ordered by a record column. Values compare as numbers
    when every non-empty value in the column is one, otherwise as text in
    natural order (img2 before img10). Files with an empty value come last in
    either direction; ties keep list order.
    """
    valued, empty = [], []
    for path in file_list.paths:
        record = file_list.record_for(path) or {}
        value = record.get(column, "").strip()
        (valued if value else empty).append((path, value))
    numbers = [_number(v) for _p, v in valued]
    if all(n is not None for n in numbers):
        keyed = [(n, p) for n, (p, _v) in zip(numbers, valued)]
    else:
        keyed = [(_natural_key(v), p) for p, v in valued]
    keyed.sort(key=lambda item: item[0], reverse=descending)
    return [p for _k, p in keyed] + [p for p, _v in empty]


@dataclass(frozen=True)
class RecordField:
    """One column of a file's record, for display. file_path is set when the
    value names an existing file (resolved like the list's paths)."""
    column: str
    value: str
    file_path: Optional[str] = None


def record_fields(file_list: FileList, path: str) -> List[RecordField]:
    """The record's columns other than the path column, in list order; empty
    when path has no record."""
    record = file_list.record_for(path)
    if record is None:
        return []
    list_dir = os.path.dirname(os.path.abspath(file_list.list_path))
    fields = []
    for column in file_list.columns:
        if column == file_list.path_column:
            continue
        value = record.get(column, "")
        file_path = None
        if value.strip():
            candidate = resolve_path(value, list_dir)
            if os.path.isfile(candidate):
                file_path = candidate
        fields.append(RecordField(column, value, file_path))
    return fields


def record_tooltip(file_list: FileList, path: str, max_fields: int = 15,
                   max_value_chars: int = 120) -> str:
    """path, then up to max_fields "column: value" lines from its record
    (values shortened to max_value_chars); just path without a record."""
    lines = [path]
    fields = record_fields(file_list, path)
    for field in fields[:max_fields]:
        value = " ".join(field.value.split())
        if len(value) > max_value_chars:
            value = value[:max_value_chars - 1].rstrip() + "\u2026"
        lines.append(f"{field.column}: {value}")
    if len(fields) > max_fields:
        lines.append("\u2026")
    return "\n".join(lines)


@dataclass(frozen=True)
class ListSort:
    """How a list is ordered while browsed: list order (column None) or by a
    record column, either way ascending or descending."""
    column: Optional[str] = None
    descending: bool = False

    def describe(self) -> str:
        if self.column is None:
            return _("list order")
        return _("column {0}").format(self.column)


def order_paths(file_list: FileList, list_sort: ListSort) -> List[str]:
    """The list's paths in list_sort's order."""
    if list_sort.column is None:
        return list(reversed(file_list.paths)) if list_sort.descending else list(file_list.paths)
    return order_by_column(file_list, list_sort.column, list_sort.descending)


@dataclass(frozen=True)
class FolderSwapPlan:
    """Where plan_folder_swap would move a file: target_dir, or refusal (translated)."""
    target_dir: Optional[str] = None
    refusal: Optional[str] = None


def _split_dir(directory: str) -> Tuple[str, List[str]]:
    """(root, folder names below it) of an absolute, normalized directory."""
    parts: List[str] = []
    while True:
        head, tail = os.path.split(directory)
        if not tail:
            return head, list(reversed(parts))
        parts.append(tail)
        directory = head


def _is_folder_name(value: str) -> bool:
    separators = {os.sep, "/"} | ({os.altsep} if os.altsep else set())
    return value not in (".", "..") and not any(s in value for s in separators)


def plan_folder_swap(file_list: FileList, path: str) -> FolderSwapPlan:
    """
    The folder file_list.folder_swap moves path to. Refused when no swap is
    set, path has no record, either value is empty or not a folder name, the
    values are the same, the from value names no folder in the path or more
    than one, or the target folder doesn't exist. Folder names compare as the
    platform compares paths (case-insensitively on Windows).
    """
    swap = file_list.folder_swap
    if swap is None:
        return FolderSwapPlan(refusal=_("No folder columns are set for this list."))
    record = file_list.record_for(path)
    if record is None:
        return FolderSwapPlan(refusal=_("{0} has no row in the file list.").format(path))
    values = []
    for column in (swap.from_column, swap.to_column):
        value = record.get(column, "").strip()
        if not value:
            return FolderSwapPlan(refusal=_("The row has no value in column {0}.").format(column))
        if not _is_folder_name(value):
            return FolderSwapPlan(refusal=_("{0} in column {1} is not a folder name.").format(
                value, column))
        values.append(value)
    from_value, to_value = values
    if os.path.normcase(from_value) == os.path.normcase(to_value):
        return FolderSwapPlan(refusal=_("Columns {0} and {1} both name the folder {2}.").format(
            swap.from_column, swap.to_column, from_value))
    root, folders = _split_dir(os.path.dirname(os.path.normpath(os.path.abspath(path))))
    matches = [i for i, folder in enumerate(folders)
               if os.path.normcase(folder) == os.path.normcase(from_value)]
    if not matches:
        return FolderSwapPlan(refusal=_("No folder named {0} in the path of {1}.").format(
            from_value, path))
    if len(matches) > 1:
        return FolderSwapPlan(refusal=_("More than one folder named {0} in the path of {1}.").format(
            from_value, path))
    folders[matches[0]] = to_value
    target_dir = os.path.join(root, *folders)
    if not os.path.isdir(target_dir):
        return FolderSwapPlan(refusal=_("The folder {0} does not exist.").format(target_dir))
    return FolderSwapPlan(target_dir=target_dir)


CURRENT_PATH_COLUMN = "current_path"


def export_file_list(file_list: FileList, paths: Sequence[str], out_path: str) -> int:
    """
    Write paths (the files browsed now, in browsing order) to a CSV: a
    current_path column, then the list's own columns from each file's record
    (empty for a file without one). A list column already named current_path
    keeps its name; the added column gets a numeric suffix. Returns the row count.
    """
    current = CURRENT_PATH_COLUMN
    n = 2
    while current in file_list.columns:
        current = f"{CURRENT_PATH_COLUMN} ({n})"
        n += 1
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([current] + list(file_list.columns))
        for path in paths:
            record = file_list.record_for(path) or {}
            writer.writerow([path] + [record.get(c, "") for c in file_list.columns])
    return len(paths)


def _final_paths(moves: Iterable[Tuple[str, str]]) -> Dict[str, str]:
    """path_key of each moved file's path before the moves -> its last path,
    following a file moved more than once."""
    forward = {path_key(old): new for old, new in moves}
    final = {}
    for start in forward:
        key, seen, path = start, set(), None
        while key in forward and key not in seen:
            seen.add(key)
            path = forward[key]
            key = path_key(path)
        final[start] = path
    return final


def record_moves_in_list(list_path: str, path_column: str,
                         moves: Iterable[Tuple[str, str]]) -> int:
    """
    Write the new paths of moved listed files into the list file's column
    moved_path_column(path_column), adding it as the last column when it is
    missing. *moves* are (old path, new path) pairs in the order they
    happened. The path column is not changed; a file moved back to the path
    it gives gets an empty cell. The header, the other cells, the delimiter,
    a UTF-8 BOM and the line ending are kept; quoting may change. Returns
    the number of rows changed; the file is only rewritten when that is not
    zero. Raises FileListError or OSError (e.g. the file is locked).
    """
    if not is_tabular(list_path) or not path_column or is_moved_path_column(path_column):
        return 0
    final = _final_paths(moves)
    if not final:
        return 0
    with open(list_path, "rb") as f:
        raw = f.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise FileListError(_("The list file {0} is not UTF-8 text.").format(list_path))
    first_line = text.split("\n", 1)[0]
    newline = "\r\n" if first_line.endswith("\r") else "\n"
    delimiter = _delimiter_for(list_path, first_line)
    try:
        rows = list(csv.reader(io.StringIO(text, newline=""), delimiter=delimiter))
    except csv.Error as e:
        raise FileListError(_("The list file {0} could not be read: {1}").format(list_path, e))
    if not rows:
        raise FileListError(_("The list file {0} is empty.").format(list_path))

    header = rows[0]
    columns = _unique_columns(header)
    if path_column not in columns:
        raise FileListError(_("The list file has no column {0}.").format(path_column))
    source_index = columns.index(path_column)
    moved_name = moved_path_column(path_column)
    added = moved_name not in columns
    moved_index = len(header) if added else columns.index(moved_name)
    list_dir = os.path.dirname(os.path.abspath(list_path))

    changed = 0
    for row in rows[1:]:
        if not any(v.strip() for v in row):
            continue
        if added:
            # Cells past the header stay after the new column.
            row[:] = row[:moved_index] + [""] * (moved_index - len(row)) + [""] + row[moved_index:]
        elif len(row) <= moved_index:
            row.extend([""] * (moved_index + 1 - len(row)))
        source = row[source_index] if source_index < len(row) else ""
        if not source.strip():
            continue
        listed = resolve_path(source, list_dir)
        current = resolve_path(row[moved_index], list_dir) if row[moved_index].strip() else listed
        new = final.get(path_key(current))
        if new is None:
            continue
        value = "" if path_key(new) == path_key(listed) else os.path.normpath(os.path.abspath(new))
        if row[moved_index] != value:
            row[moved_index] = value
            changed += 1
    if not changed:
        return 0
    if added:
        header.append(moved_name)

    temp_path = list_path + ".weidr-tmp"
    try:
        with open(temp_path, "w", encoding="utf-8-sig" if raw.startswith(codecs.BOM_UTF8) else "utf-8",
                  newline="") as f:
            csv.writer(f, delimiter=delimiter, lineterminator=newline).writerows(rows)
        os.replace(temp_path, list_path)
    except BaseException:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise
    return changed


def distinct_values(table: Table, column: str) -> List[Tuple[str, int]]:
    """A column's distinct values with their row counts, most rows first."""
    counts: Dict[str, int] = {}
    for row in table.rows:
        counts[row[column]] = counts.get(row[column], 0) + 1
    return sorted(counts.items(), key=lambda item: (-item[1], _natural_key(item[0])))
