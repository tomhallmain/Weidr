"""The file list a batch pipeline run goes over: a snapshot taken when the run
starts, so editing the list file or the list a window shows does not change
the run, and the rules for resuming a stopped run over a list.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from Weidr.compare.pipeline_run_history import SOURCE_FILE_LIST, RunSource
from Weidr.files.file_list_source import path_key
from Weidr.utils.path_utils import canonical_path
from Weidr.utils.translations import _


@dataclass(frozen=True)
class FileListSnapshot:
    """The files of a list, in run order, with how the list was read.

    *origins* holds, per entry of *paths*, the path the list file gives it:
    a file found at a new place (through the moved-path column a run fills,
    or a rename followed while browsing) keeps its listed path there. The
    fingerprint and a run's record of processed files use the origins, so a
    run can be resumed on a list whose files the run moved.
    *missing_at_start* counts listed files that did not exist when the list
    was loaded. *records* maps path_key of an entry of *paths* to its row,
    *columns* are the list's columns (none for a JSON list).
    """

    list_path: str
    paths: Tuple[str, ...]
    origins: Tuple[str, ...] = ()
    path_column: Optional[str] = None
    filter_column: Optional[str] = None
    filter_value: Optional[str] = None
    missing_at_start: int = 0
    records: Dict[str, Dict[str, str]] = field(default_factory=dict, compare=False, hash=False, repr=False)
    columns: Tuple[str, ...] = ()

    def record_for(self, path: str) -> Optional[Dict[str, str]]:
        return self.records.get(path_key(path))

    def __post_init__(self) -> None:
        if len(self.origins) != len(self.paths):
            object.__setattr__(self, "origins", tuple(self.paths))

    @classmethod
    def of(cls, file_list, paths: Optional[Sequence[str]] = None) -> "FileListSnapshot":
        """Snapshot of *file_list* (Weidr.files.file_list_source.FileList). *paths*
        is the order to run in, e.g. the list as a window sorts it; default
        the list's own order."""
        paths = tuple(file_list.paths if paths is None else paths)
        records = {}
        for path in paths:
            record = file_list.record_for(path)
            if record is not None:
                records[path_key(path)] = record
        return cls(
            list_path=file_list.list_path,
            paths=paths,
            origins=tuple(file_list.moved_from_path(p) or p for p in paths),
            path_column=file_list.path_column,
            filter_column=file_list.filter_column,
            filter_value=file_list.filter_value,
            missing_at_start=len(file_list.missing),
            records=records,
            columns=tuple(file_list.columns or ()),
        )

    def fingerprint(self) -> str:
        return fingerprint_of(self.origins)

    def parent_directories(self) -> List[str]:
        """The folders of the listed files, in first-seen order."""
        seen: Dict[str, str] = {}
        for path in self.paths:
            directory = os.path.dirname(os.path.abspath(path))
            seen.setdefault(path_key(directory), directory)
        return list(seen.values())

    def run_source(self) -> RunSource:
        return RunSource(
            kind=SOURCE_FILE_LIST,
            list_path=self.list_path,
            path_column=self.path_column,
            filter_column=self.filter_column,
            filter_value=self.filter_value,
            file_count=len(self.paths),
            fingerprint=self.fingerprint(),
        )


def fingerprint_of(paths: Iterable[str]) -> str:
    """Hash of the set of *paths*; order and spelling of a path do not count."""
    digest = hashlib.sha256()
    for key in sorted({canonical_path(p) for p in paths}):
        digest.update(key.encode("utf-8", "surrogatepass"))
        digest.update(b"\0")
    return digest.hexdigest()


def resume_problem(recorded: RunSource, snapshot: FileListSnapshot,
                   processed: Iterable[str]) -> Optional[str]:
    """Why a run over *recorded* cannot be resumed with *snapshot*, or None
    when it can: the same list read the same way, holding the same files,
    or fewer only by files the run processed (it may have moved them).
    *processed* are the files the run's checkpoint records as done.

    The run keeps a fingerprint of its files, not the files: when the
    current files plus the processed ones give that fingerprint, only
    processed files are gone. Otherwise the counts are all there is to show.
    """
    if not recorded.same_list(snapshot.run_source()):
        return _("The run went over another list, or the list was read with another path column or filter.")
    if recorded.fingerprint is None or recorded.fingerprint == snapshot.fingerprint():
        return None
    if fingerprint_of([*snapshot.origins, *processed]) == recorded.fingerprint:
        return None
    return _("The list changed since the run: it held {0} file(s) then and holds {1} now, "
             "and the difference is not only files the run already processed.").format(
        recorded.file_count, len(snapshot.paths))


def read_list_snapshot(list_path: str, *, path_column: Optional[str] = None,
                       filter_column: Optional[str] = None,
                       filter_value: Optional[str] = None) -> FileListSnapshot:
    """Snapshot of the list file *list_path*, read with the configured file
    types. Raises Weidr.files.file_list_source.FileListError or OSError."""
    from Weidr.files.file_list_source import build_file_list
    from Weidr.utils.config import config

    return FileListSnapshot.of(build_file_list(
        list_path, config.file_types, path_column=path_column,
        filter_column=filter_column, filter_value=filter_value))


def profile_list_snapshots(sources: Sequence) -> Tuple[List[FileListSnapshot], List[Tuple[str, str]]]:
    """Snapshots of the file lists of a profile run, in order, and
    (list path, reason) for each that could not be read. *sources* are list
    paths (a profile's ``file_lists``, read with the default path column and
    no filter) or RunSources (a resumed run's lists, read as recorded)."""
    from Weidr.files.file_list_source import FileListError

    snapshots: List[FileListSnapshot] = []
    unreadable: List[Tuple[str, str]] = []
    for source in sources:
        if isinstance(source, RunSource):
            list_path = source.list_path or ""
            kwargs = dict(path_column=source.path_column, filter_column=source.filter_column,
                          filter_value=source.filter_value)
        else:
            list_path, kwargs = str(source), {}
        try:
            snapshots.append(read_list_snapshot(list_path, **kwargs))
        except (FileListError, OSError) as e:
            unreadable.append((list_path, str(e)))
    return snapshots, unreadable
