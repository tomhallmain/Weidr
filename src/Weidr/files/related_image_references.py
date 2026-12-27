"""
The related-image references stored in images' metadata: which directories they
name, and changing them after the file they refer to was renamed or moved.

The lookup (ImageDataExtractor.get_related_image_path) reads PNG text entries:
the LoadImage input of a ComfyUI graph, or a "related_image" entry. Only those
text chunks are rewritten here; every other byte of the file is copied.
"""

from __future__ import annotations

import errno
import json
import os
import posixpath
import re
import shutil
import struct
import tempfile
import zlib
from dataclasses import dataclass, field
from enum import Enum
from functools import partial
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from Weidr.files.file_metadata_cache import file_metadata_cache
from Weidr.files.related_image import DEFAULT_NODE_ID, directories_agree, forget_cached_relations
from Weidr.files.sortable_file import SortableFile
from Weidr.image.image_data_extractor import ImageDataExtractor
from Weidr.utils.config import config
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename, canonical_path, is_rooted_path
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils

logger = get_logger("related_image_references")

_PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
_TEXT_CHUNKS = (b"tEXt", b"zTXt", b"iTXt")
# ComfyUI stores its graph twice: "prompt" as executed, "workflow" as edited.
_GRAPH_KEYS = (ImageDataExtractor.COMFYUI_PROMPT_KEY, "workflow")
_MAX_TEXT_BYTES = 64 * 1024 * 1024
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')
_PROBE = "\u0001weidr-reference-probe\u0001"

# The new value for a stored reference, None to leave it as it is.
ReferenceRule = Callable[[Any], Optional[str]]


@dataclass
class ReferenceUpdate:
    changed: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    cancelled: bool = False


def reference_candidates(renamed_path: str) -> List[str]:
    """The images beside *renamed_path*, without subdirectories and without
    the file itself. Whether one is a PNG is decided by its content."""
    own_key = canonical_path(renamed_path)
    return [
        p for p in images_directly_in(os.path.dirname(renamed_path) or ".")
        if canonical_path(p) != own_key
    ]


def images_directly_in(directory: str) -> List[str]:
    """The images in *directory*, without subdirectories, sorted by path."""
    extensions = tuple(ext.lower() for ext in config.image_types)
    with os.scandir(directory) as entries:
        return sorted(e.path for e in entries if e.is_file() and e.name.lower().endswith(extensions))


def update_references(
    rename: PathRename,
    candidates: Iterable[str],
    changed_files: Optional[List[str]] = None,
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> ReferenceUpdate:
    """Point references to *rename*'s old name at the new one in *candidates*;
    see rewrite_references."""
    rule = partial(renamed_reference, rename=rename)
    return rewrite_references(
        lambda _path: rule, candidates,
        changed_files, progress, is_cancelled)


def rewrite_references(
    rule_for: Callable[[str], ReferenceRule],
    candidates: Iterable[str],
    changed_files: Optional[List[str]] = None,
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> ReferenceUpdate:
    """
    Apply rule_for(path) to the references in each of *candidates*.

    Each changed file is also appended to *changed_files* right away, so an
    interrupted run leaves a complete record. A file that can't be changed is
    reported and doesn't stop the others.
    """
    result = ReferenceUpdate()
    for done, path in enumerate(candidates):
        if is_cancelled():
            result.cancelled = True
            break
        try:
            changed = _update_file(path, rule_for(path))
        except Exception as e:
            logger.error(_("Could not change the related image reference in {0}: {1}").format(path, e))
            result.failed.append(path)
        else:
            if changed:
                result.changed.append(path)
                if changed_files is not None:
                    changed_files.append(path)
                file_metadata_cache.forget(path)
        if progress is not None:
            progress(done + 1)
    for directory in {os.path.dirname(path) for path in result.changed}:
        forget_cached_relations(directory)
    return result


def split_reference(value: str) -> Tuple[str, str]:
    """(directory with its separator, file name) of a stored reference, which
    can use the separators of another system."""
    split = max(value.rfind("/"), value.rfind("\\")) + 1
    return value[:split], value[split:]


def renamed_reference(value: Any, rename: PathRename) -> Optional[str]:
    """
    *value* with the new file name, or None when it doesn't refer to the
    renamed file. A bare file name refers to it, since the image holding the
    reference is in the same directory. With a directory, that has to be the
    file's own, or have the same trailing components with no file at that path
    (a drive letter or parent directory that changed).
    """
    if not isinstance(value, str):
        return None
    directory, name = split_reference(value)
    if os.path.normcase(name) != os.path.normcase(os.path.basename(rename.old_path)):
        return None
    if directory and os.path.normpath(directory) != "." and not (
            os.path.isabs(value) and rename.matches(value)):
        own_directory = os.path.dirname(os.path.abspath(rename.old_path))
        if os.path.isfile(value) or not directories_agree(own_directory, directory):
            return None
    return directory + os.path.basename(rename.new_path)


# ----------------------------------------------------------------------
# Directories named in references
# ----------------------------------------------------------------------
def directory_key(directory: str) -> str:
    """*directory* for comparison: either separator, any letter case."""
    return posixpath.normpath(directory.replace("\\", "/")).lower()


def reference_directory(value: Optional[str]) -> Optional[str]:
    """The directory a stored reference names, as written. None for a bare
    file name and for a relative path, which doesn't say where it starts."""
    if not value or not (is_rooted_path(value) or re.match(r"[A-Za-z]:[\\/]", value)):
        return None
    directory, _name = split_reference(value)
    return (directory.rstrip("/\\") or directory) or None


def stored_reference(path: str) -> Optional[str]:
    """The related image *path* names in its metadata, as written there."""
    file = SortableFile(path)
    if file.related_image_path is None:
        file.set_related_image_path()
    return file.related_image_path or None


@dataclass
class ReferenceSearch:
    matches: List[str] = field(default_factory=list)
    scanned: int = 0
    without_directory: int = 0
    cancelled: bool = False


def files_referring_into(
    directory: str,
    paths: Iterable[str],
    include_subdirectories: bool = False,
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> ReferenceSearch:
    """Those of *paths* whose reference names a file in *directory*, which
    need not exist."""
    wanted = directory_key(directory)
    below = wanted.rstrip("/") + "/"

    def _refers_into(_value: str, named: str) -> bool:
        key = directory_key(named)
        return key == wanted or (include_subdirectories and key.startswith(below))
    return _search_references(_refers_into, paths, progress, is_cancelled)


def files_with_dead_reference(
    paths: Iterable[str],
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> ReferenceSearch:
    """Those of *paths* whose reference is a full path with no file at it."""
    return _search_references(
        lambda value, _named: not os.path.isfile(value), paths, progress, is_cancelled)


def _search_references(
    matches: Callable[[str, str], bool],
    paths: Iterable[str],
    progress: Optional[Callable[[int], None]],
    is_cancelled: Callable[[], bool],
) -> ReferenceSearch:
    """Those of *paths* for whose reference and its directory *matches* holds."""
    result = ReferenceSearch()
    for path in paths:
        if is_cancelled():
            result.cancelled = True
            break
        value = stored_reference(path)
        named = reference_directory(value)
        result.scanned += 1
        if named is None:
            result.without_directory += 1
        elif matches(value, named):
            result.matches.append(path)
        if progress is not None:
            progress(result.scanned)
    return result


# ----------------------------------------------------------------------
# Changing chosen references
# ----------------------------------------------------------------------
@dataclass(frozen=True)
class ReferenceChange:
    old: str
    new: str


def _names_other_file(path: str, value: str) -> bool:
    """Whether *value*, stored in *path*, leads to a file other than *path*."""
    target = os.path.join(os.path.dirname(path), value)
    return os.path.isfile(target) and canonical_path(target) != canonical_path(path)


def _same_reference(a: str, b: str) -> bool:
    """A graph can hold the same path twice with different separators."""
    return os.path.normcase(a.replace("\\", "/")) == os.path.normcase(b.replace("\\", "/"))


def change_references(
    changes: Dict[str, ReferenceChange],
    keep_valid: bool = False,
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> ReferenceUpdate:
    """
    Make *changes* (image -> its change) and log each with both values.

    Files can have moved since the changes were collected, so each new value
    has to lead to a file as it is written. With *keep_valid*, a reference
    whose old value leads to a file stays.
    """
    def _rule_for(path: str) -> ReferenceRule:
        change = changes[path]

        def _rule(value: Any) -> Optional[str]:
            if not isinstance(value, str) or not _same_reference(value, change.old):
                return None
            if keep_valid and _names_other_file(path, value):
                return None
            return change.new if _names_other_file(path, change.new) else None
        return _rule

    result = rewrite_references(_rule_for, changes, progress=progress, is_cancelled=is_cancelled)
    for path in result.changed:
        logger.info(_("Related image reference in {0} changed: {1} -> {2}").format(
            path, changes[path].old, changes[path].new))
    return result


# ----------------------------------------------------------------------
# Search and replace in references
# ----------------------------------------------------------------------
class ReplacementNote(Enum):
    """What makes a replacement worth a look before it is made."""
    PARTIAL_NAME = "partial_name"
    SEVERAL = "several"
    STILL_VALID = "still_valid"

    def get_text(self) -> str:
        return {
            ReplacementNote.PARTIAL_NAME: _("matches only part of a directory or file name"),
            ReplacementNote.SEVERAL: _("matches more than once"),
            ReplacementNote.STILL_VALID: _("the file is still at the old path"),
        }[self]


@dataclass
class ReplacementSurvey:
    find: str
    replace: str
    changes: Dict[str, ReferenceChange] = field(default_factory=dict)
    # Those of the changes to look at, with the reasons.
    notes: Dict[str, List[ReplacementNote]] = field(default_factory=dict)
    # Not changed, since no other file is at the new path.
    target_missing: Dict[str, ReferenceChange] = field(default_factory=dict)
    not_matching: int = 0
    without_reference: int = 0
    not_png: int = 0
    cancelled: bool = False


def replace_in_reference(value: str, find: str, replace: str) -> Tuple[Optional[str], List[ReplacementNote]]:
    """*value* with every occurrence of *find* replaced, None if nothing
    changes, and what is unusual about the matches. Either separator matches
    the other, and letter case is ignored."""
    pattern = "".join(r"[\\/]" if c in "\\/" else re.escape(c) for c in find)
    matches = list(re.finditer(pattern, value, re.IGNORECASE)) if find else []
    if not matches:
        return None, []
    new_value = re.sub(pattern, lambda _match: replace, value, flags=re.IGNORECASE)
    if new_value == value:
        return None, []

    def _is_whole(start: int, end: int) -> bool:
        return ((start == 0 or value[start] in "\\/" or value[start - 1] in "\\/")
                and (end == len(value) or value[end - 1] in "\\/" or value[end] in "\\/"))
    notes = []
    if not all(_is_whole(*match.span()) for match in matches):
        notes.append(ReplacementNote.PARTIAL_NAME)
    if len(matches) > 1:
        notes.append(ReplacementNote.SEVERAL)
    return os.path.normpath(new_value), notes


def read_references(
    paths: Iterable[str],
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> Optional[Dict[str, Optional[str]]]:
    """Each of *paths* with its stored reference; None when cancelled."""
    references: Dict[str, Optional[str]] = {}
    for path in paths:
        if is_cancelled():
            return None
        references[path] = stored_reference(path)
        if progress is not None:
            progress(len(references))
    return references


def common_reference_directory(values: Iterable[Optional[str]]) -> str:
    """The deepest directory that contains the directories *values* name, as
    the first of them is written; empty if there is none."""
    directories = [d for d in map(reference_directory, values) if d]
    if not directories:
        return ""
    split = [re.split(r"[\\/]", d.lower()) for d in directories]
    common = os.path.commonprefix(split)
    return directories[0][:len("/".join(common))]


def survey_replacement(
    references: Dict[str, Optional[str]],
    find: str,
    replace: str,
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> ReplacementSurvey:
    """What replacing *find* by *replace* would do to *references*, an image's
    path with its stored reference each."""
    survey = ReplacementSurvey(find, replace)
    for done, (path, value) in enumerate(references.items(), 1):
        if is_cancelled():
            survey.cancelled = True
            break
        new_value, notes = replace_in_reference(value, find, replace) if value else (None, [])
        if not value:
            survey.without_reference += 1
        elif new_value is None:
            survey.not_matching += 1
        elif not _is_png(path):
            survey.not_png += 1
        else:
            change = ReferenceChange(value, new_value)
            if not _names_other_file(path, new_value):
                survey.target_missing[path] = change
            else:
                survey.changes[path] = change
                if _names_other_file(path, value):
                    notes.append(ReplacementNote.STILL_VALID)
                if notes:
                    survey.notes[path] = notes
        if progress is not None:
            progress(done)
    return survey


# ----------------------------------------------------------------------
# References whose files moved into one directory
# ----------------------------------------------------------------------
@dataclass
class MovedReferences:
    """References into one former directory that can point to the directory
    their files are in now."""
    old_directory: str
    # Image holding the reference -> the stored value.
    references: Dict[str, str] = field(default_factory=dict)


@dataclass
class MovedReferenceSurvey:
    directory: str
    # Largest first.
    groups: List[MovedReferences] = field(default_factory=list)
    original_not_here: int = 0
    still_valid: int = 0
    without_directory: int = 0
    not_png: int = 0
    cancelled: bool = False

    def largest(self) -> List[MovedReferences]:
        """The largest group; several when they are of the same size."""
        return [g for g in self.groups if len(g.references) == len(self.groups[0].references)]


def moved_reference(value: Any, old_directory: str, new_directory: str) -> Optional[str]:
    """*value* pointing into *new_directory*, None if it doesn't name a file in
    *old_directory* that is now in *new_directory* and no longer where it was."""
    if not isinstance(value, str):
        return None
    named = reference_directory(value)
    if named is None or directory_key(named) != directory_key(old_directory):
        return None
    if directory_key(old_directory) == directory_key(new_directory):
        return None
    moved = os.path.join(new_directory, split_reference(value)[1])
    return moved if os.path.isfile(moved) and not os.path.isfile(value) else None


def survey_moved_references(
    directory: str,
    paths: List[str],
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> MovedReferenceSurvey:
    """Group the references of *paths*, images directly in *directory*, by the
    directory they name, counting why the others can't be moved."""
    directory = os.path.abspath(directory)
    survey = MovedReferenceSurvey(directory)
    own_key = directory_key(directory)
    groups: Dict[str, MovedReferences] = {}
    for done, path in enumerate(paths, 1):
        if is_cancelled():
            survey.cancelled = True
            break
        value = stored_reference(path)
        named = reference_directory(value)
        if named is None:
            survey.without_directory += value is not None
        elif directory_key(named) != own_key:
            if not _is_png(path):
                survey.not_png += 1
            elif moved_reference(value, named, directory) is not None:
                if canonical_path(os.path.join(directory, split_reference(value)[1])) == canonical_path(path):
                    survey.original_not_here += 1  # only the image itself has that name
                else:
                    group = groups.setdefault(directory_key(named), MovedReferences(named))
                    group.references[path] = value
            elif os.path.isfile(value):
                survey.still_valid += 1
            else:
                survey.original_not_here += 1
        if progress is not None:
            progress(done)
    survey.groups = sorted(groups.values(), key=lambda g: (-len(g.references), directory_key(g.old_directory)))
    return survey


def move_references(
    group: MovedReferences,
    directory: str,
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> ReferenceUpdate:
    """Point *group*'s references into *directory*."""
    changes = {
        path: ReferenceChange(value, os.path.join(directory, split_reference(value)[1]))
        for path, value in group.references.items()
    }
    return change_references(changes, keep_valid=True, progress=progress, is_cancelled=is_cancelled)


# ----------------------------------------------------------------------
# ComfyUI graphs
# ----------------------------------------------------------------------
def _load_image_values(graph: Any) -> Iterator[Any]:
    """The image value of every LoadImage node, in either graph form."""
    if not isinstance(graph, dict):
        return
    for node in graph.values():
        if isinstance(node, dict) and node.get("class_type") == DEFAULT_NODE_ID:
            inputs = node.get("inputs")
            if isinstance(inputs, dict):
                yield inputs.get("image")
    nodes = graph.get("nodes")
    for node in nodes if isinstance(nodes, list) else ():
        if isinstance(node, dict) and node.get("type") == DEFAULT_NODE_ID:
            values = node.get("widgets_values")
            if isinstance(values, dict):
                yield values.get("image")
            elif isinstance(values, list) and values:
                yield values[0]
    definitions = graph.get("definitions")
    subgraphs = definitions.get("subgraphs") if isinstance(definitions, dict) else None
    for subgraph in subgraphs if isinstance(subgraphs, list) else ():
        yield from _load_image_values(subgraph)


def _updated_graph(text: str, rule: ReferenceRule) -> Optional[str]:
    """
    The graph JSON with *rule* applied to its LoadImage references, None if
    none changes.

    Only those string literals are replaced, so numbers and formatting stay as
    written. The same text can also stand elsewhere, e.g. in a prompt: a
    literal is a reference if a probe put in its place shows up as one.
    """
    try:
        graph = json.loads(text)
        if not any(rule(v) is not None for v in _load_image_values(graph)):
            return None
        parts, position = [], 0
        for match in _JSON_STRING.finditer(text):
            new_value = rule(json.loads(match.group(), strict=False))
            if new_value is None:
                continue
            probed = text[:match.start()] + json.dumps(_PROBE) + text[match.end():]
            if _PROBE not in _load_image_values(json.loads(probed)):
                continue
            parts += [text[position:match.start()], json.dumps(new_value)]
            position = match.end()
    except (ValueError, RecursionError):
        return None
    return "".join(parts) + text[position:] if parts else None


# ----------------------------------------------------------------------
# PNG text chunks
# ----------------------------------------------------------------------
def _inflate(data: bytes) -> bytes:
    inflater = zlib.decompressobj()
    text = inflater.decompress(data, _MAX_TEXT_BYTES)
    if inflater.unconsumed_tail:
        raise ValueError("text chunk too large")
    return text


def _updated_text_chunk(kind: bytes, data: bytes, rule: ReferenceRule) -> Optional[bytes]:
    """The complete chunk replacing this one, None if it stays as it is."""
    keyword, _separator, rest = data.partition(b"\0")
    key = keyword.decode("latin-1")
    if key != ImageDataExtractor.RELATED_IMAGE_KEY and key not in _GRAPH_KEYS:
        return None
    language = translated_key = b""
    compressed = kind == b"zTXt"
    try:
        if kind == b"tEXt":
            text = rest.decode("latin-1")
        elif kind == b"zTXt":
            text = _inflate(rest[1:]).decode("latin-1")
        else:
            compressed = rest[0] == 1
            language, _separator, tail = rest[2:].partition(b"\0")
            translated_key, _separator, value = tail.partition(b"\0")
            text = (_inflate(value) if compressed else value).decode("utf-8")
    except (ValueError, IndexError, zlib.error):
        return None

    new_text = _updated_graph(text, rule) if key in _GRAPH_KEYS else rule(text)
    if new_text is None or new_text == text:
        return None
    if kind != b"iTXt":
        try:
            encoded = new_text.encode("latin-1")
        except UnicodeEncodeError:
            kind = b"iTXt"  # the only text chunk that holds other characters
    if kind == b"iTXt":
        encoded = new_text.encode("utf-8")
    if compressed:
        encoded = zlib.compress(encoded)
    if kind == b"tEXt":
        body = keyword + b"\0" + encoded
    elif kind == b"zTXt":
        body = keyword + b"\0\0" + encoded
    else:
        body = (keyword + b"\0" + bytes([compressed, 0]) + language + b"\0"
                + translated_key + b"\0" + encoded)
    return struct.pack(">I", len(body)) + kind + body + struct.pack(">I", zlib.crc32(kind + body))


def _is_png(path: str) -> bool:
    try:
        with open(path, "rb") as f:
            return f.read(len(_PNG_SIGNATURE)) == _PNG_SIGNATURE
    except OSError:
        return False


def _find_edits(path: str, rule: ReferenceRule) -> List[Tuple[int, int, bytes]]:
    """(start, end, new chunk) for each chunk to replace, in file order."""
    edits = []
    with open(path, "rb") as f:
        if f.read(len(_PNG_SIGNATURE)) != _PNG_SIGNATURE:
            return []
        size = os.fstat(f.fileno()).st_size
        while True:
            start = f.tell()
            header = f.read(8)
            if len(header) < 8:
                break
            length, kind = struct.unpack(">I4s", header)
            end = start + 12 + length
            if end > size:
                break
            if kind in _TEXT_CHUNKS:
                chunk = _updated_text_chunk(kind, f.read(length), rule)
                if chunk is not None:
                    edits.append((start, end, chunk))
            f.seek(end)
    return edits


def _update_file(path: str, rule: ReferenceRule) -> bool:
    """Whether *path* held a reference and was changed."""
    path = os.path.realpath(path) if os.path.islink(path) else path
    with Utils.file_operation_lock:
        edits = _find_edits(path, rule)
        if not edits:
            return False
        if not os.access(path, os.W_OK):
            # Replacing a file needs write access to its directory only, on Linux.
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), path)
        _write_edits(path, edits)
    return True


def _write_edits(path: str, edits: List[Tuple[int, int, bytes]]) -> None:
    before = os.stat(path)
    handle, temp_path = tempfile.mkstemp(
        prefix=".weidr_", suffix=".tmp", dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(handle, "wb") as out, open(path, "rb") as source:
            for start, end, chunk in edits:
                out.write(source.read(start - source.tell()))
                out.write(chunk)
                source.seek(end)
            shutil.copyfileobj(source, out)
            out.flush()
            os.fsync(out.fileno())
        shutil.copymode(path, temp_path)
        os.utime(temp_path, ns=(before.st_atime_ns, before.st_mtime_ns))
        os.replace(temp_path, path)
    except BaseException:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise
