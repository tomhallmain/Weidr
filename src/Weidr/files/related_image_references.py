"""
Changing the related-image reference in images' metadata after the file they
refer to was renamed.

The lookup (ImageDataExtractor.get_related_image_path) reads PNG text entries:
the LoadImage input of a ComfyUI graph, or a "related_image" entry. Only those
text chunks are rewritten here; every other byte of the file is copied.
"""

from __future__ import annotations

import errno
import json
import os
import re
import shutil
import struct
import tempfile
import zlib
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Iterator, List, Optional, Tuple

from Weidr.files.file_metadata_cache import file_metadata_cache
from Weidr.files.related_image import DEFAULT_NODE_ID, directories_agree, forget_cached_relations
from Weidr.image.image_data_extractor import ImageDataExtractor
from Weidr.utils.config import config
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename, canonical_path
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


@dataclass
class ReferenceUpdate:
    changed: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)
    cancelled: bool = False


def reference_candidates(renamed_path: str) -> List[str]:
    """The images beside *renamed_path*, without subdirectories and without
    the file itself. Whether one is a PNG is decided by its content."""
    directory = os.path.dirname(renamed_path) or "."
    extensions = tuple(ext.lower() for ext in config.image_types)
    own_key = canonical_path(renamed_path)
    with os.scandir(directory) as entries:
        paths = [e.path for e in entries if e.is_file() and e.name.lower().endswith(extensions)]
    return sorted(p for p in paths if canonical_path(p) != own_key)


def update_references(
    rename: PathRename,
    candidates: Iterable[str],
    changed_files: Optional[List[str]] = None,
    progress: Optional[Callable[[int], None]] = None,
    is_cancelled: Callable[[], bool] = lambda: False,
) -> ReferenceUpdate:
    """
    Point references to *rename*'s old name at the new one in *candidates*.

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
            changed = _update_file(path, rename)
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
    if result.changed:
        forget_cached_relations(os.path.dirname(rename.new_path))
    return result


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
    split = max(value.rfind("/"), value.rfind("\\")) + 1
    directory, name = value[:split], value[split:]
    if os.path.normcase(name) != os.path.normcase(os.path.basename(rename.old_path)):
        return None
    if directory and os.path.normpath(directory) != "." and not (
            os.path.isabs(value) and rename.matches(value)):
        own_directory = os.path.dirname(os.path.abspath(rename.old_path))
        if os.path.isfile(value) or not directories_agree(own_directory, directory):
            return None
    return directory + os.path.basename(rename.new_path)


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


def _updated_graph(text: str, rename: PathRename) -> Optional[str]:
    """
    The graph JSON with its LoadImage references renamed, None without one.

    Only those string literals are replaced, so numbers and formatting stay as
    written. The same text can also stand elsewhere, e.g. in a prompt: a
    literal is a reference if a probe put in its place shows up as one.
    """
    try:
        graph = json.loads(text)
        if not any(renamed_reference(v, rename) is not None for v in _load_image_values(graph)):
            return None
        parts, position = [], 0
        for match in _JSON_STRING.finditer(text):
            new_value = renamed_reference(json.loads(match.group(), strict=False), rename)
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


def _updated_text_chunk(kind: bytes, data: bytes, rename: PathRename) -> Optional[bytes]:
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

    new_text = _updated_graph(text, rename) if key in _GRAPH_KEYS else renamed_reference(text, rename)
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


def _find_edits(path: str, rename: PathRename) -> List[Tuple[int, int, bytes]]:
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
                chunk = _updated_text_chunk(kind, f.read(length), rename)
                if chunk is not None:
                    edits.append((start, end, chunk))
            f.seek(end)
    return edits


def _update_file(path: str, rename: PathRename) -> bool:
    """Whether *path* held a reference and was changed."""
    path = os.path.realpath(path) if os.path.islink(path) else path
    with Utils.file_operation_lock:
        edits = _find_edits(path, rename)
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
