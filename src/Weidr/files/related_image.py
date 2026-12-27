import bisect
import glob
import os
import re
import time
from datetime import date
from enum import Enum
from pathlib import Path
from typing import Callable, Iterable, Iterator

from Weidr.image.image_data_extractor import image_data_extractor
from Weidr.utils.config import config
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import canonical_path
from Weidr.utils.translations import _

logger = get_logger("related_image")

# Default ComfyUI node class used to locate the related image in workflow metadata.
DEFAULT_NODE_ID = "LoadImage"

# Module-level state for downstream related-image navigation.
_downstream_index: int = 0
_downstream_cache: dict[tuple[str, str], list[str]] = {}  # (image path, searched directory) -> matches
_downstream_browser = None  # FileBrowser, created lazily to avoid circular import at load time

# Broad pattern: underscore + 1–8 alphanumeric chars at end of stem.
# Covers generator-appended suffixes such as _edit, _v2, _1, _abc1.
# Used by the file browser for sort grouping where a false positive is low-cost.
_VARIANT_SUFFIX_RE = re.compile(r'^(.+)_[A-Za-z0-9]{1,8}$')

# Strict pattern: underscore + 1–8 alpha-only chars at end of stem.
# Used for cross-directory downstream detection where false positives are costly.
_VARIANT_SUFFIX_RE_STRICT = re.compile(r'^(.+)_[A-Za-z]{1,8}$')


def _stem_matches_any_suffix(stem: str, suffixes: list) -> bool:
    """Return True if *stem* ends with (a truncation of) any entry in *suffixes*.

    Matching rules (all case-insensitive):
    - Leading separators (``_``, space) in the configured suffix are stripped
      before comparison, so ``_cherry`` and ``cherry`` are equivalent specs.
    - A non-alphanumeric character must immediately precede the matched portion
      in the stem, but the exact form of the separator is unrestricted: ``__cher``
      matches ``_cherry`` (double-underscore separator, truncated word).
    - Right-side truncation: ``_cher`` and ``_che`` both match ``_cherry``.
    - Trailing variant markers are stripped before matching so that
      ``_cherry_2``, ``_cherry 2``, and ``_cherry2`` all match ``_cherry``.
    """
    s = stem.lower()
    # Build a variant-stripped copy: remove optional (_, space) then digits at end.
    s_base = re.sub(r"[_ ]*\d+$", "", s) if s and s[-1].isdigit() else s
    candidates = (s_base, s) if s_base != s else (s,)

    for sf in suffixes:
        sf_core = sf.lower().lstrip("_ ")
        if not sf_core:
            continue
        for k in range(len(sf_core), 0, -1):
            prefix = sf_core[:k]
            for candidate in candidates:
                if candidate.endswith(prefix):
                    pos = len(candidate) - len(prefix) - 1
                    # Accept if the preceding character is non-alphanumeric,
                    # or there is no preceding character (prefix fills the stem).
                    if pos < 0 or not candidate[pos].isalnum():
                        return True
    return False


def suffix_is_numeric(suffix: str) -> bool:
    """Return True if *suffix* is purely numeric after stripping leading separators.

    Applies to raw suffix strings (e.g. ``"_1280"``, ``"001"``).  A numeric
    suffix is never a meaningful category marker.
    """
    core = suffix.lstrip("_ ")
    return bool(core) and core.isdigit()


def validate_related_image_suffix(suffix: str) -> str | None:
    """Validate a user-provided suffix for related-image renaming.

    Valid: 1–8 alphanumeric characters, not purely numeric.
    Returns None when valid; a translated error string when invalid.
    """
    if not re.match(r'^[A-Za-z0-9]{1,8}$', suffix):
        return _("Suffix must be 1–8 alphanumeric characters (letters and digits only).")
    if suffix_is_numeric(suffix):
        return _("Suffix must not be purely numeric.")
    return None


def _stem_suffix_is_numeric(stem: str) -> bool:
    """Return True if the entire suffix portion of *stem* is only digits (and separators).

    Uses the rule of ``extract_filename_base_stem`` to find where the base ends, then
    delegates to ``suffix_is_numeric``.  ``_apple_1`` returns False (contains
    alpha); ``_1280`` returns True.
    """
    base = _base_stem_of(stem)
    if not base or len(base) >= len(stem):
        return False
    return suffix_is_numeric(stem[len(base):])


def _matches_any_valid_suffix(stem: str, suffixes: list) -> bool:
    """Return True if *stem* ends with a known suffix OR has a numeric-only tail.

    A purely numeric tail (e.g. ``_1280``) is never a meaningful suffix and
    should not be flagged as unrecognised.  Use this instead of
    ``_stem_matches_any_suffix`` wherever returning False would cause the stem
    to be reported as having an unknown suffix.
    """
    return _stem_matches_any_suffix(stem, suffixes) or _stem_suffix_is_numeric(stem)


def _ensure_related_path(entry) -> str:
    """Return the resolved related_image_path for entry (empty string if none)."""
    if entry.related_image_path is None:
        entry.set_related_image_path()
    return entry.related_image_path or ""


def _infer_parent_basename(
    entry, basename_lookup: dict, visited: set, stem_lookup: dict | None
) -> str | None:
    """Parent of entry inferred from its filename: the stem with its trailing
    variant suffix (_VARIANT_SUFFIX_RE) removed, with entry's extension.

    With stem_lookup (stem -> basenames in basename_lookup), a parent with
    another extension is accepted when no file has the same extension and
    exactly one file has that stem; several are ambiguous and give None.

    The end of a date or its time ("_120000" in "x_20260101_120000") is not a
    variant suffix.
    """
    stem, ext = os.path.splitext(entry.basename)
    m = _VARIANT_SUFFIX_RE.match(stem)
    if not m or any(start < m.end(1) < end for start, end in _date_spans(stem)):
        return None
    candidate = m.group(1) + ext
    if candidate in basename_lookup and candidate not in visited:
        return candidate
    if stem_lookup is not None:
        others = [b for b in stem_lookup.get(m.group(1), ()) if b not in visited]
        if len(others) == 1:
            return others[0]
    return None


def get_origin_basename(
    entry,
    basename_lookup: dict,
    visited: set = None,
    stop_at_boundary: bool = False,
    stem_lookup: dict | None = None,
    missing_seed_as_origin: bool = False,
) -> str:
    """
    Return the basename of the root origin image for entry within basename_lookup.

    Resolution order:
      1. Follow the metadata-stored related_image chain within the lookup.
         If the chain leads outside the lookup, return that basename as-is
         (the chain is broken at the directory boundary). With
         stop_at_boundary, the filename-pattern parent of the last entry
         inside the lookup is tried first; failing that the result is that
         entry's basename, or with missing_seed_as_origin the basename the
         chain points to outside the lookup (the expected, missing seed).
      2. When no metadata chain exists, attempt filename-pattern inference by
         stripping a trailing variant suffix (_[A-Za-z0-9]{1,8}) to find a
         parent in the lookup, then continue the chain from there. With
         stem_lookup, the parent may have another extension (see
         _infer_parent_basename).
      3. Return entry.basename if neither source is resolvable.

    entry must expose .basename (str), .related_image_path (str | None), and
    .set_related_image_path() — satisfied by SortableFile.
    basename_lookup maps basename → entry-like object.
    """
    if visited is None:
        visited = set()
    visited.add(entry.basename)

    def follow(basename: str) -> str:
        return get_origin_basename(
            basename_lookup[basename], basename_lookup, visited, stop_at_boundary,
            stem_lookup, missing_seed_as_origin)

    related_path = _ensure_related_path(entry)

    if related_path:
        related_basename = os.path.basename(related_path)
        if related_basename not in visited and related_basename in basename_lookup:
            return follow(related_basename)
        if not stop_at_boundary or related_basename in basename_lookup:
            return related_basename
        # The metadata names a file outside the set, e.g. a LoadImage input
        # under another name while the seed sits next to entry.
        parent = _infer_parent_basename(entry, basename_lookup, visited, stem_lookup)
        if parent is not None:
            return follow(parent)
        return related_basename if missing_seed_as_origin else entry.basename

    parent = _infer_parent_basename(entry, basename_lookup, visited, stem_lookup)
    if parent is not None:
        return follow(parent)

    return entry.basename


def group_related_families(
    paths: list[str], group_missing_seed: bool = False
) -> dict[str, list[str]]:
    """Group *paths* into related-image families keyed by origin basename.

    A family is a seed image plus every path whose origin resolves to it via
    get_origin_basename (metadata chain first, then filename-pattern
    inference, where a parent with another extension counts when it is
    unambiguous). Members keep their order from *paths*.

    A chain that leaves the set stops at its last member inside it, which
    becomes the seed. With group_missing_seed, such members are instead keyed
    by the basename the chain points to outside the set, so derivatives of
    one missing seed form one family; that key is then not a basename of
    *paths*.
    """
    from Weidr.files.sortable_file import SortableFile
    entries = [SortableFile(p) for p in paths]
    lookup = {e.basename: e for e in entries}
    stem_lookup: dict[str, list[str]] = {}
    for basename in lookup:
        stem_lookup.setdefault(os.path.splitext(basename)[0], []).append(basename)
    families: dict[str, list[str]] = {}
    for e in entries:
        origin = get_origin_basename(
            e, lookup, stop_at_boundary=True, stem_lookup=stem_lookup,
            missing_seed_as_origin=group_missing_seed)
        families.setdefault(origin, []).append(e.full_file_path)
        logger.debug(
            "Related family: %s -> %s (metadata reference: %s, seed in set: %s)",
            e.basename, origin, e.related_image_path or None, origin in lookup)
    return families


def _family_member_suffix_stem(member_path: str, origin_basename: str) -> str | None:
    """The part of member_path's stem to test against suffixes, or None for the seed.

    When the member is named after the origin, only the tail past the origin
    stem counts, so a seed named e.g. ``cat_apple`` cannot satisfy ``apple``
    for its own derivatives. Members named otherwise (linked by metadata) are
    tested on their whole stem.
    """
    stem = os.path.splitext(os.path.basename(member_path))[0]
    origin_stem = os.path.splitext(origin_basename)[0]
    if stem.lower() == origin_stem.lower():
        return None
    if stem.lower().startswith(origin_stem.lower()):
        return stem[len(origin_stem):]
    return stem


def family_has_all_suffixes(members: list[str], origin_basename: str, suffixes: list[str]) -> bool:
    """True when every suffix in *suffixes* is carried by at least one non-seed member.

    Extra members, repeated suffixes and members with other suffixes do not
    disqualify a family. Suffix matching follows _stem_matches_any_suffix
    (case-insensitive, truncation and trailing variant digits accepted).
    """
    tails = [
        t for t in (_family_member_suffix_stem(m, origin_basename) for m in members)
        if t is not None
    ]
    return bool(suffixes) and all(
        any(_stem_matches_any_suffix(t, [sf]) for t in tails) for sf in suffixes
    )


def get_families_with_all_suffixes(
    paths: list[str],
    suffixes: list[str],
    stats: dict | None = None,
) -> list[str]:
    """Return every member (seed and all related images) of each family in
    *paths* that has at least one related image for each of *suffixes*.

    stats: when given, receives {"families": total family count,
    "matched_families": qualifying family count}.
    """
    families = group_related_families(paths)
    qualifying = [
        members for origin, members in families.items()
        if family_has_all_suffixes(members, origin, suffixes)
    ]
    if stats is not None:
        stats["families"] = len(families)
        stats["matched_families"] = len(qualifying)
    matched = {p for members in qualifying for p in members}
    return [p for p in paths if p in matched]


def get_families_with_missing_seed(
    paths: list[str],
    min_members: int = 2,
    max_members: int | None = None,
    stats: dict | None = None,
) -> list[str]:
    """Return every member of each family in *paths* whose seed is expected
    but not among *paths*, for families of *min_members* to *max_members*
    members (no upper bound when *max_members* is None). The seed is absent,
    so the count is the family without its seed.

    A seed is expected when a metadata chain from inside *paths* points to a
    file outside them and no filename-pattern parent exists inside them.

    stats: when given, receives {"families": total family count,
    "matched_families": qualifying family count}.
    """
    families = group_related_families(paths, group_missing_seed=True)
    present = {os.path.basename(p) for p in paths}
    qualifying = [
        members for origin, members in families.items()
        if origin not in present
        and len(members) >= min_members
        and (max_members is None or len(members) <= max_members)
    ]
    if stats is not None:
        stats["families"] = len(families)
        stats["matched_families"] = len(qualifying)
    matched = {p for members in qualifying for p in members}
    return [p for p in paths if p in matched]


def get_related_family(path: str, paths: list[str]) -> list[str]:
    """Return the family of *path* within *paths*: its seed and every related
    image, whichever member *path* is. When the seed is missing, the family
    is that of the expected seed. *path* is included even when *paths* lacks
    it; members keep their order from *paths*.
    """
    if path not in paths:
        paths = [*paths, path]
    for members in group_related_families(paths, group_missing_seed=True).values():
        if path in members:
            return members
    return [path]


def parse_suffix_list(text: str) -> tuple[list[str], list[str]]:
    """Split user-entered suffixes on commas/whitespace.

    Leading separators are dropped (``_edit`` == ``edit``) and duplicates
    removed case-insensitively. Returns (suffixes, errors) where errors are
    translated messages for entries failing validate_related_image_suffix.
    """
    suffixes: list[str] = []
    errors: list[str] = []
    seen: set[str] = set()
    for raw in re.split(r"[,\s]+", text or ""):
        sf = raw.lstrip("_ ")
        if not sf:
            continue
        error = validate_related_image_suffix(sf)
        if error:
            errors.append(f"{raw}: {error}")
            continue
        if sf.lower() not in seen:
            seen.add(sf.lower())
            suffixes.append(sf)
    return suffixes, errors


def directories_agree(directory: str, pointer_directory: str) -> bool:
    """Whether the trailing components of both directories (up to two levels,
    drive/root excluded, case-insensitive) are the same."""
    def _tail_parts(path: str) -> list[str]:
        tail = os.path.splitdrive(os.path.normpath(path))[1]
        return [p.lower() for p in tail.replace("\\", "/").split("/") if p]

    parts = _tail_parts(directory)
    pointer_parts = _tail_parts(pointer_directory)
    n = min(2, len(parts), len(pointer_parts))
    return n > 0 and parts[-n:] == pointer_parts[-n:]


def forget_cached_relations(directory: str) -> None:
    """Drop the cached scans that can contain the files directly in
    *directory*, after one was renamed or its reference changed: scans of the
    directory itself and of its parents, which are recursive."""
    own = canonical_path(directory)
    covering = {own, *map(str, Path(own).parents)}
    for scanned in {*_generate_gate_dir_cache, *_base_stem_dir_cache, *_exact_stem_dir_cache}:
        if canonical_path(scanned) in covering:
            clear_generate_gate_cache(scanned)
            clear_base_stem_dir_cache(scanned)
    for key in list(_downstream_cache):
        if canonical_path(key[1]) in covering:
            _downstream_cache.pop(key, None)


def _find_same_directory_related_alias(image_path: str, related_image_path: str) -> str | None:
    """Rescue a stale related-image pointer whose path prefix moved.

    When an external drive's letter changes (D:\\ -> F:\\) or an ancestor
    directory is renamed/moved, the stored pointer no longer exists on disk —
    but the source image can sit right next to the image that references
    it. If the trailing directory components of the pointer's directory and
    of image_path's own directory agree (up to two levels, drive/root
    excluded, case-insensitive), look for the pointer's basename beside
    image_path and treat a hit as a valid match. The tail-agreement guard
    keeps a coincidental same-named neighbor from being claimed when the
    pointer clearly referenced an unrelated location.
    """
    image_dir = os.path.dirname(os.path.abspath(image_path))
    pointer_dir = os.path.dirname(related_image_path)
    if not pointer_dir:
        return None

    if not directories_agree(image_dir, pointer_dir):
        return None
    candidate = os.path.join(image_dir, os.path.basename(related_image_path))
    if os.path.normcase(os.path.normpath(candidate)) == os.path.normcase(
            os.path.normpath(os.path.abspath(image_path))):
        return None  # an image is not its own related image
    if not os.path.isfile(candidate):
        return None
    return candidate


def get_related_image_path(
    image_path: str,
    node_id: str = "LoadImage",
    check_extra_directories: bool | None = True,
) -> tuple[str | None, bool]:
    """
    Resolve the related image path for image_path.

    Returns (path, found_on_disk). found_on_disk is True only when the file
    was found on disk. check_extra_directories=None skips the existence
    check entirely and returns the raw metadata value with found_on_disk=False.
    """
    related_image_path = image_data_extractor.get_related_image_path(image_path, node_id)
    if related_image_path is None or related_image_path == "":
        return None, False
    elif check_extra_directories is None:
        return related_image_path, False
    elif not os.path.isfile(related_image_path):
        # Cheap rescue first, and before the check_extra_directories=False
        # early-out so the media details display benefits too: a pointer left
        # stale by a drive-letter change or directory move can refer to a
        # file sitting right beside the image.
        same_dir_alias = _find_same_directory_related_alias(image_path, related_image_path)
        if same_dir_alias is not None:
            logger.info(
                f"{image_path} - Stale related image pointer {related_image_path} "
                f"resolved beside the image as {same_dir_alias}"
            )
            return same_dir_alias, True
        if not check_extra_directories:
            return related_image_path, False
        logger.info(f"{image_path} - Related image {related_image_path} not found")
        related_image_path_found = False
        if len(config.directories_to_search_for_related_images) > 0:
            basename = os.path.basename(related_image_path)
            for directory in config.directories_to_search_for_related_images:
                dir_filepaths = glob.glob(os.path.join(directory, "**/*"), recursive=True)
                for file_path in dir_filepaths:
                    if file_path == image_path:
                        continue
                    if file_path.endswith(basename) and os.path.basename(file_path) == basename:
                        related_image_path = file_path
                        related_image_path_found = True
                        break
                if related_image_path_found:
                    break
        if not related_image_path_found or not os.path.isfile(related_image_path):
            return related_image_path, False
        logger.info(f"{image_path} - Possibly related image {related_image_path} found")
    return related_image_path, True


def get_related_image_text(image_path: str, node_id: str = "LoadImage") -> str:
    """Return a display string describing the related image for image_path."""
    related_image_path, found_on_disk = get_related_image_path(
        image_path, node_id, check_extra_directories=False
    )
    if related_image_path is not None:
        return (
            related_image_path if found_on_disk
            else related_image_path + _(" (Exact Match Not Found)")
        )
    return _("(No related image found)")


def refresh_downstream_related_image_cache(
    key: tuple[str, str], image_path: str, other_base_dir: str
) -> None:
    global _downstream_browser, _downstream_cache
    from Weidr.files.file_browser import FileBrowser
    if _downstream_browser is None or _downstream_browser.directory != other_base_dir:
        _downstream_browser = FileBrowser(directory=other_base_dir)
    _downstream_browser._gather_files()
    downstream: list[str] = []
    image_basename = os.path.basename(image_path)
    for path in _downstream_browser.filepaths:
        if path == image_path:
            continue
        related, _exact = get_related_image_path(path, check_extra_directories=None)
        if related is not None:
            if related == image_path:
                downstream.append(path)
            else:
                file_basename = os.path.basename(related)
                if len(file_basename) > 10 and image_basename == file_basename:
                    # NOTE: relation criteria is intentionally loose
                    downstream.append(path)
    _downstream_cache[key] = downstream


def get_downstream_related_images(
    image_path: str,
    other_base_dir: str,
    app_actions,
    force_refresh: bool = False,
    quiet: bool = False,
    stats: dict | None = None,
):
    # quiet: suppress the per-directory result toasts — used by callers that
    # search several directories in one pass and emit a single aggregate
    # summary themselves (e.g. the all-open-windows marks search).
    # stats: when given, receives {"cached": bool} — whether the result came
    # from the cache rather than a fresh scan. Only varies for callers that
    # leave force_refresh False; it tells a user why a count looks stale.
    global _downstream_index, _downstream_cache
    key = (image_path, other_base_dir)
    cached = False
    if force_refresh or key not in _downstream_cache:
        refresh_downstream_related_image_cache(key, image_path, other_base_dir)
        downstream = _downstream_cache[key]
        toast_text = _("{0} downstream image(s) found.").format(len(downstream))
    else:
        downstream = _downstream_cache[key]
        cached = True
        toast_text = _("{0} (cached) downstream image(s) found.").format(len(downstream))
        if _downstream_index >= len(downstream):
            refresh_downstream_related_image_cache(key, image_path, other_base_dir)
            downstream = _downstream_cache[key]
            cached = False
            toast_text = _("{0} downstream image(s) found.").format(len(downstream))
    if stats is not None:
        stats["cached"] = cached
    if len(downstream) == 0:
        if not quiet:
            app_actions.toast(_("No downstream related images found in") + f"\n{other_base_dir}")
        return None
    if not quiet:
        app_actions.toast(toast_text)
    return downstream


def next_downstream_related_image(
    image_path: str, other_base_dir: str, app_actions, stats: dict | None = None
) -> str | None:
    # stats: forwarded to get_downstream_related_images, then extended with
    # this call's position in the candidate cycle ("position"/"total"), which
    # is otherwise invisible to the caller advancing through them one at a time.
    global _downstream_index
    downstream = get_downstream_related_images(
        image_path, other_base_dir, app_actions, stats=stats
    )
    if downstream is None:
        return None
    if _downstream_index >= len(downstream):
        _downstream_index = 0
    path = downstream[_downstream_index]
    _downstream_index += 1
    if stats is not None:
        stats["position"] = _downstream_index
        stats["total"] = len(downstream)
    return path


def get_sources_with_downstream_in_dir(
    source_paths: list[str],
    other_base_dir: str,
    stats: dict | None = None,
) -> list[str]:
    """Return the subset of source_paths that have at least one downstream image in other_base_dir.

    stats: when given, receives {"by_mechanism": {name: count}} counting which
    rule claimed each result -- "metadata" (exact related-path match),
    "basename" (loose name match) or "stem" (generator-suffix inference). The
    latter two are heuristics, so reporting the split lets a user judge a
    result set they would otherwise have to take on faith.
    """
    from Weidr.files.file_browser import FileBrowser
    browser = FileBrowser(directory=other_base_dir)
    browser._gather_files()

    # Build reverse lookups from dir Y in one pass — O(|Y|) instead of O(|X|*|Y|).
    # exact_sources:   raw related-path string (path-level match)
    # basename_sources: basename string (loose match, only for len > 10)
    # stem_prefixes:   stem prefix after stripping a generator suffix
    #                  (_[A-Za-z]{1,8}) — catches derivatives whose metadata
    #                  was wiped but whose name still encodes the source stem.
    exact_sources: set[str] = set()
    basename_sources: set[str] = set()
    stem_prefixes: set[tuple[str, str]] = set()  # (prefix, ext)
    for candidate in browser.filepaths:
        stem, ext = os.path.splitext(os.path.basename(candidate))
        m = _VARIANT_SUFFIX_RE_STRICT.match(stem)
        if m:
            stem_prefixes.add((m.group(1), ext.lower()))
        related, _exact = get_related_image_path(candidate, check_extra_directories=None)
        if related is None:
            continue
        exact_sources.add(related)
        b = os.path.basename(related)
        if len(b) > 10:
            basename_sources.add(b)

    results = []
    counts = {"metadata": 0, "basename": 0, "stem": 0}
    for p in source_paths:
        if p in exact_sources:
            results.append(p)
            counts["metadata"] += 1
            continue
        if os.path.basename(p) in basename_sources:
            results.append(p)
            counts["basename"] += 1
            continue
        stem, ext = os.path.splitext(os.path.basename(p))
        if (stem, ext.lower()) in stem_prefixes:
            results.append(p)
            counts["stem"] += 1
    if stats is not None:
        stats["by_mechanism"] = {k: v for k, v in counts.items() if v}
    return results


# Cache keyed by search_dir storing (filepath, related_path_or_None) for every
# file in that directory. Amortises the filesystem scan and metadata reads across
# all images prevalidated against the same directory.  Cleared by
# clear_generate_gate_cache() after any file is written into a search directory.
_generate_gate_dir_cache: dict[str, list[tuple[str, str | None]]] = {}


def clear_generate_gate_cache(search_dir: str | None = None) -> None:
    """Invalidate the generate-gate directory cache.

    Call with the directory path after generating a file there so subsequent
    gate checks pick up the new file.  Call with no argument to clear all entries.
    """
    if search_dir is None:
        _generate_gate_dir_cache.clear()
    else:
        _generate_gate_dir_cache.pop(search_dir, None)


def _scan_dir_cached(directory: str) -> list[tuple[str, str | None]]:
    """Return (filepath, related_path_or_None) for every file in directory.

    Results are cached per directory path.  Call clear_generate_gate_cache()
    after any write to ensure subsequent calls reflect the new state.
    """
    if directory not in _generate_gate_dir_cache:
        from Weidr.files.file_browser import FileBrowser
        browser = FileBrowser(directory=directory)
        browser._gather_files()
        _generate_gate_dir_cache[directory] = [
            (fp, get_related_image_path(fp, check_extra_directories=None)[0])
            for fp in browser.filepaths
        ]
    return _generate_gate_dir_cache[directory]


def matched_by_number_only(paths: Iterable[str], suffixes: list) -> bool:
    """Whether *paths*, files _matches_any_valid_suffix accepted for
    *suffixes*, were all accepted for a numeric tail and none for a suffix."""
    stems = [os.path.splitext(os.path.basename(p))[0] for p in paths]
    return bool(stems) and not any(_stem_matches_any_suffix(stem, suffixes) for stem in stems)


def should_run_generate_action(
    image_path: str,
    edit_suffix: str,
    search_dir: str,
    count_threshold: int = 1,
    ignore_upstream_source: bool = False,
) -> bool:
    """
    Return True when a generate action should fire for image_path.

    Returns False immediately if image_path is itself a downstream image of another file
    that is present in search_dir, unless *ignore_upstream_source* is set (for a file
    chosen as a generation source although it is a derivative). A related-image pointer to a source outside search_dir
    does not block generation -- only downstream-ness relative to the current directory
    matters. Otherwise counts how many downstream images of image_path in search_dir have
    a stem ending with edit_suffix, edit_suffix followed directly by an integer, or
    edit_suffix followed by an underscore separator and an integer (e.g. "_edit",
    "_edit1", "_edit2", "_edit_2"). Returns True if that count is below count_threshold (including
    zero), False if it meets or exceeds the threshold.

    Directory listings and related-image metadata are cached per search_dir to avoid
    re-scanning the directory for every image in a prevalidation batch.
    """
    if not ignore_upstream_source and upstream_source_in_dir(image_path, search_dir) is not None:
        return False
    return len(downstream_variants_in_dir(image_path, edit_suffix, search_dir)) < count_threshold


def upstream_source_in_dir(image_path: str, search_dir: str) -> str | None:
    """The file in search_dir that image_path names as its related image, by
    path or by a file name of more than 10 characters; None without one."""
    related_path, _found = get_related_image_path(image_path, check_extra_directories=None)
    if related_path is None:
        return None
    related_basename = os.path.basename(related_path)
    for fp, _related in _scan_dir_cached(search_dir):
        if fp == related_path or (
                len(related_basename) > 10 and os.path.basename(fp) == related_basename):
            return fp
    return None


def downstream_variants_in_dir(image_path: str, edit_suffix: str, search_dir: str) -> list[str]:
    """The files in search_dir that should_run_generate_action counts as
    image_path's variants for edit_suffix."""
    source_basename = os.path.basename(image_path)
    source_stem, source_ext = os.path.splitext(source_basename)

    downstream: list[str] = []
    for fp, related in _scan_dir_cached(search_dir):
        if related is not None:
            if related == image_path:
                downstream.append(fp)
                continue
            if len(os.path.basename(related)) > 10 and os.path.basename(related) == source_basename:
                downstream.append(fp)
                continue
        fp_stem, fp_ext = os.path.splitext(os.path.basename(fp))
        # Filename-pattern fallback when metadata is absent.  Use a direct prefix
        # break (not _VARIANT_SUFFIX_RE_STRICT) so double-underscore / truncated
        # generator suffixes (e.g. __appl, __cher_2) are collected; edit_suffix
        # filtering happens below via _matches_any_valid_suffix.
        if (
            fp_ext.lower() == source_ext.lower()
            and len(fp_stem) > len(source_stem)
            and fp_stem[: len(source_stem)].lower() == source_stem.lower()
            and not fp_stem[len(source_stem)].isalnum()
        ):
            downstream.append(fp)

    return [
        fp for fp in downstream
        if _matches_any_valid_suffix(os.path.splitext(os.path.basename(fp))[0], [edit_suffix])
    ]


def get_image_edit_redo_params(
    image_path: str,
    require_related: bool = True,
) -> tuple[str | None, str | None]:
    """Return (related_path, edit_suffix) if image_path can be redone as an image edit.

    Eligible when one of, in preference order:
    - The image has a related image reference in its metadata that resolves to a
      real file (locally, or via config.directories_to_search_for_related_images).
    - No metadata reference exists, or it names a path that couldn't be verified to
      exist anywhere (e.g. the source was since moved/renamed): the base stem of the
      filename is searched for in the same directory, and used if it matches exactly
      one file whose stem is exactly that base stem (no appended suffix). This is
      preferred over an unverified metadata path because it's confirmed to exist.
    - If that search finds no unique match either, an unverified metadata reference
      (if any) is used anyway as a last resort — a sufficiently unique basename is
      likely still the correct source even though we can't confirm it exists right
      now (see get_related_image_path). Only dropped if there was no metadata
      reference at all.
    - The image's stem ends with a non-numeric variant suffix (_VARIANT_SUFFIX_RE).

    The suffix is the tail of the current stem beyond the related image's stem
    (e.g. source ``img.png``, edit ``img_edit.png`` → suffix ``_edit``).
    Returns (None, None) when no candidate source is available, or the suffix
    condition is not met. With ``require_related=False`` a missing source is
    allowed: the result is then (None, <trailing variant suffix>).
    """
    related_path, found_on_disk = get_related_image_path(image_path)

    if not found_on_disk:
        # No metadata reference, or it doesn't resolve to a real file anywhere.
        # Try a same-directory base-stem search -- it's filesystem-verified, so
        # prefer it over stale metadata when it uniquely identifies a source.
        # If it doesn't, related_path is left as-is (None, or the unverified
        # metadata path as a last resort) rather than being dropped.
        base_stem = extract_filename_base_stem(image_path)
        if base_stem:
            same_dir = os.path.dirname(os.path.abspath(image_path))
            matches = find_files_by_base_stem([same_dir], base_stem)
            source_matches = [
                f for f in matches
                if os.path.splitext(os.path.basename(f))[0] == base_stem
                and f != image_path
            ]
            if len(source_matches) == 1:
                related_path = source_matches[0]

    if related_path is None and require_related:
        return None, None

    stem = os.path.splitext(os.path.basename(image_path))[0]
    m = _VARIANT_SUFFIX_RE.match(stem)
    if not m:
        return None, None

    related_stem = (
        os.path.splitext(os.path.basename(related_path))[0] if related_path else None
    )
    if related_stem and stem.lower().startswith(related_stem.lower()):
        edit_suffix = stem[len(related_stem):]
    else:
        edit_suffix = stem[len(m.group(1)):]

    if suffix_is_numeric(edit_suffix):
        return None, None

    return related_path, edit_suffix


def get_downstream_files_for_sources(
    source_paths: list[str],
    other_base_dir: str,
    stats: dict | None = None,
) -> list[str]:
    """Return files in other_base_dir that are downstream of any path in source_paths.

    stats: as in get_sources_with_downstream_in_dir -- receives
    {"by_mechanism": {name: count}} for the rule that claimed each result.
    """
    from Weidr.files.file_browser import FileBrowser
    # Build lookup sets from dir X in one pass — O(|X|).
    source_path_set: set[str] = set(source_paths)
    source_basename_set: set[str] = set()
    source_stems: set[tuple[str, str]] = set()  # (stem, ext) for variant-suffix match
    for p in source_paths:
        b = os.path.basename(p)
        if len(b) > 10:
            source_basename_set.add(b)
        stem, ext = os.path.splitext(b)
        source_stems.add((stem, ext.lower()))

    # Scan dir Y once — O(|Y|).
    browser = FileBrowser(directory=other_base_dir)
    browser._gather_files()

    results = []
    counts = {"metadata": 0, "basename": 0, "stem": 0}
    for candidate in browser.filepaths:
        related, _exact = get_related_image_path(candidate, check_extra_directories=None)
        if related is not None:
            if related in source_path_set:
                results.append(candidate)
                counts["metadata"] += 1
                continue
            b = os.path.basename(related)
            if len(b) > 10 and b in source_basename_set:
                results.append(candidate)
                counts["basename"] += 1
                continue
        stem, ext = os.path.splitext(os.path.basename(candidate))
        m = _VARIANT_SUFFIX_RE_STRICT.match(stem)
        if m and (m.group(1), ext.lower()) in source_stems:
            results.append(candidate)
            counts["stem"] += 1
    if stats is not None:
        stats["by_mechanism"] = {k: v for k, v in counts.items() if v}
    return results


# ---------------------------------------------------------------------------
# Filename base stem matching
# ---------------------------------------------------------------------------

class _CharCategory(Enum):
    ALPHA = "alpha"
    DIGIT = "digit"
    OTHER = "other"


def _get_char_category(char: str) -> _CharCategory:
    if char.isalpha():
        return _CharCategory.ALPHA
    if char.isdigit():
        return _CharCategory.DIGIT
    return _CharCategory.OTHER


# A date by its digits, with the time of day following it if there is one.
# _date_spans checks that the day exists. The separator is the same within the
# date and within the time, so a counter after either ("12-00_02") is not taken
# for a part of it unless it uses that separator too; between the two it can
# differ. Four digits in a row are not a time: "_1024" and "_1920" are image
# sizes as well.
_DATE_RE = re.compile(
    r"(?<![0-9])(?:"
    r"(?P<y1>(?:19|20|21)[0-9]{2})(?P<sep>[-_. ]?)(?P<a1>[0-9]{2})(?P=sep)(?P<b1>[0-9]{2})"
    r"|(?P<a2>[0-9]{2})(?P<sep2>[-_. ])(?P<b2>[0-9]{2})(?P=sep2)(?P<y2>(?:19|20|21)[0-9]{2})"
    r")(?![0-9])"
    r"(?:(?:[-_. ]{1,3}|T)(?:"
    r"(?:[01][0-9]|2[0-3])(?P<tsep>[-_. ])[0-5][0-9](?:(?P=tsep)[0-5][0-9])?"
    r"|(?:[01][0-9]|2[0-3])[0-5][0-9][0-5][0-9](?:[0-9]{3})?"
    r")(?![0-9]))?"
)


def _is_calendar_day(year: int, a: int, b: int) -> bool:
    """Whether *a* and *b* are month and day, in either order, of a day in *year*."""
    for month, day in ((a, b), (b, a)):
        try:
            date(year, month, day)
            return True
        except ValueError:
            continue
    return False


def _date_spans(stem: str) -> Iterator[tuple[int, int]]:
    """(start, end) of each date in *stem*, its time of day included."""
    position = 0
    while match := _DATE_RE.search(stem, position):
        year, a, b = match.group("y1", "a1", "b1") if match["y1"] else match.group("y2", "a2", "b2")
        if _is_calendar_day(int(year), int(a), int(b)):
            yield match.span()
            position = match.end()
        else:
            position = match.start() + 1


def extract_filename_base_stem(filename: str) -> str | None:
    """
    Extract the base stem from filename using common delimiter heuristics. A
    date in or right after that part belongs to it, with its time of day.

    Examples:
      "SDWebUI_17602175357792320_0_s.png" -> "SDWebUI_17602175357792320"
      "photo_2026-01-01_12-00_edit.png" -> "photo_2026-01-01_12-00"

    Works for any file type, not just images.
    """
    return _base_stem_of(os.path.splitext(os.path.basename(filename))[0])


def _base_stem_of(stem: str) -> str:
    """extract_filename_base_stem for a file name without its extension."""
    base = _delimited_base_stem(stem)
    span = next(_date_spans(stem), None)
    if span is None:
        return base or stem
    start, end = span
    if not base:
        return stem[:end]
    if end <= len(base):
        return base
    if start >= len(base):
        if stem[len(base):start].strip("_-. \t"):
            return base  # something else is in between
        if len(base) >= 30 or re.search(r"[0-9]{10}$", base):
            return base  # identifies the file already; the date was appended
    return stem[:end]


def _delimited_base_stem(basename: str) -> str:
    """The leading part of *basename* that delimiters and part lengths suggest
    as its base stem; empty when its parts are too short to tell."""
    delimiter_pattern = r"([_\s\-\.]+)"
    parts = re.split(delimiter_pattern, basename)

    if len(parts) == 0:
        return basename

    if len(parts) == 1:
        single_part = parts[0]
        if len(single_part) >= 8 and any(c.isalnum() for c in single_part):
            return single_part
        return basename

    base_stem = parts[0]
    first_part_len = len(parts[0])

    if first_part_len >= 30:
        return base_stem

    if len(parts) < 3:
        if len(base_stem) >= 3 and any(c.isalnum() for c in base_stem):
            return base_stem
        return ""

    delimiter = parts[1]
    second_part = parts[2]

    if not second_part or len(second_part) <= 4:
        if len(base_stem) >= 3 and any(c.isalnum() for c in base_stem):
            return base_stem
        return ""

    base_stem = base_stem + delimiter + second_part

    if len(base_stem) >= 10:
        return base_stem

    for i in range(3, len(parts), 2):
        if i + 1 < len(parts):
            delim = parts[i]
            next_part = parts[i + 1]

            if not next_part or len(next_part) <= 4:
                break

            candidate = base_stem + delim + next_part
            if len(candidate) >= 3 and any(c.isalnum() for c in candidate):
                base_stem = candidate
                if len(base_stem) >= 10:
                    break
            else:
                break
        else:
            break

    if len(base_stem) >= 3 and any(c.isalnum() for c in base_stem):
        return base_stem
    return ""


def _check_base_stem_boundary(
    filename_no_ext: str, base_stem: str, last_category: _CharCategory
) -> bool:
    """Return True if filename_no_ext is a valid base stem match for base_stem."""
    if not filename_no_ext.startswith(base_stem):
        return False
    if len(filename_no_ext) == len(base_stem):
        return True
    next_char = filename_no_ext[len(base_stem)]
    if next_char in ("_", " ", "-", "."):
        return True
    return last_category != _get_char_category(next_char)


# Per-directory scan cache used by find_files_by_base_stem(use_cache=True).
# Each entry is (entries, stems, cached_at) where:
#   entries — list of (filepath, stem) sorted by stem, for every file in the dir.
#   stems   — parallel list of just the stem strings, used for bisect_left lookups.
# Entries expire after _BASE_STEM_CACHE_TTL seconds.
_BASE_STEM_CACHE_TTL: float = 300.0  # 5 minutes
_base_stem_dir_cache: dict[str, tuple[list[tuple[str, str]], list[str], float]] = {}
# Cursor state for sequential (pipeline) workloads where stems arrive in sorted order.
# Each entry is (cursor_index, last_stem_queried).  The cursor records the first
# entries index not yet consumed by a previous in-order query, so the total advance
# across an entire run is O(n) rather than O(n·m).
# Cleared alongside _base_stem_dir_cache on invalidation.
_base_stem_dir_cursor: dict[str, tuple[int, str]] = {}
# Per-directory index for find_files_by_exact_stem: lower-cased stem → file
# names directly in the directory (no subdirectories), with the time it was
# built. Same TTL as above; cleared alongside _base_stem_dir_cache.
_exact_stem_dir_cache: dict[str, tuple[dict[str, list[str]], float]] = {}
# Derived from _exact_stem_dir_cache for find_files_by_separated_suffix: each
# stem with its separator runs collapsed to "_" → the lower-cased stems it
# stands for, with the build time of the exact index it was derived from.
_separated_stem_dir_cache: dict[str, tuple[dict[str, list[str]], float]] = {}
_SEPARATOR_RUN_RE = re.compile(r"[\W_]+")


def clear_base_stem_dir_cache(search_dir: str | None = None) -> None:
    """Invalidate the base stem directory scan cache.

    Pass a directory path to evict just that entry, or no argument to clear
    everything. Call this after writing a file into a previously-scanned
    directory so the next find_files_by_base_stem(use_cache=True) call picks
    up the new entry.
    """
    if search_dir is None:
        _base_stem_dir_cache.clear()
        _base_stem_dir_cursor.clear()
        _exact_stem_dir_cache.clear()
        _separated_stem_dir_cache.clear()
    else:
        _base_stem_dir_cache.pop(search_dir, None)
        _base_stem_dir_cursor.pop(search_dir, None)
        _exact_stem_dir_cache.pop(search_dir, None)
        _separated_stem_dir_cache.pop(search_dir, None)


def find_files_by_exact_stem(directory: str, stem: str) -> list[str]:
    """Paths of files directly in *directory* whose stem equals *stem*,
    ignoring case, sorted by name.

    Indexes only the directory's own entries, once per directory until the
    TTL expires or clear_base_stem_dir_cache() evicts it. A recursive
    find_files_by_base_stem cache would hold every file of every nested
    subdirectory again for each directory a run passes through.
    """
    index, _built = _exact_stem_index(directory)
    return [os.path.join(directory, name) for name in index.get(stem.lower(), ())]


def _exact_stem_index(directory: str) -> tuple[dict[str, list[str]], float]:
    """(lower-cased stem → file names, build time) for find_files_by_exact_stem."""
    cached = _exact_stem_dir_cache.get(directory)
    if cached is None or (time.time() - cached[1]) > _BASE_STEM_CACHE_TTL:
        index: dict[str, list[str]] = {}
        try:
            with os.scandir(directory) as it:
                for entry in it:
                    if entry.is_file():
                        index.setdefault(os.path.splitext(entry.name)[0].lower(), []).append(entry.name)
        except OSError:
            logger.exception(_("Error scanning {0!r} for exact stem index").format(directory))
        for names in index.values():
            names.sort(key=str.lower)
        cached = (index, time.time())
        _exact_stem_dir_cache[directory] = cached
    return cached


def stem_has_separated_suffix(stem: str, base_stem: str, suffix: str) -> bool:
    """Whether *stem* is *base_stem* + *suffix*, or *base_stem* + a run of
    non-alphanumeric characters + *suffix* without its leading separators
    ("x_fix", "x__fix" and "x - fix" for "x" and "_fix"), ignoring case.

    The suffix itself must be complete: unlike _stem_matches_any_suffix, no
    truncation and no variant number.
    """
    s, base = stem.lower(), base_stem.lower()
    if s == base + suffix.lower():
        return True
    core = suffix.lower().lstrip("_ ")
    if not core or not s.startswith(base) or not s.endswith(core):
        return False
    separator = s[len(base):len(s) - len(core)]
    return bool(separator) and _SEPARATOR_RUN_RE.fullmatch(separator) is not None


def find_files_by_separated_suffix(directory: str, base_stem: str, suffix: str) -> list[str]:
    """Paths of files directly in *directory* whose stem passes
    stem_has_separated_suffix: the exact *base_stem* + *suffix* name first,
    then the others by name.

    Uses find_files_by_exact_stem's directory index, plus a second index
    derived from it with separator runs collapsed, so a lookup costs no scan.
    """
    index, built = _exact_stem_index(directory)
    cached = _separated_stem_dir_cache.get(directory)
    if cached is None or cached[1] != built:
        separated: dict[str, list[str]] = {}
        for stem in index:
            separated.setdefault(_SEPARATOR_RUN_RE.sub("_", stem), []).append(stem)
        cached = (separated, built)
        _separated_stem_dir_cache[directory] = cached
    core = suffix.lower().lstrip("_ ")
    exact = (base_stem + suffix).lower()
    candidates = set(cached[0].get(_SEPARATOR_RUN_RE.sub("_", f"{base_stem}_{core}".lower()), ()))
    if exact in index:
        candidates.add(exact)
    stems = sorted(
        (st for st in candidates if stem_has_separated_suffix(st, base_stem, suffix)),
        key=lambda st: (st != exact, st),
    )
    return [os.path.join(directory, name) for st in stems for name in index[st]]


def filter_files_by_base_stem(paths: Iterable[str], base_stem: str) -> list[str]:
    """The files of *paths* whose stem starts with *base_stem*, by the rule of
    find_files_by_base_stem, sorted the same way."""
    last_category = (
        _get_char_category(base_stem[-1]) if base_stem else _CharCategory.OTHER
    )
    matching = [
        p for p in paths
        if _check_base_stem_boundary(
            os.path.splitext(os.path.basename(p))[0], base_stem, last_category)
    ]
    matching.sort(key=lambda x: os.path.basename(x).lower())
    return matching


def find_files_by_base_stem(
    directories: list[str],
    base_stem: str,
    threshold: int = 400_000,
    on_threshold_exceeded: Callable[[str, int], bool] | None = None,
    use_cache: bool = False,
) -> list[str]:
    """
    Walk each directory in `directories` and return files whose stem starts
    with `base_stem` (with appropriate delimiter / character-category boundary
    check). Results are sorted by basename, lower-cased.

    When use_cache=False (default) each call performs a fresh os.walk().
    If the total file count within a directory exceeds `threshold`,
    `on_threshold_exceeded(directory, file_count)` is called. Returning False
    aborts and returns []. If `on_threshold_exceeded` is None the threshold is
    silently passed and the walk continues.

    When use_cache=True a per-directory listing of (filepath, stem) pairs is
    built on the first cold walk and reused on subsequent calls. The threshold
    is still honoured for user-confirmation callbacks; when no callback is
    provided the walk always completes so the cache is fully populated. Call
    clear_base_stem_dir_cache() after writing files into cached directories.
    Intended for batch callers (pipeline, ClassifierAction) that search the
    same directories many times within a single run.

    Works for any file type, not just images.
    """
    last_category = (
        _get_char_category(base_stem[-1]) if base_stem else _CharCategory.OTHER
    )
    matching: list[str] = []

    for directory in directories:
        if use_cache:
            cached = _base_stem_dir_cache.get(directory)
            dir_expired = cached is None or (time.time() - cached[2]) > _BASE_STEM_CACHE_TTL
            if dir_expired:
                entries: list[tuple[str, str]] = []
                file_count = 0
                threshold_cleared = False
                try:
                    for root_dir, _dirs, files in os.walk(directory):
                        for fname in files:
                            file_count += 1
                            if not threshold_cleared and file_count > threshold:
                                if on_threshold_exceeded is not None:
                                    if not on_threshold_exceeded(directory, file_count):
                                        return []
                                threshold_cleared = True
                            entries.append((
                                os.path.join(root_dir, fname),
                                os.path.splitext(fname)[0],
                            ))
                except Exception:
                    logger.exception(
                        _("Error scanning {0!r} for base stem cache").format(directory)
                    )
                entries.sort(key=lambda x: x[1])
                stems = [s for _, s in entries]
                _base_stem_dir_cache[directory] = (entries, stems, time.time())
                _base_stem_dir_cursor.pop(directory, None)
            else:
                entries, stems = cached[0], cached[1]

            cursor_idx, last_stem = _base_stem_dir_cursor.get(directory, (0, ""))
            dir_matches: list[str] = []
            if base_stem > last_stem:
                # In-order query: advance the cursor from its current position.
                # Total advance across an entire sorted run is O(n), not O(n·m).
                c = cursor_idx
                while c < len(entries) and stems[c] < base_stem:
                    c += 1
                i = c
                while i < len(entries) and stems[i].startswith(base_stem):
                    filepath, stem = entries[i]
                    if _check_base_stem_boundary(stem, base_stem, last_category):
                        dir_matches.append(filepath)
                    i += 1
                _base_stem_dir_cursor[directory] = (i, base_stem)
            else:
                # Out-of-order or repeated query: binary search from the start.
                # Does not update the cursor so a later in-order sequence can resume.
                c = bisect.bisect_left(stems, base_stem)
                i = c
                while i < len(entries) and stems[i].startswith(base_stem):
                    filepath, stem = entries[i]
                    if _check_base_stem_boundary(stem, base_stem, last_category):
                        dir_matches.append(filepath)
                    i += 1
            matching.extend(dir_matches)
        else:
            file_count = 0
            threshold_cleared = False
            try:
                for root_dir, _dirs, files in os.walk(directory):
                    for fname in files:
                        file_count += 1

                        if not threshold_cleared and file_count > threshold:
                            if on_threshold_exceeded is not None:
                                if not on_threshold_exceeded(directory, file_count):
                                    return []
                                threshold_cleared = True
                            else:
                                return matching

                        filename_no_ext = os.path.splitext(fname)[0]
                        if _check_base_stem_boundary(
                            filename_no_ext, base_stem, last_category
                        ):
                            matching.append(os.path.join(root_dir, fname))
            except Exception:
                logger.exception(
                    _("Error searching {0!r} for base stem {1!r}").format(directory, base_stem)
                )

    matching.sort(key=lambda x: os.path.basename(x).lower())
    return matching

