#!/usr/bin/env python3
"""
Anonymize classifier pipeline run dumps (pipeline_run_*.json) for sharing.

Category suffixes and names get indexed labels, so they stay traceable: the
suffix of category 1 becomes "cat1x" ("c1x" when the original is at most four
characters, the length at which base-stem extraction stops absorbing a
segment), so "_coherent" -> "_cat1x" and its variant "_coherent2" ->
"_cat1x2". A category name word that is not also a suffix word becomes "name1"
(several words: "name1a", "name1b", ...). Suffixes outside the category map
(edit suffixes, GENERATE/SCRAMBLE modifiers) continue the numbering.

Every other word taken from a path, file name, base stem, node name,
pipeline/profile name or prompt text is replaced by random characters of the
same classes: letter for letter (case kept), digit for digit, at the same
length. A word is a run of letters and digits; separators (_ - . space / \\),
file extensions, JSON keys and numbers are kept. Each replacement is
case-insensitively consistent across the dump and across all files given in
one call, and applies wherever the word occurs, prose included.

Kept as they are:
  - expected pipeline terms (EXPECTED_TERMS: action and outcome types,
    condition vocabulary, common English words) unless they are suffix words;
  - single characters (drive letters) and numbers of up to three digits
    (variant counters);
  - file extensions, wherever they occur, and strings that are a date/time
    as a whole (timestamps);
  - words given with --keep; category names and suffixes with --keep-categories.

Words that occur only in prose (messages) and in no path or name are left as
they are. Scramble modifiers lose their "semi" marker, which selects the
scramble variant. Check the output before sharing it.

Reads and writes JSON only; imports nothing from the app.

Usage:
  python scripts/anonymize_pipeline_dump.py [<pipeline_run_...json> ...]
      [-o OUT] [--seed N] [--keep WORD ...] [--keep-categories]
      [--mapping-out FILE]

With no dump given, the latest pipeline_run_*.json in the app's log
directory (WEIDR_APP_DATA_DIR, else %APPDATA%/Weidr or ~/.local/share/Weidr,
then logs/) is anonymized, and the output goes to the repo's docs/ directory.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import string
import sys

WORD_RE = re.compile(r"[^\W_]+")
PATH_SEP_RE = re.compile(r"[\\/]")
# A string that is a path as a whole: rooted (drive, UNC, /, ~), or a relative
# path without whitespace. Prose such as "a / b" is not one.
WHOLE_PATH_RE = re.compile(r"^(?:[A-Za-z]:[\\/]|[\\/~]|[^\s\\/]+[\\/]\S*$)")
# A rooted path inside prose, up to the next whitespace or quote.
EMBEDDED_PATH_RE = re.compile(r"(?:[A-Za-z]:[\\/]|\\\\)[^\s'\"]+")
# A word that is a suffix word directly followed by a variant number ("coherent2").
NUMBERED_RE = re.compile(r"^(.*?)(\d+)$")
EXTENSION_RE = re.compile(r"\.([A-Za-z0-9]{1,5})$")
# A string that is a date/time as a whole (ISO 8601 or the dump file name form).
DATETIME_RE = re.compile(
    r"^\d{4}-\d{2}-\d{2}(?:[T _]\d{2}[:-]\d{2}(?:[:-]\d{2}(?:\.\d+)?)?)?(?:Z|[+-]\d{2}:?\d{2})?$")
# Extensions kept even where they show up outside an extension position.
KNOWN_EXTENSIONS = {
    "png", "jpg", "jpeg", "jfif", "webp", "avif", "gif", "bmp", "tif", "tiff",
    "heic", "heif", "svg", "pdf", "epub", "mp4", "webm", "mkv", "mov", "avi",
    "m4v", "wmv", "mp3", "wav", "flac", "ogg", "m4a", "aac", "opus", "json",
    "txt", "html", "htm",
}
# A file name inside prose, e.g. "No preferred source file x_coherent.png for ...".
FILE_NAME_RE = re.compile(r"[^\s\\/:*?\"<>|,;()\[\]']+\.[A-Za-z][A-Za-z0-9]{1,4}\b")

# String values under these keys are names to anonymize whole.
NAME_KEYS = {"pipeline_name", "profile_name", "base_stem", "stem"}
# Keys whose string values name pipeline nodes.
NODE_NAME_KEYS = {"name", "node", "node_name", "target_node", "lookahead_name",
                  "group_node_name", "child_node_name"}
# String values (or lists of them) under these keys are free text authored with
# the pipeline: prompts and filename patterns.
TEXT_KEYS = {"prompts", "positives", "negatives", "patterns", "description"}
# Values naming category suffixes.
SUFFIX_KEYS = {"edit_suffix", "suffix_filter", "expected_suffixes"}
SUFFIX_ACTION_TYPES = {"GENERATE", "SCRAMBLE"}
# Dicts whose keys are data (node names, paths, category names), not structure.
KEYED_DICTS = {"node_verdicts", "files_by_directory", "category_map",
               # post_mortem block: keyed by category name or suffix
               "categories", "fate_counts", "presence_checks"}

EXPECTED_TERMS = {
    # action and outcome types
    "skip", "hide", "notify", "move", "copy", "delete", "add", "mark", "blur",
    "generate", "scramble", "rotate", "execute", "continue", "accept", "reject",
    "goto", "action", "actions", "outcome",
    # condition and pipeline vocabulary
    "always", "embedding", "classifier", "rank", "prompt", "prototype", "media",
    "type", "filename", "contains", "lookahead", "group", "child", "result",
    "composite", "base", "stem", "match", "unknown", "suffix", "related",
    "image", "images", "variance", "original", "audio", "video", "gif", "pdf",
    "epub", "svg", "node", "nodes", "guard", "check", "uniqueness", "unique",
    "seed", "source", "preferred", "category", "categories", "target",
    "default", "run", "pipeline", "file", "files", "directory", "dir",
    "working", "output", "root", "filter", "threshold", "fill", "vote",
    "route", "score", "positive", "negative", "edit", "variant", "frame",
    "frames", "page",
    # post_mortem block codes (dispositions, states, fates, flags, results)
    "error", "skipped", "evaluated", "requested", "decided", "earlier",
    "reached", "inactive", "several", "generate", "already", "filled",
    "malformed", "metadata", "invalid", "type1", "type2", "derivative",
    "marked", "each", "member", "absent", "wd", "many", "present", "allowed",
    "plain", "unclassified", "suspected", "expected", "modifier", "mismatch",
    "disabled", "matched", "request", "judged", "presence", "excluded",
    "directory", "processed", "by", "place", "decision", "decisions", "but",
    "twice", "seeds", "spans", "directories", "listing", "case", "collision",
    "cut", "short", "terminal", "pending", "dispatched", "queued", "batch",
    "sent", "failed", "callback", "at", "unresolved", "create", "implemented",
    "none", "dry", "missing", "carried", "exhausted", "unfinished",
    "completed", "cancelled", "interrupted", "yes", "checked", "found",
    "probe", "kind", "filed", "unknown", "variant", "only", "state",
    "buckets",
    # common English words
    "and", "or", "not", "xor", "if", "the", "a", "an", "of", "for", "to",
    "from", "in", "on", "no", "is", "has", "with", "all", "any", "new", "old",
    "first", "last", "step", "stage", "test", "only", "other", "else", "then",
}

MAX_KEPT_NUMBER_LENGTH = 3
# Base-stem extraction does not absorb a segment of at most this many characters.
SHORT_SEGMENT_LENGTH = 4


def _is_path(value: str) -> bool:
    return bool(WHOLE_PATH_RE.match(value))


def _path_words(value: str, extensions: set) -> list[str]:
    """Words of a path or file name, without the file extension, which is
    added to *extensions*."""
    words = []
    for component in PATH_SEP_RE.split(value):
        extension = EXTENSION_RE.search(component)
        if extension:
            extensions.add(extension.group(1).lower())
            component = component[:extension.start()]
        words.extend(WORD_RE.findall(component))
    return words


def _letter_index(j: int) -> str:
    """0 -> "a", 25 -> "z", 26 -> "aa"."""
    label = ""
    j += 1
    while j:
        j, rem = divmod(j - 1, 26)
        label = chr(ord("a") + rem) + label
    return label


def _recase(original: str, replacement: str) -> str:
    if len(original) == len(replacement):
        return "".join(r.upper() if o.isupper() else r for o, r in zip(original, replacement))
    if len(original) > 1 and original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


class Anonymizer:
    def __init__(self, rng: random.Random, keep: set[str], keep_categories: bool):
        self._rng = rng
        self._keep = {w.lower() for w in keep}
        self._keep_categories = keep_categories
        self._vocabulary: set[str] = set()
        # Words seen as a file extension; kept everywhere.
        self._extensions: set[str] = set(KNOWN_EXTENSIONS)
        # Indexed labels for category suffix and name words.
        self._labels: dict[str, str] = {}
        self._category_count = 0
        self._mapping: dict[str, str] = {}

    # -- categories and suffixes -------------------------------------------

    def collect_categories(self, dump) -> None:
        """Index the dump's categories (category_map order first, the pipeline's
        before the stats copy), then suffixes outside the category map."""
        maps = []
        for owner in (dump.get("pipeline"), dump.get("stats")):
            if isinstance(owner, dict) and isinstance(owner.get("category_map"), dict):
                maps.append(owner["category_map"])
        for category_map in maps:
            for name, suffix in category_map.items():
                self._add_category(suffix, [name])
        for suffix in self._suffix_values(dump):
            self._add_category(suffix, [])

    def _suffix_values(self, node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key in SUFFIX_KEYS:
                    yield from (value if isinstance(value, list) else [value])
                elif key == "action_modifier" and node.get("action_type") in SUFFIX_ACTION_TYPES:
                    yield value
                elif key in ("generates", "scrambles") and isinstance(value, list):
                    for item in value:
                        if isinstance(item, dict):
                            yield item.get("modifier")
                else:
                    yield from self._suffix_values(value)
        elif isinstance(node, list):
            for item in node:
                yield from self._suffix_values(item)

    def _add_category(self, suffix, names: list) -> None:
        if not isinstance(suffix, str) or _is_path(suffix):
            return
        suffix_words = [w.lower() for w in WORD_RE.findall(suffix)]
        new_suffix_words = [w for w in suffix_words if w not in self._labels]
        name_words = [
            w.lower() for name in names if isinstance(name, str) for w in WORD_RE.findall(name)
        ]
        new_name_words = [w for w in dict.fromkeys(name_words)
                          if w not in self._labels and w not in suffix_words]
        if not new_suffix_words and not new_name_words:
            return
        if self._keep_categories:
            self._keep.update(new_suffix_words + new_name_words)
            return
        self._category_count += 1
        k = self._category_count
        for j, word in enumerate(new_suffix_words):
            part = _letter_index(j) if len(suffix_words) > 1 else ""
            core = "c" if len(word) <= SHORT_SEGMENT_LENGTH else "cat"
            label = f"{core}{k}{part}x"
            if len(word) > SHORT_SEGMENT_LENGTH and len(label) <= SHORT_SEGMENT_LENGTH:
                label = label.ljust(SHORT_SEGMENT_LENGTH + 1, "x")
            self._labels[word] = label
        for j, word in enumerate(new_name_words):
            part = _letter_index(j) if len(new_name_words) > 1 else ""
            self._labels[word] = f"name{k}{part}"

    # -- vocabulary ---------------------------------------------------------

    def collect(self, dump) -> None:
        self._walk_collect(dump, key=None, in_pipeline=False, top_pipeline=dump.get("pipeline"))

    def _walk_collect(self, node, key, in_pipeline: bool, top_pipeline,
                      in_list: bool = False) -> None:
        # in_list: *node* is an item of the list under *key*. Its strings
        # are read as *key*'s, but its own keys are structure, not data.
        if isinstance(node, dict):
            in_pipeline = in_pipeline or node is top_pipeline
            for k, v in node.items():
                if _is_path(k):
                    self._add(_path_words(k, self._extensions))
                elif key in KEYED_DICTS and not in_list:
                    self._add(WORD_RE.findall(k))
                self._walk_collect(v, k, in_pipeline, top_pipeline)
        elif isinstance(node, list):
            for item in node:
                self._walk_collect(item, key, in_pipeline, top_pipeline, in_list=True)
        elif isinstance(node, str):
            if DATETIME_RE.match(node):
                return
            if key in NAME_KEYS or key in TEXT_KEYS or key in NODE_NAME_KEYS:
                self._add(WORD_RE.findall(node))
            elif _is_path(node):
                self._add(_path_words(node, self._extensions))
            for path in EMBEDDED_PATH_RE.findall(node):
                self._add(_path_words(path, self._extensions))
            for name in FILE_NAME_RE.findall(node):
                self._add(_path_words(name, self._extensions))

    def _add(self, words) -> None:
        for word in words:
            lowered = word.lower()
            if self._label_for(lowered) is not None or self._is_kept(lowered):
                continue
            self._vocabulary.add(lowered)

    def _label_for(self, lowered: str):
        """The indexed label of a suffix or category name word, numbered
        variants of a suffix word included ("coherent2" -> "cat1x2")."""
        label = self._labels.get(lowered)
        if label is not None:
            return label
        numbered = NUMBERED_RE.match(lowered)
        if numbered and numbered.group(1) in self._labels:
            return self._labels[numbered.group(1)] + numbered.group(2)
        return None

    def _is_kept(self, lowered: str) -> bool:
        if lowered in self._keep or lowered in EXPECTED_TERMS or len(lowered) <= 1:
            return True
        return lowered.isdigit() and len(lowered) <= MAX_KEPT_NUMBER_LENGTH

    # -- replacement --------------------------------------------------------

    def build_mapping(self) -> None:
        self._mapping.update(self._labels)
        self._vocabulary -= self._extensions
        taken = (set(self._vocabulary) | self._keep | EXPECTED_TERMS | self._extensions
                 | set(self._mapping.values()))
        for word in sorted(self._vocabulary - self._mapping.keys()):
            while True:
                replacement = "".join(self._random_like(c) for c in word)
                if replacement not in taken:
                    break
            taken.add(replacement)
            self._mapping[word] = replacement

    def _random_like(self, char: str) -> str:
        if char.isdigit():
            return self._rng.choice(string.digits)
        if char.isalpha():
            return self._rng.choice(string.ascii_lowercase)
        return char

    def _replace_word(self, match: re.Match) -> str:
        word = match.group()
        lowered = word.lower()
        replacement = self._mapping.get(lowered) or self._label_for(lowered)
        return word if replacement is None else _recase(word, replacement)

    def _replace_string(self, value: str) -> str:
        return WORD_RE.sub(self._replace_word, value)

    def apply(self, node, key=None, in_list: bool = False):
        if isinstance(node, dict):
            return {
                (self._replace_string(k)
                 if (key in KEYED_DICTS and not in_list) or _is_path(k) else k):
                    self.apply(v, k)
                for k, v in node.items()
            }
        if isinstance(node, list):
            return [self.apply(item, key, in_list=True) for item in node]
        if isinstance(node, str):
            return node if DATETIME_RE.match(node) else self._replace_string(node)
        return node

    @property
    def mapping(self) -> dict[str, str]:
        return dict(self._mapping)


def _output_path(input_path: str, directory: str | None = None) -> str:
    root, ext = os.path.splitext(input_path)
    if directory is not None:
        root = os.path.join(directory, os.path.basename(root))
    return root + ".anonymized" + (ext or ".json")


def _log_dir() -> str:
    """The app's log directory, resolved as Weidr.utils.repo_paths.logs_dir() does."""
    base = os.environ.get("WEIDR_APP_DATA_DIR")
    if not base:
        if sys.platform == "win32":
            appdata = os.environ.get("APPDATA") or os.path.join(
                os.path.expanduser("~"), "AppData", "Roaming")
        else:
            appdata = os.path.join(os.path.expanduser("~"), ".local", "share")
        base = os.path.join(appdata, "Weidr")
    return os.path.join(base, "logs")


def _latest_dump(log_dir: str) -> str | None:
    """The newest pipeline run dump in *log_dir*, by the timestamp its name
    starts with; earlier anonymized outputs are not candidates."""
    try:
        names = [
            n for n in os.listdir(log_dir)
            if n.startswith("pipeline_run_") and n.endswith(".json")
            and not n.endswith(".anonymized.json")
        ]
    except OSError:
        return None
    return os.path.join(log_dir, max(names)) if names else None


def _docs_dir() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "docs")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Anonymize classifier pipeline run dumps for sharing.")
    parser.add_argument("dumps", nargs="*",
                        help="pipeline_run_*.json file(s); default: the latest one in the "
                             "app's log directory, written to docs/")
    parser.add_argument("-o", "--output",
                        help="output file (one input only); default <input>.anonymized.json, "
                             "or docs/<name>.anonymized.json for the default input")
    parser.add_argument("--seed", type=int, default=None,
                        help="random seed, for the same replacements on a rerun")
    parser.add_argument("--keep", nargs="*", default=[], metavar="WORD",
                        help="words to leave as they are (case-insensitive)")
    parser.add_argument("--keep-categories", action="store_true",
                        help="leave category names and suffixes as they are")
    parser.add_argument("--mapping-out", metavar="FILE",
                        help="write the original -> replacement word mapping here; "
                             "keep it private, it undoes the anonymization")
    args = parser.parse_args(argv)

    if args.output and len(args.dumps) > 1:
        parser.error("-o/--output takes a single input file")

    output_dir = None
    if not args.dumps:
        log_dir = _log_dir()
        latest = _latest_dump(log_dir)
        if latest is None:
            print(f"No pipeline_run_*.json dump found in {log_dir}", file=sys.stderr)
            return 1
        args.dumps = [latest]
        output_dir = _docs_dir()
        os.makedirs(output_dir, exist_ok=True)

    rng = random.Random(args.seed) if args.seed is not None else random.SystemRandom()
    anonymizer = Anonymizer(rng, set(args.keep), keep_categories=args.keep_categories)

    dumps = []
    for path in args.dumps:
        with open(path, encoding="utf-8") as f:
            dump = json.load(f)
        if not isinstance(dump, dict):
            print(f"{path}: not a pipeline run dump (top level is not an object)", file=sys.stderr)
            return 1
        dumps.append((path, dump))
    for _path, dump in dumps:
        anonymizer.collect_categories(dump)
    for _path, dump in dumps:
        anonymizer.collect(dump)
    anonymizer.build_mapping()

    for path, dump in dumps:
        out_path = args.output or _output_path(path, output_dir)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(anonymizer.apply(dump), f, indent=2, ensure_ascii=False)
        print(f"{path} -> {out_path}")

    if args.mapping_out:
        with open(args.mapping_out, "w", encoding="utf-8") as f:
            json.dump(anonymizer.mapping, f, indent=2, ensure_ascii=False, sort_keys=True)
        print(f"Mapping written to {args.mapping_out}")
    print(f"{len(anonymizer.mapping)} distinct word(s) replaced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
