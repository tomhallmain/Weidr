#!/usr/bin/env python3
"""
Pack the example pipeline JSON files (assets/pipelines/*.json in Weidr's data
directory, Weidr.utils.repo_paths.user_root()) into the encrypted archive the app
extracts them from (assets/example_pipelines.enc in the repo).

Edit or add the JSON files there, then run this and commit the archive; the
JSON files themselves are not tracked. Archived files missing from the
directory are extracted into it first (creating it), so files added to a
directory the app never filled do not drop the archived ones from the archive. Every file must hold
one pipeline and be exactly what exporting it writes (ClassifierPipeline.to_dict()), or nothing is
written; --dry-run reports such files too. After writing, the archive is decrypted again
and compared with the files.

--normalize first rewrites files in export form, when the only differences
are keys the file leaves out: loading fills those with their defaults, so
the pipeline stays the same. A file with an extra key or a differing value
would lose that content and is never rewritten; then no file is. The
originals are copied to a backup directory beside the files first.

Usage:
  python scripts/update_example_pipelines.py --dry-run   # report changes only
  python scripts/update_example_pipelines.py --normalize --dry-run   # also what would be rewritten
  python scripts/update_example_pipelines.py [--normalize]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "src"))

from Weidr.compare import example_pipelines  # noqa: E402
from Weidr.compare.classifier_pipeline import ClassifierPipelines  # noqa: E402


def _current_files() -> dict[str, bytes]:
    directory = example_pipelines.EXAMPLE_PIPELINES_DIRECTORY
    files = {}
    for name in example_pipelines.json_files_in(directory):
        with open(os.path.join(directory, name), "rb") as f:
            files[name] = f.read()
    return files


def _archived_files() -> dict[str, bytes]:
    if not os.path.isfile(example_pipelines.EXAMPLE_PIPELINES_ARCHIVE):
        print("No existing archive.")
        return {}
    try:
        return example_pipelines.read_archive()
    except Exception as e:
        print(f"Existing archive could not be read ({e}); treating it as empty.")
        return {}


def _report(current: dict, archived: dict) -> bool:
    """Print the differences; True when there are any."""
    added = sorted(set(current) - set(archived))
    removed = sorted(set(archived) - set(current))
    changed = sorted(n for n in set(current) & set(archived) if current[n] != archived[n])
    unchanged = len(set(current) & set(archived)) - len(changed)
    print(f"Unchanged: {unchanged}  Added: {len(added)}  Changed: {len(changed)}  Removed: {len(removed)}")
    for label, names in (("+", added), ("~", changed), ("-", removed)):
        for name in names:
            print(f"  {label} {name}")
    return bool(added or removed or changed)


MAX_DIFFERENCES_PER_FILE = 20


def _differences(exported, data, path: str = "") -> list[tuple[str, bool]]:
    """Where *data* (the file) differs from *exported* (to_dict()), as
    ("path: ...", safe) pairs; key order is not a difference. *safe*: a
    missing key, which loading fills with the default export writes. Extra
    keys and differing values are content a rewrite would drop or change."""
    if isinstance(exported, dict) and isinstance(data, dict):
        found = [(f"{path or '<top>'}: missing key {k!r}", True) for k in exported if k not in data]
        found += [(f"{path or '<top>'}: extra key {k!r}", False) for k in data if k not in exported]
        for k in exported:
            if k in data:
                found += _differences(exported[k], data[k], f"{path}.{k}" if path else k)
        return found
    if isinstance(exported, list) and isinstance(data, list):
        if len(exported) != len(data):
            return [(f"{path}: {len(data)} item(s), export writes {len(exported)}", False)]
        found = []
        for i, (e, d) in enumerate(zip(exported, data)):
            found += _differences(e, d, f"{path}[{i}]")
        return found
    if exported != data or type(exported) is not type(data):
        return [(f"{path or '<top>'}: {data!r}, export writes {exported!r}", False)]
    return []


def _load_one(content: bytes):
    """(pipeline, parsed JSON) of a file's *content*; raises ValueError
    unless it holds exactly one pipeline."""
    data = json.loads(content)
    pipelines = ClassifierPipelines.pipelines_from_json(data)
    if len(pipelines) != 1:
        raise ValueError(f"holds {len(pipelines)} pipelines, not one")
    return pipelines[0], data


def _differences_lines(differences: list[tuple[str, bool]], mark_unsafe: bool = False) -> list[str]:
    lines = [f"    {'! ' if mark_unsafe and not safe else ''}{text}"
             for text, safe in differences[:MAX_DIFFERENCES_PER_FILE]]
    if len(differences) > MAX_DIFFERENCES_PER_FILE:
        lines.append(f"    ... and {len(differences) - MAX_DIFFERENCES_PER_FILE} more")
    return lines


def _invalid_files(current: dict) -> list[str]:
    """One line per problem: a file that does not load as exactly one
    pipeline, or that is not in to_dict() form (a hand edit drifting from
    what export writes; the example pipeline tests reject it as well)."""
    problems = []
    for name, content in current.items():
        try:
            pipeline, data = _load_one(content)
        except ValueError as e:
            problems.append(f"{name}: {e}")
            continue
        differences = _differences(pipeline.to_dict(), data)
        if differences:
            problems.append(f"{name}: not in the form export writes:")
            problems += _differences_lines(differences)
    return problems


def _normalized_files(current: dict) -> tuple[dict[str, bytes], list[str]]:
    """(name -> content in export form, refusals) for the files that differ
    from export form. Files that do not load are left to _invalid_files. A
    file is refused when a difference is not a missing key, or when the
    rewritten content does not load back as the same pipeline."""
    normalized, refusals = {}, []
    for name, content in current.items():
        try:
            pipeline, data = _load_one(content)
        except ValueError:
            continue
        exported = pipeline.to_dict()
        differences = _differences(exported, data)
        if not differences:
            continue
        if not all(safe for _text, safe in differences):
            refusals.append(f"{name}: would lose content (marked !):")
            refusals += _differences_lines(differences, mark_unsafe=True)
            continue
        new_content = (json.dumps(exported, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
        try:
            reloaded, _data = _load_one(new_content)
        except ValueError as e:
            refusals.append(f"{name}: the rewritten file does not load ({e})")
            continue
        if reloaded.to_dict() != exported:
            refusals.append(f"{name}: the rewritten file loads as a different pipeline")
            continue
        normalized[name] = new_content
    return normalized, refusals


def _write_normalized(normalized: dict[str, bytes]) -> str:
    """Copy the originals of *normalized* into a new backup directory, then
    replace each file (written beside it, then renamed over it). Returns the
    backup directory."""
    directory = example_pipelines.EXAMPLE_PIPELINES_DIRECTORY
    # A subdirectory: json_files_in() lists only files directly in *directory*,
    # so the backups are not packed.
    backup_dir = os.path.join(directory, "normalize_backup_" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(backup_dir)
    for name in normalized:
        shutil.copy2(os.path.join(directory, name), os.path.join(backup_dir, name))
    for name, content in normalized.items():
        path = os.path.join(directory, name)
        tmp_path = path + ".normalize.tmp"
        with open(tmp_path, "wb") as f:
            f.write(content)
        os.replace(tmp_path, path)
    return backup_dir


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", "-n", action="store_true",
                        help="Report what would change without writing the archive or any file.")
    parser.add_argument("--normalize", action="store_true",
                        help="First rewrite files in export form where only keys with "
                             "default values are missing (originals are backed up).")
    args = parser.parse_args()

    directory = example_pipelines.EXAMPLE_PIPELINES_DIRECTORY
    try:
        extracted = example_pipelines.extract_missing()
    except Exception as e:
        print(f"The archive {example_pipelines.EXAMPLE_PIPELINES_ARCHIVE} could not be read ({e}).")
        return 1
    if extracted:
        print(f"Extracted from the archive into {directory}: {', '.join(extracted)}")

    current = _current_files()
    if not current:
        print(f"No JSON files in {example_pipelines.EXAMPLE_PIPELINES_DIRECTORY}; nothing to pack.")
        return 1
    if args.normalize:
        normalized, refusals = _normalized_files(current)
        if refusals:
            print("Not normalized; no file was rewritten. Fix these by hand first:")
            for line in refusals:
                print(f"  {line}")
            return 1
        if not normalized:
            print("Normalize: every file is already in export form.")
        elif args.dry_run:
            print(f"Would rewrite in export form: {', '.join(sorted(normalized))}")
            # The report below then shows the files as they would be.
            current = {**current, **normalized}
        else:
            backup_dir = _write_normalized(normalized)
            print(f"Rewrote in export form: {', '.join(sorted(normalized))}")
            print(f"Originals backed up to {backup_dir}")
            current = _current_files()
            if any(current.get(name) != content for name, content in normalized.items()):
                print("Verification failed: a rewritten file does not hold what was written.")
                return 1

    changes = _report(current, _archived_files())
    problems = _invalid_files(current)
    if problems:
        print("\nThese files must be fixed before packing:" if args.dry_run
              else "\nNot written; these files must be fixed first:")
        for p in problems:
            print(f"  {p}")
    if args.dry_run:
        if not changes:
            print("No changes: the archive is up to date.")
        return 1 if problems else 0
    if problems:
        return 1

    names = example_pipelines.pack()
    print(f"\nWrote {example_pipelines.EXAMPLE_PIPELINES_ARCHIVE} ({len(names)} file(s)).")
    if example_pipelines.read_archive() != current:
        print("Verification failed: the decrypted archive does not match the files.")
        return 1
    print("Verified: the decrypted archive matches the files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
