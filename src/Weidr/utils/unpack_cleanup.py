"""Removes folders older builds unpacked to.

A onefile build unpacks to ``<app data>/unpacked/weidr-<build id>``, and the
headless build to ``weidr-headless-<build id>`` (``build_exe.py``), one folder
of several GB per build, and Nuitka never removes them. Each executable
removes only folders of its own kind, so the GUI never deletes the headless
build's folder, nor the reverse. A build runs its executable from its own
folder, so a folder holding the executable of a running process is skipped. On Windows each
folder is also renamed before it is deleted, which Windows refuses while a
running exe holds files in it; macOS and Linux allow that rename, so there
the process check alone decides, and nothing is removed when processes
cannot be listed.
"""

import os
import shutil
import sys
from typing import Optional

from Weidr.utils.logging_setup import get_logger
from Weidr.utils.repo_paths import is_compiled, resource_root
from Weidr.utils.translations import _

logger = get_logger("unpack_cleanup")

UNPACK_PARENT_NAME = "unpacked"
UNPACK_DIR_PREFIX = "weidr-"
HEADLESS_UNPACK_DIR_PREFIX = "weidr-headless-"
# Longest first: a headless folder name also starts with UNPACK_DIR_PREFIX.
_UNPACK_DIR_PREFIXES = (HEADLESS_UNPACK_DIR_PREFIX, UNPACK_DIR_PREFIX)
_REMOVING_SUFFIX = ".removing"
_IS_WINDOWS = sys.platform == "win32"


def _normalize(path: str) -> str:
    return os.path.normcase(os.path.normpath(path))


def _running_executables() -> Optional[set]:
    """Normalized executable paths of the running processes this user can
    see, or None when they cannot be listed."""
    try:
        import psutil
    except ImportError:
        return None
    try:
        # A process this user may not inspect reports exe as None.
        return {_normalize(p.info["exe"]) for p in psutil.process_iter(["exe"]) if p.info.get("exe")}
    except Exception as e:
        logger.warning(_("Could not list running processes: {0}").format(e))
        return None


def _holds_running_executable(folder: str, executables: set) -> bool:
    prefix = _normalize(folder) + os.sep
    return any(exe.startswith(prefix) for exe in executables)


def _is_same_folder(path: str, other: str) -> bool:
    # A Windows build can see its own folder under its 8.3 short name
    # (WEIDR-~1), which no string comparison matches.
    try:
        return os.path.samefile(path, other)
    except OSError:
        return _normalize(path) == _normalize(other)


def _unpack_dir_kind(name: str) -> Optional[str]:
    """The prefix of the kind of build folder *name* is, or None."""
    return next((prefix for prefix in _UNPACK_DIR_PREFIXES if name.startswith(prefix)), None)


def remove_stale_unpack_dirs(prefix: str = UNPACK_DIR_PREFIX) -> list:
    """Delete sibling build folders of the running build's whose kind is
    *prefix* (UNPACK_DIR_PREFIX or HEADLESS_UNPACK_DIR_PREFIX); returns the
    paths removed."""
    if not is_compiled():
        return []
    current = resource_root()
    parent = os.path.dirname(_normalize(current))
    if (os.path.basename(parent) != UNPACK_PARENT_NAME
            or _unpack_dir_kind(os.path.basename(_normalize(current))) != prefix):
        logger.warning(
            _("Not cleaning up old build folders: {0} is not an unpack folder").format(current)
        )
        return []
    executables = _running_executables()
    if executables is None:
        if not _IS_WINDOWS:
            logger.info(_("Not cleaning up old build folders: running processes cannot be listed"))
            return []
        executables = set()  # the rename alone guards running builds
    try:
        names = sorted(os.listdir(parent))
    except OSError as e:
        logger.error(_("Could not list {0}: {1}").format(parent, e))
        return []
    removed = []
    for name in names:
        path = os.path.join(parent, name)
        if (_unpack_dir_kind(name) != prefix or not os.path.isdir(path)
                or _is_same_folder(path, current)):
            continue
        if _holds_running_executable(path, executables):
            logger.info(_("Not removing {0}: a running build uses it").format(path))
            continue
        if not name.endswith(_REMOVING_SUFFIX):
            # Marks the folder so a delete cut short is finished at the next
            # start; on Windows, failing here also means it is in use.
            renamed = path + _REMOVING_SUFFIX
            try:
                os.rename(path, renamed)
            except OSError as e:
                logger.info(_("Not removing {0}, possibly in use: {1}").format(path, e))
                continue
            path = renamed
        shutil.rmtree(path, ignore_errors=True)
        if os.path.exists(path):
            logger.warning(
                _("Could not fully remove {0}; trying again at the next start").format(path)
            )
        else:
            logger.info(_("Removed old build folder {0}").format(path))
            removed.append(path)
    return removed
