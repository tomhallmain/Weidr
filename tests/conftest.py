"""
Root conftest for the Weidr test suite.

IMPORTANT: The env vars below must be set at module load time — before any app
module is imported — because both `app_info_cache` and `config` are module-level
singletons instantiated on first import. Any nested conftest.py files must
mirror this same module-level assignment for the same reason.
"""

import atexit
import os
import shutil
import sys
import tempfile

# ---------------------------------------------------------------------------
# Manual / prospective scripts that live in tests/ but are NOT pytest suites.
# Exclude them from collection so `pytest tests/` never accidentally runs them.
#
# test_gegl_operations.py    — requires GIMP 3 + a CLI image path argument
# test_gimp_gegl_direct.py   — requires GIMP 3; invokes it via raw subprocess
# test_compare_embedding_matrix.py — calls input() (blocks on stdin); reads from
#                              a hardcoded user path; imports tests.analysis
# ---------------------------------------------------------------------------
_here = os.path.dirname(os.path.abspath(__file__))
collect_ignore = [
    os.path.join(_here, "test_gegl_operations.py"),
    os.path.join(_here, "test_gimp_gegl_direct.py"),
    os.path.join(_here, "test_compare_embedding_matrix.py"),
]

# Ensure the project root and src/ (which holds the Weidr package)
# are both on sys.path so app modules are importable regardless of which
# directory pytest is invoked from. pytest.ini's `pythonpath` setting covers
# this too, but this runs at collection time either way, so keep both.
_project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
_src_dir = os.path.join(_project_root, "src")
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from Weidr.utils.windows_dll_compat import prefer_system_icu

# Before any test module imports PySide6. See windows_dll_compat.
prefer_system_icu()

# Bootstrap a safe temporary location so that the singletons created during
# initial import never touch the real cache or config files.
_bootstrap_tmp = tempfile.mkdtemp(prefix="weidr_tests_")
os.environ.setdefault("WEIDR_CACHE_DIR", os.path.join(_bootstrap_tmp, "cache"))
os.environ.setdefault("WEIDR_CONFIGS_DIR", os.path.join(_bootstrap_tmp, "configs"))
# Assigned, not setdefault: user_root() resolves to this directory, and a value
# inherited from the shell could be the real one.
os.environ["WEIDR_APP_DATA_DIR"] = os.path.join(_bootstrap_tmp, "app_data")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.makedirs(os.environ["WEIDR_CACHE_DIR"], exist_ok=True)
os.makedirs(os.environ["WEIDR_CONFIGS_DIR"], exist_ok=True)
_src_example = os.path.join(os.path.dirname(__file__), "..", "configs", "config_example.json")
shutil.copy(_src_example, os.path.join(os.environ["WEIDR_CONFIGS_DIR"], "config.json"))
atexit.register(shutil.rmtree, _bootstrap_tmp, True)

# get_logger() binds a logger's file handler on first call, which for module-level
# loggers is test-collection time -- before isolated_singletons' per-test
# get_log_dir patch exists. Bind those handlers to the bootstrap dir as well, so
# test runs never append to (or prune) the real user log directory.
from pathlib import Path
import logging
import Weidr.utils.logging_setup as _logging_setup
from Weidr.utils import repo_paths as _repo_paths
# A process's first user_root() call moves user files out of the repo when no
# override is set. The overrides above already prevent that; this keeps it
# prevented if one of them is ever dropped.
_repo_paths._migration_done = True

_bootstrap_log_dir = Path(_bootstrap_tmp) / "logs"
_bootstrap_log_dir.mkdir(parents=True, exist_ok=True)
_logging_setup.get_log_dir = lambda: _bootstrap_log_dir
# atexit runs last-registered first: close the log files before the rmtree above,
# which would otherwise fail on the still-open files on Windows.
atexit.register(logging.shutdown)

import pytest


def repoint_singleton_bindings(monkeypatch, attr_name, old_obj, new_obj):
    """Repoint every imported module's module-level binding of *old_obj* to
    *new_obj* (undone automatically by monkeypatch at test teardown).

    Modules that do e.g. `from Weidr.utils.app_info_cache import app_info_cache` at
    module level hold their own reference to the singleton, so patching only
    the source module leaves those bindings stale — historically handled by a
    per-module patch list that had to be extended every time a new module
    adopted the import style. Sweeping sys.modules retires that whack-a-mole:
    the identity comparison guarantees only bindings to the exact old object
    are touched, and modules imported later get the new object naturally via
    the patched source module.
    """
    for module in list(sys.modules.values()):
        try:
            if getattr(module, attr_name, None) is old_obj:
                monkeypatch.setattr(module, attr_name, new_obj)
        except Exception:
            continue


@pytest.fixture(autouse=True)
def isolated_singletons(tmp_path, monkeypatch):
    """Re-initialise the app_info_cache and config singletons for each test,
    pointing at a fresh per-test temp directory. No production files are touched."""
    cache_dir = tmp_path / "cache"
    configs_dir = tmp_path / "configs"
    log_dir = tmp_path / "logs"
    cache_dir.mkdir()
    configs_dir.mkdir()
    log_dir.mkdir()
    shutil.copy(_src_example, configs_dir / "config.json")

    # Redirect the log directory so no test can accidentally write pipeline
    # run dumps (or any other log-dir artefact) to the real user log path.
    import Weidr.utils.logging_setup as _ls
    monkeypatch.setattr(_ls, "get_log_dir", lambda: log_dir)

    monkeypatch.setenv("WEIDR_CACHE_DIR", str(cache_dir))
    monkeypatch.setenv("WEIDR_CONFIGS_DIR", str(configs_dir))

    import Weidr.utils.app_info_cache as aic
    import Weidr.utils.config as cfg

    old_cache = aic.app_info_cache
    new_cache = aic.AppInfoCache()
    # Repoints Weidr.utils.app_info_cache itself plus every imported module holding
    # a module-level `from Weidr.utils.app_info_cache import app_info_cache` binding.
    repoint_singleton_bindings(monkeypatch, "app_info_cache", old_cache, new_cache)

    # Silence startup log spam; patch before instantiation so __init__ skips the print.
    monkeypatch.setattr(cfg.Config, "print_config_settings", lambda self: None)
    # Same sweep as the cache: repoints Weidr.utils.config itself plus every module
    # (test modules included — they hold module-level `from Weidr.utils.config
    # import config` bindings too) so tests and production agree on the fresh
    # per-test Config instance.
    old_config = cfg.config
    repoint_singleton_bindings(monkeypatch, "config", old_config, cfg.Config())

    yield new_cache


@pytest.fixture(autouse=True)
def reset_app_globals():
    """Reset class-level mutable state on the shared singletons that are not
    covered by isolated_singletons (which only handles config + app_info_cache).

    Runs before each test so any state leaked by a previous test does not
    pollute the next one.  Teardown after yield is a courtesy reset so that a
    failing test leaves the process in a clean state for potential post-run
    inspection fixtures.
    """
    def _reset():
        # MarkedFiles
        try:
            from Weidr.files.marked_files import MarkedFiles
            MarkedFiles.file_marks = []
            MarkedFiles.is_performing_action = False
            MarkedFiles.is_cancelled_action = False
            MarkedFiles.delete_lock = False
            # What Ctrl+Z undoes: one test's transfer must not be undone by the next.
            MarkedFiles.previous_marks = []
            MarkedFiles.previous_action = None
            MarkedFiles.last_set_target_dir = None
        except Exception:
            pass

        # FileAction
        try:
            from Weidr.files.file_action import FileAction
            FileAction.action_history = []
            FileAction.permanent_action = None
            FileAction.hotkey_actions = {}
        except Exception:
            pass

        # FileInterceptorRulesManager — process-wide ordered rule list
        try:
            from Weidr.files.file_interceptor_rules_manager import FileInterceptorRulesManager
            FileInterceptorRulesManager.rules = []
        except Exception:
            pass

        # AutoSortConfirmation — process-wide gated category set
        try:
            from Weidr.files.auto_sort_confirmation import AutoSortConfirmation
            AutoSortConfirmation.confirm_categories = set()
        except Exception:
            pass

        # ClassifierActionsManager
        try:
            from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
            ClassifierActionsManager.prevalidated_cache.clear()
            ClassifierActionsManager.list_prevalidated_cache.clear()
            ClassifierActionsManager.prevalidations = []
            ClassifierActionsManager._prevalidations_initialized = False
        except Exception:
            pass

        # ClassifierPipelines
        try:
            from Weidr.compare.classifier_pipeline import ClassifierPipelines
            ClassifierPipelines.pipelines = []
            ClassifierPipelines._prevalidation_pipelines = []
            ClassifierPipelines._action_pipelines = []
        except Exception:
            pass

        # ClassifierPipelinesTab — class-level editor window reference
        try:
            from Weidr.ui.compare.classifier_pipelines_tab_qt import ClassifierPipelinesTab
            ClassifierPipelinesTab._editor_window = None
        except Exception:
            pass

        # ClassifierManagementWindow — singleton dialog reference
        try:
            from Weidr.ui.compare.classifier_management_window_qt import ClassifierManagementWindow
            ClassifierManagementWindow._instance = None
        except Exception:
            pass

        # LastSelection — process-wide slot for reapplying the last selection
        try:
            from Weidr.image.selection_reapply import LastSelection
            LastSelection.clear()
        except Exception:
            pass

        # Lookahead — shared list of lookahead definitions
        try:
            from Weidr.compare.lookahead import Lookahead
            Lookahead.lookaheads = []
        except Exception:
            pass

        # DirectoryProfile — shared list of directory profiles
        try:
            from Weidr.files.directory_profile import DirectoryProfile
            DirectoryProfile.directory_profiles = []
        except Exception:
            pass

        # HfModelManagerWindow — singleton dialog reference, set by its __init__
        try:
            from Weidr.ui.compare.hf_model_manager_window_qt import HfModelManagerWindow
            HfModelManagerWindow._instance = None
        except Exception:
            pass

        # FavoritesWindow — singleton dialog reference
        try:
            from Weidr.ui.files.favorites_window_qt import FavoritesWindow
            FavoritesWindow._instance = None
        except Exception:
            pass

        # EmbeddingSeed — shared list of embedding seed library entries
        try:
            from Weidr.compare.embedding_seed import EmbeddingSeed
            EmbeddingSeed.seeds = []
        except Exception:
            pass

        # EmbeddingSeedLibraryWindow — singleton dialog reference
        try:
            from Weidr.ui.compare.embedding_seed_library_window_qt import EmbeddingSeedLibraryWindow
            EmbeddingSeedLibraryWindow._instance = None
        except Exception:
            pass

        # SeekToTriggerTab — class-level action cache and cycling state
        try:
            from Weidr.ui.compare.seek_to_trigger_tab_qt import SeekToTriggerTab
            SeekToTriggerTab._last_action = None
            SeekToTriggerTab._last_trigger_slot.clear()
            SeekToTriggerTab._headless_worker = None
        except Exception:
            pass

        # FillPalette — session override of the fill-matching switch; it is
        # deliberately process-wide and not persisted, so only a reset here
        # keeps one test's toggle out of the next one.
        try:
            from Weidr.image.fill_palette import FillPalette
            FillPalette.reset_session_match_enabled()
        except Exception:
            pass

        # Classifier prediction cache — process-wide rows keyed by model and path
        try:
            from Weidr.image.classifier_prediction_cache import classifier_prediction_cache
            classifier_prediction_cache.reset()
        except Exception:
            pass

        # File metadata cache — process-wide entries keyed by path. Without the
        # reset, an earlier test's load() leaves it loaded and a later store()
        # writes that test's entries into the next test's cache directory.
        try:
            from Weidr.files.file_metadata_cache import file_metadata_cache
            file_metadata_cache.reset()
        except Exception:
            pass

        # Pipeline run history and active-run registry — process-wide
        try:
            from Weidr.compare.pipeline_run_history import pipeline_run_history
            pipeline_run_history.reset()
        except Exception:
            pass
        try:
            from Weidr.compare import pipeline_run_service
            pipeline_run_service.reset()
        except Exception:
            pass

        # FrameCache — clear in-memory dicts only; leave temp dir intact
        try:
            from Weidr.image.frame_cache import FrameCache
            FrameCache.clear()
        except Exception:
            pass

        # WindowManager — UI tests should unregister on close; reset if any leaked
        try:
            from Weidr.ui.app_window.window_manager import WindowManager
            WindowManager._windows.clear()
            WindowManager._primary = None
            WindowManager._secondary_toplevels.clear()
            WindowManager._cycle_index = 0
        except Exception:
            pass

        # FileBrowser — confirmed-directories list persists across tests otherwise
        try:
            from Weidr.files.file_browser import FileBrowser
            FileBrowser.have_confirmed_directories.clear()
        except Exception:
            pass

        # Downstream related-image cache keyed by path; stale entries from one
        # test would silently skip the refresh in the next
        try:
            import Weidr.files.related_image as _ri
            _ri._downstream_cache.clear()
            _ri._downstream_index = 0
            _ri._downstream_browser = None
        except Exception:
            pass

    _reset()
    yield
    _reset()
