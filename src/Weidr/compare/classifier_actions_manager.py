"""
Classification Actions Manager module for managing prevalidations, classifier actions, and directory profiles.

This module centralizes the management of:
- Prevalidations list
- Classifier actions list  
- Directory profiles and their usage tracking
"""

import hashlib
import json
import os
import sys
import threading
import time
from typing import Callable, Dict, List, Optional, Tuple

from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_action import ClassifierAction, Prevalidation
from Weidr.compare.lookahead import Lookahead
from Weidr.files.directory_profile import (
    PROFILE_ADDED,
    PROFILE_REMOVED,
    PROFILE_RENAMED,
    DirectoryProfile,
)
from lib.file_invalidation_cache import (
    DEFAULT_STALE_ENTRY_MAX_AGE_SECONDS,
    FileKeyedInvalidationCache,
    estimate_file_buckets_map_overhead_bytes,
    evacuate_buckets_for_directories,
    evacuate_stale_file_buckets,
    get_file_bucket_for_media,
    get_signature_memo,
    install_file_bucket,
    invalidate_policy_caches,
    iter_file_buckets,
    set_signature_memo,
)
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.config import config
from Weidr.utils.media_utils import is_paged_document_path, is_unreadable_image, is_video_path_by_extension
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.path_utils import PathRename
from Weidr.utils.translations import _
from Weidr.utils.utils import Utils



logger = get_logger("classifier_actions_manager")

# Actions an early (slideshow look-ahead) prevalidation leaves for the normal
# prevalidation on arrival: a copy keeps the source in place, so running it
# early would let arrival copy again; a notification only makes sense while
# the file is on screen.
EARLY_DEFERRED_ACTION_TYPES = frozenset({ClassifierActionType.COPY, ClassifierActionType.NOTIFY})

# Matched actions after which the file is still shown. ROTATE corrects the
# file in place, so the file at the same path is shown right-side-up.
DISPLAYED_PREVALIDATION_ACTIONS = frozenset({
    ClassifierActionType.NOTIFY,
    ClassifierActionType.BLUR,
    ClassifierActionType.GENERATE,
    ClassifierActionType.ROTATE,
})


# Marks that _evaluate_prevalidations ran to the end (None is a valid early result).
_NO_EARLY_RESULT = object()


def prevalidation_action_skips(action: Optional[ClassifierActionType]) -> bool:
    """Whether a prevalidation result means the file is not shown."""
    return action is not None and action not in DISPLAYED_PREVALIDATION_ACTIONS





class ClassifierActionsManager:
    """Manages prevalidations, classifier actions, and directory profiles."""

    PREVALIDATION_FILE_CACHE_META_KEY = "prevalidation_file_invalidation_cache_v2"

    # Lists managed by this module
    prevalidations: List['Prevalidation'] = []
    classifier_actions: List['ClassifierAction'] = []
    prevalidated_cache: Dict[str, Optional[ClassifierActionType]] = {}
    # Results while browsing a file list, keyed (normalized list path, media
    # path). Which rules apply there differs from browsing the file's
    # directory, and the file buckets key results by file alone, so these
    # are kept for the session only and never written to the buckets.
    list_prevalidated_cache: Dict[Tuple[str, str], Optional[ClassifierActionType]] = {}
    user_prevalidation_overrides: set = set()
    # Held for every prevalidate_media/advise_media call: evaluations share
    # process-wide state (Lookahead.run_result) and models, so they never run
    # concurrently. Reentrant so a caller can take it before calling in.
    evaluation_lock = threading.RLock()
    directories_to_exclude: list[str] = []
    _prevalidations_initialized: bool = False

    @staticmethod
    def _parse_cached_action_name(name: Optional[str]) -> Optional[ClassifierActionType]:
        if name is None:
            return None
        try:
            return ClassifierActionType[name]
        except KeyError:
            return None

    @staticmethod
    def _compute_prevalidation_signature() -> str:
        def _strip_last_used(d):
            out = dict(d)
            out.pop("_last_used_profile", None)
            return out

        from Weidr.compare.classifier_pipeline import ClassifierPipelines

        payload = {
            "prevalidations": [_strip_last_used(pv.to_dict()) for pv in ClassifierActionsManager.prevalidations],
            "classifier_actions": [_strip_last_used(a.to_dict()) for a in ClassifierActionsManager.classifier_actions],
            "pipelines": [_strip_last_used(p.to_dict()) for p in ClassifierPipelines.get_prevalidation_pipelines()],
            "enable_prevalidations": config.enable_prevalidations,
            "dynamic_media_min_sample_count": config.dynamic_media_min_sample_count,
            "dynamic_media_max_sample_frames": config.dynamic_media_max_sample_frames,
            "dynamic_media_max_sample_pages": config.dynamic_media_max_sample_pages,
            "profiles": [p.to_dict() for p in DirectoryProfile.directory_profiles],
            "lookaheads": [la.to_dict() for la in Lookahead.lookaheads],
        }
        # Only when a rule asks the LLM, so a configuration change elsewhere
        # leaves the cached results of everyone else alone.
        if any(
            a.has_whole_media_validation()
            for a in (*ClassifierActionsManager.prevalidations, *ClassifierActionsManager.classifier_actions)
        ) or any(p.uses_llm() for p in ClassifierPipelines.get_prevalidation_pipelines()):
            from Weidr.utils.llm_config import llm_cache_signature
            payload["llm"] = llm_cache_signature()
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    @staticmethod
    def get_prevalidation_signature() -> str:
        """Policy fingerprint; memo lives in ``lib.file_invalidation_cache``."""
        m = get_signature_memo()
        if m is None:
            s = ClassifierActionsManager._compute_prevalidation_signature()
            set_signature_memo(s)
            return s
        return m

    @staticmethod
    def record_prevalidation_override(media_path: str) -> None:
        """Mark *media_path* as user-overridden so prevalidation is skipped for it."""
        ClassifierActionsManager.user_prevalidation_overrides.add(media_path)

    @staticmethod
    def follow_rename(rename: PathRename) -> None:
        """Keep a renamed file's override. A result cached under the new name
        belongs to an earlier file."""
        overrides = ClassifierActionsManager.user_prevalidation_overrides
        for path in [p for p in overrides if rename.matches(p)]:
            overrides.discard(path)
            overrides.add(rename.with_new_name(path))
        ClassifierActionsManager.prevalidated_cache.pop(rename.new_path, None)

    @staticmethod
    def _invalidate_after_prevalidation_policy_change() -> None:
        """Call when rules or models that affect prevalidation outcomes change."""
        logger.info(
            "Prevalidation cache: full eviction — policy change affects all directories"
        )
        invalidate_policy_caches()
        ClassifierActionsManager.prevalidated_cache.clear()
        ClassifierActionsManager.list_prevalidated_cache.clear()
        ClassifierActionsManager.user_prevalidation_overrides.clear()

    @staticmethod
    def load_prevalidation_file_cache_from_disk() -> None:
        raw = app_info_cache.get_meta(ClassifierActionsManager.PREVALIDATION_FILE_CACHE_META_KEY, default_val=None)
        if not isinstance(raw, dict):
            return
        disk_sig = raw.get("signature")
        entries = raw.get("entries")
        if not isinstance(disk_sig, str) or not isinstance(entries, list):
            return
        if disk_sig != ClassifierActionsManager.get_prevalidation_signature():
            return
        overrides = raw.get("user_overrides")
        if isinstance(overrides, list):
            ClassifierActionsManager.user_prevalidation_overrides.update(
                p for p in overrides if isinstance(p, str)
            )
        for item in entries:
            if not isinstance(item, dict):
                continue
            try:
                media_key = item["media_key"]
                path_mtimes = item["path_mtimes"]
                val = ClassifierActionsManager._parse_cached_action_name(item.get("value"))
                bucket_sig = item.get("bucket_signature", disk_sig)
                epoch_at_set = item.get("epoch_at_set")
            except (KeyError, TypeError):
                continue
            cached_at = item.get("cached_at_unix")
            if isinstance(cached_at, (int, float)):
                if time.time() - float(cached_at) > DEFAULT_STALE_ENTRY_MAX_AGE_SECONDS:
                    continue
            b: FileKeyedInvalidationCache[Optional[ClassifierActionType]] = FileKeyedInvalidationCache()
            b.load_from_snapshot(
                path_mtimes,
                val,
                bucket_sig if isinstance(bucket_sig, str) else disk_sig,
                epoch_at_set if isinstance(epoch_at_set, int) else None,
                float(cached_at) if isinstance(cached_at, (int, float)) else None,
            )
            install_file_bucket(media_key, b)

    @staticmethod
    def store_prevalidation_file_cache_to_disk() -> None:
        evacuate_stale_file_buckets()
        entries = []
        for media_key, bucket in iter_file_buckets():
            snap = bucket.snapshot_for_persistence()
            if snap is None:
                continue
            v = bucket.peek_value()
            entries.append(
                {
                    "media_key": media_key,
                    "path_mtimes": snap["path_mtimes"],
                    "bucket_signature": snap.get("signature"),
                    "epoch_at_set": snap.get("epoch_at_set"),
                    "cached_at_unix": snap.get("cached_at_unix"),
                    "value": v.name if v is not None else None,
                }
            )
        payload = {
            "signature": ClassifierActionsManager.get_prevalidation_signature(),
            "entries": entries,
            "user_overrides": list(ClassifierActionsManager.user_prevalidation_overrides),
        }
        app_info_cache.set_meta(ClassifierActionsManager.PREVALIDATION_FILE_CACHE_META_KEY, payload)

    @staticmethod
    def clear_prevalidation_result_cache() -> None:
        ClassifierActionsManager._invalidate_after_prevalidation_policy_change()

    @staticmethod
    def get_prevalidation_cache_statistics() -> tuple[int, int, int]:
        """
        Approximate in-memory footprint of the session dict plus file buckets,
        and counts of unique cached media paths and their parent directories.

        Returns:
            ``(estimated_bytes, n_cached_media_paths, n_parent_directories)``
        """
        total = sys.getsizeof(ClassifierActionsManager.prevalidated_cache)
        for path, val in ClassifierActionsManager.prevalidated_cache.items():
            total += sys.getsizeof(path) + sys.getsizeof(val)

        total += estimate_file_buckets_map_overhead_bytes()
        for media_key, bucket in iter_file_buckets():
            total += sys.getsizeof(media_key) + bucket.estimated_footprint_bytes()

        norm_paths: set[str] = set()
        for path in ClassifierActionsManager.prevalidated_cache:
            norm_paths.add(FileKeyedInvalidationCache._path_key(path))
        for media_key, bucket in iter_file_buckets():
            if bucket.has_cached_entry():
                norm_paths.add(media_key)

        n_items = len(norm_paths)
        parent_dirs = {os.path.dirname(p) for p in norm_paths if p}
        n_dirs = len(parent_dirs)
        return total, n_items, n_dirs

    @staticmethod
    def invalidate_session_cache_only() -> None:
        """Clear the in-memory prevalidated_cache and signature memo without
        touching the on-disk buckets.

        Use for is_active toggles on global-scoped prevalidations: the bucket
        entries self-invalidate via signature mismatch on next access, so
        explicit bucket eviction is unnecessary and would discard still-valid
        entries in the accident (toggle-off then immediately toggle-on) case.
        """
        logger.info("Prevalidation cache: session-cache + memo cleared (buckets preserved)")
        ClassifierActionsManager.prevalidated_cache.clear()
        ClassifierActionsManager.list_prevalidated_cache.clear()
        set_signature_memo(None)

    @staticmethod
    def invalidate_list_context_cache(*, reason: str = "") -> None:
        """Drop the results cached while browsing file lists, e.g. after the
        file lists of a profile changed. Profiles are part of the policy
        signature, so its memo is recomputed too."""
        if ClassifierActionsManager.list_prevalidated_cache:
            logger.info("Prevalidation cache: file list results cleared — %s", reason)
        ClassifierActionsManager.list_prevalidated_cache.clear()
        set_signature_memo(None)

    @staticmethod
    def invalidate_for_directories(
        directories: set[str], *, evict_buckets: bool = True
    ) -> None:
        """
        Targeted eviction: drop caches only for files whose immediate parent
        directory is in *directories*.

        Does NOT bump the policy epoch, so unaffected buckets remain valid
        in-memory.  Clears the signature memo so subsequent bucket.set()
        calls record the updated policy fingerprint.

        Use this when a profile-scoped prevalidation changes and only the
        affected directories need re-evaluation.  Fall back to
        clear_prevalidation_result_cache() for global-scope changes.

        Pass ``evict_buckets=False`` when only the signature changes (e.g. an
        is_active toggle): stale bucket entries self-invalidate via signature
        mismatch on next access, so explicit eviction is unnecessary and would
        discard still-valid entries for the no-op (accident) case.
        """
        logger.info(
            "Prevalidation cache: targeted eviction for %d dir(s)%s: %s",
            len(directories),
            "" if evict_buckets else " (session cache only)",
            sorted(directories),
        )
        if evict_buckets:
            evacuate_buckets_for_directories(directories)
        norm_dirs = {os.path.normcase(os.path.normpath(d)) for d in directories}
        for path in list(ClassifierActionsManager.prevalidated_cache.keys()):
            if os.path.normcase(os.path.normpath(os.path.dirname(path))) in norm_dirs:
                del ClassifierActionsManager.prevalidated_cache[path]
        # Profile-scoped objects in the list context are scoped by the
        # profile's lists, which a directory eviction can't name.
        ClassifierActionsManager.list_prevalidated_cache.clear()
        set_signature_memo(None)

    @staticmethod
    def get_profile_scope_dirs(obj) -> Optional[set]:
        """
        Return the directory set a profile-scoped prevalidation or
        prevalidation-pipeline is gated to, or ``None`` if it's global (no
        profile). Works for both ``Prevalidation`` and
        ``PrevalidationPipeline`` -- both expose the same
        ``profile``/``profile_name`` attributes, resolved identically by
        ``update_profile_instance()``. Shared so both object kinds compute
        "which directories does this thing affect" the same way.
        """
        if obj.profile is not None and not obj.profile.removed:
            return set(obj.profile.directories)
        if obj.profile_name:
            prof = DirectoryProfile.get_profile_by_name(obj.profile_name)
            # A named profile that doesn't exist scopes the object to nothing.
            return set(prof.directories) if prof else set()
        return None

    @staticmethod
    def invalidate_for_profile_edit(
        old_dirs: Optional[set], new_dirs: Optional[set], *, reason: str = ""
    ) -> None:
        """
        For a DirectoryProfile's own directory-list edit (add/remove a
        directory from the profile) -- evict only the directories whose
        profile membership actually changed: the symmetric difference of
        *old_dirs* and *new_dirs*.

        Symmetric difference, not union, is correct specifically here
        because editing a profile's directory list cannot change any
        prevalidation/pipeline's own matching logic -- only which
        directories that unchanged logic applies to. A directory present in
        both snapshots had an unchanged gating relationship throughout, so
        nothing cached under it could have gone stale. (This is the
        opposite of ``invalidate_for_policy_save`` below, where the
        object's own content may have changed too.)

        Either side being ``None`` means global scope (no profile) and
        forces a full eviction, since a global-scoped prevalidation/pipeline
        can affect any directory.
        """
        # Scopes are given as directories; a profile's file lists aren't,
        # so the session-only file list results are always dropped.
        ClassifierActionsManager.list_prevalidated_cache.clear()
        if old_dirs is None or new_dirs is None:
            logger.info(
                "Prevalidation cache: full eviction — %s (global-scoped prevalidation/pipeline affected)",
                reason,
            )
            ClassifierActionsManager.clear_prevalidation_result_cache()
            return
        affected = old_dirs ^ new_dirs
        if affected:
            logger.info(
                "Prevalidation cache: targeted eviction for changed profile membership — %s",
                reason,
            )
            ClassifierActionsManager.invalidate_for_directories(affected)
        else:
            logger.info(
                "Prevalidation cache: no eviction needed — %s (directory scope unchanged)",
                reason,
            )

    @staticmethod
    def invalidate_for_policy_save(
        old_dirs: Optional[set], new_dirs: Optional[set], *, reason: str = ""
    ) -> None:
        """
        For a prevalidation/pipeline itself being saved (added or modified)
        -- evict the union of its profile-scoped directories before and
        after the edit.

        Union, not symmetric difference, is correct here because the saved
        object's own matching logic may have changed too, not just its
        profile assignment -- any directory it was scoped to *or* is now
        scoped to could have a stale cached result. A freshly added object
        has no prior state, so callers should pass an empty set for
        *old_dirs* in that case.

        Either side being ``None`` means global scope (no profile) and
        forces a full eviction.
        """
        # Scopes are given as directories; a profile's file lists aren't,
        # so the session-only file list results are always dropped.
        ClassifierActionsManager.list_prevalidated_cache.clear()
        if old_dirs is None or new_dirs is None:
            logger.info(
                "Prevalidation cache: full eviction — %s (global-scoped prevalidation/pipeline affected)",
                reason,
            )
            ClassifierActionsManager.clear_prevalidation_result_cache()
            return
        affected = old_dirs | new_dirs
        if affected:
            logger.info(
                "Prevalidation cache: targeted eviction requested — %s", reason
            )
            ClassifierActionsManager.invalidate_for_directories(affected)
        else:
            logger.info(
                "Prevalidation cache: no eviction needed — %s (no directories affected)",
                reason,
            )

    @staticmethod
    def invalidate_for_removal(dirs: Optional[set], *, reason: str = "") -> None:
        """
        For a prevalidation/pipeline being deleted -- evict exactly its own
        profile-scoped directories, or nothing if it was global-scoped
        (removal only narrows the effective scope: no cached result becomes
        wrong when a global rule stops applying).

        *dirs* is the deleted object's own scope, from
        ``get_profile_scope_dirs`` read *before* removal -- ``None`` means it
        was global, an empty set means it was profile-scoped to a profile
        with no directories.
        """
        # Scopes are given as directories; a profile's file lists aren't,
        # so the session-only file list results are always dropped.
        ClassifierActionsManager.list_prevalidated_cache.clear()
        if dirs is None:
            logger.info(
                "Prevalidation cache: no eviction — %s"
                " (global scope narrows, no cached results become stale)",
                reason,
            )
            return
        if dirs:
            logger.info("Prevalidation cache: targeted eviction — %s", reason)
            ClassifierActionsManager.invalidate_for_directories(dirs)
        else:
            logger.info(
                "Prevalidation cache: no eviction needed — %s (no directories affected)",
                reason,
            )

    @staticmethod
    def _prevalidations_post_init():
        """Lazy initialization of prevalidations - called just before first use."""
        if ClassifierActionsManager._prevalidations_initialized:
            return
        temp_prevalidations = ClassifierActionsManager.prevalidations[:]
        for prevalidation in temp_prevalidations:
            try:
                prevalidation.update_profile_instance()
                prevalidation.validate_dirs()
                prevalidation.ensure_prototype_loaded(None)
                prevalidation.validate()
                prevalidation.can_run = True
                prevalidation.initialization_error = None
                prevalidation._blocked_run_logged = False
            except Exception as e:
                prevalidation.can_run = False
                prevalidation.initialization_error = str(e)
                logger.error(
                    _("Prevalidation {0!r} cannot run until fixed (kept in list): {1}").format(prevalidation.name, e)
                )
        # Load ClassifierPipelines (load() also resolves prevalidation
        # pipelines' profiles) for the pipeline loop in prevalidate_media().
        try:
            from Weidr.compare.classifier_pipeline import ClassifierPipelines
            ClassifierPipelines.load()
        except Exception:
            logger.exception(_("Failed to load ClassifierPipelines during post-init"))

        ClassifierActionsManager._prevalidations_initialized = True

    @staticmethod
    def reset_prevalidation_lazy_init() -> None:
        """Call when image classifier registry changes so lazy init re-runs on next prevalidate."""
        ClassifierActionsManager._prevalidations_initialized = False
        ClassifierActionsManager._invalidate_after_prevalidation_policy_change()
    
    @staticmethod
    def is_dynamic_prevalidation_media(path: str) -> bool:
        """Return True if *path* requires dynamic (frame-sampling) prevalidation."""
        path_lower = path.lower()
        return (
            (config.enable_videos and is_video_path_by_extension(path))
            or (config.enable_gifs and path_lower.endswith(".gif"))
            or is_paged_document_path(path)
        )

    @staticmethod
    def gather_sorted_media_paths(directory_paths: List[str]) -> List[tuple]:
        """Resolve directory_paths into (media_path, base_directory) pairs for a
        bulk classifier action run, using each directory's cached sort preference
        (app_info_cache, the same source app_window.py reads when navigating)
        rather than the global config.sort_by default — only the cache knows
        what a given directory's sort was last set to by the user. Falls back
        to config.sort_by when a directory has no cached preference.

        base_directory is the top-level directory_paths entry a file was found
        under, NOT the file's own immediate parent (os.path.dirname) — matching
        prevalidate_media's documented behavior. Recursive listing means an
        already-categorized file from a prior run can be found deep under a
        MOVE target subdirectory; using its own dirname as base_directory would
        make run_action's "already at target" check
        (dirname(media_path) == target) never match, causing it to re-nest into
        target/category/category instead of recognizing it's already in place.

        This is the "gathering" step callers must run before invoking
        ClassifierAction.run(media_paths=...) for any non-prototype-only
        validation; ClassifierAction itself has no directory-walking logic.
        """
        from Weidr.files.file_browser import FileBrowser
        from Weidr.utils.constants import SortBy

        all_paths: List[tuple] = []
        for directory in directory_paths:
            if not Utils.isdir_with_retry(directory):
                logger.warning(_("Directory does not exist: {0}").format(directory))
                continue
            sort_by = config.sort_by
            cached_sort_by = app_info_cache.get(directory, "sort_by", default_val=None)
            if cached_sort_by:
                try:
                    sort_by = (
                        SortBy.get(cached_sort_by)
                        if isinstance(cached_sort_by, str)
                        else cached_sort_by
                    )
                except Exception:
                    logger.warning(
                        _("Invalid cached sort_by {0!r} for {1}, using default").format(cached_sort_by, directory)
                    )
            fb = FileBrowser(directory, recursive=True, sort_by=sort_by)
            fb.set_directory(directory)
            while fb.is_incremental_loading:
                time.sleep(0.05)
            for media_path in fb.get_files():
                all_paths.append((media_path, directory))
        return all_paths

    @staticmethod
    def prevalidate_media(
        media_path,
        get_base_dir_func,
        callbacks: ActionCallbacks,
        force: bool = False,
        early: bool = False,
        get_list_path_func: Optional[Callable[[], Optional[str]]] = None,
        get_record_func: Optional[Callable[[str], Optional[dict]]] = None,
    ) -> Optional[ClassifierActionType]:
        """Run active prevalidations for *media_path* while browsing *base_dir*,
        or the file list *get_list_path_func* returns (see below).

        Gating uses the app's current base directory (from *get_base_dir_func*), not
        the parent folder of *media_path*. Recursive subdirectory listing only
        changes which files appear in the browser; it does not treat each file's
        directory as the effective base for profile or exclusion checks.

        Relevant behavior today:

        - **Directory profile:** If a prevalidation has a profile, it runs only when
          ``base_dir`` is listed in ``profile.directories`` (compared after
          ``DirectoryProfile.normalize_directory``). Files under other folders
          are not skipped on that basis alone. A prevalidation naming a profile
          that does not exist runs nowhere (see ``profile_scope_allows``).

        - **MOVE/COPY into current dir:** MOVE and COPY prevalidations whose target
          (``action_modifier``) equals ``base_dir`` are skipped so files are not
          moved or copied into the directory being browsed.

        - **MOVE/COPY target exclusion:** Each MOVE and COPY prevalidation's target
          directory is recorded in ``directories_to_exclude``. When the user sets
          ``base_dir`` to one of those paths (e.g. a subdirectory that received files
          from an earlier bulk or per-file run on the parent), this function returns
          immediately and no prevalidations run for any media there. That is why
          browsing inside a former move/copy target can appear to skip prevalidation
          entirely.

        - **Idempotent MOVE:** When a match fires but the file is already in the MOVE
          target (``dirname(media_path) == target``), no file I/O runs. That MOVE
          result is stored in ``prevalidated_cache`` and the file bucket (same as
          cache-type actions), so later navigations skip re-running the classifier.

        - **User override:** If *media_path* is present in
          ``user_prevalidation_overrides``, the function returns ``None`` immediately
          and no prevalidation runs. ``force=True`` bypasses this check (and the
          cache) to unconditionally re-evaluate the file.

        - **Early mode** (``early=True``, a slideshow evaluating its next slide
          before reaching it): a matching rule whose action is in
          ``EARLY_DEFERRED_ACTION_TYPES`` is only dry-run, and prevalidation
          pipelines are not run. Either way the result is returned without
          being cached, so the normal call on arrival evaluates the file again
          and executes what was left. Every other matched action executes now.

        - **File list:** While a file list is browsed (*get_list_path_func*
          returns its path), no directory decides what runs: a profile-scoped
          rule or pipeline runs when the list is among its profile's
          ``file_lists``; a MOVE/COPY rule is skipped when its target is the
          file's own directory; ``directories_to_exclude`` doesn't apply,
          since the list selected the file. Results are cached in
          ``list_prevalidated_cache`` per list, for the session only.
          Pipelines read the file's row through *get_record_func*.

        - **List rows:** A result that read a list row (a column condition or
          an LLM question placeholder) is not cached at all; see
          ``_evaluation_cacheable``.

        - **Failing rules:** An exception in one rule doesn't keep the others
          and the pipelines from running. If none of them matches, it is
          raised, so the file doesn't pass as checked, unless the file is an
          image with no decodable content to check.
        """
        list_path = ClassifierActionsManager._list_path_from(get_list_path_func)
        with ClassifierActionsManager.evaluation_lock:
            if list_path is not None:
                return ClassifierActionsManager._prevalidate_listed_media_locked(
                    media_path, list_path, callbacks, force=force, early=early,
                    record_lookup=get_record_func,
                )
            return ClassifierActionsManager._prevalidate_media_locked(
                media_path, get_base_dir_func, callbacks, force=force, early=early
            )

    @staticmethod
    def _list_path_from(get_list_path_func) -> Optional[str]:
        """The browsed list's path, or None when no list is browsed."""
        if get_list_path_func is None:
            return None
        list_path = get_list_path_func()
        return list_path if isinstance(list_path, str) and list_path else None

    @staticmethod
    def _prevalidate_listed_media_locked(
        media_path,
        list_path: str,
        callbacks: ActionCallbacks,
        force: bool = False,
        early: bool = False,
        record_lookup: Optional[Callable[[str], Optional[dict]]] = None,
    ) -> Optional[ClassifierActionType]:
        if not ClassifierActionsManager._prevalidations_initialized:
            ClassifierActionsManager._prevalidations_post_init()
        for lookahead in Lookahead.lookaheads:
            lookahead.run_result = None

        if not force and media_path in ClassifierActionsManager.user_prevalidation_overrides:
            return None

        cache = ClassifierActionsManager.list_prevalidated_cache
        key = (DirectoryProfile.normalize_list_path(list_path), media_path)
        if not force and key in cache:
            return cache[key]

        from Weidr.compare.llm_question import track_llm_calls
        from Weidr.compare.record_values import track_record_use

        with track_llm_calls() as llm_tracker, track_record_use() as record_tracker:
            prevalidation_action, matched_prevalidation, early_result = (
                ClassifierActionsManager._evaluate_prevalidations(
                    media_path, None, callbacks, early, list_path=list_path,
                    record_lookup=record_lookup)
            )
        if early_result is not _NO_EARLY_RESULT:
            return early_result

        if ClassifierActionsManager._evaluation_cacheable(
            llm_tracker, record_tracker, prevalidation_action, matched_prevalidation, media_path
        ):
            cache[key] = prevalidation_action
        else:
            cache.pop(key, None)
        return prevalidation_action

    @staticmethod
    def _prevalidate_media_locked(
        media_path,
        get_base_dir_func,
        callbacks: ActionCallbacks,
        force: bool = False,
        early: bool = False,
    ) -> Optional[ClassifierActionType]:
        # Lazy initialization - ensure prevalidations are initialized before first use
        if not ClassifierActionsManager._prevalidations_initialized:
            ClassifierActionsManager._prevalidations_post_init()

        # Reset lookahead cache for this prevalidate call
        for lookahead in Lookahead.lookaheads:
            lookahead.run_result = None

        base_dir = get_base_dir_func()
        if len(ClassifierActionsManager.directories_to_exclude) > 0 and base_dir in ClassifierActionsManager.directories_to_exclude:
            return None

        if not force and media_path in ClassifierActionsManager.user_prevalidation_overrides:
            return None

        bucket = get_file_bucket_for_media(media_path)
        if not force:
            if media_path in ClassifierActionsManager.prevalidated_cache:
                return ClassifierActionsManager.prevalidated_cache[media_path]

            ok_hit, cached_action = bucket.try_get((media_path,))
            if ok_hit:
                ClassifierActionsManager.prevalidated_cache[media_path] = cached_action
                return cached_action

        from Weidr.compare.llm_question import track_llm_calls
        from Weidr.compare.record_values import track_record_use

        with track_llm_calls() as llm_tracker, track_record_use() as record_tracker:
            prevalidation_action, matched_prevalidation, early_result = (
                ClassifierActionsManager._evaluate_prevalidations(media_path, base_dir, callbacks, early)
            )
        if early_result is not _NO_EARLY_RESULT:
            return early_result

        if ClassifierActionsManager._evaluation_cacheable(
            llm_tracker, record_tracker, prevalidation_action, matched_prevalidation, media_path
        ):
            ClassifierActionsManager.prevalidated_cache[media_path] = prevalidation_action
            pv_sig = ClassifierActionsManager.get_prevalidation_signature()
            bucket.set((media_path,), prevalidation_action, pv_sig)
        else:
            # Non-cacheable action (MOVE, COPY, DELETE) was triggered, or an
            # LLM question went unanswered or got no readable answer -- evict
            # both caches so a stale
            # session-cache entry cannot shadow the cleared bucket on the
            # next evaluation of this path.
            ClassifierActionsManager.prevalidated_cache.pop(media_path, None)
            bucket.clear()
        return prevalidation_action

    @staticmethod
    def _evaluate_prevalidations(media_path, base_dir, callbacks: ActionCallbacks, early: bool,
                                 list_path: Optional[str] = None, record_lookup=None):
        """Run the applicable prevalidations, then pipelines if none matched.
        With *list_path* (a browsed file list), *base_dir* is ignored and
        actions take the file's own directory as their base directory, as in
        a pipeline run over a list.

        Returns (action, matched prevalidation, early result); the early
        result is _NO_EARLY_RESULT unless early mode returns before caching.
        Raises the first rule's exception if nothing matched, unless the
        file is an image that cannot be decoded at all."""
        if list_path is not None:
            base_dir = os.path.dirname(media_path)
            applicable = ClassifierActionsManager.applicable_prevalidations(
                media_path, None, list_path=list_path)
        else:
            applicable = ClassifierActionsManager.applicable_prevalidations(media_path, base_dir)

        def _pipelines():
            if list_path is not None:
                return ClassifierActionsManager.applicable_prevalidation_pipelines(
                    media_path, None, list_path=list_path)
            return ClassifierActionsManager.applicable_prevalidation_pipelines(media_path, base_dir)

        prevalidation_action = None
        matched_prevalidation: Optional[Prevalidation] = None
        first_error: Optional[Exception] = None
        for prevalidation in applicable:
            deferred = early and prevalidation.action in EARLY_DEFERRED_ACTION_TYPES
            try:
                prevalidation_action = prevalidation.run_on_media_path(
                    media_path,
                    callbacks,
                    base_directory=base_dir,
                    dry_run=deferred,
                )
            except Exception as e:
                logger.error(
                    _("Error running prevalidation {0} for {1}: {2}").format(prevalidation.name, media_path, e))
                first_error = first_error or e
                continue
            if prevalidation_action is not None:
                if deferred:
                    return prevalidation_action, None, prevalidation_action
                matched_prevalidation = prevalidation
                break

        if prevalidation_action is None and early:
            if first_error is not None and not is_unreadable_image(media_path):
                raise first_error
            if _pipelines():
                return None, None, None
        elif prevalidation_action is None:
            try:
                from Weidr.compare.classifier_pipeline_runner import run_pipeline
                # Only a browsed list has rows; passed only then.
                record_kwargs = {"record_lookup": record_lookup} if record_lookup is not None else {}
                for pipeline in _pipelines():
                    pipeline_action = run_pipeline(
                        pipeline,
                        media_path,
                        callbacks,
                        base_directory=base_dir,
                        **record_kwargs,
                    )
                    if pipeline_action is not None:
                        prevalidation_action = pipeline_action
                        break
            except Exception:
                logger.exception(_("Error running classifier pipelines for {0}").format(media_path))

        if prevalidation_action is None and first_error is not None and not is_unreadable_image(media_path):
            raise first_error
        return prevalidation_action, matched_prevalidation, _NO_EARLY_RESULT

    @staticmethod
    def peek_session_cached_result(media_path: str) -> tuple[bool, Optional[ClassifierActionType]]:
        """``(hit, action)`` from the in-memory result cache, without running
        or initializing anything."""
        if media_path in ClassifierActionsManager.prevalidated_cache:
            return True, ClassifierActionsManager.prevalidated_cache[media_path]
        return False, None

    @staticmethod
    def applicable_prevalidations(media_path: str, base_dir: Optional[str], *,
                                  list_path: Optional[str] = None) -> List['Prevalidation']:
        """Prevalidations that would run for *media_path* while browsing *base_dir*,
        or the file list *list_path*, in evaluation order (gating as described
        on :meth:`prevalidate_media`)."""
        if list_path is not None:
            media_dir = DirectoryProfile.normalize_directory(os.path.dirname(media_path))
            return [
                prevalidation for prevalidation in ClassifierActionsManager.prevalidations
                if prevalidation.is_active and prevalidation.can_run
                and not (prevalidation.is_move_action()
                         and DirectoryProfile.normalize_directory(prevalidation.action_modifier) == media_dir)
                and ClassifierActionsManager.list_scope_allows(prevalidation, list_path)
                and prevalidation.media_type_allowed(media_path)
            ]
        normalized_base_dir = DirectoryProfile.normalize_directory(base_dir)
        return [
            prevalidation for prevalidation in ClassifierActionsManager.prevalidations
            if prevalidation.is_active and prevalidation.can_run
            and not (prevalidation.is_move_action() and prevalidation.action_modifier == base_dir)
            and ClassifierActionsManager.profile_scope_allows(prevalidation, normalized_base_dir)
            and prevalidation.media_type_allowed(media_path)
        ]

    @staticmethod
    def applicable_prevalidation_pipelines(media_path: str, base_dir: Optional[str], *,
                                           list_path: Optional[str] = None) -> list:
        """Prevalidation pipelines that would run for *media_path* while
        browsing *base_dir*, or the file list *list_path*."""
        from Weidr.compare.classifier_pipeline import ClassifierPipelines
        if list_path is not None:
            return [
                pipeline for pipeline in ClassifierPipelines.get_prevalidation_pipelines()
                if pipeline.is_active
                and ClassifierActionsManager.list_scope_allows(pipeline, list_path)
                and pipeline.media_type_allowed(media_path)
            ]
        normalized_base_dir = DirectoryProfile.normalize_directory(base_dir)
        return [
            pipeline for pipeline in ClassifierPipelines.get_prevalidation_pipelines()
            if pipeline.is_active
            and ClassifierActionsManager.profile_scope_allows(pipeline, normalized_base_dir)
            and pipeline.media_type_allowed(media_path)
        ]

    @staticmethod
    def profile_scope_allows(obj, normalized_base_dir: Optional[str]) -> bool:
        """Whether a Prevalidation or PrevalidationPipeline's profile scope
        admits a window browsing *normalized_base_dir* (already passed through
        DirectoryProfile.normalize_directory). Reads only the held profile:
        DirectoryProfile change listeners keep it current.

        No profile_name: global. A profile_name with no held profile (it
        doesn't exist, or was removed): no directory at all.
        """
        if ClassifierActionsManager.profile_scope_unresolved(obj):
            return False
        if obj.profile is None:
            return True
        return obj.profile.contains_normalized_directory(normalized_base_dir)

    @staticmethod
    def list_scope_allows(obj, list_path: str) -> bool:
        """Whether a Prevalidation or PrevalidationPipeline's profile scope
        admits browsing the file list *list_path*: global objects always,
        profile-scoped ones when the list is among their profile's
        ``file_lists``. The profile's directories don't count here."""
        if ClassifierActionsManager.profile_scope_unresolved(obj):
            return False
        if obj.profile is None:
            return True
        return obj.profile.contains_file_list(list_path)

    @staticmethod
    def profile_scope_unresolved(obj) -> bool:
        """Whether *obj* names a profile it doesn't hold (missing or removed),
        which scopes it to no directory."""
        profile = obj.profile
        if profile is None:
            return bool(obj.profile_name)
        return profile.removed

    @staticmethod
    def has_move_prevalidation_for_base_dir(base_dir: str) -> bool:
        """True when an active MOVE/COPY prevalidation would run while browsing
        *base_dir*, applying the same gates as prevalidate_media().

        Media already inside such a rule's target (or any subdirectory where it
        matches) is skipped when browsing recursively. Safe to call before the
        lazy prevalidation init: the profile is resolved by name here.
        """
        if base_dir in ClassifierActionsManager.directories_to_exclude:
            return False
        for prevalidation in ClassifierActionsManager.prevalidations:
            if not (prevalidation.is_active and prevalidation.can_run and prevalidation.is_move_action()):
                continue
            if prevalidation.action_modifier == base_dir:
                continue
            profile = prevalidation.profile
            if profile is None and prevalidation.profile_name:
                profile = DirectoryProfile.get_profile_by_name(prevalidation.profile_name)
                if profile is None:
                    continue  # named profile missing: runs nowhere
            if profile is not None and not profile.contains_directory(base_dir):
                continue
            return True
        return False

    @staticmethod
    def advise_media(media_path: str, base_dir: Optional[str] = None) -> tuple[Optional[ClassifierActionType], Optional[str]]:
        """Dry-run prevalidations for a file shown outside the current browsing
        context (related image / temp media canvas).

        *base_dir* is the base directory of the **originating window** (where
        the request came from), not the file's parent directory.

        Unlike prevalidate_media:

        - **The file's own directory is never gated** — it is unrelated to any
          window's base_dir.
        - **Originating-context gating is respected** — when browsing the
          requesting window would run no prevalidations, the advisory doesn't
          either: a *base_dir* in ``directories_to_exclude`` returns no
          advisory, and per-prevalidation profile directories and the
          MOVE-target == base_dir exclusion apply exactly as in
          prevalidate_media. With no *base_dir* available, all prevalidations
          are considered except those naming a profile that does not exist.
        - **No execution** — matches are evaluated with ``dry_run=True``; no
          file I/O, callbacks, FileAction history, or marks.
        - **No caching** — neither ``prevalidated_cache`` nor the file buckets
          are read or written; a cached result would imply the action was
          handled when nothing ran.
        - **User overrides are respected** — an overridden file returns no
          advisory.

        Returns ``(would_be_action, prevalidation_or_pipeline_name)``, or
        ``(None, None)`` when nothing matches. The caller decides how to warn
        the user before displaying the file.
        """
        with ClassifierActionsManager.evaluation_lock:
            return ClassifierActionsManager._advise_media_locked(media_path, base_dir)

    @staticmethod
    def _advise_media_locked(media_path: str, base_dir: Optional[str]) -> tuple[Optional[ClassifierActionType], Optional[str]]:
        if not ClassifierActionsManager._prevalidations_initialized:
            ClassifierActionsManager._prevalidations_post_init()

        for lookahead in Lookahead.lookaheads:
            lookahead.run_result = None

        if media_path in ClassifierActionsManager.user_prevalidation_overrides:
            return None, None

        if base_dir and base_dir in ClassifierActionsManager.directories_to_exclude:
            return None, None

        no_op_callbacks = ActionCallbacks()
        normalized_base_dir = DirectoryProfile.normalize_directory(base_dir)
        for prevalidation in ClassifierActionsManager.prevalidations:
            if prevalidation.is_active and prevalidation.can_run:
                if base_dir:
                    if prevalidation.is_move_action() and prevalidation.action_modifier == base_dir:
                        continue
                    if not ClassifierActionsManager.profile_scope_allows(prevalidation, normalized_base_dir):
                        continue
                elif ClassifierActionsManager.profile_scope_unresolved(prevalidation):
                    continue
                if not prevalidation.media_type_allowed(media_path):
                    continue
                try:
                    action = prevalidation.run_on_media_path(
                        media_path,
                        no_op_callbacks,
                        base_directory=None,
                        dry_run=True,
                    )
                except Exception:
                    logger.exception(
                        _("Error dry-running prevalidation {0} for {1}").format(prevalidation.name, media_path)
                    )
                    continue
                if action is not None:
                    return action, prevalidation.name

        try:
            from Weidr.compare.classifier_pipeline import ClassifierPipelines
            from Weidr.compare.classifier_pipeline_runner import run_pipeline
            for pipeline in ClassifierPipelines.get_prevalidation_pipelines():
                if not pipeline.is_active:
                    continue
                if base_dir:
                    if not ClassifierActionsManager.profile_scope_allows(pipeline, normalized_base_dir):
                        continue
                elif ClassifierActionsManager.profile_scope_unresolved(pipeline):
                    continue
                if not pipeline.media_type_allowed(media_path):
                    continue
                action = run_pipeline(
                    pipeline,
                    media_path,
                    no_op_callbacks,
                    base_directory=None,
                    dry_run=True,
                )
                if action is not None:
                    return action, pipeline.name
        except Exception:
            logger.exception(_("Error dry-running classifier pipelines for {0}").format(media_path))

        return None, None

    @staticmethod
    def is_exempt_from_direct_display_check(media_path: str) -> bool:
        """True when advisory prevalidation should be skipped for *media_path*.

        Exemptions:

        - the file's name matches the first file of any of the last 100
          move/copy actions — the same test for both initiators, for different
          reasons: a manual move implies the file was displayable in its
          original context (movable means it was not skippable), and an auto
          move means it was already skipped once (warning again would force a
          double skip);
        - the file sits in a known prevalidation MOVE/COPY target directory
          (parity with the normal flow, which never prevalidates inside
          ``directories_to_exclude``).
        """
        from Weidr.files.file_action import FileAction

        if FileAction.was_recently_actioned(media_path):
            return True
        media_dir = os.path.normcase(os.path.normpath(os.path.dirname(media_path)))
        return any(
            os.path.normcase(os.path.normpath(d)) == media_dir
            for d in ClassifierActionsManager.directories_to_exclude
        )

    @staticmethod
    def _evaluation_cacheable(llm_tracker, record_tracker, action, matched_prevalidation,
                              media_path: str) -> bool:
        """Whether a prevalidation result may be cached: the one place that
        decides. Not when an LLM question went unanswered or got a refusal
        or an unclear reply, or text recognition failed (the next pass may
        get an answer), nor when the
        result read a list row (the same file can come out differently in
        another list or without one; a key with list path and row could
        replace this), nor for actions that moved the file away."""
        if not llm_tracker.cacheable or record_tracker.used:
            return False
        return ClassifierActionsManager._should_persist_prevalidation_cache(
            action, matched_prevalidation, media_path)

    @staticmethod
    def _should_persist_prevalidation_cache(
        action: Optional[ClassifierActionType],
        matched_prevalidation: Optional[Prevalidation],
        media_path: str,
    ) -> bool:
        if action is None or action.is_cache_type():
            return True
        if (
            action == ClassifierActionType.MOVE
            and matched_prevalidation is not None
            and matched_prevalidation.action_modifier
            and os.path.normpath(os.path.dirname(media_path))
                == os.path.normpath(matched_prevalidation.action_modifier)
        ):
            return True
        return False
    
    @staticmethod
    def get_profile_usage(profile_name: str) -> dict:
        """
        Get information about what's using a profile by checking the actual lists.

        Matches by object identity (``.profile is profile``) as well as by
        name, so a reference survives an in-place profile rename
        (``DirectoryProfile.update_profile()`` mutates the same object;
        ``Prevalidation``/``PrevalidationPipeline`` resolve ``.profile`` to
        that live object, but only refresh their own ``.profile_name``
        string when explicitly re-saved).

        Returns:
            Dictionary with keys:
            - 'prevalidations': names of prevalidations using this profile
            - 'pipelines': names of prevalidation pipelines using this profile
            - 'classifier_actions': names of classifier actions that have this profile as their last used profile
        """
        profile = DirectoryProfile.get_profile_by_name(profile_name)

        def _references(obj) -> bool:
            return (profile is not None and obj.profile is profile) or obj.profile_name == profile_name

        prevalidation_names = [
            pv.name for pv in ClassifierActionsManager.prevalidations if _references(pv)
        ]

        from Weidr.compare.classifier_pipeline import ClassifierPipelines
        pipeline_names = [
            p.name for p in ClassifierPipelines.get_prevalidation_pipelines() if _references(p)
        ]

        # Check classifier actions for last used profile matching profile name
        classifier_action_names = [
            ca.name for ca in ClassifierActionsManager.classifier_actions
            if ca._last_used_profile and ca._last_used_profile == profile_name
        ]

        return {
            'prevalidations': prevalidation_names,
            'pipelines': pipeline_names,
            'classifier_actions': classifier_action_names
        }

    @staticmethod
    def can_remove_profile(profile_name: str) -> tuple[bool, List[str]]:
        """
        Check if a profile can be safely removed.

        Returns:
            Tuple of (can_remove, warnings)
            - can_remove: True if profile can be removed
            - warnings: List of warning messages
        """
        usage = ClassifierActionsManager.get_profile_usage(profile_name)
        warnings = []

        if usage['prevalidations']:
            warnings.append(_("prevalidations: {0}").format(", ".join(usage['prevalidations'])))

        if usage['pipelines']:
            warnings.append(_("pipelines: {0}").format(", ".join(usage['pipelines'])))

        if usage['classifier_actions']:
            warnings.append(_("classifier actions (last used profile): {0}").format(
                ", ".join(usage['classifier_actions'])))

        return (len(warnings) == 0, warnings)
    
    @staticmethod
    def remove_profile(profile_name: str) -> bool:
        """
        Remove a profile after checking usage.
        
        Args:
            profile_name: Name of the profile to remove
            
        Returns:
            True if profile was removed, False if removal was prevented
        """
        # Find the profile
        profile = DirectoryProfile.get_profile_by_name(profile_name)
        if profile is None:
            logger.error(_("Profile {0} not found").format(profile_name))
            return False
        
        # Check if it can be removed
        can_remove, warnings = ClassifierActionsManager.can_remove_profile(profile_name)
        
        if warnings:
            # Removal is allowed; references to the profile fail closed.
            logger.warning(_("Profile {0} is used by: {1}").format(profile_name, "; ".join(warnings)))
        
        # Listeners (on_directory_profile_changed) unbind the references.
        DirectoryProfile.remove_profile(profile)
        return True
    
    @staticmethod
    def on_directory_profile_changed(event: str, profile: DirectoryProfile, old_name: Optional[str] = None) -> None:
        """Rebind the prevalidations and prevalidation pipelines that reference
        *profile* after it was added, removed or renamed (a DirectoryProfile
        change listener), so gating never has to look profiles up by name.

        - renamed: references follow the object and take its new name.
        - removed: references keep the name and drop the object, so they run
          nowhere until a profile of that name exists again.
        - added: references to that name bind to the new object.

        Cached results for the directories whose gating changed are evicted.
        """
        from Weidr.compare.classifier_pipeline import ClassifierPipelines, PrevalidationPipeline
        holders = list(ClassifierActionsManager.prevalidations) + list(
            ClassifierPipelines.get_prevalidation_pipelines()
        )
        changed = []
        affected_dirs: set = set()
        for obj in holders:
            if event == PROFILE_RENAMED:
                if obj.profile is profile or (old_name and obj.profile_name == old_name):
                    obj.profile = profile
                    obj.profile_name = profile.name
                    changed.append(obj)
            elif event == PROFILE_REMOVED:
                if obj.profile is profile or (obj.profile is None and obj.profile_name == profile.name):
                    obj.profile = None
                    obj.profile_name = profile.name
                    affected_dirs |= set(profile.directories)
                    changed.append(obj)
            elif event == PROFILE_ADDED:
                if obj.profile_name == profile.name and obj.profile is not profile:
                    if obj.profile is not None:
                        affected_dirs |= set(obj.profile.directories)
                    obj.profile = profile
                    affected_dirs |= set(profile.directories)
                    changed.append(obj)
        # Profiles are part of the policy signature. Recomputing it keeps the
        # disk cache's stored signature matching what the next start computes;
        # a stale memo would make that start discard the whole disk cache.
        set_signature_memo(None)
        if not changed:
            return
        ClassifierActionsManager.invalidate_list_context_cache(
            reason=f"profile '{profile.name}' {event}")

        names = ", ".join(obj.name for obj in changed)
        if event == PROFILE_REMOVED:
            logger.warning(_("Profile {0} was removed. These prevalidations and pipelines are "
                             "scoped to it and will not run until it exists again or they are saved with "
                             "another profile: {1}").format(profile.name, names))
        elif event == PROFILE_RENAMED:
            logger.info(_("Profile {0} renamed to {1}; updated: {2}").format(
                old_name, profile.name, names))
        else:
            logger.info(_("Profile {0} added; now applies to: {1}").format(profile.name, names))

        if affected_dirs:
            ClassifierActionsManager.invalidate_for_directories(affected_dirs)
        if any(isinstance(obj, PrevalidationPipeline) for obj in changed):
            # Pipelines are reloaded from storage (e.g. when the Pipelines tab
            # opens), which would bring back a stale profile_name.
            try:
                ClassifierPipelines.store()
            except Exception:
                logger.exception(_("Could not store pipelines after a profile change."))

    @staticmethod
    def get_prevalidation_by_name(name: str) -> 'Prevalidation':
        """Get a prevalidation by name. Returns None if not found."""
        for prevalidation in ClassifierActionsManager.prevalidations:
            if name == prevalidation.name:
                return prevalidation
        return None

    @staticmethod
    def get_classifier_action_by_name(name: str) -> 'ClassifierAction':
        """Get a classifier action by name. Returns None if not found."""
        for classifier_action in ClassifierActionsManager.classifier_actions:
            if name == classifier_action.name:
                return classifier_action
        return None
    
    @staticmethod
    def load_prevalidations():
        """Load prevalidations from app cache (disk persistence).

        Does **not** evict prevalidation result caches: restoring the same session
        from disk is not a policy change. Call ``clear_prevalidation_result_cache``
        (or targeted eviction) after user edits that change outcomes.
        """
        # Load lookaheads first
        for lookahead_dict in list(app_info_cache.get_meta("recent_lookaheads", default_val=[])):
            lookahead = Lookahead.from_dict(lookahead_dict)
            # Check if lookahead already exists - if so, use existing one; otherwise add it
            existing = Lookahead.get_lookahead_by_name(lookahead.name)
            if existing is None:
                Lookahead.lookaheads.append(lookahead)
            # If it exists, we silently use the existing lookahead (no error)

        # Load profiles
        for profile_dict in list(app_info_cache.get_meta("recent_profiles", default_val=[])):
            profile = DirectoryProfile.from_dict(profile_dict)
            # Check if profile already exists - if so, use existing one; otherwise add it
            existing = DirectoryProfile.get_profile_by_name(profile.name)
            if existing is None:
                DirectoryProfile.add_profile(profile)
            # If it exists, we silently use the existing profile (no error)

        for prevalidation_dict in list(app_info_cache.get_meta("recent_prevalidations", default_val=[])):
            prevalidation: Prevalidation = Prevalidation.from_dict(prevalidation_dict)
            # Post-init methods (update_profile_instance, validate_dirs, ensure_prototype_loaded)
            # are called lazily in _ensure_prevalidations_initialized() just before first use
            if prevalidation not in ClassifierActionsManager.prevalidations:
                ClassifierActionsManager.prevalidations.append(prevalidation)

                # Build directories_to_exclude from loaded prevalidations
                if (
                    prevalidation.is_move_action()
                    and prevalidation.action_modifier
                    and prevalidation.action_modifier not in ClassifierActionsManager.directories_to_exclude
                ):
                    ClassifierActionsManager.directories_to_exclude.append(prevalidation.action_modifier)

        set_signature_memo(None)

    @staticmethod
    def store_prevalidations():
        """Store prevalidations to cache."""
        # Store lookaheads
        lookahead_dicts = []
        for lookahead in Lookahead.lookaheads:
            lookahead_dicts.append(lookahead.to_dict())
        app_info_cache.set_meta("recent_lookaheads", lookahead_dicts)

        # Store profiles
        profile_dicts = []
        for profile in DirectoryProfile.directory_profiles:
            profile_dicts.append(profile.to_dict())
        app_info_cache.set_meta("recent_profiles", profile_dicts)

        prevalidation_dicts = []
        for prevalidation in ClassifierActionsManager.prevalidations:
            prevalidation_dicts.append(prevalidation.to_dict())
        app_info_cache.set_meta("recent_prevalidations", prevalidation_dicts)

    @staticmethod
    def load_classifier_actions():
        """Load classifier actions from app cache (disk persistence).

        Does **not** evict prevalidation result caches; see :meth:`load_prevalidations`.
        """
        for classifier_action_dict in list(app_info_cache.get_meta("recent_classifier_actions", default_val=[])):
            classifier_action: ClassifierAction = ClassifierAction.from_dict(classifier_action_dict)
            try:
                classifier_action.validate_dirs()
                classifier_action.validate()
                classifier_action.can_run = True
                classifier_action.initialization_error = None
                classifier_action._blocked_run_logged = False
            except Exception as e:
                classifier_action.can_run = False
                classifier_action.initialization_error = str(e)
                logger.error(
                    _("Classifier action {0!r} cannot run until fixed (kept in list): {1}").format(classifier_action.name, e)
                )
            if classifier_action not in ClassifierActionsManager.classifier_actions:
                ClassifierActionsManager.classifier_actions.append(classifier_action)

        set_signature_memo(None)

    @staticmethod
    def store_classifier_actions():
        """Store classifier actions to cache."""
        classifier_action_dicts = []
        for classifier_action in ClassifierActionsManager.classifier_actions:
            classifier_action_dicts.append(classifier_action.to_dict())
        app_info_cache.set_meta("recent_classifier_actions", classifier_action_dicts)


def _on_directory_profile_changed(event, profile, old_name=None) -> None:
    # Looked up at call time so tests can patch the static method.
    ClassifierActionsManager.on_directory_profile_changed(event, profile, old_name)


DirectoryProfile.add_change_listener(_on_directory_profile_changed)
