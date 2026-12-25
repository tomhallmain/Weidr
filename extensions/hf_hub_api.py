from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Optional

from Weidr.utils.constants import HfHubModelTask, HfHubSortDirection, HfHubSortOption
from Weidr.utils.logging_setup import get_logger

logger = get_logger("image_to_prompt.model_download")

# Reduce known HF Hub console noise on Windows/non-symlink setups and repeated cached fetches.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

def ensure_hf_file(repo_id: str, filename: str, cache_dir: str | None = None) -> str:
    """Download one file from Hugging Face Hub if missing and return its path.

    When ``cache_dir`` is None, Hugging Face default cache resolution is used
    (e.g. HF_HOME / HUGGINGFACE_HUB_CACHE / user .cache locations).
    """
    try:
        from huggingface_hub import hf_hub_download
    except Exception as e:
        raise RuntimeError(
            "huggingface_hub is required for automatic model download. "
            "Install with: pip install huggingface_hub"
        ) from e

    logger.info(f"Ensuring HF file: {repo_id}/{filename}")
    kwargs = {
        "repo_id": repo_id,
        "filename": filename,
    }
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    return hf_hub_download(
        **kwargs,
    )


def ensure_hf_snapshot(
    repo_id: str,
    allow_patterns: list[str] | None = None,
    cache_dir: str | None = None,
) -> str:
    """Download a repo snapshot subset from Hugging Face Hub and return local dir.

    When ``cache_dir`` is None, Hugging Face default cache resolution is used
    (e.g. HF_HOME / HUGGINGFACE_HUB_CACHE / user .cache locations).
    """
    try:
        from huggingface_hub import snapshot_download
    except Exception as e:
        raise RuntimeError(
            "huggingface_hub is required for automatic model download. "
            "Install with: pip install huggingface_hub"
        ) from e

    logger.info(f"Ensuring HF snapshot: {repo_id}")
    kwargs = {
        "repo_id": repo_id,
        "allow_patterns": allow_patterns,
    }
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    return snapshot_download(**kwargs)


@dataclass(slots=True)
class HfModelSearchResult:
    repo_id: str
    task: str
    downloads: int
    likes: int
    license: str
    gated: bool
    private: bool
    tags: list[str]
    created_at: str
    last_modified: str


class HfHubApiBackend:
    """Hugging Face Hub API backend for model search + download."""

    KNOWN_MEDIA_TASKS = HfHubModelTask.api_values()

    def __init__(self):
        try:
            from huggingface_hub import HfApi
        except Exception as e:
            raise RuntimeError(
                "huggingface_hub is required for HF Hub search. "
                "Install with: pip install huggingface_hub"
            ) from e
        self._api = HfApi()

    @staticmethod
    def _safe_list(v: Any) -> list[str]:
        if not v:
            return []
        if isinstance(v, list):
            return [str(x) for x in v]
        return [str(v)]

    @staticmethod
    def _to_int(v: Any) -> int:
        try:
            return int(v or 0)
        except Exception:
            return 0

    @staticmethod
    def _extract_unexpected_kwarg(error: TypeError) -> str:
        msg = str(error)
        m = re.search(r"unexpected keyword argument '([^']+)'", msg)
        return str(m.group(1)) if m else ""

    def _build_task_filter(self, task_value: str):
        """Build a task filter object when supported by hub version."""
        if not task_value:
            return None
        try:
            from huggingface_hub import ModelFilter
        except Exception:
            return task_value
        try:
            return ModelFilter(task=task_value)
        except Exception:
            return task_value

    def _list_models_compat(self, kwargs: dict[str, Any]):
        """Call list_models with graceful fallback for older hub versions."""
        call_kwargs = dict(kwargs)
        # Keep retrying by removing unsupported args reported by TypeError.
        for _ in range(8):
            try:
                return self._api.list_models(**call_kwargs)
            except TypeError as e:
                bad_kw = self._extract_unexpected_kwarg(e)
                if not bad_kw:
                    raise
                if bad_kw in call_kwargs:
                    call_kwargs.pop(bad_kw, None)
                    continue
                # Sometimes old versions fail on nested args (e.g. filter object shape).
                if bad_kw == "task":
                    call_kwargs.pop("task", None)
                    call_kwargs.pop("filter", None)
                    continue
                raise
        return self._api.list_models(**call_kwargs)

    def search_models(
        self,
        query: str = "",
        *,
        task: Optional[str | HfHubModelTask] = None,
        known_task_only: bool = True,
        limit: int = 100,
        sort: str | HfHubSortOption = HfHubSortOption.DOWNLOADS,
        direction: int | HfHubSortDirection = HfHubSortDirection.DESCENDING,
        include_gated: bool = True,
    ) -> list[HfModelSearchResult]:
        """Search models on HF Hub with metadata useful for UI filtering."""
        sort_value = sort.value if isinstance(sort, HfHubSortOption) else str(sort)
        direction_value = direction.value if isinstance(direction, HfHubSortDirection) else int(direction)
        if isinstance(task, HfHubModelTask):
            task_value = task.value
        else:
            task_value = str(task or "")

        logger.info(
            "Searching HF models: query=%s task=%s limit=%s sort=%s direction=%s",
            query, task_value, limit, sort_value, direction_value,
        )
        list_models_kwargs: dict[str, Any] = {
            "search": (query or None),
            "sort": sort_value,
            "direction": direction_value,
            "full": True,
            "limit": limit,
        }
        if task_value:
            # Prefer modern ModelFilter path, fallback handled in _list_models_compat.
            list_models_kwargs["filter"] = self._build_task_filter(task_value)
        model_iter = self._list_models_compat(list_models_kwargs)

        results: list[HfModelSearchResult] = []
        for m in model_iter:
            gated = bool(getattr(m, "gated", False))
            if gated and not include_gated:
                continue
            tags = self._safe_list(getattr(m, "tags", []))
            pipeline_tag = getattr(m, "pipeline_tag", "") or ""
            # If server-side task filtering is unavailable in current hub version,
            # keep a client-side fallback.
            if task_value and pipeline_tag != task_value and task_value not in tags:
                continue
            if known_task_only and not task_value and pipeline_tag not in self.KNOWN_MEDIA_TASKS:
                continue
            license_tag = ""
            for t in tags:
                if str(t).startswith("license:"):
                    license_tag = str(t).split(":", 1)[1]
                    break
            results.append(
                HfModelSearchResult(
                    repo_id=str(getattr(m, "id", "")),
                    task=str(pipeline_tag),
                    downloads=self._to_int(getattr(m, "downloads", 0)),
                    likes=self._to_int(getattr(m, "likes", 0)),
                    license=license_tag or "unknown",
                    gated=gated,
                    private=bool(getattr(m, "private", False)),
                    tags=tags,
                    created_at=str(getattr(m, "created_at", "") or ""),
                    last_modified=str(getattr(m, "last_modified", "") or ""),
                )
            )
        return results

    @staticmethod
    def download_file(repo_id: str, filename: str, cache_dir: str | None = None) -> str:
        """Download one file from a model repo (wrapper around ensure_hf_file)."""
        return ensure_hf_file(repo_id=repo_id, filename=filename, cache_dir=cache_dir)

    @staticmethod
    def download_snapshot(
        repo_id: str,
        allow_patterns: list[str] | None = None,
        cache_dir: str | None = None,
    ) -> str:
        """Download a repo snapshot (wrapper around ensure_hf_snapshot)."""
        return ensure_hf_snapshot(
            repo_id=repo_id,
            allow_patterns=allow_patterns,
            cache_dir=cache_dir,
        )

    def list_model_files(self, repo_id: str) -> list[str]:
        """List files in a model repository."""
        info = self._api.model_info(repo_id=repo_id, files_metadata=False)
        siblings = getattr(info, "siblings", []) or []
        out: list[str] = []
        for sibling in siblings:
            filename = str(getattr(sibling, "rfilename", "") or "").strip()
            if filename:
                out.append(filename)
        out.sort(key=str.lower)
        return out

    def get_model_card_text(self, repo_id: str) -> str:
        """Fetch model card content with a graceful fallback."""
        try:
            from huggingface_hub import ModelCard
            card = ModelCard.load(repo_id)
            text = str(getattr(card, "content", "") or "").strip()
            if text:
                return text
        except Exception:
            pass
        try:
            readme_path = ensure_hf_file(repo_id=repo_id, filename="README.md")
            with open(readme_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except Exception as e:
            raise RuntimeError(f"Unable to fetch model card for {repo_id}: {e}") from e

    def has_connection(self) -> bool:
        """Best-effort online check against HF Hub."""
        try:
            _ = list(self._api.list_models(limit=1))
            return True
        except Exception:
            return False

    def is_repo_hosted(self, repo_id: str) -> tuple[bool, str]:
        """Check whether a model repo currently exists on Hugging Face."""
        try:
            self._api.model_info(repo_id=repo_id)
            return True, "repo exists"
        except Exception as e:
            return False, str(e)

    @staticmethod
    def get_default_cache_dir() -> str:
        """Return HF cache directory used by huggingface_hub."""
        try:
            from huggingface_hub.constants import HUGGINGFACE_HUB_CACHE
            return str(HUGGINGFACE_HUB_CACHE)
        except Exception:
            hf_home = os.environ.get("HF_HOME")
            if hf_home:
                return os.path.join(hf_home, "hub")
            return os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub")

    def delete_cached_repo(self, repo_id: str) -> tuple[bool, str, str]:
        """Delete cached revisions for a repo. Returns (deleted, cache_dir, message)."""
        cache_dir = self.get_default_cache_dir()
        try:
            from huggingface_hub import scan_cache_dir
            cache_info = scan_cache_dir()
            matching_revisions: list[str] = []
            for repo in list(getattr(cache_info, "repos", []) or []):
                if str(getattr(repo, "repo_id", "")) != repo_id:
                    continue
                repo_type = str(getattr(repo, "repo_type", "model") or "model")
                if repo_type != "model":
                    continue
                for revision in list(getattr(repo, "revisions", []) or []):
                    commit_hash = str(getattr(revision, "commit_hash", "") or "").strip()
                    if commit_hash:
                        matching_revisions.append(commit_hash)
            if not matching_revisions:
                return False, cache_dir, f"No cached revisions found for {repo_id}"
            strategy = cache_info.delete_revisions(*matching_revisions)
            strategy.execute()
            return True, cache_dir, f"Removed {len(matching_revisions)} cached revision(s) for {repo_id}"
        except Exception as e:
            return False, cache_dir, f"Failed deleting cached repo {repo_id}: {e}"
