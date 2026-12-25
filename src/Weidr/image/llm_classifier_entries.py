"""LLM classifier entries in config.image_classifier_models, as the model
manager's "LLM Classifiers" tab edits them. The other tabs share the list
and must keep these entries."""

from __future__ import annotations

from typing import Any, Optional

from Weidr.image.image_classifier_model_config import LLM_BACKEND
from Weidr.utils.translations import _

CATEGORY_SEPARATOR = ":"


def is_llm_entry(entry: Any) -> bool:
    return isinstance(entry, dict) and str(entry.get("backend") or "").strip().lower() == LLM_BACKEND


def parse_category_lines(text: str) -> tuple[list[str], dict[str, str]]:
    """One category per line, "name" or "name: description". Blank lines
    and repeated names are skipped."""
    categories: list[str] = []
    descriptions: dict[str, str] = {}
    for line in (text or "").splitlines():
        name, _sep, description = line.partition(CATEGORY_SEPARATOR)
        name = name.strip()
        if not name or name in categories:
            continue
        categories.append(name)
        if description.strip():
            descriptions[name] = description.strip()
    return categories, descriptions


def format_category_lines(categories: list[str], descriptions: Optional[dict[str, str]]) -> str:
    descriptions = descriptions or {}
    return "\n".join(
        f"{name}{CATEGORY_SEPARATOR} {descriptions[name]}" if descriptions.get(name) else name
        for name in categories
    )


def upsert_entry(entries: list[dict], entry: dict, original_name: str = "") -> list[dict]:
    """*entries* with *entry* in place of the one named *original_name*
    (or of its own name). Raises ValueError when the name belongs to an
    entry of the other kind (LLM vs. installed model), which would
    otherwise be overwritten from a tab that does not show it."""
    name = str(entry.get("model_name") or "").strip()
    original_name = (original_name or "").strip()
    for existing in entries:
        existing_name = str(existing.get("model_name") or "").strip()
        if existing_name == name and existing_name != original_name and is_llm_entry(existing) != is_llm_entry(entry):
            raise ValueError(_("A classifier named \"{0}\" already exists.").format(name))
    updated: list[dict] = []
    placed = False
    for existing in entries:
        existing_name = str(existing.get("model_name") or "").strip()
        if existing_name in (name, original_name) and existing_name:
            if not placed:
                updated.append(entry)
                placed = True
            continue
        updated.append(existing)
    if not placed:
        updated.append(entry)
    return updated


def remove_entry(entries: list[dict], name: str) -> list[dict]:
    return [e for e in entries if str(e.get("model_name") or "").strip() != name]


def format_groups(groups: Any) -> str:
    """Positive groups as edited in one line: "a,b; c"."""
    if not isinstance(groups, list):
        return ""
    out: list[str] = []
    for group in groups:
        if isinstance(group, list):
            cats = [str(c).strip() for c in group if str(c).strip()]
            if cats:
                out.append(",".join(cats))
    return "; ".join(out)


def parse_groups(text: str) -> list[list[str]]:
    groups: list[list[str]] = []
    for raw_group in (text or "").split(";"):
        cats = [c.strip() for c in raw_group.split(",") if c.strip()]
        if cats:
            groups.append(cats)
    return groups


def parse_names(text: str) -> list[str]:
    """A comma-separated list of category names."""
    return [c.strip() for c in (text or "").split(",") if c.strip()]
