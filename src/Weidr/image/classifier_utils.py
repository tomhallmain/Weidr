"""Helpers shared by the image and audio classifier wrappers and backends: raw
model output to probabilities, probabilities to per-category scores, scores to a
single resulting category, and transformers loading (device, processor input
size, weight-loading report, label matching)."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("classifier_utils")


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically-stable softmax."""
    shifted = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically-stable logistic function."""
    e = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def logits_to_probabilities(logits: np.ndarray) -> np.ndarray:
    """Probabilities from logits shaped [batch, N, ...]: softmax over axis 1, or a
    sigmoid when N == 1, where the single value is a binary model's positive logit
    (a softmax over one value is always 1.0)."""
    logits = np.asarray(logits)
    if logits.ndim >= 2 and logits.shape[1] == 1:
        return sigmoid(logits)
    return softmax(logits, axis=1)


def ensure_probabilities(output: np.ndarray) -> np.ndarray:
    """*output* as-is when every value is already in [0, 1]; otherwise it is treated
    as logits (see logits_to_probabilities)."""
    output = np.asarray(output)
    if np.all(output >= 0) and np.all(output <= 1):
        return output
    return logits_to_probabilities(output)


def map_scores_to_categories(
    scores: Sequence[float],
    categories: Sequence[str],
    model_name: str,
    log=logger,
) -> Dict[str, float]:
    """Pair one row of model output with *categories* by position.

    A single score with two categories is a binary model's positive-class
    probability and becomes ``[1 - p, p]``, so the negative category goes first.
    Any other count mismatch logs a warning and maps only the overlapping
    positions; categories past the end of the output get no score.
    """
    flat = np.asarray(scores).reshape(-1)
    if len(flat) == 1 and len(categories) == 2:
        p = float(flat[0])
        return {categories[0]: 1.0 - p, categories[1]: p}
    if len(flat) != len(categories):
        log.warning(
            _("Model {0!r} outputs {1} classes but expected {2}").format(model_name, len(flat), len(categories))
        )
    return {category: float(score) for category, score in zip(categories, flat)}


def top_category(classed_predictions: Dict[str, float], categories: Iterable[str]) -> str:
    """Highest-scoring category among *categories* that received a score; ties go
    to the earliest in *categories*."""
    scored = [c for c in categories if c in classed_predictions]
    if not scored:
        raise ValueError("Model output did not score any configured category")
    return max(scored, key=lambda c: classed_predictions[c])


def derive_neutral_categories_from_positive_groups(
    model_categories: List[str],
    positive_groups: List[List[str]],
) -> List[str]:
    """Categories not present in any positive group (complement of the union of groups)."""
    positive_categories: set[str] = set()
    for group in positive_groups:
        positive_categories.update(group)
    return [cat for cat in model_categories if cat not in positive_categories]


def pick_split_positive(
    classed_predictions: Dict[str, float],
    positive_groups: List[List[str]],
    neutral_categories: List[str],
    severity_order: List[str],
    margin: float,
) -> Optional[Tuple[str, List[str], float]]:
    """Split-positive assignment: among positive groups of two or more categories,
    the one whose combined score beats the aggregate neutral score by more than
    *margin* and is highest. Returns (assigned category, group, combined score), or
    None when no group qualifies. The assigned category is the group's
    highest-scoring category. *severity_order* breaks ties only: an earlier name
    wins when two categories share that top score. A softmax leaves every class
    above 0, so treating any positive score as a hit would always assign the
    first name in *severity_order*."""
    neutral_prob = sum(classed_predictions.get(cat, 0) for cat in neutral_categories)
    best: Optional[Tuple[str, List[str], float]] = None
    best_combined_prob = 0.0
    severity_rank = {cat: index for index, cat in enumerate(severity_order or [])}

    for group_cats in positive_groups:
        if len(group_cats) <= 1:
            continue
        combined_prob = sum(classed_predictions.get(cat, 0) for cat in group_cats)
        if combined_prob > neutral_prob + margin and combined_prob > best_combined_prob:
            best_combined_prob = combined_prob
            picked = min(
                group_cats,
                key=lambda cat: (
                    -classed_predictions.get(cat, 0),
                    severity_rank.get(cat, len(severity_rank)),
                ),
            )
            best = (picked, group_cats, combined_prob)

    if best is None or not best[0]:
        return None
    return best


def format_prediction_line(classed_predictions: Dict[str, float]) -> str:
    """One-line ``name=score`` listing, highest score first, for debug logs."""
    ordered_pairs = sorted(classed_predictions.items(), key=lambda kv: kv[1], reverse=True)
    return ", ".join(f"{name}={score:.6f}" for name, score in ordered_pairs)


def _preview(items: List[str], limit: int = 10) -> str:
    shown = ", ".join(items[:limit])
    return shown + (_(", ... ({0} more)").format(len(items) - limit) if len(items) > limit else "")


def report_weight_loading(loading_info: Dict, model_name: str, log=logger) -> bool:
    """Log a transformers ``from_pretrained(..., output_loading_info=True)`` report.

    Missing or shape-mismatched weights are left randomly initialized, which can
    make a model return near-constant predictions without raising, so they are
    errors. Unexpected checkpoint weights are unused by the model (e.g. a
    pretraining head it drops) and only warned about. Returns True if any error
    was logged.
    """
    def keys(name: str) -> List[str]:
        return sorted(str(k) for k in (loading_info.get(name) or []))

    missing = keys("missing_keys")
    mismatched = keys("mismatched_keys")
    unexpected = keys("unexpected_keys")
    errors = [str(e) for e in loading_info.get("error_msgs") or []]
    errors += [f"{k}: {v}" for k, v in (loading_info.get("conversion_errors") or {}).items()]

    if missing:
        log.error(
            _(
                "Model {0!r}: {1} weights missing from the checkpoint (randomly initialized, "
                "predictions unreliable): {2}"
            ).format(model_name, len(missing), _preview(missing))
        )
    if mismatched:
        log.error(
            _(
                "Model {0!r}: {1} weights have a shape mismatch (randomly initialized, predictions "
                "unreliable): {2}"
            ).format(model_name, len(mismatched), _preview(mismatched))
        )
    if errors:
        log.error(
            _("Model {0!r}: errors while loading weights: {1}").format(model_name, _preview(errors))
        )
    if unexpected:
        log.warning(
            _("Model {0!r}: {1} checkpoint weights unused by the model: {2}").format(model_name, len(unexpected), _preview(unexpected))
        )
    has_errors = bool(missing or mismatched or errors)
    if not has_errors and not unexpected:
        log.info(f"Model {model_name!r}: all weights loaded from the checkpoint")
    return has_errors


def from_pretrained_checked(model_cls, source: str, model_name: str, log=logger, **kwargs):
    """``model_cls.from_pretrained(source, **kwargs)`` with its weight-loading report
    logged (see report_weight_loading)."""
    kwargs.pop("output_loading_info", None)
    model, loading_info = model_cls.from_pretrained(source, output_loading_info=True, **kwargs)
    report_weight_loading(loading_info, model_name, log=log)
    return model


def resolve_torch_device(device: str):
    """``torch.device`` for "auto" (CUDA when available, else CPU); any other value as given."""
    if device == 'auto':
        try:
            import torch
            return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        except ImportError:
            raise ImportError("PyTorch not installed. Install with: pip install torch torchvision")
    return device


def infer_processor_input_shape(processor) -> Tuple[int, int]:
    """(width, height) a transformers image processor resizes to, from its ``size``
    setting; (224, 224) when it can't be read."""
    try:
        size = getattr(processor, "size", None)
        if isinstance(size, dict):
            if "shortest_edge" in size:
                edge = int(size["shortest_edge"])
                return (edge, edge)
            if "height" in size and "width" in size:
                return (int(size["width"]), int(size["height"]))
            if "longest_edge" in size:
                edge = int(size["longest_edge"])
                return (edge, edge)
        if isinstance(size, int):
            return (size, size)
    except Exception:
        pass
    return (224, 224)


def normalize_label(label: str) -> str:
    """Case-insensitive label key: "_" and "-" count as spaces, runs of spaces collapse."""
    return " ".join(str(label).replace("_", " ").replace("-", " ").lower().split())
