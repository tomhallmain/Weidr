"""Tests for editing LLM classifier entries in image_classifier_models and
for their mark in classifier pickers (K-11, K-12)."""

import pytest

from Weidr.image.image_classifier_manager import image_classifier_manager
from Weidr.image.llm_classifier_entries import (
    format_category_lines,
    is_llm_entry,
    parse_category_lines,
    remove_entry,
    upsert_entry,
)
from Weidr.utils.translations import _

LLM = {"model_name": "pets", "backend": "llm", "model_categories": ["cat", "dog"]}
ONNX = {"model_name": "nsfw", "backend": "onnx", "model_location": "/m.onnx", "model_categories": ["a", "b"]}


def test_category_lines_round_trip():
    categories, descriptions = parse_category_lines("cat: a domestic cat\n\ndog\ncat: again\n  bird :  small: flies ")
    assert categories == ["cat", "dog", "bird"]
    assert descriptions == {"cat": "a domestic cat", "bird": "small: flies"}
    assert parse_category_lines(format_category_lines(categories, descriptions)) == (categories, descriptions)


def test_is_llm_entry():
    assert is_llm_entry(LLM) and not is_llm_entry(ONNX) and not is_llm_entry(None)


def test_upsert_replaces_renames_and_appends():
    entries = [ONNX, LLM]
    renamed = dict(LLM, model_name="animals")
    assert upsert_entry(entries, renamed, "pets") == [ONNX, renamed]
    new = dict(LLM, model_name="other")
    assert upsert_entry(entries, new) == [ONNX, LLM, new]


@pytest.mark.parametrize("entry, original", [(dict(LLM, model_name="nsfw"), "pets"), (dict(ONNX, model_name="pets"), "")])
def test_upsert_refuses_a_name_of_the_other_kind(entry, original):
    with pytest.raises(ValueError):
        upsert_entry([ONNX, LLM], entry, original)


def test_remove_entry():
    assert remove_entry([ONNX, LLM], "pets") == [ONNX]


def test_selection_label_marks_llm_classifiers():
    image_classifier_manager.add_classifier_metadata(dict(LLM))
    try:
        assert image_classifier_manager.selection_label("pets") == _("{0} (LLM)").format("pets")
        assert image_classifier_manager.selection_label("unknown") == "unknown"
    finally:
        image_classifier_manager.remove_classifier_metadata("pets")
