"""Tests for LLM classifiers: configuration (K-1, K-2), prompt (K-4),
scores (K-5), answers outside the category set (K-6) and the wrapper's
score cache (K-9)."""

import math
from types import SimpleNamespace

import pytest

from compare.llm_question import track_llm_calls
from extensions.llm import GenerationResult, LLMUnavailable
from extensions.llm.types import BackendCapabilities, TokenLogprob
from image import llm_media_classifier as lic
from image.image_classifier import BackendType, ImageClassifierWrapper
from image.image_classifier_model_config import ImageClassifierModelConfig
from utils.llm_media import MediaAttachment
from utils.translations import _

CATEGORIES = ["cat", "dog", "bird"]


def _config(**overrides):
    data = {"model_name": "pets", "backend": "llm", "model_categories": list(CATEGORIES)}
    data.update(overrides)
    return ImageClassifierModelConfig.from_dict(data)


# -- configuration -------------------------------------------------------------

def test_llm_config_needs_no_model_file_and_round_trips():
    config = _config(llm_options={
        "instructions": "Judge the animal, not the style.",
        "category_descriptions": {"cat": "small feline", "dog": " "},
        "model": "m1",
        "fallback_category": "bird",
    })
    assert config.model_location == ""
    assert config.llm_options == {
        "instructions": "Judge the animal, not the style.",
        "category_descriptions": {"cat": "small feline"},
        "model": "m1",
        "fallback_category": "bird",
    }
    again = ImageClassifierModelConfig.from_dict(config.to_dict())
    assert again.llm_options == config.llm_options and again.backend == "llm"


@pytest.mark.parametrize("categories", [["only"], [f"c{i}" for i in range(21)]])
def test_category_count_is_limited(categories):
    with pytest.raises(ValueError, match="pets"):
        _config(model_categories=categories)


@pytest.mark.parametrize("options", [
    {"category_descriptions": {"fish": "x"}},
    {"fallback_category": "fish"},
    {"temperature": 0},
    "not a dict",
])
def test_invalid_llm_options(options):
    with pytest.raises(ValueError, match="pets"):
        _config(llm_options=options)


def test_other_backends_still_need_a_model_file():
    with pytest.raises(ValueError):
        ImageClassifierModelConfig.from_dict({"model_name": "x", "model_categories": ["a", "b"]})


def test_llm_is_not_offered_for_model_files():
    assert BackendType.parse("llm") is BackendType.LLM
    assert "llm" not in BackendType.config_values()


# -- prompt, answers, scores ---------------------------------------------------

def test_user_text_lists_categories_with_letters():
    text = lic.build_user_text(CATEGORIES, {"dog": "canine"}, "Look at the animal.")
    assert text.splitlines() == ["Look at the animal.", "", "Categories:", "A: cat", "B: dog - canine", "C: bird"]


@pytest.mark.parametrize("answer,expected", [
    ("B", "dog"), ("B.", "dog"), ("**C**", "bird"), ("B: dog", "dog"),
    ("Dog", "dog"), ("birds", "bird"), ("D", None), ("no idea", None), ("", None),
    # Lower-case letters are read as names, and "b" names none.
    ("b", None),
])
def test_parse_category(answer, expected):
    assert lic.parse_category(answer, CATEGORIES) == expected


def test_name_wins_over_letter():
    assert lic.parse_category("A cat", ["A cat", "dog"]) == "A cat"


def _lp(token, *top):
    return TokenLogprob(token, math.log(dict(top).get(token, 0.5)), [(t, math.log(p)) for t, p in top])


def test_scores_from_logprobs_are_normalized_over_the_categories():
    logprobs = [_lp("B", ("B", 0.6), ("A", 0.2), ("x", 0.2))]
    scores = lic.scores_from_logprobs(logprobs, CATEGORIES)
    assert scores["dog"] == pytest.approx(0.75)
    assert scores["cat"] == pytest.approx(0.25)
    assert scores["bird"] == 0.0


def test_scores_skip_inline_reasoning():
    logprobs = [TokenLogprob("<think>", 0.0), _lp("A", ("A", 0.9)), TokenLogprob("</think>", 0.0),
                _lp("C", ("C", 0.8), ("B", 0.2))]
    scores = lic.scores_from_logprobs(logprobs, CATEGORIES)
    assert scores["bird"] == pytest.approx(0.8)


def test_no_scores_without_a_letter_token():
    assert lic.scores_from_logprobs([_lp("dog", ("dog", 0.9))], CATEGORIES) is None


# -- asking the model ----------------------------------------------------------

class _FakeClient:
    def __init__(self, result=None, error=None, logprobs=True):
        self.settings = SimpleNamespace(model="default-model", thinking_model=False)
        self.backend = SimpleNamespace(capabilities=BackendCapabilities(logprobs=logprobs, reasoning_effort=True))
        self.result = result
        self.error = error
        self.requests = []

    def is_thinking_model(self, model):
        return False

    def generate(self, req, **kwargs):
        self.requests.append(req)
        if self.error is not None:
            raise self.error
        return self.result


@pytest.fixture
def fake_llm(monkeypatch):
    import utils.llm_config
    import utils.llm_media

    holder = {}

    def install(**kwargs):
        client = _FakeClient(**kwargs)
        holder["client"] = client
        return client

    monkeypatch.setattr(utils.llm_config, "get_llm_client", lambda purpose: holder["client"])
    monkeypatch.setattr(utils.llm_media, "media_attachment", lambda path, client: MediaAttachment([]))
    return install


def _classifier(**options):
    return lic.LLMMediaClassifier("", CATEGORIES, options, "pets")


def test_request_fields(fake_llm):
    client = fake_llm(result=GenerationResult("B"))
    _classifier(model="m1", instructions="Look closely.").classify("/m/a.png")
    req = client.requests[0]
    assert req.model == "m1" and req.temperature == 0 and req.stream is False
    assert req.top_logprobs == len(CATEGORIES)
    assert req.reasoning_effort == "none"
    assert req.messages[0].text == lic.SYSTEM_PROMPT
    assert "Look closely." in req.messages[1].text


def test_answer_without_logprobs_is_one_hot(fake_llm):
    fake_llm(result=GenerationResult("B"), logprobs=False)
    assert _classifier().classify("/m/a.png") == {"cat": 0.0, "dog": 1.0, "bird": 0.0}


def test_unclear_answer_uses_the_fallback_or_raises(fake_llm):
    fake_llm(result=GenerationResult("I cannot tell"))
    assert _classifier(fallback_category="bird").classify("/m/a.png")["bird"] == 1.0
    with pytest.raises(lic.LLMClassificationUnclear):
        _classifier().classify("/m/a.png")


def test_unavailable_server_counts_as_unanswered(fake_llm):
    fake_llm(error=LLMUnavailable("down"))
    with track_llm_calls() as tracker:
        with pytest.raises(lic.LLMClassificationUnavailable):
            _classifier().classify("/m/a.png")
    assert tracker.unanswered == 1


# -- the wrapper -----------------------------------------------------------------

def test_wrapper_runs_without_a_model_file_and_caches_only_answers(fake_llm, tmp_path):
    path = tmp_path / "a.png"
    path.write_bytes(b"x")
    wrapper = ImageClassifierWrapper(_config())
    assert wrapper.can_run and wrapper.is_llm

    client = fake_llm(result=GenerationResult("nonsense"))
    with pytest.raises(lic.LLMClassificationUnclear):
        wrapper.predict_image(str(path))
    client.result = GenerationResult("C")
    assert wrapper.classify_image(str(path)) == "bird"
    wrapper.predict_image(str(path))
    assert len(client.requests) == 2


def test_signature_follows_the_llm_settings(fake_llm, monkeypatch):
    from utils.config import config

    wrapper = ImageClassifierWrapper(_config())
    _key, first = wrapper._persisted_prediction_key()
    monkeypatch.setattr(config, "llm_model_name", "another-model", raising=False)
    monkeypatch.setattr(config, "llm_classifier_model", "", raising=False)
    _key, second = wrapper._persisted_prediction_key()
    assert first != second


# -- the model manager's test ------------------------------------------------------

def test_test_reports_choice_raw_answer_and_score_source(fake_llm):
    fake_llm(result=GenerationResult("B", raw_text="<think>hm</think>B"), logprobs=False)
    result = _classifier().test("/m/a.png")
    assert result.chosen == "dog" and not result.from_logprobs
    assert result.raw_text == "<think>hm</think>B"
    assert result.ranked()[0] == ("dog", 1.0)
    assert result.seconds >= 0


def test_test_counts_no_call_for_a_run(fake_llm):
    fake_llm(result=GenerationResult("B"))
    with track_llm_calls() as tracker:
        _classifier().test("/m/a.png")
    assert tracker.model_calls == 0
