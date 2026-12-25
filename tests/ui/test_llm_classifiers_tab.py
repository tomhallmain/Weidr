"""UI tests for the model manager's LLM Classifiers tab (K-11): it lists
only LLM classifiers, Installed Models hides them, and saving from either
tab keeps the other's entries."""

from unittest.mock import MagicMock

import pytest

from Weidr.image.image_classifier_manager import image_classifier_manager
from Weidr.ui.compare.hf_model_manager_window_qt import HfModelManagerWindow
from Weidr.ui.compare.llm_classifiers_tab_qt import entry_from_fields
from Weidr.utils.config import config
from Weidr.utils.translations import _

LLM = {
    "model_name": "pets",
    "model_location": "",
    "backend": "llm",
    "model_categories": ["cat", "dog"],
    "llm_options": {"category_descriptions": {"cat": "a domestic cat"}},
}


def _image_model(tmp_path):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"x")
    return {"model_name": "nsfw", "model_location": str(path), "backend": "onnx", "model_categories": ["a", "b"]}


@pytest.fixture
def window(qtbot, monkeypatch, tmp_path):
    monkeypatch.setattr(config, "image_classifier_models", [_image_model(tmp_path), dict(LLM)])
    monkeypatch.setattr(config, "audio_classifier_models", [])
    monkeypatch.setattr(config, "persist", lambda *a, **k: None)
    monkeypatch.setattr(image_classifier_manager, "set_classifier_metadata", lambda *a, **k: None)
    win = HfModelManagerWindow(parent=None, app_actions=MagicMock())
    qtbot.addWidget(win)
    return win


def _names(tree):
    return [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]


def test_each_tab_lists_its_own_entries(window):
    assert _names(window._installed_tree) == ["nsfw"]
    assert _names(window._llm_tab._tree) == ["pets"]


def test_saving_an_installed_model_keeps_llm_classifiers(window, tmp_path):
    window._save_installed_model_details(_image_model(tmp_path), "nsfw")
    assert [m["model_name"] for m in config.image_classifier_models] == ["nsfw", "pets"]


def test_saving_an_llm_classifier_keeps_installed_models(window):
    entry = entry_from_fields("pets", "cat: a cat\ndog\nbird", "Look at the animal.", "", "bird")
    assert window._llm_tab._save_entry(entry, "pets")
    saved = config.image_classifier_models
    assert [m["model_name"] for m in saved] == ["nsfw", "pets"]
    assert saved[1]["model_categories"] == ["cat", "dog", "bird"]
    assert saved[1]["llm_options"]["fallback_category"] == "bird"


def test_llm_classifier_cannot_take_an_installed_name(window):
    entry = entry_from_fields("nsfw", "cat\ndog", "", "", "")
    assert not window._llm_tab._save_entry(entry, "")
    assert [m["backend"] for m in config.image_classifier_models] == ["onnx", "llm"]


def test_invalid_fields_raise():
    with pytest.raises(ValueError):
        entry_from_fields("x", "only one", "", "", "")
    with pytest.raises(ValueError):
        entry_from_fields("x", "cat\ndog", "", "", "bird")


def test_test_button_shows_the_result_without_caching(window, monkeypatch, tmp_path):
    from extensions.llm import GenerationResult
    from Weidr.image.llm_media_classifier import LLMMediaClassifier
    from Weidr.ui.compare.llm_classifiers_tab_qt import _LLMClassifierTestWorker

    media = tmp_path / "a.png"
    media.write_bytes(b"x")
    requests = []

    def fake_ask(self, media_path, cancel, note_model_call):
        requests.append(media_path)
        return GenerationResult("B", raw_text="B")

    monkeypatch.setattr(LLMMediaClassifier, "_ask", fake_ask)
    monkeypatch.setattr(_LLMClassifierTestWorker, "start", lambda self: self.run())
    shown = []
    tab = window._llm_tab
    tab._show_text = lambda title, text: shown.append(text)
    window._app_actions.get_active_media_filepath.return_value = str(media)
    tab._tree.topLevelItem(0).setSelected(True)

    tab._test_selected()
    tab._test_selected()
    assert requests == [str(media)] * 2
    assert len(shown) == 2
    assert _("Chosen category: {0}").format("dog") in shown[0]
    assert tab._test_btn.isEnabled()
