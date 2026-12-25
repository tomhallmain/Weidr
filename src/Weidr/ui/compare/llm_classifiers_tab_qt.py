"""The model manager's "LLM Classifiers" tab: classifiers the configured
LLM answers, defined by categories and instructions. They are stored in
config.image_classifier_models with backend "llm", next to the installed
models, which the other tabs list."""

from __future__ import annotations

import os
from typing import Any, Callable, Optional

from PySide6.QtCore import QThread, Signal, Slot
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from extensions.llm.refusal import REPLY_REFUSAL
from Weidr.image.image_classifier_manager import image_classifier_manager
from Weidr.image.image_classifier_model_config import (
    LLM_BACKEND,
    LLM_MAX_CATEGORIES,
    LLM_MIN_CATEGORIES,
    ImageClassifierModelConfig,
)
from Weidr.image.llm_classifier_entries import (
    format_category_lines,
    format_groups,
    is_llm_entry,
    parse_category_lines,
    parse_groups,
    parse_names,
    remove_entry,
    upsert_entry,
)
from lib.multi_display_qt import SmartDialog
from lib.qt_alert import qt_alert
from Weidr.utils.config import config
from Weidr.utils.logging_setup import get_logger
from Weidr.utils.translations import _

logger = get_logger("llm_classifiers_tab_qt")


def llm_entries() -> list[dict]:
    return [m for m in config.image_classifier_models if is_llm_entry(m)]


def logprobs_hint() -> str:
    """What the configured backend means for the scores (one-hot without
    token probabilities). Building the client sends no request."""
    from Weidr.utils.llm_config import PURPOSE_CLASSIFIER, get_llm_client

    try:
        has_logprobs = get_llm_client(PURPOSE_CLASSIFIER).backend.capabilities.logprobs
    except Exception as e:
        return _("The LLM is not available: {0}").format(e)
    if has_logprobs:
        return _("The configured LLM backend reports token probabilities: scores are graded, "
                 "so rank windows and a minimum confidence work.")
    return _("The configured LLM backend reports no token probabilities: the chosen category "
             "scores 1.0 and all others 0.0, so only rank 1 is meaningful and a minimum "
             "confidence has no effect.")


def entry_from_fields(
    name: str,
    category_text: str,
    instructions: str,
    model: str,
    fallback: str,
    positive_groups_text: str = "",
    neutral_text: str = "",
    severity_text: str = "",
) -> dict[str, Any]:
    """A validated, normalized config entry; raises ValueError with a
    user-facing message."""
    name = (name or "").strip()
    if not name:
        raise ValueError(_("A name is required."))
    categories, descriptions = parse_category_lines(category_text)
    if len(categories) < LLM_MIN_CATEGORIES:
        raise ValueError(_("Enter at least {0} categories, one per line.").format(LLM_MIN_CATEGORIES))
    entry: dict[str, Any] = {
        "model_name": name,
        "model_location": "",
        "model_categories": categories,
        "backend": LLM_BACKEND,
        "llm_options": {
            "instructions": (instructions or "").strip(),
            "category_descriptions": descriptions,
            "model": (model or "").strip(),
            "fallback_category": (fallback or "").strip(),
        },
    }
    positive_groups = parse_groups(positive_groups_text)
    neutral = parse_names(neutral_text)
    severity = parse_names(severity_text)
    if positive_groups:
        entry["positive_groups"] = positive_groups
    if neutral:
        entry["neutral_categories"] = neutral
    if severity:
        entry["severity_order"] = severity
    return ImageClassifierModelConfig.from_dict(entry, logger=logger).to_dict()


class _LLMClassifierEditDialog(SmartDialog):
    def __init__(self, parent: QWidget, title: str, initial: dict[str, Any],
                 save_callback: Callable[[dict[str, Any], str], bool]):
        super().__init__(parent=parent, position_parent=parent, title=title, geometry="760x640")
        self._save_callback = save_callback
        self._initial_name = str(initial.get("model_name", ""))
        options = dict(initial.get("llm_options") or {})

        layout = QVBoxLayout(self)
        form = QFormLayout()
        self._name_edit = QLineEdit(self._initial_name)
        form.addRow(_("Name"), self._name_edit)

        self._categories_edit = QPlainTextEdit(format_category_lines(
            list(initial.get("model_categories") or []), options.get("category_descriptions")))
        self._categories_edit.setPlaceholderText(_("cat: a domestic cat\ndog: any dog\nother"))
        self._categories_edit.setToolTip(
            _("One category per line, optionally followed by a colon and a description the "
              "model sees. 2 to {0} categories.").format(LLM_MAX_CATEGORIES))
        form.addRow(_("Categories"), self._categories_edit)

        self._instructions_edit = QPlainTextEdit(str(options.get("instructions") or ""))
        self._instructions_edit.setPlaceholderText(_("Optional: what to look for, how to decide borderline cases"))
        self._instructions_edit.setMaximumHeight(110)
        form.addRow(_("Instructions"), self._instructions_edit)

        self._model_edit = QLineEdit(str(options.get("model") or ""))
        self._model_edit.setPlaceholderText(_("Empty: the model set in the LLM configuration"))
        form.addRow(_("Model"), self._model_edit)

        self._fallback_edit = QLineEdit(str(options.get("fallback_category") or ""))
        self._fallback_edit.setPlaceholderText(_("Optional: category for answers that name none"))
        form.addRow(_("Fallback category"), self._fallback_edit)

        self._positive_groups_edit = QLineEdit(format_groups(initial.get("positive_groups")))
        self._positive_groups_edit.setPlaceholderText(_("Groups separated by ';', categories by ','"))
        form.addRow(_("Positive groups"), self._positive_groups_edit)
        self._neutral_edit = QLineEdit(", ".join(initial.get("neutral_categories") or []))
        form.addRow(_("Neutral categories"), self._neutral_edit)
        self._severity_edit = QLineEdit(", ".join(initial.get("severity_order") or []))
        form.addRow(_("Severity order"), self._severity_edit)
        layout.addLayout(form)

        hint = QLabel(logprobs_hint())
        hint.setWordWrap(True)
        layout.addWidget(hint)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        cancel_btn = QPushButton(_("Cancel"))
        cancel_btn.clicked.connect(self.close)
        btn_row.addWidget(cancel_btn)
        save_btn = QPushButton(_("Save"))
        save_btn.clicked.connect(self._save)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    def _save(self) -> None:
        try:
            entry = entry_from_fields(
                self._name_edit.text(),
                self._categories_edit.toPlainText(),
                self._instructions_edit.toPlainText(),
                self._model_edit.text(),
                self._fallback_edit.text(),
                self._positive_groups_edit.text(),
                self._neutral_edit.text(),
                self._severity_edit.text(),
            )
        except ValueError as e:
            qt_alert(self, _("Invalid LLM classifier"), str(e), kind="warning")
            return
        if self._save_callback(entry, self._initial_name):
            self.close()


class _LLMClassifierTestWorker(QThread):
    finished = Signal(str, str, object)  # name, media_path, LLMClassifierTestResult
    failed = Signal(str, str, str)       # name, media_path, error

    def __init__(self, entry: dict[str, Any], media_path: str):
        super().__init__()
        self._entry = entry
        self._media_path = media_path

    def run(self):
        from Weidr.image.llm_media_classifier import LLMMediaClassifier

        name = str(self._entry.get("model_name", ""))
        try:
            cfg = ImageClassifierModelConfig.from_dict(self._entry, logger=logger)
            classifier = LLMMediaClassifier("", cfg.model_categories, cfg.llm_options, cfg.model_name)
            self.finished.emit(name, self._media_path, classifier.test(self._media_path))
        except Exception as e:
            self.failed.emit(name, self._media_path, str(e))


class LLMClassifiersTab(QWidget):
    """*show_text(title, text)* shows a test result."""

    def __init__(self, app_actions, show_text: Callable[[str, str], None], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._app_actions = app_actions
        self._show_text = show_text
        self._test_worker: Optional[_LLMClassifierTestWorker] = None

        layout = QVBoxLayout(self)
        intro = QLabel(_("LLM classifiers sort media into your categories using the configured LLM. "
                         "Each file costs one request; dynamic media is judged as a whole."))
        intro.setWordWrap(True)
        layout.addWidget(intro)
        self._hint_label = QLabel("")
        self._hint_label.setWordWrap(True)
        layout.addWidget(self._hint_label)

        self._tree = QTreeWidget()
        self._tree.setHeaderLabels([_("Name"), _("Categories"), _("Model"), _("Fallback category")])
        self._tree.setRootIsDecorated(False)
        self._tree.setAlternatingRowColors(True)
        self._tree.itemDoubleClicked.connect(lambda *_args: self._edit_selected())
        layout.addWidget(self._tree)

        btn_row = QHBoxLayout()
        for label, slot in (
            (_("Add New"), self._add),
            (_("Edit Selected"), self._edit_selected),
            (_("Remove Selected"), self._remove_selected),
            (_("Refresh"), self.refresh),
        ):
            btn = QPushButton(label)
            btn.clicked.connect(slot)
            btn_row.addWidget(btn)
        self._test_btn = QPushButton(_("Test on Current Media"))
        self._test_btn.clicked.connect(self._test_selected)
        btn_row.addWidget(self._test_btn)
        discard_btn = QPushButton(_("Discard Stored Scores"))
        discard_btn.setToolTip(_("Forget the scores stored for the selected classifier, so every file is "
                                 "asked again."))
        discard_btn.clicked.connect(self._discard_scores_selected)
        btn_row.addWidget(discard_btn)
        btn_row.addStretch()
        layout.addLayout(btn_row)
        self.refresh()

    def refresh(self) -> None:
        self._hint_label.setText(logprobs_hint())
        self._tree.clear()
        for entry in llm_entries():
            options = entry.get("llm_options") or {}
            item = QTreeWidgetItem([
                str(entry.get("model_name", "")),
                ", ".join(entry.get("model_categories") or []),
                str(options.get("model") or _("(configured)")),
                str(options.get("fallback_category") or ""),
            ])
            self._tree.addTopLevelItem(item)

    def _selected_entry(self) -> Optional[dict[str, Any]]:
        items = self._tree.selectedItems()
        if not items:
            self._app_actions.warn(_("Please select an LLM classifier first."))
            return None
        name = items[0].text(0)
        return next((dict(e) for e in llm_entries() if str(e.get("model_name", "")) == name), None)

    def _add(self) -> None:
        _LLMClassifierEditDialog(self, _("Add LLM Classifier"), {}, self._save_entry).show()

    def _edit_selected(self) -> None:
        entry = self._selected_entry()
        if entry is not None:
            _LLMClassifierEditDialog(self, _("Edit LLM Classifier"), entry, self._save_entry).show()

    def _save_entry(self, entry: dict[str, Any], original_name: str) -> bool:
        try:
            updated = upsert_entry(list(config.image_classifier_models), entry, original_name)
        except ValueError as e:
            self._app_actions.alert(_("Invalid LLM classifier"), str(e), kind="warning", master=self)
            return False
        if not self._persist(updated):
            return False
        self._app_actions.success(_("Saved LLM classifier '{0}'.").format(entry["model_name"]))
        return True

    def _persist(self, models: list[dict]) -> bool:
        try:
            config.set_image_classifier_models(models)
            image_classifier_manager.set_classifier_metadata(config.image_classifier_models)
            ClassifierActionsManager.reset_prevalidation_lazy_init()
        except Exception as e:
            logger.error(_("Could not save the LLM classifiers: {0}").format(e))
            self._app_actions.alert(_("Config Update Error"), str(e), kind="error", master=self)
            return False
        self.refresh()
        return True

    def _remove_selected(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        name = str(entry.get("model_name", ""))
        if not self._app_actions.alert(
            _("Remove LLM Classifier?"),
            _("Remove the LLM classifier '{0}'? Rules and pipelines that use it stop matching.").format(name),
            kind="askokcancel",
            master=self,
        ):
            return
        if self._persist(remove_entry(list(config.image_classifier_models), name)):
            self._app_actions.success(_("Removed LLM classifier '{0}'.").format(name))

    def _discard_scores_selected(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        name = str(entry.get("model_name", ""))
        if not self._app_actions.alert(
            _("Discard Stored Scores?"),
            _("Forget all stored scores of the LLM classifier '{0}'? Every file is asked again "
              "the next time the classifier runs.").format(name),
            kind="askokcancel",
            master=self,
        ):
            return
        removed = image_classifier_manager.discard_stored_predictions(name)
        self._app_actions.success(_("Discarded {0} stored scores of '{1}'.").format(removed, name))

    def _test_selected(self) -> None:
        entry = self._selected_entry()
        if entry is None:
            return
        media_path = self._app_actions.get_active_media_filepath()
        if not media_path or not os.path.isfile(media_path):
            self._app_actions.warn(_("No active media is available for testing."))
            return
        self._test_btn.setEnabled(False)
        self._test_btn.setText(_("Running…"))
        worker = _LLMClassifierTestWorker(entry, media_path)
        worker.finished.connect(self._on_test_finished)
        worker.failed.connect(self._on_test_failed)
        self._test_worker = worker
        worker.start()

    def _end_test(self) -> None:
        self._test_btn.setEnabled(True)
        self._test_btn.setText(_("Test on Current Media"))
        worker, self._test_worker = self._test_worker, None
        if worker is not None:
            worker.deleteLater()

    @Slot(str, str, object)
    def _on_test_finished(self, name: str, media_path: str, result) -> None:
        self._end_test()
        self._show_text(_("LLM Classifier Test — {0}").format(name), format_test_result(name, media_path, result))

    @Slot(str, str, str)
    def _on_test_failed(self, name: str, media_path: str, error: str) -> None:
        self._end_test()
        logger.warning(_("The LLM classifier test of {0} on {1} failed: {2}").format(name, media_path, error))
        self._app_actions.alert(_("Classifier Test Failed"), f"{name}\n{media_path}\n\n{error}",
                                kind="error", master=self)


def format_test_result(name: str, media_path: str, result) -> str:
    lines = [
        _("Classifier: {0}").format(name),
        _("Media: {0}").format(media_path),
        "",
        _("Chosen category: {0}").format(result.chosen),
        _("Duration: {0:.1f} s").format(result.seconds),
        _("Requests: {0} (asked again after a refusal or an unreadable answer)").format(result.attempts)
        if result.attempts > 1 else _("Requests: 1"),
        _("Scores from token probabilities") if result.from_logprobs
        else _("No token probabilities: the chosen category scores 1.0"),
        "",
        _("Scores (ranked):"),
    ]
    lines.extend(f"  {cat}: {score:.4f}  ({score * 100:.1f}%)" for cat, score in result.ranked())
    if result.fallback_reason == REPLY_REFUSAL:
        lines.extend(["", _("The model declined to classify the file; the fallback category stands in "
                            "and is not cached.")])
    elif result.fallback_reason:
        lines.extend(["", _("The answer named no category; the fallback category stands in "
                            "and is not cached.")])
    lines.extend(["", _("Raw answer (last request):") if result.attempts > 1 else _("Raw answer:"),
                  result.raw_text])
    return "\n".join(lines)
