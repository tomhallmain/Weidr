"""
Classifier management dialogs (PySide6).

  - ClassifierActionModifyWindow -- base modify dialog for classifier
    actions and prevalidations (shared fields, prototype support).
  - ClassifierManagementWindow -- tabbed window hosting ClassifierActionsTab
    and PrevalidationsTab.

Non-UI: ``ClassifierAction``, ``Prevalidation``, ``ClassifierActionsManager``,
``image_classifier_manager``.
"""

from __future__ import annotations

import os
import threading
from typing import Callable, Optional

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView, QCheckBox, QComboBox, QGridLayout,
    QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem,
    QPlainTextEdit, QPushButton, QScrollArea, QSlider, QTabWidget, QVBoxLayout, QWidget,
)

from Weidr.compare.classifier_action import (
    ClassifierAction,
    ClassifierClassificationMode,
    Prevalidation,
    ValidationCombineMode,
)
from Weidr.compare.classifier_actions_manager import ClassifierActionsManager
from Weidr.image.audio_classifier_manager import audio_classifier_manager
from Weidr.image.image_classifier_manager import image_classifier_manager
from lib.fast_directory_picker_qt import get_existing_directory
from lib.multi_display_qt import SmartDialog
from Weidr.ui.app_style import AppStyle
from Weidr.utils.app_info_cache import app_info_cache
from Weidr.utils.config import config
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _
from Weidr.utils.logging_setup import get_logger
logger = get_logger("classifier_management_window_qt")

_CMW_TAB_CACHE_KEY = "classifier_management_tab"


class _ResultBridge(QObject):
    """Carries a worker thread's result to the GUI thread."""

    posted = Signal(object)


# ======================================================================
# ClassifierActionModifyWindow
# ======================================================================
class ClassifierActionModifyWindow(SmartDialog):
    """
    Base modify dialog for classifier actions and prevalidations.

    Contains all shared UI elements: name, positives, negatives, validation
    type checkboxes, thresholds, action dropdown, image classifier selector,
    category multi-select, prototype directory fields.

    Subclassed by PrevalidationModifyWindow for lookahead / profile fields.
    """

    # The paid-request hint is shown once per session.
    _remote_llm_hint_shown = False

    _instance: Optional[ClassifierActionModifyWindow] = None

    def __init__(
        self,
        parent: QWidget,
        app_actions,
        refresh_callback: Callable,
        classifier_action: Optional[ClassifierAction],
        window_title: Optional[str] = None,
        name_label_text: Optional[str] = None,
        new_name_default: Optional[str] = None,
        dimensions: str = "600x600",
    ) -> None:
        # Defaults based on type
        if window_title is None:
            if isinstance(classifier_action, Prevalidation):
                window_title = _("Modify Prevalidation")
                name_label_text = _("Prevalidation Name")
                new_name_default = _("New Prevalidation")
            else:
                window_title = _("Modify Classifier Action")
                name_label_text = _("Classifier Action Name")
                new_name_default = _("New Classifier Action")

        if classifier_action is None:
            classifier_action = ClassifierAction()

        title_str = f"{window_title}: {classifier_action.name}"
        super().__init__(
            parent=parent,
            position_parent=parent,
            title=title_str,
            geometry=dimensions,
        )
        ClassifierActionModifyWindow._instance = self

        self._app_actions = app_actions
        self._refresh_callback = refresh_callback
        self._classifier_action = classifier_action
        self._name_label_text = name_label_text or _("Name")
        self._new_name_default = new_name_default or _("New")

        # Ensure image classifier is loaded for display
        if hasattr(self._classifier_action, "ensure_image_classifier_loaded"):
            self._classifier_action.ensure_image_classifier_loaded(
                app_actions.title_notify if app_actions else None
            )
        elif hasattr(self._classifier_action, "_ensure_image_classifier_loaded"):
            self._classifier_action._ensure_image_classifier_loaded(
                app_actions.title_notify if app_actions else None
            )

        self._build_ui()

        QShortcut(QKeySequence(Qt.Key_Escape), self).activated.connect(self.close)

    # ------------------------------------------------------------------
    # UI
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setStyleSheet(
            f"QScrollArea {{ border: none; background: {AppStyle.BG_COLOR}; }}"
        )
        content = QWidget()
        grid = QGridLayout(content)
        grid.setContentsMargins(10, 10, 10, 10)
        grid.setSpacing(6)
        scroll.setWidget(content)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.addWidget(scroll)

        ca = self._classifier_action
        row = 0

        # -- Name ---------------------------------------------------------
        grid.addWidget(self._lbl(self._name_label_text), row, 0, Qt.AlignLeft)
        self._name_edit = QLineEdit(ca.name)
        grid.addWidget(self._name_edit, row, 1)
        row += 1

        # -- Positives ----------------------------------------------------
        self._positives_lbl = self._lbl(_("Positives"))
        grid.addWidget(self._positives_lbl, row, 0, Qt.AlignLeft)
        self._positives_edit = QLineEdit(ca.get_positives_str())
        grid.addWidget(self._positives_edit, row, 1)
        row += 1

        # -- Negatives ----------------------------------------------------
        self._negatives_lbl = self._lbl(_("Negatives"))
        grid.addWidget(self._negatives_lbl, row, 0, Qt.AlignLeft)
        self._negatives_edit = QLineEdit(ca.get_negatives_str())
        grid.addWidget(self._negatives_edit, row, 1)
        row += 1

        # -- Validation types ---------------------------------------------
        grid.addWidget(self._lbl(_("Validation Types")), row, 0, Qt.AlignLeft)
        self._use_embedding_cb = QCheckBox(_("Use Text Embeddings"))
        self._use_embedding_cb.setChecked(ca.use_embedding)
        self._use_embedding_cb.stateChanged.connect(self._update_ui_for_validation_types)
        grid.addWidget(self._use_embedding_cb, row, 1)
        row += 1

        self._use_classifier_cb = QCheckBox(_("Use Classifier"))
        self._use_classifier_cb.setChecked(ca.use_image_classifier)
        self._use_classifier_cb.stateChanged.connect(self._update_ui_for_validation_types)
        grid.addWidget(self._use_classifier_cb, row, 1)
        row += 1

        self._use_prompts_cb = QCheckBox(_("Use Prompts"))
        self._use_prompts_cb.setChecked(ca.use_prompts)
        self._use_prompts_cb.stateChanged.connect(self._update_ui_for_validation_types)
        grid.addWidget(self._use_prompts_cb, row, 1)
        row += 1

        self._use_prototype_cb = QCheckBox(_("Use Embedding Prototype"))
        self._use_prototype_cb.setChecked(ca.use_prototype)
        self._use_prototype_cb.stateChanged.connect(self._update_ui_for_validation_types)
        grid.addWidget(self._use_prototype_cb, row, 1)
        row += 1

        self._use_pseudostatic_dynamic_cb = QCheckBox(
            _("Match pseudo-static dynamic media (video/GIF/PDF with no meaningful variation)")
        )
        self._use_pseudostatic_dynamic_cb.setChecked(ca.use_pseudostatic_dynamic_media)
        self._use_pseudostatic_dynamic_cb.stateChanged.connect(self._update_ui_for_validation_types)
        grid.addWidget(self._use_pseudostatic_dynamic_cb, row, 1)
        row += 1

        self._use_filename_contains_cb = QCheckBox(_("Match by Filename"))
        self._use_filename_contains_cb.setChecked(ca.use_filename_contains)
        self._use_filename_contains_cb.stateChanged.connect(self._update_ui_for_validation_types)
        grid.addWidget(self._use_filename_contains_cb, row, 1)
        row += 1

        # -- Filename Contains patterns ------------------------------------
        self._filename_patterns_lbl = self._lbl(_("Filename Patterns (comma-separated)"))
        grid.addWidget(self._filename_patterns_lbl, row, 0, Qt.AlignLeft)
        self._filename_patterns_edit = QLineEdit(
            ", ".join(ca.filename_contains_patterns) if ca.filename_contains_patterns else ""
        )
        self._filename_patterns_edit.setPlaceholderText(_("e.g. _hq, draft, _final"))
        grid.addWidget(self._filename_patterns_edit, row, 1)
        row += 1

        self._filename_case_sensitive_cb = QCheckBox(_("Case-sensitive filename matching"))
        self._filename_case_sensitive_cb.setChecked(ca.filename_contains_case_sensitive)
        grid.addWidget(self._filename_case_sensitive_cb, row, 1)
        row += 1

        # -- Base Stem Match ----------------------------------------------
        self._use_base_stem_match_cb = QCheckBox(_("Match by Base Stem (related file exists)"))
        self._use_base_stem_match_cb.setChecked(ca.use_base_stem_match)
        self._use_base_stem_match_cb.stateChanged.connect(self._update_ui_for_validation_types)
        grid.addWidget(self._use_base_stem_match_cb, row, 1)
        row += 1

        self._base_stem_require_match_cb = QCheckBox(
            _("Pass when file found (uncheck to pass when not found)")
        )
        self._base_stem_require_match_cb.setChecked(ca.base_stem_match_require_match)
        grid.addWidget(self._base_stem_require_match_cb, row, 1)
        row += 1

        row = self._add_llm_question_fields(grid, row)

        # -- Validation combine mode (OR vs AND across enabled types) -----
        self._combine_mode_lbl = self._lbl(_("Combine Validation Types"))
        grid.addWidget(self._combine_mode_lbl, row, 0, Qt.AlignLeft)
        self._combine_mode_combo = QComboBox()
        self._combine_mode_combo.addItem(
            _("OR - any enabled type matching is enough"), ValidationCombineMode.OR.value
        )
        self._combine_mode_combo.addItem(
            _("AND - every enabled type must match"), ValidationCombineMode.AND.value
        )
        combine_mode_value = getattr(
            ca, "validation_combine_mode", ValidationCombineMode.OR
        ).value
        combine_idx = self._combine_mode_combo.findData(combine_mode_value)
        self._combine_mode_combo.setCurrentIndex(combine_idx if combine_idx >= 0 else 0)
        grid.addWidget(self._combine_mode_combo, row, 1)
        row += 1

        # -- Text Embedding Threshold -------------------------------------
        self._text_thresh_lbl = self._lbl(_("Text Embedding Threshold"))
        grid.addWidget(self._text_thresh_lbl, row, 0, Qt.AlignLeft)
        self._text_thresh_slider = QSlider(Qt.Horizontal)
        self._text_thresh_slider.setRange(0, 100)
        self._text_thresh_slider.setValue(int(ca.text_embedding_threshold * 100))
        grid.addWidget(self._text_thresh_slider, row, 1)
        row += 1

        # -- Prototype Threshold ------------------------------------------
        self._proto_thresh_lbl = self._lbl(_("Embedding Prototype Threshold"))
        grid.addWidget(self._proto_thresh_lbl, row, 0, Qt.AlignLeft)
        self._proto_thresh_slider = QSlider(Qt.Horizontal)
        self._proto_thresh_slider.setRange(0, 100)
        self._proto_thresh_slider.setValue(int(ca.prototype_threshold * 100))
        grid.addWidget(self._proto_thresh_slider, row, 1)
        row += 1

        # -- Action -------------------------------------------------------
        grid.addWidget(self._lbl(_("Action")), row, 0, Qt.AlignLeft)
        _action_row = QHBoxLayout()
        self._action_combo = QComboBox()
        action_options = [k.get_translation() for k in ClassifierActionType]
        self._action_combo.addItems(action_options)
        self._action_combo.setCurrentText(ca.action.get_translation())
        self._action_combo.currentTextChanged.connect(self._update_ui_for_validation_types)
        _action_row.addWidget(self._action_combo)
        self._move_to_same_dir_cb = QCheckBox(_("Move to same dir"))
        self._move_to_same_dir_cb.setChecked(getattr(ca, "move_to_same_dir", False))
        self._move_to_same_dir_cb.setToolTip(
            _("Move the generated file into the same directory as the source image.")
        )
        _action_row.addWidget(self._move_to_same_dir_cb)
        _action_row.addStretch(1)
        grid.addLayout(_action_row, row, 1)
        row += 1

        # -- Action modifier ----------------------------------------------
        grid.addWidget(self._lbl(_("Action Modifier")), row, 0, Qt.AlignLeft)
        self._action_modifier_edit = QLineEdit(ca.action_modifier)
        self._action_modifier_hint_text = _(
            "Leave blank to auto-route by classifier selected category."
        )
        self._action_modifier_edit.setToolTip(self._action_modifier_hint_text)
        grid.addWidget(self._action_modifier_edit, row, 1)
        row += 1

        # -- Classifier domain (image vs audio) ----------------------------
        self._ic_domain_lbl = self._lbl(_("Classifier Domain"))
        grid.addWidget(self._ic_domain_lbl, row, 0, Qt.AlignLeft)
        self._ic_domain_combo = QComboBox()
        self._ic_domain_combo.addItem(_("Image"), "image")
        self._ic_domain_combo.addItem(_("Audio"), "audio")
        domain_idx = self._ic_domain_combo.findData(getattr(ca, "classifier_domain", "image"))
        self._ic_domain_combo.setCurrentIndex(domain_idx if domain_idx >= 0 else 0)
        self._ic_domain_combo.currentIndexChanged.connect(self._on_classifier_domain_changed)
        grid.addWidget(self._ic_domain_combo, row, 1)
        row += 1

        # -- Classifier name -------------------------------------------
        self._ic_name_lbl = self._lbl(_("Classifier Name"))
        grid.addWidget(self._ic_name_lbl, row, 0, Qt.AlignLeft)
        self._ic_name_combo = QComboBox()
        self._populate_ic_name_options()
        name_index = self._ic_name_combo.findData(ca.image_classifier_name or "")
        if name_index >= 0:
            self._ic_name_combo.setCurrentIndex(name_index)
        self._ic_name_combo.currentIndexChanged.connect(
            lambda _index: self._on_image_classifier_changed(self._ic_name_combo.currentData() or ""))
        grid.addWidget(self._ic_name_combo, row, 1)
        row += 1

        # -- Classifier categories (multi-select list) ---------------
        self._ic_cat_lbl = self._lbl(_("Classifier Selected Category"))
        grid.addWidget(self._ic_cat_lbl, row, 0, Qt.AlignLeft | Qt.AlignTop)
        self._ic_cat_list = QListWidget()
        self._ic_cat_list.setSelectionMode(QAbstractItemView.SelectionMode.MultiSelection)
        self._ic_cat_list.setMaximumHeight(100)
        self._populate_ic_categories()
        grid.addWidget(self._ic_cat_list, row, 1)
        row += 1

        # -- Classifier mode ----------------------------------------
        self._ic_mode_lbl = self._lbl(_("Classifier Classification Mode"))
        grid.addWidget(self._ic_mode_lbl, row, 0, Qt.AlignLeft)
        self._ic_mode_combo = QComboBox()
        self._ic_mode_combo.addItem(_("Selected categories"), ClassifierClassificationMode.SELECTED_CATEGORIES.value)
        self._ic_mode_combo.addItem(_("Model strategy"), ClassifierClassificationMode.MODEL_STRATEGY.value)
        mode_value = ca.classification_mode.value if hasattr(ca, "classification_mode") else ClassifierClassificationMode.SELECTED_CATEGORIES.value
        idx = self._ic_mode_combo.findData(mode_value)
        self._ic_mode_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._ic_mode_combo.currentIndexChanged.connect(self._update_ui_for_validation_types)
        grid.addWidget(self._ic_mode_combo, row, 1)
        row += 1

        # -- Prototype directory ------------------------------------------
        self._proto_dir_lbl = self._lbl(_("Prototype Directory"))
        grid.addWidget(self._proto_dir_lbl, row, 0, Qt.AlignLeft)
        proto_row = QHBoxLayout()
        self._proto_dir_edit = QLineEdit(ca.prototype_directory)
        proto_row.addWidget(self._proto_dir_edit, 1)
        proto_browse_btn = QPushButton(_("Browse..."))
        proto_browse_btn.clicked.connect(self._browse_prototype_directory)
        proto_row.addWidget(proto_browse_btn)
        grid.addLayout(proto_row, row, 1)
        row += 1

        # -- Force recalculate prototype button ---------------------------
        self._force_recalc_btn = QPushButton(_("Force Recalculate Prototype"))
        self._force_recalc_btn.clicked.connect(self._force_recalculate_prototype)
        grid.addWidget(self._force_recalc_btn, row, 1, Qt.AlignLeft)
        row += 1

        # -- Negative prototype directory ---------------------------------
        self._neg_proto_dir_lbl = self._lbl(_("Negative Prototype Directory (Optional)"))
        grid.addWidget(self._neg_proto_dir_lbl, row, 0, Qt.AlignLeft)
        neg_proto_row = QHBoxLayout()
        self._neg_proto_dir_edit = QLineEdit(ca.negative_prototype_directory)
        neg_proto_row.addWidget(self._neg_proto_dir_edit, 1)
        neg_proto_browse_btn = QPushButton(_("Browse..."))
        neg_proto_browse_btn.clicked.connect(self._browse_negative_prototype_directory)
        neg_proto_row.addWidget(neg_proto_browse_btn)
        grid.addLayout(neg_proto_row, row, 1)
        row += 1

        # -- Negative prototype lambda ------------------------------------
        self._neg_proto_lambda_lbl = self._lbl(_("Negative Prototype Weight (\u03bb)"))
        grid.addWidget(self._neg_proto_lambda_lbl, row, 0, Qt.AlignLeft)
        self._neg_proto_lambda_slider = QSlider(Qt.Horizontal)
        self._neg_proto_lambda_slider.setRange(0, 100)
        self._neg_proto_lambda_slider.setValue(
            int(ca.negative_prototype_lambda * 100)
        )
        grid.addWidget(self._neg_proto_lambda_slider, row, 1)
        row += 1

        # -- Subclass-specific fields hook --------------------------------
        row = self.add_specific_fields(grid, row)

        # -- Is active checkbox -------------------------------------------
        grid.addWidget(self._lbl(_("Should Run")), row, 0, Qt.AlignLeft)
        self._is_active_cb = QCheckBox(_("Enable this classifier action"))
        self._is_active_cb.setChecked(ca.is_active)
        grid.addWidget(self._is_active_cb, row, 1)
        row += 1

        # -- Done button --------------------------------------------------
        done_btn = QPushButton(_("Done"))
        done_btn.clicked.connect(self._finalize)
        grid.addWidget(done_btn, row, 0, Qt.AlignLeft)
        row += 1

        grid.setRowStretch(row, 1)

        # Initial visibility
        self._update_ui_for_validation_types()

    # ------------------------------------------------------------------
    # LLM question
    # ------------------------------------------------------------------
    def _add_llm_question_fields(self, grid: QGridLayout, row: int) -> int:
        ca = self._classifier_action
        self._use_llm_question_cb = QCheckBox(_("Ask the LLM a Yes/No Question"))
        self._use_llm_question_cb.setChecked(ca.use_llm_question)
        self._use_llm_question_cb.stateChanged.connect(self._update_ui_for_validation_types)
        grid.addWidget(self._use_llm_question_cb, row, 1)
        row += 1

        self._llm_question_lbl = self._lbl(_("Question"))
        grid.addWidget(self._llm_question_lbl, row, 0, Qt.AlignLeft | Qt.AlignTop)
        self._llm_question_edit = QPlainTextEdit(ca.llm_question)
        self._llm_question_edit.setPlaceholderText(_("e.g. Is there a person in this image?"))
        self._llm_question_edit.setFixedHeight(60)
        grid.addWidget(self._llm_question_edit, row, 1)
        row += 1

        self._llm_trigger_lbl = self._lbl(_("Match When the Answer Is"))
        grid.addWidget(self._llm_trigger_lbl, row, 0, Qt.AlignLeft)
        self._llm_trigger_combo = QComboBox()
        self._llm_trigger_combo.addItem(_("Yes"), "yes")
        self._llm_trigger_combo.addItem(_("No"), "no")
        self._llm_trigger_combo.setCurrentIndex(max(0, self._llm_trigger_combo.findData(ca.llm_trigger_on)))
        grid.addWidget(self._llm_trigger_combo, row, 1)
        row += 1

        self._llm_confidence_lbl = self._lbl(_("Minimum Confidence (0-1, blank = any)"))
        grid.addWidget(self._llm_confidence_lbl, row, 0, Qt.AlignLeft)
        self._llm_confidence_edit = QLineEdit(
            "" if ca.llm_min_confidence is None else str(ca.llm_min_confidence)
        )
        self._llm_confidence_edit.setToolTip(
            _("Applies only when the LLM server reports token probabilities.")
        )
        grid.addWidget(self._llm_confidence_edit, row, 1)
        row += 1

        self._llm_model_lbl = self._lbl(_("Model (blank = configured classifier model)"))
        grid.addWidget(self._llm_model_lbl, row, 0, Qt.AlignLeft)
        self._llm_model_edit = QLineEdit(ca.llm_model)
        grid.addWidget(self._llm_model_edit, row, 1)
        row += 1

        self._llm_test_btn = QPushButton(_("Test on Current Media"))
        self._llm_test_btn.clicked.connect(self._test_llm_question)
        grid.addWidget(self._llm_test_btn, row, 0, Qt.AlignLeft | Qt.AlignTop)
        self._llm_test_label = self._lbl("")
        grid.addWidget(self._llm_test_label, row, 1)
        row += 1
        self._llm_test_bridge = _ResultBridge(self)
        self._llm_test_bridge.posted.connect(self._show_llm_test_result)
        return row

    def _parse_llm_min_confidence(self) -> Optional[float]:
        """Raises ValueError for text that is not a number from 0 to 1."""
        text = self._llm_confidence_edit.text().strip()
        if not text:
            return None
        value = float(text)
        if not 0.0 <= value <= 1.0:
            raise ValueError(text)
        return value

    def _test_llm_question(self) -> None:
        """Ask the question as entered about the main window's current
        media, on a worker thread, without running the action."""
        from Weidr.compare.llm_question import ask_about_media

        question = self._llm_question_edit.toPlainText().strip()
        if not question:
            self._llm_test_label.setText(_("Enter a question first."))
            return
        media_path = self._app_actions.get_active_media_filepath() if self._app_actions else None
        if not media_path:
            self._llm_test_label.setText(_("No media is shown in the main window."))
            return
        try:
            min_confidence = self._parse_llm_min_confidence()
        except ValueError:
            self._llm_test_label.setText(_("The minimum confidence must be a number from 0 to 1."))
            return
        expected = self._llm_trigger_combo.currentData() == "yes"
        model = self._llm_model_edit.text().strip()
        self._llm_test_btn.setEnabled(False)
        self._llm_test_label.setText(_("Asking about {0} ...").format(os.path.basename(media_path)))
        bridge = self._llm_test_bridge

        def work() -> None:
            outcome = ask_about_media(media_path, question, model=model, use_cache=False)
            try:
                bridge.posted.emit((outcome, expected, min_confidence))
            except RuntimeError:
                pass  # The dialog was closed meanwhile.

        threading.Thread(target=work, name="llm-question-test", daemon=True).start()

    def _show_llm_test_result(self, result) -> None:
        outcome, expected, min_confidence = result
        self._llm_test_btn.setEnabled(True)
        if outcome.answer is None:
            self._llm_test_label.setText(_("No answer: {0}").format(outcome.error))
            return
        answer = outcome.answer
        if answer.refused:
            reply = _("refused")
        elif answer.answer is None:
            reply = _("unclear")
        else:
            reply = _("yes") if answer.answer else _("no")
        lines = [_("Answer: {0} ({1:.1f} s)").format(reply, outcome.seconds)]
        if answer.confidence is not None:
            lines.append(_("Confidence: {0:.0%}").format(answer.confidence))
        lines.append(
            _("This rule would match.") if answer.meets(expected, min_confidence)
            else _("This rule would not match.")
        )
        raw = answer.raw.strip()
        if raw:
            lines.append(_("Raw reply: {0}").format(raw[:300]))
        self._llm_test_label.setText("\n".join(lines))

    # ------------------------------------------------------------------
    # Subclass hooks
    # ------------------------------------------------------------------
    def add_specific_fields(self, grid: QGridLayout, row: int) -> int:
        """Override in subclasses to add type-specific fields. Returns next row."""
        return row

    def _finalize_specific(self) -> None:
        """Override in subclasses for extra finalization."""
        pass

    def _update_specific_ui_for_validation_types(self) -> None:
        """Override in subclasses for extra visibility toggling."""
        pass

    # ------------------------------------------------------------------
    # Visibility toggling
    # ------------------------------------------------------------------
    def _update_ui_for_validation_types(self) -> None:
        use_emb = self._use_embedding_cb.isChecked()
        use_ic = self._use_classifier_cb.isChecked()
        use_pr = self._use_prompts_cb.isChecked()
        use_proto = self._use_prototype_cb.isChecked()

        # Positives / negatives
        show_pn = use_emb or use_pr
        self._positives_lbl.setVisible(show_pn)
        self._positives_edit.setVisible(show_pn)
        self._negatives_lbl.setVisible(show_pn)
        self._negatives_edit.setVisible(show_pn)

        # Text embedding threshold
        self._text_thresh_lbl.setVisible(use_emb)
        self._text_thresh_slider.setVisible(use_emb)

        # Classifier fields (image or audio, per domain toggle)
        self._ic_domain_lbl.setVisible(use_ic)
        self._ic_domain_combo.setVisible(use_ic)
        self._ic_name_lbl.setVisible(use_ic)
        self._ic_name_combo.setVisible(use_ic)
        mode = ClassifierClassificationMode.from_value(self._ic_mode_combo.currentData())
        uses_selected_categories = mode == ClassifierClassificationMode.SELECTED_CATEGORIES
        if use_ic and uses_selected_categories:
            self._action_modifier_edit.setPlaceholderText(self._action_modifier_hint_text)
        else:
            self._action_modifier_edit.setPlaceholderText("")
        self._ic_mode_lbl.setVisible(use_ic)
        self._ic_mode_combo.setVisible(use_ic)
        self._ic_cat_lbl.setVisible(use_ic and uses_selected_categories)
        self._ic_cat_list.setVisible(use_ic and uses_selected_categories)

        # Prototype fields
        self._proto_dir_lbl.setVisible(use_proto)
        self._proto_dir_edit.setVisible(use_proto)
        self._force_recalc_btn.setVisible(use_proto)
        self._neg_proto_dir_lbl.setVisible(use_proto)
        self._neg_proto_dir_edit.setVisible(use_proto)
        self._neg_proto_lambda_lbl.setVisible(use_proto)
        self._neg_proto_lambda_slider.setVisible(use_proto)
        self._proto_thresh_lbl.setVisible(use_proto)
        self._proto_thresh_slider.setVisible(use_proto)

        use_fn = self._use_filename_contains_cb.isChecked()
        self._filename_patterns_lbl.setVisible(use_fn)
        self._filename_patterns_edit.setVisible(use_fn)
        self._filename_case_sensitive_cb.setVisible(use_fn)

        use_bsm = self._use_base_stem_match_cb.isChecked()
        self._base_stem_require_match_cb.setVisible(use_bsm)

        use_llm = self._use_llm_question_cb.isChecked()
        for widget in (
            self._llm_question_lbl, self._llm_question_edit,
            self._llm_trigger_lbl, self._llm_trigger_combo,
            self._llm_confidence_lbl, self._llm_confidence_edit,
            self._llm_model_lbl, self._llm_model_edit,
            self._llm_test_btn, self._llm_test_label,
        ):
            widget.setVisible(use_llm)

        # Combine mode (AND/OR) only means something once 2+ validation types
        # are enabled -- with 0 or 1, there's nothing to combine.
        enabled_type_count = sum(
            (use_emb, use_ic, use_pr, use_proto, use_fn, use_bsm, use_llm)
        )
        show_combine_mode = enabled_type_count >= 2
        self._combine_mode_lbl.setVisible(show_combine_mode)
        self._combine_mode_combo.setVisible(show_combine_mode)

        is_generate = (
            ClassifierActionType.get_action(self._action_combo.currentText())
            == ClassifierActionType.GENERATE
        )
        self._move_to_same_dir_cb.setVisible(is_generate)

        self._update_specific_ui_for_validation_types()

    # ------------------------------------------------------------------
    # Classifier (image or audio) helpers
    # ------------------------------------------------------------------
    def _selected_classifier_domain(self) -> str:
        return self._ic_domain_combo.currentData() or "image"

    def _classifier_manager_for_domain(self, domain: str):
        return audio_classifier_manager if domain == "audio" else image_classifier_manager

    def _populate_ic_name_options(self) -> None:
        manager = self._classifier_manager_for_domain(self._selected_classifier_domain())
        self._ic_name_combo.blockSignals(True)
        self._ic_name_combo.clear()
        self._ic_name_combo.addItem("", "")
        selection_label = getattr(manager, "selection_label", None)
        for name in manager.get_model_names():
            self._ic_name_combo.addItem(selection_label(name) if selection_label else name, name)
        self._ic_name_combo.blockSignals(False)

    def _on_classifier_domain_changed(self, _index: int) -> None:
        # Switching domains invalidates any cached classifier/categories from the
        # other registry -- reset the name selection rather than risk leaving a
        # stale image classifier wired up while classifier_domain says "audio" (or
        # vice versa).
        self._classifier_action.classifier_domain = self._selected_classifier_domain()
        self._populate_ic_name_options()
        self._ic_name_combo.setCurrentIndex(0)
        self._classifier_action.set_image_classifier("")
        self._populate_ic_categories()

    def _populate_ic_categories(self) -> None:
        ca = self._classifier_action
        self._ic_cat_list.clear()
        for cat in ca.image_classifier_categories:
            item = QListWidgetItem(cat)
            self._ic_cat_list.addItem(item)
            if cat in ca.image_classifier_selected_categories:
                item.setSelected(True)

    def _on_image_classifier_changed(self, name: str) -> None:
        self._classifier_action.set_image_classifier(name)
        self._populate_ic_categories()

    # ------------------------------------------------------------------
    # Browse helpers
    # ------------------------------------------------------------------
    def _browse_prototype_directory(self) -> None:
        d = get_existing_directory(
            self, _("Select Prototype Directory")
        )
        if d:
            self._proto_dir_edit.setText(d)

    def _browse_negative_prototype_directory(self) -> None:
        d = get_existing_directory(
            self, _("Select Negative Prototype Directory")
        )
        if d:
            self._neg_proto_dir_edit.setText(d)

    def _force_recalculate_prototype(self) -> None:
        from Weidr.compare.embedding_prototype import EmbeddingPrototype

        notify_cb = (
            self._app_actions.title_notify if self._app_actions else None
        )
        success_count = 0

        directory = self._proto_dir_edit.text().strip()
        if directory:
            if not os.path.isdir(directory):
                logger.error(_("Prototype directory does not exist: {0}").format(directory))
            else:
                try:
                    prototype = EmbeddingPrototype.calculate_prototype_from_directory(
                        directory, force_recalculate=True, notify_callback=notify_cb
                    )
                    if prototype is not None:
                        self._classifier_action.prototype_directory = directory
                        self._classifier_action._cached_prototype = prototype
                        success_count += 1
                    else:
                        logger.error(_("Failed to recalculate positive prototype"))
                except Exception as e:
                    logger.error(_("Error recalculating positive prototype: {0}").format(e))

        neg_dir = self._neg_proto_dir_edit.text().strip()
        if neg_dir:
            if not os.path.isdir(neg_dir):
                logger.error(_("Negative prototype directory does not exist: {0}").format(neg_dir))
            else:
                try:
                    neg_proto = EmbeddingPrototype.calculate_prototype_from_directory(
                        neg_dir, force_recalculate=True, notify_callback=notify_cb
                    )
                    if neg_proto is not None:
                        self._classifier_action.negative_prototype_directory = neg_dir
                        self._classifier_action._cached_negative_prototype = neg_proto
                        success_count += 1
                    else:
                        logger.error(_("Failed to recalculate negative prototype"))
                except Exception as e:
                    logger.error(_("Error recalculating negative prototype: {0}").format(e))

        if notify_cb and success_count > 0:
            notify_cb(_("Prototypes recalculated successfully"))

    # ------------------------------------------------------------------
    # Finalize
    # ------------------------------------------------------------------
    def _finalize(self) -> None:
        ca = self._classifier_action
        ca.name = self._name_edit.text().strip()

        pos_text = self._positives_edit.text().strip()
        if pos_text != ClassifierAction.NO_POSITIVES_STR:
            ca.set_positives(pos_text)

        neg_text = self._negatives_edit.text().strip()
        if neg_text != ClassifierAction.NO_NEGATIVES_STR:
            ca.set_negatives(neg_text)

        ca.text_embedding_threshold = self._text_thresh_slider.value() / 100.0
        ca.threshold = ca.text_embedding_threshold
        ca.prototype_threshold = self._proto_thresh_slider.value() / 100.0

        ca.use_embedding = self._use_embedding_cb.isChecked()
        ca.use_image_classifier = self._use_classifier_cb.isChecked()
        ca.use_prompts = self._use_prompts_cb.isChecked()
        ca.use_prototype = self._use_prototype_cb.isChecked()
        ca.use_pseudostatic_dynamic_media = self._use_pseudostatic_dynamic_cb.isChecked()
        ca.use_filename_contains = self._use_filename_contains_cb.isChecked()
        raw_patterns = self._filename_patterns_edit.text()
        ca.filename_contains_patterns = [p.strip() for p in raw_patterns.split(",") if p.strip()]
        ca.filename_contains_case_sensitive = self._filename_case_sensitive_cb.isChecked()
        ca.use_base_stem_match = self._use_base_stem_match_cb.isChecked()
        ca.base_stem_match_require_match = self._base_stem_require_match_cb.isChecked()
        try:
            llm_min_confidence = self._parse_llm_min_confidence()
        except ValueError:
            self._app_actions.alert(
                _("Invalid Configuration"),
                _("The minimum confidence must be a number from 0 to 1."),
                kind="error",
                master=self,
            )
            return
        ca.use_llm_question = self._use_llm_question_cb.isChecked()
        ca.llm_question = self._llm_question_edit.toPlainText().strip()
        ca.llm_trigger_on = self._llm_trigger_combo.currentData()
        ca.llm_min_confidence = llm_min_confidence
        ca.llm_model = self._llm_model_edit.text().strip()
        ca.validation_combine_mode = ValidationCombineMode.from_value(
            self._combine_mode_combo.currentData()
        )

        ca.action = ClassifierActionType.get_action(
            self._action_combo.currentText()
        )
        ca.move_to_same_dir = self._move_to_same_dir_cb.isChecked()
        ca.action_modifier = self._action_modifier_edit.text().strip()

        ca.classifier_domain = self._selected_classifier_domain()
        ca.image_classifier_selected_categories = [
            item.text() for item in self._ic_cat_list.selectedItems()
        ]
        ca.classification_mode = ClassifierClassificationMode.from_value(
            self._ic_mode_combo.currentData()
        )

        ca.prototype_directory = self._proto_dir_edit.text().strip()
        ca.negative_prototype_directory = self._neg_proto_dir_edit.text().strip()
        ca.negative_prototype_lambda = (
            self._neg_proto_lambda_slider.value() / 100.0
        )
        ca.is_active = self._is_active_cb.isChecked()

        self._finalize_specific()
        try:
            ca.validate()
        except Exception as e:
            self._app_actions.alert(_("Invalid Configuration"), str(e), kind="error", master=self)
            return
        if ca.use_llm_question and not config.llm_enabled:
            self._app_actions.alert(
                _("LLM Is Switched Off"),
                _("This rule asks the LLM a question, but LLM features are off in the "
                  "configuration. The question counts as not matching until they are on."),
                kind="warning",
                master=self,
            )
        elif ca.use_llm_question and self._asks_about_audio_without_service(ca):
            self._app_actions.alert(
                _("Audio Service Is Switched Off"),
                _("This rule asks the LLM a question and applies to audio files, but the "
                  "audio service is off in the configuration. For audio files the question "
                  "counts as not matching until it is on."),
                kind="warning",
                master=self,
            )
        if ca.use_llm_question and self._llm_question_is_billed():
            ClassifierActionModifyWindow._remote_llm_hint_shown = True
            self._app_actions.alert(
                _("LLM Server on Another Machine"),
                _("This rule asks the LLM server {0}, which is not on this computer. "
                  "Each file the rule checks can cost a paid request; as a prevalidation, "
                  "that is every file shown. A daily limit can be set in the LLM settings.").format(
                    self._llm_classifier_url()),
                kind="info",
                master=self,
            )
        ca.mark_runtime_valid()
        self.close()
        self._refresh_callback(ca)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    @classmethod
    def _llm_question_is_billed(cls) -> bool:
        """Once per session: the classification LLM is on another machine."""
        from extensions.llm.settings import is_remote_url

        if cls._remote_llm_hint_shown or not config.llm_enabled:
            return False
        return is_remote_url(cls._llm_classifier_url())

    @staticmethod
    def _llm_classifier_url() -> str:
        from Weidr.utils.llm_config import PURPOSE_CLASSIFIER, llm_settings_from_config

        try:
            return llm_settings_from_config(PURPOSE_CLASSIFIER).resolved_base_url
        except Exception:
            return str(config.llm_base_url or "")

    @staticmethod
    def _asks_about_audio_without_service(ca) -> bool:
        from Weidr.utils.constants import CompareMediaType
        from Weidr.utils.llm_config import llm_audio_enabled

        if llm_audio_enabled() or not getattr(config, "enable_audio", False):
            return False
        # Only rules restricted to media types that include audio: a rule for
        # all types is not meant for audio in particular.
        types = ca.applies_to_media_types
        return types is not None and CompareMediaType.AUDIO in types

    @staticmethod
    def _lbl(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setStyleSheet(f"color: {AppStyle.FG_COLOR};")
        lbl.setWordWrap(True)
        return lbl

    def closeEvent(self, event) -> None:  # noqa: N802
        ClassifierActionModifyWindow._instance = None
        super().closeEvent(event)


# ======================================================================
# ClassifierManagementWindow
# ======================================================================
class ClassifierManagementWindow(SmartDialog):
    """
    Tabbed management window hosting ClassifierActionsTab and
    PrevalidationsTab via QTabWidget.
    """

    _instance: Optional[ClassifierManagementWindow] = None

    def __init__(self, parent: QWidget, app_actions) -> None:
        super().__init__(
            parent=parent,
            position_parent=parent,
            title=_("Classifier Management"),
            geometry="1200x700",
        )
        ClassifierManagementWindow._instance = self
        self._app_actions = app_actions

        root = QVBoxLayout(self)
        root.setContentsMargins(5, 5, 5, 5)
        self._tabs = QTabWidget()
        root.addWidget(self._tabs)

        # Lazy imports to avoid circulars
        from Weidr.ui.compare.classifier_actions_tab_qt import ClassifierActionsTab
        from Weidr.ui.compare.classifier_pipelines_tab_qt import ClassifierPipelinesTab
        from Weidr.ui.compare.directory_profiles_tab_qt import DirectoryProfilesTab
        from Weidr.ui.compare.lookaheads_tab_qt import LookaheadsTab
        from Weidr.ui.compare.pipeline_history_tab_qt import PipelineHistoryTab
        from Weidr.ui.compare.prevalidations_tab_qt import PrevalidationsTab
        from Weidr.ui.compare.seek_to_trigger_tab_qt import SeekToTriggerTab

        self._classifier_actions_tab = ClassifierActionsTab(
            self._tabs, app_actions
        )
        self._prevalidations_tab = PrevalidationsTab(
            self._tabs, app_actions
        )
        self._lookaheads_tab = LookaheadsTab(
            self._tabs, app_actions
        )
        self._directory_profiles_tab = DirectoryProfilesTab(
            self._tabs, app_actions
        )
        self._classifier_pipelines_tab = ClassifierPipelinesTab(
            self._tabs, app_actions
        )
        self._seek_to_trigger_tab = SeekToTriggerTab(
            self._tabs, app_actions
        )
        self._pipeline_history_tab = PipelineHistoryTab(
            self._tabs, app_actions
        )

        # Tab indices: 0=Classifier Actions, 1=Pipelines, 2=History,
        #              3=Prevalidations, 4=Seek to Trigger,
        #              5=Lookaheads, 6=Directory Profiles
        self._tabs.addTab(self._classifier_actions_tab, _("Classifier Actions"))
        self._tabs.addTab(self._classifier_pipelines_tab, _("Pipelines"))
        self._tabs.addTab(self._pipeline_history_tab, _("History"))
        self._tabs.addTab(self._prevalidations_tab, _("Prevalidations"))
        self._tabs.addTab(self._seek_to_trigger_tab, _("Seek to Trigger"))
        self._tabs.addTab(self._lookaheads_tab, _("Lookaheads"))
        self._tabs.addTab(self._directory_profiles_tab, _("Profiles"))

        # Restore last-selected tab, then persist any future changes.
        # Default is 3 (Prevalidations) so first-time opens land there.
        saved_tab = app_info_cache.get_meta(_CMW_TAB_CACHE_KEY, 3)
        if isinstance(saved_tab, int) and 0 <= saved_tab < self._tabs.count():
            self._tabs.setCurrentIndex(saved_tab)
        self._tabs.currentChanged.connect(
            lambda idx: app_info_cache.set_meta(_CMW_TAB_CACHE_KEY, idx)
        )

        QShortcut(QKeySequence(Qt.Key_Escape), self).activated.connect(
            self.close
        )

    # ------------------------------------------------------------------
    # Factory
    # ------------------------------------------------------------------
    @classmethod
    def show_window(cls, parent: QWidget, app_actions) -> None:
        if cls._instance is not None:
            try:
                if cls._instance.isVisible():
                    if cls._instance.isMinimized():
                        cls._instance.showNormal()
                    cls._instance.raise_()
                    cls._instance.activateWindow()
                    return
                else:
                    # Exists but hidden (e.g. via reject()) — discard stale ref.
                    cls._instance = None
            except Exception:
                cls._instance = None
        win = cls(parent, app_actions)
        win.show()

    # ------------------------------------------------------------------
    # Static persistence helpers (matching original API)
    # ------------------------------------------------------------------
    @staticmethod
    def set_prevalidations() -> None:
        ClassifierActionsManager.load_prevalidations()

    @staticmethod
    def store_prevalidations() -> None:
        ClassifierActionsManager.store_prevalidations()

    @staticmethod
    def set_classifier_actions() -> None:
        ClassifierActionsManager.load_classifier_actions()

    @staticmethod
    def store_classifier_actions() -> None:
        ClassifierActionsManager.store_classifier_actions()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def _on_close(self) -> None:
        ClassifierManagementWindow._instance = None

    def reject(self) -> None:  # noqa: N802  (Escape key — does NOT call closeEvent)
        self._on_close()
        super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802  (X button → default QDialog.closeEvent calls reject())
        self._on_close()
        super().closeEvent(event)
