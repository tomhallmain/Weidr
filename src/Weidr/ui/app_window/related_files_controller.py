"""
RelatedFilesController -- related-image actions that read many files' names or
references: coverage reports against a pipeline, marking files by where their
reference leads, and changing the references of marked files or, in one step,
of the files whose originals are now in the current directory.

The work itself is compare/stem_group_coverage.py and
files/related_image_references.py; this class runs it in the background, asks
and reports.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Callable, Dict, List, Optional

from PySide6.QtWidgets import QInputDialog

from Weidr.compare import stem_group_coverage as coverage
from Weidr.compare.classifier_pipeline import ClassifierPipelines
from Weidr.files.marked_files import MarkedFiles
from Weidr.files.related_image import extract_filename_base_stem
from Weidr.files.related_image_references import (
    MovedReferences, MovedReferenceSurvey, ReferenceSearch, ReferenceUpdate, ReplacementSurvey,
    change_references, common_reference_directory, files_referring_into, files_with_dead_reference,
    images_directly_in, move_references, read_references, survey_moved_references, survey_replacement,
)
from Weidr.ui.app_window.file_task import FileTask, open_windows, path_change_refusal, scan_refusal
from Weidr.ui.auth.password_utils import require_password
from Weidr.ui.files.replace_references_dialog_qt import ReplacementPreviewDialog, ReplaceReferencesDialog
from Weidr.ui.text_report_window_qt import TextReportWindow
from Weidr.utils.constants import ProtectedActions
from Weidr.utils.path_utils import contains_path, is_rooted_path
from Weidr.utils.translations import _

if TYPE_CHECKING:
    from Weidr.ui.app_window.app_window import AppWindow

_EXAMPLES = 5


class RelatedFilesController:
    def __init__(self, app_window: AppWindow):
        self._app = app_window
        self._report_window: Optional[TextReportWindow] = None

    # ==================================================================
    # Shared
    # ==================================================================
    def _report(self, message: str, label: str, warn: bool = False, **data) -> None:
        """Toast *message*, or warn with it, and add it to the related images
        window's results; *data* as in AppActions.report_related_images."""
        if warn:
            self._app.app_actions.warn(message)
        else:
            self._app.notification_ctrl.toast(message)
        self._app.app_actions.report_related_images(message, action_label=label, **data)

    def _refused(self, refusal: Optional[str], label: str) -> bool:
        if refusal:
            self._report(refusal, label, warn=True, outcome="blocked")
        return refusal is not None

    def _on_failed(self, label: str) -> Callable[[str], None]:
        return lambda error: self._report(
            _("The action failed: {0}").format(error), label, warn=True)

    def _own_directory(self, label: str) -> Optional[str]:
        """The window's directory; reports and returns None while it shows a
        file list, whose files can come from anywhere."""
        if self._app.file_browser.file_list is not None:
            self._report(_("Not available while a file list is open."), label, warn=True, outcome="blocked")
            return None
        return self._app.get_base_dir()

    # ==================================================================
    # Coverage of stem groups
    # ==================================================================
    @staticmethod
    def coverage_pipeline_names() -> List[str]:
        return [p.name for p in ClassifierPipelines.get_all_pipelines() if coverage.can_report_coverage(p)]

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def report_coverage_of_current(self, pipeline_name: str) -> None:
        """Report which categories the current file's stem group lacks."""
        label = _("Coverage of the current stem group")
        media_path = self._app.media_navigator.get_active_media_filepath()
        base_stem = extract_filename_base_stem(media_path) if media_path else None
        if not base_stem:
            self._report(_("No valid current media file."), label, outcome="no_media")
            return
        base_dir = self._app.get_base_dir()
        if self._app.file_browser.file_list is not None or not contains_path(base_dir, media_path):
            base_dir = os.path.dirname(os.path.abspath(media_path))

        def _show(report: coverage.CoverageReport) -> None:
            if report.cancelled:
                self._report(_("Cancelled."), label, outcome="blocked")
                return
            if not report.groups:
                self._report(
                    _("A run of the pipeline {0} over the directory does not cover this file.").format(
                        pipeline_name),
                    label, source=media_path, base_dir=base_dir)
                return
            group = report.groups[0]
            missing = group.in_state(coverage.CoverageState.MISSING)
            if missing:
                message = _("Missing for {0}: {1}").format(base_stem, ", ".join(c.name for c in missing))
            else:
                message = _("Nothing is missing for {0}.").format(base_stem)
            details = [coverage.category_line(c) for c in group.categories]
            self._report(message, label, source=media_path, base_dir=base_dir, details=details)
            text = [pipeline_name, coverage.group_text(group, with_checks=True)]
            text += [_("Search directory not found: {0}").format(d) for d in report.missing_directories]
            self._show_text(label, "\n\n".join(text))

        self._start_coverage(pipeline_name, label, base_dir, base_stem, _show)

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def report_coverage_of_directory(self, pipeline_name: str) -> None:
        """Report which categories the stem groups of the current directory lack."""
        label = _("Coverage of all stem groups")
        base_dir = self._own_directory(label)
        if base_dir is None:
            return

        def _show(report: coverage.CoverageReport) -> None:
            headline, *details = coverage.summary_lines(report)
            self._report(headline, label, base_dir=base_dir, details=details)
            self._show_text(label, coverage.report_text(report))

        self._start_coverage(pipeline_name, label, base_dir, None, _show)

    def _start_coverage(
        self, pipeline_name: str, label: str, directory: str, base_stem: Optional[str],
        on_done: Callable[[coverage.CoverageReport], None],
    ) -> None:
        pipeline = ClassifierPipelines.get_pipeline_by_name(pipeline_name)
        if pipeline is None:
            self._report(_("Choose a pipeline first."), label, outcome="blocked")
            return
        errors = pipeline.validate()
        if errors:
            self._report(
                _("The pipeline {0} has errors and cannot be checked:").format(pipeline_name)
                + "\n" + "\n".join(errors), label, warn=True, outcome="blocked")
            return
        if self._refused(scan_refusal(label), label):
            return
        FileTask.start(
            self._app, label, _("Checking stem groups…"),
            lambda progress, is_cancelled: coverage.report_coverage(
                pipeline, directory, base_stem, progress=progress, is_cancelled=is_cancelled),
            on_done=on_done, on_failed=self._on_failed(label),
        )

    def _show_text(self, title: str, text: str) -> None:
        if self._report_window is not None and not self._report_window.has_closed:
            self._report_window.close()
        self._report_window = TextReportWindow(self._app, title, text)
        self._report_window.show()

    # ==================================================================
    # Moving references to the current directory
    # ==================================================================
    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def move_references_here(self) -> None:
        """Point the largest group of references into one former directory at
        the current directory, where the files they name are now."""
        label = _("Correct references to the current directory")
        directory = self._own_directory(label)
        if directory is None or self._refused(path_change_refusal(self._app, directory, label), label):
            return
        self._find_moved_group(
            directory, label, lambda group, survey, _scanned: self._confirm_move_references(group, survey, label))

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def mark_moved_references(self) -> None:
        """Mark the files move_references_here would change."""
        label = _("Mark the largest group whose originals are now here")
        directory = self._own_directory(label)
        if directory is None or self._refused(scan_refusal(label), label):
            return
        self._find_moved_group(directory, label, lambda group, survey, scanned: self._mark(
            list(group.references), label, scanned=scanned, base_dir=directory,
            details=[_("former directory: {0}").format(group.old_directory)] + self._survey_lines(survey)))

    def _find_moved_group(
        self, directory: str, label: str,
        on_found: Callable[[MovedReferences, MovedReferenceSurvey, int], None],
    ) -> None:
        """Survey *directory* in the background; *on_found* gets the largest
        group, the survey and the number of images read."""
        images = images_directly_in(directory)

        def _done(survey: MovedReferenceSurvey) -> None:
            if survey.cancelled:
                self._report(_("Cancelled."), label, outcome="blocked")
                return
            if not survey.groups:
                self._report(
                    _("No reference to correct was found."), label, found=0, base_dir=directory,
                    scanned=len(images), details=self._survey_lines(survey))
                return
            group = self._choose_group(survey.largest(), label)
            if group is None:
                self._report(_("Cancelled."), label, outcome="blocked")
            else:
                on_found(group, survey, len(images))

        FileTask.start(
            self._app, label, _("Reading references…"),
            lambda progress, is_cancelled: survey_moved_references(
                directory, images, progress=progress, is_cancelled=is_cancelled),
            on_done=_done, on_failed=self._on_failed(label), total=len(images),
        )

    def _confirm_move_references(
        self, group: MovedReferences, survey: MovedReferenceSurvey, label: str,
    ) -> None:
        if not self._app.notification_ctrl.alert(label, self._preview(group, survey), kind="askokcancel"):
            self._report(_("Cancelled: no reference was changed."), label, outcome="blocked")
            return
        # Other work can have started while the question was open.
        if self._refused(path_change_refusal(self._app, survey.directory, label), label):
            return
        FileTask.start(
            self._app, label, _("Updating references in related images…"),
            lambda progress, is_cancelled: move_references(
                group, survey.directory, progress=progress, is_cancelled=is_cancelled),
            on_done=lambda result: self._on_references_changed(
                result, label, [_("from: {0}").format(group.old_directory)], base_dir=survey.directory),
            on_failed=self.warn_references_failed, total=len(group.references), after_close=True,
        )

    def _choose_group(self, groups: List[MovedReferences], label: str) -> Optional[MovedReferences]:
        if len(groups) == 1:
            return groups[0]
        directories = [g.old_directory for g in groups]
        chosen, accepted = QInputDialog.getItem(
            self._app, label,
            _("Several former directories are named by {0} image(s) each. Choose one:").format(
                len(groups[0].references)),
            directories, 0, False)
        return groups[directories.index(chosen)] if accepted else None

    @staticmethod
    def _survey_lines(survey: MovedReferenceSurvey) -> List[str]:
        counts = (
            (survey.original_not_here, _("original not in this directory: {0}")),
            (survey.still_valid, _("reference still valid: {0}")),
            (survey.without_directory, _("reference without a directory: {0}")),
            (survey.not_png, _("not a PNG file: {0}")),
        )
        return [text.format(count) for count, text in counts if count]

    @staticmethod
    def _preview(group: MovedReferences, survey: MovedReferenceSurvey) -> str:
        details = RelatedFilesController._survey_lines(survey)
        lines = [
            _("References in {0} image(s) will be changed.").format(len(group.references)),
            _("from: {0}").format(group.old_directory),
            _("to: {0}").format(survey.directory),
            "",
            *(os.path.basename(path) for path in list(group.references)[:_EXAMPLES]),
        ]
        if len(group.references) > _EXAMPLES:
            lines.append("…")
        others = [g for g in survey.groups if g is not group]
        if others or details:
            lines += ["", _("Not changed:")]
            lines += [_("{0}: {1} image(s)").format(g.old_directory, len(g.references)) for g in others]
            lines += details
        lines += ["", _("This cannot be undone.")]
        return "\n".join(lines)

    def _on_references_changed(
        self, result: ReferenceUpdate, label: str, details: List[str], **data,
    ) -> None:
        message = _("References changed in {0} image(s).").format(len(result.changed))
        self.announce_reference_update(result, message)
        self._app.app_actions.report_related_images(
            message, action_label=label, found=len(result.changed), files=result.changed,
            details=details + self._result_lines(result), **data)

    @staticmethod
    def _result_lines(result: ReferenceUpdate) -> List[str]:
        lines = []
        if result.failed:
            lines.append(_("{0} image(s) could not be changed, see the log.").format(len(result.failed)))
        if result.cancelled:
            lines.append(_("Cancelled before all images were checked."))
        return lines

    def announce_reference_update(self, result: ReferenceUpdate, message: str) -> None:
        """Have the windows read the changed images again, and show *message*
        with what went wrong."""
        for window in open_windows(self._app):
            window.file_browser.forget_file_info(result.changed)
        self._app.app_actions.store_info_cache()
        problems = self._result_lines(result)
        text = "\n".join([message] + problems)
        if problems:
            self._app.app_actions.warn(text)
        else:
            self._app.notification_ctrl.toast(text)

    def warn_references_failed(self, error: str) -> None:
        self._app.app_actions.warn(_("The references could not be updated: {0}").format(error))

    # ==================================================================
    # Changing the references of marked files
    # ==================================================================
    @require_password(ProtectedActions.RUN_FILE_ACTIONS)
    def replace_references_in_marked(self) -> None:
        """Replace text in the references of the marked files, after a preview."""
        label = _("Change references of marked files")
        files = [path for path in MarkedFiles.file_marks if os.path.isfile(path)]
        if not files:
            self._report(_("No files are marked."), label, outcome="no_files")
            return
        if self._change_refused(files, label):
            return

        def _done(references: Optional[Dict[str, Optional[str]]]) -> None:
            if references is None:
                self._report(_("Cancelled: no reference was changed."), label, outcome="blocked")
            elif not any(references.values()):
                self._report(_("None of the marked files has a reference."), label, found=0,
                             scanned=len(files))
            else:
                self._ask_replacement(references, label, common_reference_directory(references.values()), "")

        FileTask.start(
            self._app, label, _("Reading references…"),
            lambda progress, is_cancelled: read_references(files, progress, is_cancelled),
            on_done=_done, on_failed=self._on_failed(label), total=len(files),
        )

    def _change_refused(self, paths, label: str) -> bool:
        """Refuse when other work holds paths in a directory of *paths*."""
        for directory in {os.path.dirname(os.path.abspath(path)) for path in paths}:
            if self._refused(path_change_refusal(self._app, directory, label), label):
                return True
        return False

    def _ask_replacement(
        self, references: Dict[str, Optional[str]], label: str, find: str, replace: str,
    ) -> None:
        dialog = ReplaceReferencesDialog(self._app, len(references), find, replace)
        if not dialog.exec():
            self._report(_("Cancelled: no reference was changed."), label, outcome="blocked")
            return
        find, replace = dialog.find_entry.text(), dialog.replace_entry.text()
        if self._refused(scan_refusal(label), label):
            return
        FileTask.start(
            self._app, label, _("Checking the new paths…"),
            lambda progress, is_cancelled: survey_replacement(
                references, find, replace, progress, is_cancelled),
            on_done=lambda survey: self._confirm_replacement(references, survey, label),
            on_failed=self._on_failed(label), total=len(references),
        )

    def _confirm_replacement(
        self, references: Dict[str, Optional[str]], survey: ReplacementSurvey, label: str,
    ) -> None:
        confirmed = False
        if not survey.cancelled:
            dialog = ReplacementPreviewDialog(self._app, survey)
            confirmed = bool(dialog.exec())
            if dialog.go_back:
                self._ask_replacement(references, label, survey.find, survey.replace)
                return
        if not confirmed:
            self._report(_("Cancelled: no reference was changed."), label, outcome="blocked")
            return
        # Other work can have started while the preview was open.
        if self._change_refused(survey.changes, label):
            return
        details = [_("from: {0}").format(survey.find), _("to: {0}").format(survey.replace)]
        FileTask.start(
            self._app, label, _("Updating references in related images…"),
            lambda progress, is_cancelled: change_references(
                survey.changes, progress=progress, is_cancelled=is_cancelled),
            on_done=lambda result: self._on_references_changed(
                result, label, details, scanned=len(references)),
            on_failed=self.warn_references_failed, total=len(survey.changes), after_close=True,
        )

    # ==================================================================
    # Marking files by where their reference leads
    # ==================================================================
    def _mark(self, files: List[str], label: str, **data) -> None:
        """Replace the marks by *files* and show the first; *data* as in
        AppActions.report_related_images."""
        if not MarkedFiles.guard_mark_mutation(self._app.app_actions, label):
            self._report(_("Cancelled: marks were not changed."), label, outcome="blocked")
            return
        MarkedFiles.file_marks = files
        self._report(_("{0} file(s) marked").format(len(files)), label, found=len(files), files=files, **data)
        self._app.file_marks_ctrl.go_to_mark()
        self._app.media_frame.setFocus()

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def mark_files_referring_into(self, directory: str, include_subdirectories: bool = False) -> None:
        """Mark the window's files whose reference names a file in *directory*."""
        label = _("Mark files by referenced directory")
        directory = directory.strip()
        if not is_rooted_path(directory):
            self._report(_("Enter the full path of a directory."), label, outcome="blocked")
            return
        self._mark_by_reference(
            lambda files, progress, is_cancelled: files_referring_into(
                directory, files, include_subdirectories, progress, is_cancelled),
            label, _("No file refers to a file in {0}").format(directory), directory)

    @require_password(ProtectedActions.VIEW_MEDIA_DETAILS)
    def mark_files_with_dead_reference(self) -> None:
        """Mark the window's files whose reference is a path without a file."""
        self._mark_by_reference(
            files_with_dead_reference, _("Mark files whose related image is not at the stored path"),
            _("Every stored path leads to a file."), self._app.get_base_dir())

    @staticmethod
    def _search_lines(found: ReferenceSearch) -> List[str]:
        if not found.without_directory:
            return []
        return [_("no reference, or one without a directory: {0}").format(found.without_directory)]

    def _mark_by_reference(
        self, search: Callable[..., ReferenceSearch], label: str, none_found: str, directory: str,
    ) -> None:
        """Run *search*(files, progress, is_cancelled) on the window's files in
        the background and mark what it finds. Without a match, the marks stay
        and *none_found* is reported."""
        files = list(self._app.file_browser.get_files())
        if not files:
            self._report(_("No files in current directory."), label, outcome="no_files")
            return
        if self._refused(scan_refusal(label), label):
            return

        def _done(found: ReferenceSearch) -> None:
            if found.cancelled:
                self._report(_("Cancelled."), label, outcome="blocked")
            elif not found.matches:
                self._report(none_found, label, found=0, scanned=found.scanned,
                             base_dir=directory, details=self._search_lines(found))
            else:
                self._mark(found.matches, label, scanned=found.scanned, base_dir=directory,
                           details=self._search_lines(found))

        FileTask.start(
            self._app, label, _("Reading references…"),
            lambda progress, is_cancelled: search(files, progress, is_cancelled),
            on_done=_done, on_failed=self._on_failed(label), total=len(files),
        )
