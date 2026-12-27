"""
The file references one run_pipeline call works with, each under its own name.

A pipeline run touches up to three files of a stem group: the file it was
called with (*reached*), the group's *seed* (stem equal to the base stem), and
with ``preferred_target_category`` set, the *preferred* file (stem: base stem,
any separator run, that category's suffix), which replaces the reached file as the
*evaluated* file. Keeping each as a separate field means no variable stands for
"the seed or whatever replaced it".

When the preferred file is missing but the seed is in the working directory,
*preferred_to_generate* holds the path the preferred file is expected at: the
runner then requests it from the seed, and the other categories from that path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cached_property
from typing import Optional

from Weidr.files import related_image
from Weidr.utils.translations import _


@dataclass(frozen=True)
class PipelineContext:
    reached_path: str
    base_stem: Optional[str]
    # Filename fact about the reached file.
    reached_is_seed_by_name: bool
    # Caller intent ("Run Current"): treat the reached file as its group's seed
    # for the seed-category GENERATE guard. Not a statement of which file the
    # seed is.
    assume_seed: bool = False
    seed_category: str = ""
    seed_suffix: str = ""
    preferred_target_category: str = ""
    preferred_suffix: str = ""
    preferred_path: Optional[str] = None
    # Expected path of a missing preferred file: base stem + preferred suffix +
    # the seed's extension, in the working directory. Set only when the seed is
    # there to generate it from.
    preferred_to_generate: Optional[str] = None
    # Translated reason the group is skipped without evaluation; None otherwise.
    skip_reason: Optional[str] = None
    # Untranslated identifier of skip_reason, for the run's post-mortem report.
    skip_code: Optional[str] = None
    # The reached file's row in the file list being run or browsed (column ->
    # text); None without a list or when the file has no row there.
    record: Optional[dict] = None

    @property
    def working_dir(self) -> str:
        return os.path.dirname(os.path.abspath(self.reached_path))

    @property
    def substitution_enabled(self) -> bool:
        return bool(self.preferred_suffix)

    @property
    def substituted(self) -> bool:
        return self.preferred_path is not None

    @property
    def evaluated_path(self) -> str:
        """The file nodes and actions run on."""
        return self.preferred_path if self.preferred_path is not None else self.reached_path

    @property
    def evaluated_is_seed_by_name(self) -> bool:
        if not self.substituted:
            return self.reached_is_seed_by_name
        return _stem_equals(self.preferred_path, self.base_stem)

    @property
    def seed_guard_applies(self) -> bool:
        """Whether GENERATE for the seed category's suffix is skipped.

        With substitution the seed still represents its category for the whole
        group, whichever file is evaluated.
        """
        if not self.seed_suffix:
            return False
        return self.substituted or self.assume_seed or self.reached_is_seed_by_name

    def skips_generate(self, action_modifier: Optional[str]) -> Optional[str]:
        """Which guard skips a GENERATE with *action_modifier*: "seed",
        "preferred", or None."""
        if not action_modifier:
            return None
        if self.seed_guard_applies and action_modifier == self.seed_suffix:
            return "seed"
        if self.substituted and action_modifier == self.preferred_suffix:
            return "preferred"
        return None

    def source_for(self, suffix: str) -> str:
        """The file a GENERATE for *suffix* starts from: the evaluated file,
        or, with the preferred file missing, the seed for the preferred
        suffix and the preferred file's expected path for the others."""
        if self.preferred_to_generate is None:
            return self.evaluated_path
        if suffix == self.preferred_suffix:
            return self.seed_path
        return self.preferred_to_generate

    def represents(self, suffix: str) -> bool:
        """Whether a file the group already has stands for *suffix*'s
        category, so that nothing is generated for it."""
        if self.preferred_to_generate is not None:
            return suffix == self.seed_suffix
        return self.skips_generate(suffix) is not None

    @cached_property
    def seed_path(self) -> Optional[str]:
        """The group's seed among the working directory's own files, or None.

        Resolved on first access only, so a run that never asks pays no
        directory scan. With the seed present in several formats, the first by
        name.
        """
        if self.reached_is_seed_by_name:
            return self.reached_path
        if not self.base_stem:
            return None
        matches = related_image.find_files_by_exact_stem(self.working_dir, self.base_stem)
        return matches[0] if matches else None


def _stem_equals(path: str, stem: Optional[str]) -> bool:
    if not stem:
        return False
    return os.path.splitext(os.path.basename(path))[0].lower() == stem.lower()


def build_pipeline_context(
    pipeline,
    reached_path: str,
    base_stem: Optional[str],
    *,
    assume_seed: bool = False,
) -> PipelineContext:
    """Resolve the references for one run of *pipeline* on *reached_path*.

    *base_stem* comes from the caller, which has already extracted it. With
    the pipeline's preferred_target_category set, looks up the preferred file
    (base stem, any separator run, the suffix; the first of several) and
    records a skip_reason when none of them has a media type the pipeline
    applies to. When there is none, sets
    preferred_to_generate if the working directory holds a seed of an allowed
    media type, and records a skip_reason otherwise.
    """
    reached_is_seed_by_name = _stem_equals(reached_path, base_stem)
    seed_category = pipeline.seed_category or ""
    fields = dict(
        reached_path=reached_path,
        base_stem=base_stem,
        reached_is_seed_by_name=reached_is_seed_by_name,
        assume_seed=assume_seed,
        seed_category=seed_category,
        seed_suffix=pipeline.category_map.get(seed_category, "") if seed_category else "",
        preferred_target_category=pipeline.preferred_target_category or "",
        preferred_suffix=pipeline.preferred_target_suffix(),
    )
    preferred_suffix = fields["preferred_suffix"]
    if not preferred_suffix:
        return PipelineContext(**fields)

    name = os.path.basename(reached_path)
    if not base_stem:
        return PipelineContext(
            **fields,
            skip_reason=_("No base stem could be determined for {0}; preferred source file "
                          "lookup skipped.").format(name),
            skip_code="no_base_stem",
        )

    working_dir = os.path.dirname(os.path.abspath(reached_path))
    wanted_stem = base_stem + preferred_suffix
    # Generated files can carry the suffix after a separator of their own
    # ("x__fix" from "x" and "_fix"), so any separator run counts.
    matches = related_image.find_files_by_separated_suffix(working_dir, base_stem, preferred_suffix)
    if not matches:
        return _context_for_missing_preferred(pipeline, fields, working_dir, wanted_stem, name)
    # Several candidates are equally good sources: take the first (the exact
    # name if present) of a media type the pipeline applies to.
    preferred_path = next((m for m in matches if pipeline.media_type_allowed(m)), None)
    if preferred_path is None:
        return PipelineContext(
            **fields,
            skip_reason=_("Preferred source file {0} has a media type this pipeline does not "
                          "apply to; stem group skipped.").format(os.path.basename(matches[0])),
            skip_code="preferred_media_type",
        )
    return PipelineContext(**fields, preferred_path=preferred_path)


def _context_for_missing_preferred(
    pipeline, fields: dict, working_dir: str, wanted_stem: str, name: str,
) -> PipelineContext:
    seeds = related_image.find_files_by_exact_stem(working_dir, fields["base_stem"])
    if not seeds:
        return PipelineContext(
            **fields,
            skip_reason=_("No preferred source file {0} for {1}, and no seed in the working "
                          "directory to generate it from; stem group skipped.").format(
                wanted_stem, name
            ),
            skip_code="no_seed_for_preferred",
        )
    seed = seeds[0]
    if not pipeline.media_type_allowed(seed):
        return PipelineContext(
            **fields,
            skip_reason=_("No preferred source file {0} for {1}, and seed {2} has a media type "
                          "this pipeline does not apply to; stem group skipped.").format(
                wanted_stem, name, os.path.basename(seed)
            ),
            skip_code="seed_media_type",
        )
    extension = os.path.splitext(seed)[1]
    return PipelineContext(
        **fields, preferred_to_generate=os.path.join(working_dir, wanted_stem + extension),
    )


@dataclass(frozen=True)
class PipelineFileResult:
    """What run_pipeline_with_context hands back.

    *evaluated* is True when the pipeline's nodes ran. *context* is None when
    the run ended before one was built (inactive pipeline, media type gate,
    stem group already done). *unanswered* is True when evaluation stopped
    without a verdict because an LLM question got no answer, or because a
    list value was missing where its condition says "end" (*record_missing*
    is then True as well), or because text recognition failed (*ocr_failed*
    is then True as well).
    """
    action: Optional[object] = None
    context: Optional[PipelineContext] = None
    evaluated: bool = False
    unanswered: bool = False
    record_missing: bool = False
    ocr_failed: bool = False
