"""Coverage reports: which categories a stem group lacks by the pipeline's own
presence checks (Weidr.compare.stem_group_coverage)."""

import os
from unittest.mock import patch

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from Weidr.compare import stem_group_coverage as coverage
from Weidr.compare.action_callbacks import ActionCallbacks
from Weidr.compare.classifier_pipeline import (
    AlwaysCondition, BaseStemMatchCondition, ClassifierPipeline, ClassifierRankCondition,
    CompositeCondition, NodeOutcome, OutcomeType, PipelineNode, RelatedImageCondition,
)
from Weidr.compare.classifier_pipeline_runner import run_pipeline_with_context
from Weidr.compare.stem_group_coverage import CoverageState, report_coverage
from Weidr.files.related_image import clear_base_stem_dir_cache, clear_generate_gate_cache
from Weidr.utils.config import config
from Weidr.utils.constants import ClassifierActionType

ROSE = "rose_17820172251234"
LILY = "lily_17820172259999"
SUFFIXES = {"Apple": "_apple", "Banana": "_banana", "Cherry": "_cherry"}


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    monkeypatch.setattr(config, "directories_to_search_for_related_images", [])
    clear_base_stem_dir_cache()
    clear_generate_gate_cache()
    yield
    clear_base_stem_dir_cache()
    clear_generate_gate_cache()


@pytest.fixture
def work(tmp_path):
    directory = tmp_path / "work"
    directory.mkdir()
    return directory


def _make(directory, *names, related=None):
    for name in names:
        path = os.path.join(str(directory), name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        info = PngInfo()
        if related:
            info.add_text("related_image", related)
        Image.new("RGB", (4, 4)).save(path, pnginfo=info)
    return path


def _node(suffix, *conditions, enabled=True):
    return PipelineNode(
        name=f"Generate {suffix}",
        condition=CompositeCondition(operator="AND", sub_conditions=list(conditions)),
        on_match=NodeOutcome(OutcomeType.EXECUTE_AND_CONTINUE,
                             action_type=ClassifierActionType.GENERATE, action_modifier=suffix),
        on_no_match=NodeOutcome.continue_(),
        enabled=enabled,
    )


def _local(suffix, threshold=1):
    return RelatedImageCondition(
        edit_suffix=suffix, use_configured_search_directories=False, count_threshold=threshold)


def _pipeline(tmp_path=None, nodes=None, **kwargs):
    if nodes is None:
        nodes = [
            _node(suffix, _local(suffix), *(
                [BaseStemMatchCondition(require_match=False, search_directory=str(tmp_path / name))]
                if tmp_path is not None else []))
            for name, suffix in SUFFIXES.items()
        ]
    return ClassifierPipeline(name="p", category_map=dict(SUFFIXES), nodes=nodes, **kwargs)


def _states(group):
    return {c.name: c.state for c in group.categories}


def _only(report):
    (group,) = report.groups
    return group


def _category(group, name):
    return next(c for c in group.categories if c.name == name)


class TestStates:
    def test_present_missing_and_filed(self, tmp_path, work):
        for name in SUFFIXES:
            (tmp_path / name).mkdir()
        _make(work, f"{ROSE}.png", f"{ROSE}_apple.png")
        _make(tmp_path / "Banana", f"{ROSE}.png")
        group = _only(report_coverage(_pipeline(tmp_path), str(work)))
        assert _states(group) == {
            "Apple": CoverageState.COVERED, "Banana": CoverageState.COVERED,
            "Cherry": CoverageState.MISSING}
        assert [os.path.basename(f) for f in _category(group, "Apple").files] == [f"{ROSE}_apple.png"]
        assert group.missing_directories == []

    def test_seed_category_is_covered_by_the_seed(self, work):
        _make(work, f"{ROSE}.png")
        group = _only(report_coverage(_pipeline(seed_category="Apple"), str(work)))
        assert _states(group)["Apple"] is CoverageState.COVERED
        assert _states(group)["Banana"] is CoverageState.MISSING

    def test_missing_seed_is_told(self, work):
        _make(work, f"{ROSE}_apple.png")
        group = _only(report_coverage(_pipeline(), str(work)))
        assert group.seed_path is None
        assert group.checked_from.endswith(f"{ROSE}_apple.png")

    def test_below_the_threshold_is_missing_with_its_files(self, work):
        _make(work, f"{ROSE}.png", f"{ROSE}_apple.png")
        nodes = [_node("_apple", _local("_apple", threshold=2))]
        category = _category(_only(report_coverage(_pipeline(nodes=nodes), str(work))), "Apple")
        assert category.state is CoverageState.MISSING
        assert len(category.files) == 1 and category.reason

    def test_a_derivative_is_blocked_not_covered(self, work):
        source = _make(work, f"{ROSE}.png")
        _make(work, f"{LILY}.png", related=source)
        report = report_coverage(_pipeline(), str(work), base_stem=LILY)
        assert set(_states(_only(report)).values()) == {CoverageState.BLOCKED}

    def test_filed_file_covers_a_blocked_derivative(self, tmp_path, work):
        source = _make(work, f"{ROSE}.png")
        _make(work, f"{LILY}.png", related=source)
        _make(tmp_path / "Apple", f"{LILY}.png")
        group = _only(report_coverage(_pipeline(tmp_path), str(work), base_stem=LILY))
        assert _states(group)["Apple"] is CoverageState.COVERED
        assert _states(group)["Banana"] is CoverageState.BLOCKED

    def test_required_file_missing_is_blocked(self, tmp_path, work):
        _make(work, f"{ROSE}.png")
        (tmp_path / "seeds").mkdir()
        nodes = [_node("_apple", _local("_apple"), BaseStemMatchCondition(
            require_match=True, search_directory=str(tmp_path / "seeds")))]
        group = _only(report_coverage(_pipeline(nodes=nodes), str(work)))
        assert _states(group)["Apple"] is CoverageState.BLOCKED

    def test_uncheckable(self, work):
        _make(work, f"{ROSE}.png")
        nodes = [
            _node("_apple", AlwaysCondition()),
            _node("_banana", _local("_banana"), enabled=False),
            _node("_cherry", BaseStemMatchCondition(require_match=False, search_directory="relative")),
        ]
        group = _only(report_coverage(_pipeline(nodes=nodes), str(work)))
        assert set(_states(group).values()) == {CoverageState.UNCHECKABLE}

    def test_error_in_a_check(self, work):
        _make(work, f"{ROSE}.png")
        with patch("Weidr.compare.classifier_pipeline_runner._eval_related_image",
                   side_effect=OSError("gone")):
            group = _only(report_coverage(_pipeline(), str(work)))
        assert set(_states(group).values()) == {CoverageState.ERROR}

    def test_search_directory_not_found(self, tmp_path, work):
        _make(work, f"{ROSE}.png")
        report = report_coverage(_pipeline(tmp_path), str(work))
        assert report.missing_directories == sorted(str(tmp_path / name) for name in SUFFIXES)
        assert set(_states(_only(report)).values()) == {CoverageState.MISSING}


class TestNumberEnding:
    def test_covered_only_by_a_number(self, work):
        _make(work, f"{ROSE}.png", f"{ROSE}_1280.png")
        report = report_coverage(_pipeline(), str(work))
        group = _only(report)
        assert set(_states(group).values()) == {CoverageState.COVERED}
        assert all(c.number_only for c in group.categories)
        # Listed although nothing is missing.
        assert ROSE in coverage.report_text(report)

    def test_a_file_with_the_suffix_clears_the_note(self, work):
        _make(work, f"{ROSE}.png", f"{ROSE}_1280.png", f"{ROSE}_apple.png")
        group = _only(report_coverage(_pipeline(), str(work)))
        assert not _category(group, "Apple").number_only
        assert _category(group, "Banana").number_only

    def test_original_with_a_number_does_not_count_itself(self, work):
        _make(work, f"{ROSE}_1280.png")
        group = _only(report_coverage(_pipeline(), str(work)))
        assert set(_states(group).values()) == {CoverageState.MISSING}
        assert not group.number_only


class TestSkippedGroups:
    def test_seed_not_filed(self, tmp_path, work, monkeypatch):
        archive = tmp_path / "archive"
        archive.mkdir()
        monkeypatch.setattr(config, "directories_to_search_for_related_images", [str(archive)])
        _make(work, f"{ROSE}.png")
        group = _only(report_coverage(_pipeline(), str(work)))
        assert group.skip_reason
        assert set(_states(group).values()) == {CoverageState.MISSING}

        _make(archive, f"{ROSE}.png")
        assert _only(report_coverage(_pipeline(), str(work))).skip_reason == ""


class TestDirectory:
    def test_group_across_subdirectories_is_checked_once(self, work):
        _make(work, os.path.join("a", f"{ROSE}.png"), os.path.join("a", f"{ROSE}_banana.png"),
              f"{ROSE}_apple.png")
        group = _only(report_coverage(_pipeline(), str(work)))
        assert len(group.members) == 3
        assert group.checked_from.endswith(f"{ROSE}.png")
        assert _states(group)["Apple"] is CoverageState.COVERED
        # RelatedImageCondition looks at the files directly in its directory.
        assert _states(group)["Banana"] is CoverageState.MISSING

    def test_photos_of_one_day_are_separate_groups(self, work):
        first, second = "IMG_20260101_120000", "IMG_20260101_120500"
        _make(work, f"{first}.png", f"{first}_apple.png", f"{second}.png")
        groups = {g.base_stem: g for g in report_coverage(_pipeline(), str(work)).groups}
        assert set(groups) == {first, second}
        assert _states(groups[first])["Apple"] is CoverageState.COVERED
        assert _states(groups[second])["Apple"] is CoverageState.MISSING

    def test_one_group_gives_the_same_as_all(self, work):
        _make(work, f"{ROSE}.png", f"{ROSE}_apple.png", f"{LILY}_banana.png")
        everything = {g.base_stem: g for g in report_coverage(_pipeline(), str(work)).groups}
        assert set(everything) == {ROSE, LILY}
        for stem, group in everything.items():
            assert _only(report_coverage(_pipeline(), str(work), base_stem=stem)) == group

    def test_cancel(self, work):
        _make(work, f"{ROSE}.png", f"{LILY}.png")
        done = []
        report = report_coverage(
            _pipeline(), str(work), progress=lambda *counts: done.append(counts),
            is_cancelled=lambda: bool(done))
        assert report.cancelled
        assert (len(report.groups), done) == (1, [(1, 2)])

    def test_empty(self, work):
        report = report_coverage(_pipeline(), str(work))
        assert report.groups == []
        assert coverage.report_text(report)

    def test_counts(self, work):
        _make(work, f"{ROSE}.png", f"{ROSE}_apple.png", f"{LILY}.png")
        counts = report_coverage(_pipeline(), str(work)).missing_by_category()
        assert counts == {"Apple": 1, "Banana": 2, "Cherry": 2}


def test_content_conditions_are_not_evaluated(work):
    _make(work, f"{ROSE}.png")
    nodes = [_node("_apple", _local("_apple"), ClassifierRankCondition())]
    with patch("Weidr.compare.classifier_pipeline_runner._eval_classifier_rank",
               side_effect=AssertionError("evaluated")):
        group = _only(report_coverage(_pipeline(nodes=nodes), str(work)))
    assert _states(group)["Apple"] is CoverageState.MISSING


@pytest.mark.parametrize("preferred", ["", "Cherry"])
@pytest.mark.parametrize("present", [
    (), ("_apple",), ("_1280",), ("__che_2",), ("_cherry",), ("_apple", "_banana", "_cherry"),
])
def test_missing_is_what_a_run_requests(work, preferred, present):
    """With presence checks only, a run generates exactly what is missing."""
    pipeline = _pipeline(preferred_target_category=preferred)
    seed = _make(work, f"{ROSE}.png")
    others = [_make(work, f"{ROSE}{suffix}.png") for suffix in present]
    group = _only(report_coverage(pipeline, str(work)))

    clear_base_stem_dir_cache()
    clear_generate_gate_cache()
    requested, stems = set(), set()
    callbacks = ActionCallbacks(
        generate_callback=lambda _path, suffix=None, target_dir=None: requested.add(suffix))
    for path in [seed] + others:
        run_pipeline_with_context(
            pipeline, path, callbacks, base_directory=str(work), processed_stems=stems)
    missing = {c.suffix for c in group.in_state(CoverageState.MISSING)}
    if group.skip_reason:
        assert requested == set()
    else:
        assert missing == requested
