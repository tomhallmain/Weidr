"""
The stem-group post-mortem of a batch pipeline run
(Weidr.compare.pipeline_post_mortem, written by Weidr.compare.classifier_pipeline_batch).

The runs here use preferred_target_category, so each stem group is decided at
the first member the run reaches and evaluated on its preferred file: what the
post-mortem says about a group does not depend on gather_files' file order.
Each category's GENERATE node fires when the category's target directory has
no file of the stem (category-fill style). Teikr is replaced by a fake;
related-image directories are empty, so seed filing is not checked.
"""

import importlib.util
import json
import os
import re

import pytest
from PIL import Image

from Weidr.compare import classifier_pipeline_batch as pipeline_batch
from Weidr.compare.classifier_pipeline import (
    BaseStemMatchCondition,
    ClassifierPipeline,
    NodeOutcome,
    OutcomeType,
    PipelineNode,
)
from Weidr.compare.pipeline_post_mortem import (
    failing_conditions,
    iter_groups,
    render_log_text,
)
from Weidr.compare.pipeline_run_control import CANCEL_SHUTDOWN, CANCEL_USER, PipelineRunControl
from Weidr.files.related_image import clear_base_stem_dir_cache, clear_generate_gate_cache
from Weidr.utils.config import config
from Weidr.utils.constants import ClassifierActionType
from Weidr.utils.translations import _

# Suffixes of at most four characters: base-stem extraction does not absorb them.
CAT_MAP = {"Seed": "_sd", "Coherent": "_co", "Apple": "_ap", "Inco": "_in"}

# Stem groups by base stem: the files each one holds.
GROUPS = {
    "stemgroup01x": ["stemgroup01x.png", "stemgroup01x_co.png"],           # preferred present
    "stemgroup02x": ["stemgroup02x.png", "stemgroup02x_co.png"],           # + Apple filed
    "stemgroup03x": ["stemgroup03x.png"],                                   # preferred missing
    "stemgroup05x": ["stemgroup05x_ap.png"],                                # no seed, no preferred
    "stemgroup07x": ["stemgroup07x.png", "stemgroup07x__c.png"],           # preferred, truncated suffix
    "stemgroup08x": ["stemgroup08x.png", "stemgroup08x__co.png"],          # preferred, double separator
    "stemgroup10x": ["stemgroup10x.png", "stemgroup10x_co.png"],           # same as 01
}


class _FakeTeikr:
    batches: list = []
    fail = False

    def run_batch(self, generation_type, batch_args):
        if _FakeTeikr.fail:
            raise RuntimeError("teikr down")
        _FakeTeikr.batches.append(list(batch_args))


@pytest.fixture(autouse=True)
def _environment(monkeypatch):
    clear_base_stem_dir_cache()
    clear_generate_gate_cache()
    monkeypatch.setattr(config, "directories_to_search_for_related_images", [])
    import extensions.teikr_client as teikr_client
    monkeypatch.setattr(teikr_client, "TeikrClient", _FakeTeikr)
    _FakeTeikr.batches = []
    _FakeTeikr.fail = False
    yield
    clear_base_stem_dir_cache()
    clear_generate_gate_cache()


def _png(path) -> None:
    Image.new("RGB", (4, 4), (128, 128, 128)).save(path, format="PNG")


@pytest.fixture
def targets(tmp_path):
    """One target directory per generated category; Apple already holds
    stemgroup02x's file."""
    dirs = {suffix: tmp_path / "targets" / suffix.strip("_") for suffix in ("_co", "_ap", "_in")}
    for d in dirs.values():
        d.mkdir(parents=True)
    _png(dirs["_ap"] / "stemgroup02x_ap.png")
    return {suffix: str(d) for suffix, d in dirs.items()}


@pytest.fixture
def work_dir(tmp_path, targets):
    directory = tmp_path / "work"
    directory.mkdir()
    for names in GROUPS.values():
        for name in names:
            _png(directory / name)
    return str(directory)


def _generate_node(name, suffix, target_dir):
    return PipelineNode(
        name=name,
        condition=BaseStemMatchCondition(require_match=False, search_directory=target_dir),
        on_match=NodeOutcome(OutcomeType.EXECUTE_AND_CONTINUE,
                             action_type=ClassifierActionType.GENERATE, action_modifier=suffix),
        on_no_match=NodeOutcome.continue_(),
    )


@pytest.fixture
def pipeline(targets):
    return ClassifierPipeline(
        name="PostMortem",
        category_map=dict(CAT_MAP),
        seed_category="Seed",
        preferred_target_category="Coherent",
        nodes=[
            _generate_node("Generate Coherent", "_co", targets["_co"]),
            _generate_node("Generate Apple", "_ap", targets["_ap"]),
            _generate_node("Generate Inco", "_in", targets["_in"]),
        ],
    )


def _run(pipeline, directories, run_control=None):
    outcome = pipeline_batch.run_pipeline_over_directories(
        pipeline, directories, run_control=run_control)
    with open(outcome.dump_path, encoding="utf-8") as f:
        dump = json.load(f)
    return outcome, dump["post_mortem"]


def _groups(post_mortem) -> dict:
    """{base stem: (outcome bucket, state bucket, group)}."""
    return {g["base_stem"]: (b, sb, g) for b, sb, g in iter_groups(post_mortem)}


def _real_members(group) -> list:
    return [m for m in group["members"] if m[1] != "expected_preferred"]


@pytest.fixture
def completed(pipeline, work_dir):
    return _run(pipeline, [work_dir])


class TestCoverage:
    def test_every_stem_group_and_file_is_listed(self, completed):
        _outcome, pm = completed
        assert set(_groups(pm)) == set(GROUPS)
        assert pm["totals"]["groups"] == len(GROUPS)
        assert pm["totals"]["files"] == sum(len(v) for v in GROUPS.values())

    def test_one_decision_per_group_the_rest_already_decided(self, completed):
        _outcome, pm = completed
        for stem, (_b, _sb, group) in _groups(pm).items():
            deciding = [m for m in _real_members(group) if m[2] != "already_decided"]
            assert len(deciding) == 1, stem
            assert len(group["decisions"]) == 1, stem

    def test_status_and_presentation(self, completed):
        outcome, pm = completed
        assert pm["status"] == "completed"
        assert pm["presented"] is True
        assert outcome.post_mortem["dump_path"] == outcome.dump_path
        assert [b["number"] for b in outcome.post_mortem["buckets"]] == [
            b["number"] for b in pm["buckets"]]
        assert "state_buckets" not in outcome.post_mortem["buckets"][0]

    def test_group_omits_what_the_bucket_key_says(self, completed):
        _outcome, pm = completed
        _b, _sb, group = _groups(pm)["stemgroup05x"]
        assert "disposition" not in group
        # Skipped group: no fates, only what is present.
        assert group["categories"] == {"Apple": {"wd": ["stemgroup05x_ap.png"]}}
        [member] = group["members"]
        assert member[:3] == ["stemgroup05x_ap.png", "derivative:Apple", "skipped_group"]
        # The only extra is the reference to the skip's report message.
        assert set(member[3]) == {"messages"} and member[3]["messages"]


class TestBuckets:
    def test_same_outcome_and_before_state_share_a_state_bucket(self, completed):
        _outcome, pm = completed
        groups = _groups(pm)
        bucket, state_bucket, _g = groups["stemgroup01x"]
        assert groups["stemgroup10x"][1]["number"] == state_bucket["number"]
        # Natural order: 01 before 10.
        # The double-separator preferred file counts as present; natural order.
        assert [g["base_stem"] for g in state_bucket["groups"]] == [
            "stemgroup01x", "stemgroup08x", "stemgroup10x"]
        assert bucket["key"]["disposition"] == "evaluated"
        assert bucket["key"]["actions"] == ["GENERATE _ap", "GENERATE _in"]
        assert state_bucket["categories"] == {
            "Seed": "seed", "Coherent": "present", "Apple": "absent", "Inco": "absent"}

    def test_different_before_state_same_outcome_is_a_sibling_state_bucket(self, completed):
        _outcome, pm = completed
        groups = _groups(pm)
        bucket3, state3, _g3 = groups["stemgroup03x"]
        bucket7, state7, _g7 = groups["stemgroup07x"]
        assert bucket3["number"] == bucket7["number"]
        assert state3["number"] != state7["number"]
        assert state3["categories"]["Coherent"] == "absent"
        assert state7["categories"]["Coherent"] == "variant_only"

    def test_preferred_under_another_name_is_flagged(self, completed):
        _outcome, pm = completed
        _b, _sb, group = _groups(pm)["stemgroup07x"]
        assert "preferred_variant_only" in group["flags"]
        assert group["categories"]["Coherent"]["wd"] == ["stemgroup07x__c.png"]
        assert pm["flag_totals"]["preferred_variant_only"] == 1

    def test_present_category_gives_its_own_bucket_and_says_why_not(self, completed):
        _outcome, pm = completed
        bucket, state_bucket, group = _groups(pm)["stemgroup02x"]
        assert bucket["number"] != _groups(pm)["stemgroup01x"][0]["number"]
        assert state_bucket["categories"]["Apple"] == "filed"
        assert bucket["key"]["actions"] == ["GENERATE _in"]
        apple = group["categories"]["Apple"]
        assert apple["filed"] == ["stemgroup02x_ap.png"]
        assert apple["fate"] == "present_no_action"
        assert apple["why"]["reason"] == "no_match"
        assert apple["why"]["failing"][0]["type"] == "base_stem_match"
        assert group["categories"]["Coherent"]["fate"] == "preferred_source"
        assert group["categories"]["Seed"]["fate"] == "seed"
        assert bucket["fate_counts"]["Apple"] == {"present_no_action": 1}

    def test_preferred_guard_recorded_in_trail(self, completed):
        _outcome, pm = completed
        _b, _sb, group = _groups(pm)["stemgroup01x"]
        steps = {s["node"]: s["step"] for s in group["decisions"][0]["node_trail"]}
        assert steps == {"Generate Coherent": "guard_preferred",
                         "Generate Apple": "matched", "Generate Inco": "matched"}

    def test_missing_preferred_is_requested_from_seed(self, completed):
        _outcome, pm = completed
        bucket, _sb, group = _groups(pm)["stemgroup03x"]
        assert bucket["key"]["disposition"] == "preferred_requested"
        sources = {a["modifier"]: a["source"] for a in group["actions"]}
        assert sources == {
            "_co": "stemgroup03x.png", "_ap": "stemgroup03x_co.png", "_in": "stemgroup03x_co.png"}
        expected = [m for m in group["members"] if m[1] == "expected_preferred"]
        assert expected == [["stemgroup03x_co.png", "expected_preferred", "requested_from_seed"]]
        assert group["categories"]["Coherent"]["fate"] == "requested"

    def test_skipped_group_carries_its_skip_code(self, completed):
        _outcome, pm = completed
        bucket, _sb, _group = _groups(pm)["stemgroup05x"]
        assert bucket["key"]["disposition"] == "skipped"
        assert bucket["key"]["detail"] == "no_seed_for_preferred"
        assert bucket["key"]["seed"] == "0/not_checked"
        assert set(bucket["fate_counts"]["Apple"]) == {"group_skipped"}

    def test_bucket_order_follows_disposition(self, completed):
        _outcome, pm = completed
        order = [b["key"]["disposition"] for b in pm["buckets"]]
        assert order.index("skipped") < order.index("preferred_requested") < order.index("evaluated")


class TestDispatchResults:
    def test_generates_sent_in_a_batch(self, completed):
        _outcome, pm = completed
        generates = [a for _b, _sb, group in _groups(pm).values()
                     for a in group.get("actions", []) if a["action"] == "GENERATE"]
        assert generates
        for action in generates:
            assert action["result"] == "batch_sent"
            assert action["batch"] >= 1

    def test_exhausted_walk_without_default_records_no_action(self, completed):
        _outcome, pm = completed
        _b, _sb, group = _groups(pm)["stemgroup01x"]
        assert all(a["action"] is not None for a in group["actions"])
        assert group["decisions"][0]["terminal"]["exhausted"] == "last_execute_and_continue"

    def test_failed_batch_is_attributed(self, pipeline, work_dir):
        _FakeTeikr.fail = True
        _outcome, pm = _run(pipeline, [work_dir])
        _b, _sb, group = _groups(pm)["stemgroup01x"]
        generates = [a for a in group["actions"] if a["action"] == "GENERATE"]
        assert {a["result"] for a in generates} == {"batch_failed"}
        assert "teikr down" in generates[0]["error"]


class TestWhenPresented:
    def test_shutdown_writes_the_block_without_presenting_it(self, pipeline, work_dir):
        control = PipelineRunControl("r1", [work_dir])
        control.request_cancel(CANCEL_SHUTDOWN)
        outcome, pm = _run(pipeline, [work_dir], run_control=control)
        assert pm["status"] == "interrupted"
        assert pm["presented"] is False
        assert pm["run"]["directories_not_scanned"] == [work_dir]
        assert outcome.post_mortem is None

    def test_user_stop_is_presented(self, pipeline, work_dir):
        control = PipelineRunControl("r2", [work_dir])
        control.request_cancel(CANCEL_USER)
        outcome, pm = _run(pipeline, [work_dir], run_control=control)
        assert pm["status"] == "cancelled"
        assert pm["presented"] is True
        assert outcome.post_mortem is not None


class TestLogText:
    def test_default_log_holds_the_index_only(self, completed):
        outcome, pm = completed
        text = render_log_text(pm, outcome.dump_path, detailed=False)
        assert _("Buckets") in text
        assert outcome.dump_path in text
        assert "stemgroup01x" not in text

    def test_detailed_log_adds_groups(self, completed):
        outcome, pm = completed
        text = render_log_text(pm, outcome.dump_path, detailed=True)
        assert "stemgroup01x" in text


class TestFailingConditions:
    def test_false_operand_of_and(self):
        tree = {"type": "composite", "operator": "AND", "matched": False, "children": [
            {"type": "related_image", "label": "r", "matched": True},
            {"type": "base_stem_match", "label": "b", "matched": False},
        ]}
        assert [c["type"] for c in failing_conditions(tree)] == ["base_stem_match"]

    def test_matching_operand_under_not(self):
        tree = {"type": "composite", "operator": "NOT", "matched": False, "children": [
            {"type": "unknown_suffix", "label": "u", "matched": True},
        ]}
        assert [c["type"] for c in failing_conditions(tree)] == ["unknown_suffix"]


def test_codes_survive_the_anonymizer(completed):
    """Every word of the block's codes is kept by scripts/anonymize_pipeline_dump.py."""
    path = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "anonymize_pipeline_dump.py")
    spec = importlib.util.spec_from_file_location("anonymize_pipeline_dump", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _outcome, pm = completed
    codes = {pm["status"]}
    for bucket in pm["buckets"]:
        codes.add(bucket["key"]["disposition"])
        for fates in bucket["fate_counts"].values():
            codes.update(fates)
        for state_bucket in bucket["state_buckets"]:
            codes.update(state_bucket["categories"].values())
        codes.update(bucket["flag_counts"])
    for _b, _sb, group in iter_groups(pm):
        for member in group["members"]:
            codes.add(member[1].split(":")[0])
            codes.add(member[2])
        codes.update(a["result"] for a in group.get("actions", []))
    words = {w.lower() for code in codes if code for w in re.findall(r"[^\W_]+", code)}
    missing = {w for w in words if len(w) > 1 and w not in module.EXPECTED_TERMS}
    assert not missing


def test_anonymizer_keeps_keys_of_dicts_inside_lists():
    """A list under a data-keyed name ("categories") holds dicts whose keys
    are structure: only a dict that is the key's own value has data keys."""
    path = os.path.join(os.path.dirname(__file__), "..", "..", "scripts", "anonymize_pipeline_dump.py")
    spec = importlib.util.spec_from_file_location("anonymize_pipeline_dump", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import random
    anonymizer = module.Anonymizer(random.Random(0), set(), keep_categories=False)
    dump = {
        "pipeline": {"name": "zebra pipeline", "category_map": {"Zebra": "_zeb"}},
        "post_mortem": {"pipeline": {"categories": [{"name": "Zebra", "role": "plain"}]}},
    }
    anonymizer.collect_categories(dump)
    anonymizer.collect(dump)
    anonymizer.build_mapping()
    out = anonymizer.apply(dump)
    assert set(out["post_mortem"]["pipeline"]["categories"][0]) == {"name", "role"}
