import csv
import sys
import unittest
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "evaluation"))

from agent import (
    _validate_allocations_override,
    _validate_llm_json_shape,
    validate_plan,
)
from data_layer import DatasetStore
from evaluation.independent_audit import IndependentAllocationAuditor
from optimizer import _extract_min_outcomes_rule, evaluate_and_optimize


class MinimumOutcomeGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = DatasetStore.load(REPO_ROOT / "dataset")
        cls.request = next(
            dict(row) for row in cls.store.marketing_requests if row["case_id"] == "case_43"
        )

    def test_supported_minimum_phrasings(self) -> None:
        self.assertEqual(_extract_min_outcomes_rule("Require at least 9 confirmed outcomes."), (9, None))
        self.assertEqual(_extract_min_outcomes_rule("Minimum of 8 qualifying outcomes."), (8, None))
        self.assertEqual(_extract_min_outcomes_rule("No fewer than 7 confirmed outcomes."), (7, None))

    def test_unrecognized_minimum_fails_closed(self) -> None:
        value, error = _extract_min_outcomes_rule(
            "Do not fund an option until no fewer than nine confirmed outcomes are reached."
        )
        self.assertIsNone(value)
        self.assertIsNotNone(error)

        request = dict(self.request)
        request["question"] = (
            "Do not fund an option until no fewer than nine confirmed outcomes are reached."
        )
        opt = evaluate_and_optimize(self.store.build_case_evidence(request))
        self.assertEqual(opt["allocations"], [])
        self.assertTrue(opt["question_rule_errors"])

    def test_override_cannot_fund_optimizer_rejected_pair(self) -> None:
        request = dict(self.request)
        request["question"] = "Require at least 999 confirmed outcomes before funding."
        context = self.store.build_case_evidence(request)
        opt = evaluate_and_optimize(context)
        pair = ("ad_41", "scope_333")
        self.assertEqual(opt["allocations"], [])
        self.assertNotIn(pair, {(c["ad_variant_id"], c["scope_id"]) for c in opt["candidates"]})
        self.assertIn(
            pair,
            {(d["ad_variant_id"], d["scope"]["scope_id"]) for d in opt["decision_metrics"]},
        )
        override = [{
            "ad_variant_id": pair[0],
            "scope": {"scope_id": pair[1]},
            "allocation_usd": 160,
        }]
        self.assertIsNone(_validate_allocations_override(override, context, opt))

    def test_independent_auditor_rejects_below_threshold_allocation(self) -> None:
        request = dict(self.request)
        request["question"] = "Require at least 999 confirmed outcomes before funding."
        context = self.store.build_case_evidence(request)
        opt = evaluate_and_optimize(context)
        audit = IndependentAllocationAuditor(REPO_ROOT / "dataset")
        result = audit.audit(
            request,
            [{
                "ad_variant_id": "ad_41",
                "scope": {"scope_id": "scope_333"},
                "allocation_usd": 160,
            }],
            opt["decision_metrics"],
            0,
        )
        self.assertTrue(any("candidate eligibility" in issue for issue in result["issues"]))

    def test_unparseable_per_ad_value_fails_closed_and_is_audited(self) -> None:
        request = next(
            dict(row)
            for row in self.store.marketing_requests
            if row["objective"] == "net_value"
            and evaluate_and_optimize(self.store.build_case_evidence(row))["candidates"]
        )
        original_opt = evaluate_and_optimize(self.store.build_case_evidence(request))
        pair = original_opt["candidates"][0]
        ad_id = pair["ad_variant_id"]
        scope_id = pair["scope_id"]
        request["question"] = (
            f"Maximize net value; contribution for {ad_id} is approximately $100 per outcome."
        )
        context = self.store.build_case_evidence(request)
        opt = evaluate_and_optimize(context)
        self.assertTrue(opt["question_rule_errors"])
        self.assertNotIn(
            (ad_id, scope_id),
            {(candidate["ad_variant_id"], candidate["scope_id"]) for candidate in opt["candidates"]},
        )

        result = IndependentAllocationAuditor(REPO_ROOT / "dataset").audit(
            request,
            [{
                "ad_variant_id": ad_id,
                "scope": {"scope_id": scope_id},
                "allocation_usd": 1,
            }],
            opt["decision_metrics"],
            float(request["budget_usd"]) - 1,
        )
        self.assertTrue(any("not safely parseable" in issue for issue in result["issues"]))
        self.assertTrue(any("candidate eligibility" in issue for issue in result["issues"]))

    def test_unified_validator_rejects_malformed_or_duplicate_allocations(self) -> None:
        context = self.store.build_case_evidence(self.request)
        opt = evaluate_and_optimize(context)

        malformed = [{"ad_variant_id": "ad_41", "scope": {"scope_id": "scope_333"}, "allocation_usd": True}]
        self.assertIsNone(validate_plan(malformed, context, opt, require_candidate_set=True))

        if opt["allocations"]:
            duplicate = [opt["allocations"][0], opt["allocations"][0]]
            self.assertIsNone(validate_plan(duplicate, context, opt, require_candidate_set=True))

        self.assertIsNotNone(
            validate_plan(opt["allocations"], context, opt, require_candidate_set=True)
        )

    def test_llm_json_shape_rejects_wrong_field_types(self) -> None:
        valid = {
            "creative_recommendations": [],
            "comparisons": [],
            "evidence_refs": [],
            "rationale": "Deterministic rationale.",
            "allocation_override": None,
        }
        self.assertTrue(_validate_llm_json_shape(valid))

        malformed = dict(valid)
        malformed["evidence_refs"] = {}
        self.assertFalse(_validate_llm_json_shape(malformed))

        malformed = dict(valid)
        malformed["rationale"] = {"text": "not a string"}
        self.assertFalse(_validate_llm_json_shape(malformed))

    def test_independent_auditor_matches_existing_output_metrics(self) -> None:
        with (REPO_ROOT / "output.csv").open("r", encoding="utf-8", newline="") as fh:
            row = next(item for item in csv.DictReader(fh) if item["case_id"] == "case_43")
        audit = IndependentAllocationAuditor(REPO_ROOT / "dataset")
        import json

        result = audit.audit(
            self.request,
            json.loads(row["allocations_json"]),
            json.loads(row["decision_metrics_json"]),
            float(row["unallocated_budget_usd"]),
        )
        self.assertEqual(result["issues"], [])


if __name__ == "__main__":
    unittest.main()
