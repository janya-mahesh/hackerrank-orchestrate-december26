"""Independent allocation and metric audit using raw SQLite records.

This module intentionally does not import the optimizer or data-layer transforms.
"""

from __future__ import annotations

import math
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any


def _read_table(dataset_dir: Path, database: str, table: str) -> list[dict[str, Any]]:
    conn = sqlite3.connect(str(dataset_dir / database))
    conn.row_factory = sqlite3.Row
    try:
        return [dict(row) for row in conn.execute(f'SELECT * FROM "{table}"')]
    finally:
        conn.close()


def _id_order(value: str) -> int:
    match = re.search(r"(\d+)$", value or "")
    return int(match.group(1)) if match else 0


def _latest(rows: list[dict[str, Any]], id_key: str) -> dict[str, Any] | None:
    if not rows:
        return None
    return max(rows, key=lambda row: (row.get("reported_on") or "", _id_order(row[id_key])))


def _parse_minimum_independently(question: str) -> tuple[int | None, str | None]:
    """Reference parser deliberately maintained separately from optimizer parsing."""
    accepted = (
        r"\b(?:at least|no fewer than|no less than|minimum(?:\s+of)?)\s+"
        r"(\d+)\s+(?:(?:confirmed|qualifying)\s+){0,2}outcomes?\b",
        r"\b(?:require|requires|need|needs|must have|must reach|threshold of)\s+"
        r"(\d+)\s+(?:(?:confirmed|qualifying)\s+){0,2}outcomes?\b",
    )
    parsed = {
        int(match.group(1))
        for expression in accepted
        for match in re.finditer(expression, question, re.IGNORECASE)
    }
    if len(parsed) > 1:
        return None, "Independent audit: conflicting minimum-outcome rules are ambiguous."
    if parsed:
        return next(iter(parsed)), None

    for sentence in re.split(r"(?<=[.!?;])\s+", question):
        if (
            re.search(r"\boutcomes?\b", sentence, re.IGNORECASE)
            and re.search(
                r"\b(at least|minimum|no fewer|no less|require(?:s|d)?|need(?:s)?|must|threshold)\b",
                sentence,
                re.IGNORECASE,
            )
        ):
            return None, "Independent audit: minimum-outcome rule is not safely parseable."
    return 0, None


def _meets_limit(value: float | None, operator: str, limit: float | None) -> bool | None:
    if value is None or limit is None:
        return None
    if operator == "<=":
        return value <= limit + 1e-9
    if operator == ">=":
        return value >= limit - 1e-9
    if operator == "<":
        return value < limit - 1e-9
    if operator == ">":
        return value > limit + 1e-9
    return None


class IndependentAllocationAuditor:
    """Reconstruct candidate eligibility from source tables without optimizer helpers."""

    def __init__(self, dataset_dir: Path) -> None:
        self.dataset_dir = dataset_dir
        self.scopes = _read_table(dataset_dir, "case_scopes.sqlite", "case_scopes")
        self.ads = _read_table(dataset_dir, "ads.sqlite", "ads")
        self.deliveries = _read_table(dataset_dir, "delivery_report.sqlite", "delivery_report")
        self.outcomes = _read_table(dataset_dir, "outcome_reports.sqlite", "outcome_reports")
        self.secondaries = _read_table(dataset_dir, "secondary_reports.sqlite", "secondary_reports")
        self.limits = _read_table(dataset_dir, "ad_limits.sqlite", "ad_limits")

        self.scopes_by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.deliveries_by_scope: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.outcomes_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.secondaries_by_delivery: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.limits_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for row in self.scopes:
            self.scopes_by_case[row["case_id"]].append(row)
        for row in self.deliveries:
            self.deliveries_by_scope[row["scope_id"]].append(row)
        for row in self.outcomes:
            self.outcomes_by_delivery[row["delivery_id"]].append(row)
        for row in self.secondaries:
            self.secondaries_by_delivery[row["delivery_id"]].append(row)
        for row in self.limits:
            self.limits_by_pair[(row["scope_id"], row["ad_id"])].append(row)

    def audit(
        self,
        request: dict[str, str],
        allocations: list[Any],
        decision_metrics: list[Any],
        unallocated_budget: float,
    ) -> dict[str, Any]:
        issues: list[str] = []
        cutoff = request["as_of"]
        budget = float(request["budget_usd"])
        minimum, minimum_error = _parse_minimum_independently(request["question"])
        if minimum_error:
            issues.append(minimum_error)

        scope_rows = self.scopes_by_case.get(request["case_id"], [])
        scope_by_id = {scope["scope_id"]: scope for scope in scope_rows}
        campaign_ads = [ad for ad in self.ads if ad["campaign_id"] == request["campaign_id"]]
        ad_by_id = {ad["ad_id"]: ad for ad in campaign_ads}

        visible_deliveries: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for scope in scope_rows:
            for delivery in self.deliveries_by_scope.get(scope["scope_id"], []):
                if (delivery.get("delivery_date") or "") <= cutoff:
                    visible_deliveries[scope["scope_id"]].append(delivery)

        active_limits: dict[tuple[str, str], dict[str, Any]] = {}
        for (scope_id, ad_id), rows in self.limits_by_pair.items():
            if scope_id not in scope_by_id:
                continue
            visible = [
                row for row in rows
                if (row.get("reported_on") or "") <= cutoff
                and (row.get("effective_on") or "") <= cutoff
            ]
            if visible:
                active_limits[(scope_id, ad_id)] = max(
                    visible,
                    key=lambda row: (
                        row.get("effective_on") or "",
                        row.get("reported_on") or "",
                        _id_order(row["limit_id"]),
                    ),
                )

        contribution_by_ad: dict[str, float] = {}
        for (_scope_id, ad_id), limit_row in active_limits.items():
            match = re.search(
                r"Contribution is \$([0-9]+(?:\.[0-9]+)?)\s+per qualifying",
                limit_row.get("reason") or "",
                re.IGNORECASE,
            )
            if match:
                contribution_by_ad[ad_id] = float(match.group(1))
        question = request["question"]
        parsed_question_ads: set[str] = set()
        effective = re.search(r"effective on (\d{4}-\d{2}-\d{2})", question, re.IGNORECASE)
        if not effective or effective.group(1) <= cutoff:
            patterns = (
                (r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per qualifying (?:unit|order)\s*)?for\s+(ad_\d+)", 1, 2),
                (r"(ad_\d+)\s+(?:contributes|generates|earns|yields)\s+\$([0-9]+(?:\.[0-9]+)?)", 2, 1),
            )
            for expression, amount_index, ad_index in patterns:
                for match in re.finditer(expression, question, re.IGNORECASE):
                    ad_id = match.group(ad_index)
                    parsed_question_ads.add(ad_id)
                    contribution_by_ad.setdefault(
                        ad_id,
                        float(match.group(amount_index)),
                    )
        contribution_errors: list[str] = []
        if re.search(r"\b(contribution|net value|revenue|margin|signed economics?)\b", question, re.IGNORECASE):
            for ad_match in re.finditer(r"\bad_\d+\b", question, re.IGNORECASE):
                ad_id = ad_match.group(0)
                nearby = question[max(0, ad_match.start() - 90):ad_match.end() + 90]
                if (
                    re.search(r"\$\s*[0-9]", nearby)
                    and ad_id not in parsed_question_ads
                    and ad_id not in contribution_by_ad
                ):
                    contribution_errors.append(
                        f"Independent audit: contribution value for {ad_id} is not safely parseable."
                    )
        if request["objective"] == "net_value":
            issues.extend(contribution_errors)
        default_contribution = float(request["outcome_value_usd"]) if request.get("outcome_value_usd") else None
        if contribution_errors:
            default_contribution = None
        incentive = float(request.get("incentive_cost_usd") or 0)
        full_budget_mode = (
            "reservations are full-budget alternatives" in question.lower()
            or "multiplying its reservation price by historical outcomes per historical ad dollar" in question.lower()
        )

        metric_map: dict[tuple[str, str], dict[str, Any]] = {}
        candidate_pairs: set[tuple[str, str]] = set()
        for scope_id, deliveries in visible_deliveries.items():
            scope = scope_by_id[scope_id]
            grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for delivery in deliveries:
                if delivery["ad_id"] in ad_by_id:
                    grouped[delivery["ad_id"]].append(delivery)

            for ad_id, pair_deliveries in grouped.items():
                ad = ad_by_id[ad_id]
                spend = sum(float(delivery["spend_usd"] or 0) for delivery in pair_deliveries)
                outcome_states: list[str] = []
                outcome_counts: list[int] = []
                secondary_states: list[str] = []
                secondary_numerators: list[int] = []
                secondary_denominators: list[int] = []

                for delivery in pair_deliveries:
                    outcome_snapshots = [
                        row for row in self.outcomes_by_delivery.get(delivery["delivery_id"], [])
                        if row["event"] == request["success_event"]
                        and row["stage"] == "outcome"
                        and (row.get("reported_on") or "") <= cutoff
                    ]
                    latest_outcome = _latest(outcome_snapshots, "report_id")
                    if latest_outcome is None:
                        outcome_states.append("unavailable")
                    elif latest_outcome.get("count") is None or (
                        latest_outcome.get("settles_on") and latest_outcome["settles_on"] > cutoff
                    ):
                        outcome_states.append("pending")
                    else:
                        outcome_states.append("confirmed")
                        outcome_counts.append(int(latest_outcome["count"]))

                    secondary_snapshots = [
                        row for row in self.secondaries_by_delivery.get(delivery["delivery_id"], [])
                        if row["metric"] == request["secondary_metric"]
                        and (row.get("reported_on") or "") <= cutoff
                    ]
                    latest_secondary = _latest(secondary_snapshots, "report_id")
                    if latest_secondary is None:
                        secondary_states.append("unavailable")
                    elif latest_secondary.get("settles_on") and latest_secondary["settles_on"] > cutoff:
                        secondary_states.append("pending")
                    elif latest_secondary.get("numerator") is None:
                        secondary_states.append(
                            "pending" if latest_secondary.get("settles_on") else "unavailable"
                        )
                    elif latest_secondary.get("denominator") in (None, 0):
                        secondary_states.append("unavailable")
                    else:
                        secondary_states.append("confirmed")
                        secondary_numerators.append(int(latest_secondary["numerator"]))
                        secondary_denominators.append(int(latest_secondary["denominator"]))

                if outcome_states and all(state == "confirmed" for state in outcome_states) and outcome_counts:
                    outcome_status = "confirmed"
                    outcome_count: int | None = sum(outcome_counts)
                elif "pending" in outcome_states:
                    outcome_status = "pending"
                    outcome_count = None
                else:
                    outcome_status = "unavailable"
                    outcome_count = None

                if (
                    secondary_states
                    and all(state == "confirmed" for state in secondary_states)
                    and sum(secondary_denominators) > 0
                ):
                    secondary_status = "confirmed"
                    secondary_value: float | None = round(
                        sum(secondary_numerators) / sum(secondary_denominators) * 100,
                        2,
                    )
                elif "pending" in secondary_states:
                    secondary_status = "pending"
                    secondary_value = None
                else:
                    secondary_status = "unavailable"
                    secondary_value = None
                try:
                    secondary_limit = float(request["secondary_limit_pct"])
                except (KeyError, TypeError, ValueError):
                    secondary_limit = None
                secondary_meets = _meets_limit(
                    secondary_value,
                    request["secondary_operator"],
                    secondary_limit,
                )

                primary_value: float | int | None = None
                primary_status = outcome_status
                projected_net_value: float | None = None
                efficiency: float | None = None
                if outcome_status == "confirmed" and outcome_count is not None:
                    objective = request["objective"]
                    if objective == "cost_per_outcome":
                        if outcome_count > 0:
                            primary_value = round(spend / outcome_count, 2)
                            efficiency = -primary_value
                        else:
                            primary_status = "unavailable"
                    elif objective == "max_confirmed_outcomes":
                        primary_value = outcome_count
                        efficiency = outcome_count / spend if spend > 0 else 0.0
                    elif objective == "net_value":
                        contribution = contribution_by_ad.get(ad_id, default_contribution)
                        if contribution is None:
                            primary_status = "unavailable"
                        else:
                            net_per_outcome = contribution - incentive
                            if full_budget_mode and spend > 0:
                                projected_count = math.floor(budget * outcome_count / spend)
                                projected_net_value = round(projected_count * net_per_outcome - budget, 2)
                                primary_value = projected_net_value
                                primary_status = "projected"
                                efficiency = projected_net_value
                            else:
                                primary_value = round(outcome_count * net_per_outcome - spend, 2)
                                efficiency = primary_value / spend if spend > 0 else -1e9

                if int(scope.get("eligible") or 0) == 1 and ad.get("ad_source") == "campaign":
                    key = (ad_id, scope_id)
                    metric_map[key] = {
                        "primary": {"value": primary_value, "status": primary_status},
                        "secondary": {
                            "value": secondary_value,
                            "status": secondary_status,
                            "operator": request["secondary_operator"],
                            "limit": secondary_limit,
                            "meets_limit": secondary_meets,
                        },
                    }

                scope_cap = float(scope["max_spend_usd"]) if scope.get("max_spend_usd") is not None else budget
                limit = active_limits.get((scope_id, ad_id))
                ad_cap = (
                    float(limit["max_spend_usd"])
                    if limit and limit.get("max_spend_usd") is not None
                    else scope_cap
                )
                if limit and limit.get("remaining_capacity") is not None and int(limit["remaining_capacity"]) <= 0:
                    ad_cap = 0.0
                allocatable = (
                    int(scope.get("eligible") or 0) == 1
                    and ad.get("ad_source") == "campaign"
                    and budget > 0
                    and min(scope_cap, ad_cap) > 0
                    and outcome_status == "confirmed"
                    and primary_value is not None
                    and secondary_status == "confirmed"
                    and secondary_meets is True
                    and minimum is not None
                    and outcome_count is not None
                    and outcome_count >= minimum
                    and efficiency is not None
                    and (request["objective"] != "net_value" or primary_value > 0)
                    and (not full_budget_mode or projected_net_value is not None and projected_net_value > 0)
                )
                if allocatable:
                    candidate_pairs.add((ad_id, scope_id))

        parsed_metrics: dict[tuple[str, str], dict[str, Any]] = {}
        for metric in decision_metrics:
            if not isinstance(metric, dict) or not isinstance(metric.get("scope"), dict):
                issues.append("decision_metrics_json contains a malformed metric object.")
                continue
            key = (metric.get("ad_variant_id"), metric["scope"].get("scope_id"))
            if key in parsed_metrics:
                issues.append(f"decision_metrics_json duplicates {key}.")
            parsed_metrics[key] = metric
        if set(parsed_metrics) != set(metric_map):
            issues.append(
                f"Independent decision-metric coverage mismatch ({len(parsed_metrics)} vs {len(metric_map)})."
            )
        for key in set(parsed_metrics).intersection(metric_map):
            actual = parsed_metrics[key]
            expected = metric_map[key]
            for section in ("primary", "secondary"):
                actual_section = actual.get(section) or {}
                for field in ("status", "value"):
                    got = actual_section.get(field)
                    want = expected[section].get(field)
                    if isinstance(got, (int, float)) and isinstance(want, (int, float)):
                        if abs(float(got) - float(want)) > 1e-6:
                            issues.append(f"Independent {section}.{field} mismatch for {key}.")
                    elif got != want:
                        issues.append(f"Independent {section}.{field} mismatch for {key}.")
            for field in ("operator", "limit", "meets_limit"):
                got = (actual.get("secondary") or {}).get(field)
                want = expected["secondary"].get(field)
                if isinstance(got, (int, float)) and isinstance(want, (int, float)):
                    equal = abs(float(got) - float(want)) <= 1e-6
                else:
                    equal = got == want
                if not equal:
                    issues.append(f"Independent secondary.{field} mismatch for {key}.")

        total_allocated = 0.0
        scope_totals: dict[str, float] = defaultdict(float)
        seen_pairs: set[tuple[str, str]] = set()
        for allocation in allocations:
            if not isinstance(allocation, dict) or not isinstance(allocation.get("scope"), dict):
                issues.append("allocations_json contains a malformed allocation object.")
                continue
            ad_id = allocation.get("ad_variant_id")
            scope_id = allocation["scope"].get("scope_id")
            amount = allocation.get("allocation_usd")
            if not ad_id or not scope_id or not isinstance(amount, (int, float)) or amount <= 0:
                issues.append(f"allocations_json contains an invalid allocation: {allocation}.")
                continue
            pair = (ad_id, scope_id)
            if pair in seen_pairs:
                issues.append(f"allocations_json duplicates funded pair {pair}.")
            seen_pairs.add(pair)
            if pair not in candidate_pairs:
                issues.append(f"Independent audit: funded pair {pair} fails candidate eligibility.")
            scope = scope_by_id.get(scope_id)
            if scope is None or int(scope.get("eligible") or 0) != 1:
                issues.append(f"Independent audit: ineligible scope funded: {scope_id}.")
                continue
            scope_cap = float(scope["max_spend_usd"]) if scope.get("max_spend_usd") is not None else budget
            limit = active_limits.get((scope_id, ad_id))
            ad_cap = (
                float(limit["max_spend_usd"])
                if limit and limit.get("max_spend_usd") is not None
                else scope_cap
            )
            if limit and limit.get("remaining_capacity") is not None and int(limit["remaining_capacity"]) <= 0:
                ad_cap = 0.0
            if amount > min(scope_cap, ad_cap) + 1e-6:
                issues.append(f"Independent audit: allocation exceeds cap for {pair}.")
            scope_totals[scope_id] += float(amount)
            total_allocated += float(amount)

        for scope_id, amount in scope_totals.items():
            scope = scope_by_id[scope_id]
            cap = float(scope["max_spend_usd"]) if scope.get("max_spend_usd") is not None else budget
            if amount > cap + 1e-6:
                issues.append(f"Independent audit: combined allocations exceed scope cap for {scope_id}.")
        if total_allocated > budget + 1e-6:
            issues.append("Independent audit: allocations exceed the request budget.")
        if abs(total_allocated + unallocated_budget - budget) > 1e-4:
            issues.append("Independent audit: allocation and unallocated amount do not reconcile to budget.")

        return {
            "issues": issues,
            "expected_metrics": metric_map,
            "candidate_pairs": candidate_pairs,
        }
