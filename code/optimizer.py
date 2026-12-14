"""Deterministic metric calculation, guardrail verification, and budget allocation optimizer."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any


def _clean_num(val: float) -> int | float:
    """Return int if whole number (e.g., 55.0 -> 55), else rounded to 2 decimal places."""
    r = round(float(val), 2)
    if abs(r - round(r)) < 1e-6:
        return int(round(r))
    return r


def _parse_float(raw: str | None) -> float | None:
    if raw is None or str(raw).strip() == "":
        return None
    return float(str(raw).strip())


def _extract_per_ad_contributions(
    question: str,
    as_of: str,
    visible_limits: dict[tuple[str, str], dict[str, Any]],
    default_value: float | None,
) -> tuple[dict[str, float], list[str]]:
    """Extract per-ad contribution per qualifying outcome from visible ad_limits or question text."""
    per_ad: dict[str, float] = {}
    errors: list[str] = []

    # 1. From visible ad_limits reason text (already filtered <= as_of)
    for (_sid, ad_id), lim in visible_limits.items():
        reason = lim.get("reason") or ""
        m = re.search(r"Contribution is \$([0-9]+(?:\.[0-9]+)?)\s+per qualifying", reason, re.IGNORECASE)
        if m:
            per_ad[ad_id] = float(m.group(1))

    # 2. From question text: e.g. "$22 per qualifying unit for ad_09 and $25 for ad_11"
    # Check if there's an "effective on YYYY-MM-DD" gate in the sentence
    eff_match = re.search(r"effective on (\d{4}-\d{2}-\d{2})", question, re.IGNORECASE)
    if not eff_match or eff_match.group(1) <= as_of:
        patterns = (
            r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per qualifying (?:unit|order)\s*)?for\s+(ad_\d+)",
            r"(ad_\d+)\s+(?:contributes|generates|earns|yields)\s+\$([0-9]+(?:\.[0-9]+)?)"
            r"(?:\s+per qualifying (?:unit|order))?",
        )
        parsed_question_ads: set[str] = set()
        for pattern_index, pattern in enumerate(patterns):
            for m in re.finditer(pattern, question, re.IGNORECASE):
                amount, ad_id = (m.group(1), m.group(2)) if pattern_index == 0 else (m.group(2), m.group(1))
                parsed_question_ads.add(ad_id)
                per_ad.setdefault(ad_id, float(amount))

        economic_context = re.search(
            r"\b(contribution|net value|revenue|margin|signed economics?)\b",
            question,
            re.IGNORECASE,
        )
        if economic_context:
            for ad_match in re.finditer(r"\bad_\d+\b", question, re.IGNORECASE):
                ad_id = ad_match.group(0)
                near_money = re.search(
                    r"\$[0-9]+(?:\.[0-9]+)?",
                    question[max(0, ad_match.start() - 90):ad_match.end() + 90],
                )
                if near_money and ad_id not in parsed_question_ads and ad_id not in per_ad:
                    errors.append(f"Could not safely parse the explicit contribution value for {ad_id}.")

    if default_value is not None and not errors:
        # Used as fallback for any ad without explicit per-ad override
        per_ad.setdefault("__default__", default_value)

    return per_ad, errors


def _extract_min_outcomes_rule(question: str) -> tuple[int | None, str | None]:
    """Parse supported minimum-outcome wording and fail closed on ambiguous requirements."""
    patterns = (
        r"\b(?:at least|no fewer than|no less than|minimum(?:\s+of)?)\s+"
        r"(\d+)\s+(?:(?:confirmed|qualifying)\s+){0,2}outcomes?\b",
        r"\b(?:require|requires|need|needs|must have|must reach|threshold of)\s+"
        r"(\d+)\s+(?:(?:confirmed|qualifying)\s+){0,2}outcomes?\b",
    )
    values = {
        int(match.group(1))
        for pattern in patterns
        for match in re.finditer(pattern, question, re.IGNORECASE)
    }
    if len(values) > 1:
        return None, "Conflicting minimum confirmed-outcome thresholds were found; leaving budget unallocated."
    if values:
        return next(iter(values)), None

    # A threshold-like phrase near outcome language is a rule even if its number or
    # wording is outside the supported grammar. Never silently convert it to zero.
    for sentence in re.split(r"(?<=[.!?;])\s+", question):
        has_outcomes = re.search(r"\boutcomes?\b", sentence, re.IGNORECASE)
        has_threshold_intent = re.search(
            r"\b(at least|minimum|no fewer|no less|require(?:s|d)?|need(?:s)?|must|threshold)\b",
            sentence,
            re.IGNORECASE,
        )
        if has_outcomes and has_threshold_intent:
            return None, "Could not safely parse the minimum confirmed-outcome rule; leaving budget unallocated."
    return 0, None


def _is_full_budget_reservation_mode(question: str) -> bool:
    q = question.lower()
    return "reservations are full-budget alternatives" in q or (
        "multiplying its reservation price by historical outcomes per historical ad dollar" in q
    )


def _check_secondary_limit(value: float | None, operator: str, limit_pct: float | None) -> bool | None:
    if value is None or limit_pct is None:
        return None
    if operator == "<=":
        return value <= limit_pct + 1e-9
    if operator == ">=":
        return value >= limit_pct - 1e-9
    if operator == "<":
        return value < limit_pct - 1e-9
    if operator == ">":
        return value > limit_pct + 1e-9
    return None


def evaluate_and_optimize(context: dict[str, Any]) -> dict[str, Any]:
    """Compute exact deterministic metrics, eligibility checks, and optimal budget allocations."""
    req = context["request"]
    as_of = req["as_of"]
    budget_usd = float(req["budget_usd"])
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric_name = req["secondary_metric"]
    sec_op = req["secondary_operator"]
    sec_limit = _parse_float(req.get("secondary_limit_pct"))
    outcome_val_col = _parse_float(req.get("outcome_value_usd"))
    incentive_col = _parse_float(req.get("incentive_cost_usd")) or 0.0
    question = req["question"]

    ads_by_id = {a["ad_id"]: a for a in context["ads"]}
    scopes_by_id = {s["scope_id"]: s for s in context["scopes"]}
    visible_limits = context["active_limits"]

    question_rule_errors: list[str] = []
    per_ad_contrib, contribution_errors = _extract_per_ad_contributions(
        question, as_of, visible_limits, outcome_val_col
    )
    if objective == "net_value":
        question_rule_errors.extend(contribution_errors)
    min_outcomes_req, min_outcomes_error = _extract_min_outcomes_rule(question)
    if min_outcomes_error:
        question_rule_errors.append(min_outcomes_error)
    full_budget_mode = _is_full_budget_reservation_mode(question)

    # Group visible deliveries by (ad_id, scope_id)
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in context["deliveries"]:
        grouped[(d["ad_id"], d["scope_id"])].append(d)

    decision_metrics: list[dict[str, Any]] = []
    ineligible_notes: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []

    for (ad_id, scope_id), dels in sorted(grouped.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        scope = scopes_by_id.get(scope_id, {})
        ad = ads_by_id.get(ad_id, {})
        ad_source = ad.get("ad_source", "campaign")
        is_scope_eligible = int(scope.get("eligible") or 0) == 1
        raw_scope_cap = scope.get("max_spend_usd")
        scope_cap = float(raw_scope_cap) if raw_scope_cap is not None else budget_usd

        # Aggregate spend and outcomes across deliveries in this (ad_id, scope_id)
        total_spend = sum(float(d["spend_usd"]) for d in dels)
        outcome_counts: list[int] = []
        outcome_statuses: list[str] = []
        outcome_expected: list[str] = []
        outcome_report_ids: list[str] = []

        for d in dels:
            matched_outs = [
                o for o in d["outcomes"]
                if o["stage"] == "outcome" and o["event"] == success_event
            ]
            if not matched_outs:
                outcome_statuses.append("unavailable")
            else:
                o = matched_outs[0]
                outcome_report_ids.append(o["report_id"])
                outcome_statuses.append(o["status"])
                if o["status"] == "confirmed" and o["count"] is not None:
                    outcome_counts.append(int(o["count"]))
                elif o.get("settles_on"):
                    outcome_expected.append(o["settles_on"])

        if all(st == "confirmed" for st in outcome_statuses) and outcome_counts:
            total_outcomes: int | None = sum(outcome_counts)
            outcome_status = "confirmed"
        elif "pending" in outcome_statuses:
            total_outcomes = None
            outcome_status = "pending"
        else:
            total_outcomes = None
            outcome_status = "unavailable"

        # Aggregate secondary metric across deliveries
        sec_nums: list[int] = []
        sec_dens: list[int] = []
        sec_statuses: list[str] = []
        sec_expected: list[str] = []
        sec_report_ids: list[str] = []

        for d in dels:
            matched_secs = [s for s in d["secondaries"] if s["metric"] == sec_metric_name]
            if not matched_secs:
                sec_statuses.append("unavailable")
            else:
                s = matched_secs[0]
                sec_report_ids.append(s["report_id"])
                sec_statuses.append(s["status"])
                if s["status"] == "confirmed" and s["numerator"] is not None and s["denominator"]:
                    sec_nums.append(int(s["numerator"]))
                    sec_dens.append(int(s["denominator"]))
                elif s.get("settles_on"):
                    sec_expected.append(s["settles_on"])

        if all(st == "confirmed" for st in sec_statuses) and sum(sec_dens) > 0:
            total_sec_num: int | None = sum(sec_nums)
            total_sec_den: int | None = sum(sec_dens)
            sec_val: float | None = round((total_sec_num / total_sec_den) * 100.0, 2)
            sec_status = "confirmed"
        elif "pending" in sec_statuses:
            total_sec_num = None
            total_sec_den = None
            sec_val = None
            sec_status = "pending"
        else:
            total_sec_num = None
            total_sec_den = None
            sec_val = None
            sec_status = "unavailable"

        meets_limit = _check_secondary_limit(sec_val, sec_op, sec_limit)

        # Compute primary metric
        contrib_per_unit = per_ad_contrib.get(ad_id, per_ad_contrib.get("__default__"))
        net_per_unit = (contrib_per_unit - incentive_col) if contrib_per_unit is not None else None

        primary_unit = "USD" if objective in ("cost_per_outcome", "net_value") else "count"
        primary_val: float | int | None = None
        primary_status = outcome_status
        projected_outcomes: int | None = None
        projected_net_value: float | None = None
        efficiency_score: float | None = None

        if outcome_status == "confirmed" and total_outcomes is not None:
            if objective == "cost_per_outcome":
                if total_outcomes > 0:
                    primary_val = round(total_spend / total_outcomes, 2)
                    efficiency_score = -primary_val  # lower CPO is better
                else:
                    primary_status = "unavailable"
            elif objective == "max_confirmed_outcomes":
                primary_val = int(total_outcomes)
                efficiency_score = (total_outcomes / total_spend) if total_spend > 0 else 0.0
            elif objective == "net_value":
                if net_per_unit is not None:
                    hist_nv = round(total_outcomes * net_per_unit - total_spend, 2)
                    if full_budget_mode and total_spend > 0:
                        projected_outcomes = math.floor(budget_usd * (total_outcomes / total_spend))
                        projected_net_value = round(projected_outcomes * net_per_unit - budget_usd, 2)
                        primary_val = projected_net_value
                        primary_status = "projected"
                        efficiency_score = projected_net_value
                    else:
                        primary_val = hist_nv
                        efficiency_score = (hist_nv / total_spend) if total_spend > 0 else -1e9
                else:
                    primary_status = "unavailable"

        # Effective ad limit & capacity check
        lim = visible_limits.get((scope_id, ad_id))
        ad_cap = float(lim["max_spend_usd"]) if (lim and lim.get("max_spend_usd") is not None) else scope_cap
        rem_cap = lim.get("remaining_capacity") if lim else None
        if rem_cap is not None and int(rem_cap) <= 0:
            ad_cap = 0.0
        effective_cap = min(scope_cap, ad_cap) if is_scope_eligible else 0.0

        dm_entry: dict[str, Any] = {
            "ad_variant_id": ad_id,
            "scope": {"scope_id": scope_id},
            "spend_usd": _clean_num(total_spend) if isinstance(total_spend, (int, float)) else total_spend,
            "qualifying_outcomes": total_outcomes,
            "primary": {
                "name": objective,
                "value": _clean_num(primary_val) if primary_val is not None else None,
                "unit": primary_unit,
                "status": primary_status,
            },
            "secondary": {
                "name": sec_metric_name,
                "value": sec_val,
                "unit": "percent",
                "status": sec_status,
                "operator": sec_op,
                "limit": _clean_num(sec_limit) if sec_limit is not None else None,
                "meets_limit": meets_limit,
            },
        }
        if total_sec_num is not None and total_sec_den is not None:
            dm_entry["secondary"]["numerator"] = total_sec_num
            dm_entry["secondary"]["denominator"] = total_sec_den

        if is_scope_eligible and ad_source == "campaign":
            decision_metrics.append(dm_entry)
        else:
            ineligible_notes.append({
                "ad_variant_id": ad_id,
                "scope_id": scope_id,
                "ad_source": ad_source,
                "scope_eligible": is_scope_eligible,
                "qualifying_outcomes": total_outcomes,
                "spend_usd": round(total_spend, 2),
                "reason": "ineligible_scope" if not is_scope_eligible else "peer_ad",
            })

        # Candidate eligibility for rollout allocation
        passes_min_outcomes = (
            min_outcomes_req is not None
            and (total_outcomes or 0) >= min_outcomes_req
        )
        passes_positive_value = True
        if objective == "net_value":
            if full_budget_mode:
                passes_positive_value = (projected_net_value is not None and projected_net_value > 0)
            else:
                passes_positive_value = (primary_val is not None and primary_val > 0)

        if (
            is_scope_eligible
            and ad_source == "campaign"
            and budget_usd > 0
            and effective_cap > 0
            and outcome_status == "confirmed"
            and primary_val is not None
            and sec_status == "confirmed"
            and meets_limit is True
            and passes_min_outcomes
            and not question_rule_errors
            and passes_positive_value
            and efficiency_score is not None
        ):
            candidates.append({
                "ad_variant_id": ad_id,
                "scope_id": scope_id,
                "scope_cap": scope_cap,
                "ad_cap": ad_cap,
                "effective_cap": effective_cap,
                "efficiency_score": efficiency_score,
                "primary_value": primary_val,
                "qualifying_outcomes": total_outcomes,
                "spend_usd": total_spend,
                "sec_value": sec_val,
                "sec_num": total_sec_num,
                "sec_den": total_sec_den,
                "projected_outcomes": projected_outcomes,
                "projected_net_value": projected_net_value,
                "outcome_report_ids": outcome_report_ids,
                "sec_report_ids": sec_report_ids,
                "limit_id": lim["limit_id"] if lim else None,
            })

    # Rank candidates by efficiency_score DESC, then qualifying_outcomes DESC, then ad_id ASC
    candidates.sort(
        key=lambda c: (-round(c["efficiency_score"], 6), -(c["qualifying_outcomes"] or 0), c["ad_variant_id"], c["scope_id"])
    )

    allocations: list[dict[str, Any]] = []
    remaining_budget = budget_usd
    scope_spent: dict[str, float] = defaultdict(float)

    if full_budget_mode:
        # At most one full-budget reservation
        for c in candidates:
            if c["effective_cap"] + 1e-9 >= budget_usd and budget_usd > 0:
                alloc_amt = _clean_num(budget_usd)
                allocations.append({
                    "ad_variant_id": c["ad_variant_id"],
                    "scope": {"scope_id": c["scope_id"]},
                    "allocation_usd": alloc_amt,
                })
                remaining_budget = 0.0
                break
    else:
        for c in candidates:
            if remaining_budget <= 1e-6:
                break
            sid = c["scope_id"]
            room_scope = max(0.0, c["scope_cap"] - scope_spent[sid])
            room_ad = c["effective_cap"]
            amt = min(remaining_budget, room_scope, room_ad)
            if amt > 1e-6:
                clean_amt = _clean_num(amt)
                allocations.append({
                    "ad_variant_id": c["ad_variant_id"],
                    "scope": {"scope_id": sid},
                    "allocation_usd": clean_amt,
                })
                remaining_budget = round(remaining_budget - float(clean_amt), 2)
                scope_spent[sid] = round(scope_spent[sid] + float(clean_amt), 2)

    unallocated = _clean_num(max(0.0, round(budget_usd - sum(a["allocation_usd"] for a in allocations), 2)))

    return {
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "decision_metrics": decision_metrics,
        "candidates": candidates,
        "ineligible_notes": ineligible_notes,
        "full_budget_mode": full_budget_mode,
        "per_ad_contrib": per_ad_contrib,
        "min_outcomes_req": min_outcomes_req,
        "question_rule_errors": question_rule_errors,
    }
