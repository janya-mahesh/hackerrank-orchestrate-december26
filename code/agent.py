"""Campaign planning agent combining deterministic evidence/optimization with structured LLM synthesis."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

from llm_client import LLMClient
from optimizer import _clean_num, evaluate_and_optimize

VISUAL_KEYWORDS = (
    "image",
    "photo",
    "picture",
    "still",
    "crop",
    "address",
    "storefront",
    "logo",
    "cup",
    "cups",
    "visual",
    "shown in the asset",
    "visible in the asset",
    "visible in the image",
    "poster",
    "bottle",
    "packaging",
    "phone shot",
    "frame",
    "color",
    "background",
    "banner",
    "parlour",
    "parlor",
)

SYSTEM_PROMPT = """You are a senior media-planning and marketing-analytics agent.
You receive ONLY strictly as_of-filtered campaign records and pre-verified deterministic metrics and budget allocations.

Follow these strict rules:
1. Return ONE valid JSON object with keys:
   - "creative_recommendations": array of objects (empty [] if question does not ask for creative edits/ideas or asset checks).
     Each object: {"ad_variant_id": "ad_XX" or null, "element": str, "proposed_change": str, "reference": str (optional: exact timestamp like "00:03–00:04", copy quote, or visual detail), "reason": str (optional), "source_id": str (optional, must be in valid_source_ids)}.
   - "comparisons": array of objects (empty [] if no completed A/B test is relevant and no future test is requested).
     - For completed tests in ab_tests: {"status": "analyzed", "comparison_id": "ab-test_XX", "arms": ["arm_01", "arm_02"], "varied": [str], "held_fixed": [str], "finding": str}.
     - For proposed future tests: {"status": "proposed", "comparison_id": null, "arms": [str, str], "varied": [str], "held_fixed": [str], "decision_rule": str}. If the request gives test pricing, ALSO include "estimated_cost_usd" (number), "available_for_test_usd" (number = unallocated_budget_usd after rollout), and "fits_budget" (boolean). Include "fits_deadline" (boolean) ONLY if the request gives a deadline for the test result.
   - "evidence_refs": array of {"source_id": str, "detail": str}. ONLY use source_id values present in valid_source_ids. Cite the case, relevant scopes, key outcome/secondary reports, deliveries, ad limits, ab_tests, video segments, and ads used.
   - "rationale": crisp 1-4 sentence plain-English explanation answering every specific question in the client request, respecting as_of cutoff, pending reports, budget caps, and secondary metric limits.
   - "allocation_override": null (keep deterministic recommended_allocations unless a visual/creative production rule in the question explicitly forbids or requires switching an ad; if overriding, supply an array of {"ad_variant_id": str, "scope": {"scope_id": str}, "allocation_usd": number}).

2. NEVER invent metrics, dates, or source_ids outside the provided evidence.
3. For creative or A/B test questions, isolate credit ONLY to elements actually isolated by the test design."""


def _needs_visual_attachments(question: str) -> bool:
    q = question.lower()
    return any(kw in q for kw in VISUAL_KEYWORDS)


def detect_question_intents(question: str, evidence: dict[str, Any]) -> dict[str, bool]:
    """Return a deterministic checklist of response fields likely required by the question."""
    q = (question or "").lower()
    proposed_test = any(
        kw in q
        for kw in ("test", "experiment", "a/b", "ab test", "decision_rule", "try", "switch")
    )
    return {
        "ab_test_isolation_or_confounding": bool(
            evidence.get("ab_tests") or any(kw in q for kw in ("a/b", "ab test", "comparison", "confound"))
        ),
        "proposed_ab_test_with_economics": proposed_test,
        "timestamped_video_segment_critique": bool(
            evidence.get("video_segments") or any(kw in q for kw in ("timestamp", "video", "opening", "segment"))
        ),
        "stress_test_per_100_pending_math": any(
            kw in q
            for kw in ("stress", "per $100", "per-100", "pending", "threshold", "100 ")
        ),
        "creative_copy_cta_alignment": any(
            kw in q
            for kw in ("copy", "headline", "cta", "call to action", "creative", "image", "visual", "align")
        ),
    }


def _select_jpg_paths(context: dict[str, Any], dataset_dir: Path, max_images: int = 6) -> list[Path]:
    """Select unique existing .jpg media files for ads relevant to this case."""
    if not _needs_visual_attachments(context["request"]["question"]):
        return []
    delivered_ads = {d["ad_id"] for d in context["deliveries"]} | {
        d["ad_id"] for d in context.get("peer_deliveries", [])
    }
    ordered_ads = sorted(
        context["ads"],
        key=lambda a: (0 if a["ad_id"] in delivered_ads else 1, a["ad_id"]),
    )
    selected: list[Path] = []
    seen: set[Path] = set()
    for ad in ordered_ads:
        for rel in ad.get("media_files", []):
            if rel.lower().endswith((".jpg", ".jpeg")):
                full = (dataset_dir / rel).resolve()
                if full.exists() and full not in seen:
                    seen.add(full)
                    selected.append(full)
                    if len(selected) >= max_images:
                        return selected
    return selected


def _format_ms(ms: int) -> str:
    sec = ms / 1000.0
    mins = int(sec // 60)
    rem = sec - mins * 60
    if abs(rem - round(rem)) < 1e-6:
        return f"{mins:02d}:{int(round(rem)):02d}"
    return f"{mins:02d}:{rem:04.1f}"


def _build_user_prompt(context: dict[str, Any], opt: dict[str, Any], image_names: list[str]) -> str:
    req = context["request"]
    compact_scopes = [
        {
            "scope_id": s["scope_id"],
            "country": s["country"],
            "region": s["region"],
            "audience": s["audience"],
            "platform": s["platform"],
            "channel": s["channel"],
            "device": s["device"],
            "os": s["os"],
            "language": s["language"],
            "age_band": s["age_band"],
            "eligible": bool(int(s["eligible"] or 0)),
            "max_spend_usd": s["max_spend_usd"] if s["max_spend_usd"] is not None else (float(req["budget_usd"]) if int(s["eligible"] or 0) == 1 else 0),
            "scope_cap_is_unbounded": (s["max_spend_usd"] is None and int(s["eligible"] or 0) == 1),
        }
        for s in context["scopes"]
    ]
    compact_ads = [
        {
            "ad_id": a["ad_id"],
            "ad_source": a["ad_source"],
            "brand": a["brand"],
            "ad_copy": a["ad_copy"],
            "cta": a["cta"],
            "media_files": a["media_files"],
        }
        for a in context["ads"]
    ]
    compact_segs: dict[str, list[dict[str, Any]]] = {}
    for did, segs in context["video_segments"].items():
        compact_segs[did] = [
            {
                "segment_report_id": sg["segment_report_id"],
                "window": f"{_format_ms(sg['segment_start_ms'])}–{_format_ms(sg['segment_end_ms'])}",
                "playbacks_at_start": sg["playbacks_at_start"],
                "playbacks_at_end": sg["playbacks_at_end"],
                "cta_clicks": sg["cta_clicks"],
                "cta_per_100_starts": round((sg["cta_clicks"] / sg["playbacks_at_start"]) * 100.0, 2)
                if sg["playbacks_at_start"]
                else None,
            }
            for sg in segs
        ]

    compact_ab = []
    for ab in context["ab_tests"]:
        arms_info = []
        for arm in ab["arms"]:
            spend = sum(d["spend_usd"] for d in arm["deliveries"])
            outs = sum(
                o["count"]
                for d in arm["deliveries"]
                for o in d["outcomes"]
                if o["stage"] == "outcome" and o["event"] == req["success_event"] and o["status"] == "confirmed" and o["count"] is not None
            )
            sec_num = sum(
                s["numerator"]
                for d in arm["deliveries"]
                for s in d["secondaries"]
                if s["metric"] == req["secondary_metric"] and s["status"] == "confirmed" and s["numerator"] is not None
            )
            sec_den = sum(
                s["denominator"]
                for d in arm["deliveries"]
                for s in d["secondaries"]
                if s["metric"] == req["secondary_metric"] and s["status"] == "confirmed" and s["denominator"]
            )
            arms_info.append({
                "arm_id": arm["arm_id"],
                "delivery_ids": arm["delivery_ids"],
                "ad_ids": sorted({d["ad_id"] for d in arm["deliveries"]}),
                "assignment_method": arm["assignment_method"],
                "changed_element": arm["changed_element"],
                "held_fixed": arm["held_fixed"],
                "pooled_spend_usd": round(spend, 2),
                "pooled_qualifying_outcomes": outs,
                "pooled_cpo": round(spend / outs, 2) if outs > 0 else None,
                "pooled_secondary_num": sec_num,
                "pooled_secondary_den": sec_den,
                "pooled_secondary_pct": round((sec_num / sec_den) * 100.0, 2) if sec_den > 0 else None,
            })
        compact_ab.append({"comparison_id": ab["comparison_id"], "reported_on": ab["reported_on"], "arms": arms_info})

    payload = {
        "request": req,
        "campaign_brief": context["brief"]["text"],
        "question_intent_checklist": detect_question_intents(req["question"], context),
        "scopes": compact_scopes,
        "ads": compact_ads,
        "visible_deliveries": context["deliveries"],
        "peer_deliveries": context["peer_deliveries"],
        "visible_ad_limits": context["all_visible_limits"],
        "ab_tests": compact_ab,
        "video_segments": compact_segs,
        "deterministic_decision_metrics": opt["decision_metrics"],
        "recommended_allocations": opt["allocations"],
        "recommended_unallocated_budget_usd": opt["unallocated_budget_usd"],
        "question_rule_errors": opt.get("question_rule_errors", []),
        "ineligible_or_peer_notes": opt["ineligible_notes"],
        "attached_image_files": image_names,
        "valid_source_ids": sorted(context["valid_source_ids"]),
    }
    return json.dumps(payload, ensure_ascii=False)


def _deterministic_evidence_refs(context: dict[str, Any], opt: dict[str, Any]) -> list[dict[str, str]]:
    req = context["request"]
    refs: list[dict[str, str]] = [
        {
            "source_id": req["case_id"],
            "detail": f"Objective: {req['objective']} for {req['success_event']}. Budget ${req['budget_usd']}, cutoff {req['as_of']}, limit {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%.",
        }
    ]
    seen = {req["case_id"]}

    for s in context["scopes"]:
        if s["scope_id"] not in seen:
            seen.add(s["scope_id"])
            status = "Eligible" if int(s["eligible"] or 0) == 1 else "Ineligible"
            refs.append({
                "source_id": s["scope_id"],
                "detail": f"{status} placement in {s['region']} ({s['channel']}). Cap ${s['max_spend_usd'] or 0}.",
            })

    funded_keys = {(a["ad_variant_id"], a["scope"]["scope_id"]) for a in opt["allocations"]}
    for d in context["deliveries"]:
        if (d["ad_id"], d["scope_id"]) in funded_keys or len(refs) < 18:
            if d["delivery_id"] not in seen:
                seen.add(d["delivery_id"])
                refs.append({
                    "source_id": d["delivery_id"],
                    "detail": f"{d['ad_id']} ran in {d['scope_id']} on {d['delivery_date']} and spent ${d['spend_usd']}.",
                })
        for o in d["outcomes"]:
            if o["stage"] == "outcome" and o["event"] == req["success_event"] and o["report_id"] not in seen:
                seen.add(o["report_id"])
                detail = (
                    f"{d['ad_id']} in {d['scope_id']}: {o['count']} qualifying outcomes."
                    if o["status"] == "confirmed"
                    else f"{d['ad_id']} in {d['scope_id']}: outcome report pending (expected {o.get('settles_on')})."
                )
                refs.append({"source_id": o["report_id"], "detail": detail})
        for sec in d["secondaries"]:
            if sec["metric"] == req["secondary_metric"] and sec["report_id"] not in seen:
                seen.add(sec["report_id"])
                detail = (
                    f"{sec['metric']} was {sec['numerator']} of {sec['denominator']} ({sec['rate_pct']}%)."
                    if sec["status"] == "confirmed"
                    else f"{sec['metric']} is {sec['status']} (expected {sec.get('settles_on')})."
                )
                refs.append({"source_id": sec["report_id"], "detail": detail})

    for lim in context["all_visible_limits"]:
        if lim["limit_id"] not in seen:
            seen.add(lim["limit_id"])
            refs.append({"source_id": lim["limit_id"], "detail": lim.get("reason") or f"Spend cap ${lim['max_spend_usd']}."})

    for ab in context["ab_tests"]:
        if ab["comparison_id"] not in seen:
            seen.add(ab["comparison_id"])
            refs.append({"source_id": ab["comparison_id"], "detail": "Completed A/B comparison visible by cutoff."})

    return refs


def _deterministic_fallback(context: dict[str, Any], opt: dict[str, Any]) -> dict[str, Any]:
    req = context["request"]
    allocs = opt["allocations"]
    unalloc = opt["unallocated_budget_usd"]
    if allocs:
        parts = [f"allocate ${a['allocation_usd']} to {a['ad_variant_id']} in {a['scope']['scope_id']}" for a in allocs]
        rationale = (
            f"Based on evidence as of {req['as_of']}, " + "; ".join(parts)
            + f", leaving ${unalloc} unallocated. All funded options pass {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%."
        )
    else:
        rationale = (
            f"Hold all ${req['budget_usd']} unallocated as of {req['as_of']}. "
            f"No eligible campaign placement has confirmed results satisfying {req['secondary_metric']} {req['secondary_operator']} {req['secondary_limit_pct']}%."
        )
    if opt.get("question_rule_errors"):
        rationale = (
            " ".join(opt["question_rule_errors"])
            + " " + rationale
        )

    comps = []
    for ab in context["ab_tests"]:
        comps.append({
            "status": "analyzed",
            "comparison_id": ab["comparison_id"],
            "arms": [arm["arm_id"] for arm in ab["arms"]],
            "varied": [arm.get("changed_element") or "variant" for arm in ab["arms"][:1]],
            "held_fixed": ["audience", "placement", "spend"],
            "finding": f"Completed comparison {ab['comparison_id']} reported on {ab['reported_on']}.",
        })

    q_lower = req["question"].lower()
    funded_ids = {a["ad_variant_id"] for a in allocs}
    creative_recs = []
    if any(word in q_lower for word in ("copy", "headline", "cta", "call to action", "creative", "image", "visual")):
        delivered_ids = {d["ad_id"] for d in context["deliveries"]}
        for ad in context["ads"]:
            if ad["ad_id"] not in delivered_ids or ad["ad_id"] not in funded_ids:
                continue
            if "cta" in q_lower or "call to action" in q_lower:
                element = "call-to-action"
                reference = ad.get("cta") or ""
                proposed = f"Preserve the evidenced offer and test copy variants for the exact CTA: {reference}"
            else:
                element = "creative copy"
                reference = ad.get("ad_copy") or ""
                proposed = f"Preserve approved product claims and test only a case-specific copy variant of: {reference}"
            creative_recs.append({
                "ad_variant_id": ad["ad_id"],
                "element": element,
                "proposed_change": proposed,
                "reference": reference,
                "source_id": ad["ad_id"],
                "reason": "Recommendation is grounded in the funded ad's observed creative and remains subject to campaign approval.",
            })

    if any(word in q_lower for word in ("test", "experiment", "a/b", "ab test")) and not comps:
        arms = [ad_id for ad_id in sorted(funded_ids)]
        if len(arms) >= 2:
            comps.append({
                "status": "proposed",
                "comparison_id": None,
                "arms": arms,
                "varied": ["funded ad creative"],
                "held_fixed": ["audience", "placement", "spend", "reporting window"],
                "decision_rule": "Use the predeclared primary metric and secondary limit; leave budget unallocated if evidence remains ambiguous.",
            })

    return {
        "creative_recommendations": creative_recs,
        "comparisons": comps,
        "evidence_refs": _deterministic_evidence_refs(context, opt),
        "rationale": rationale,
        "allocation_override": None,
    }


def _validate_allocations_override(
    override: Any,
    context: dict[str, Any],
    opt: dict[str, Any],
) -> list[dict[str, Any]] | None:
    """Validate optional LLM allocation override against strict eligibility, caps, and budget."""
    if not isinstance(override, list):
        return None
    return validate_plan(override, context, opt, require_candidate_set=True)


def validate_plan(
    allocations: Any,
    context: dict[str, Any],
    opt: dict[str, Any],
    require_candidate_set: bool = False,
) -> list[dict[str, Any]] | None:
    """Single validation gate for deterministic, fallback, and LLM allocation plans."""
    if not isinstance(allocations, list):
        return None
    req = context["request"]
    budget_usd = float(req["budget_usd"])
    scopes_by_id = {s["scope_id"]: s for s in context["scopes"]}
    ads_by_id = {a["ad_id"]: a for a in context["ads"]}
    dm_map = {(d["ad_variant_id"], d["scope"]["scope_id"]): d for d in opt["decision_metrics"]}
    candidate_pairs = {
        (candidate["ad_variant_id"], candidate["scope_id"])
        for candidate in opt["candidates"]
    }
    visible_limits = context["active_limits"]

    validated: list[dict[str, Any]] = []
    total = 0.0
    scope_totals: dict[str, float] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for item in allocations:
        if not isinstance(item, dict):
            return None
        ad_id = item.get("ad_variant_id")
        scope_obj = item.get("scope") or {}
        sid = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt = item.get("allocation_usd")
        if (
            not isinstance(ad_id, str)
            or not isinstance(sid, str)
            or isinstance(amt, bool)
            or not isinstance(amt, (int, float))
            or not math.isfinite(float(amt))
            or amt <= 0
        ):
            return None
        pair = (ad_id, sid)
        if pair in seen_pairs:
            return None
        seen_pairs.add(pair)
        scope = scopes_by_id.get(sid)
        ad = ads_by_id.get(ad_id)
        dm = dm_map.get((ad_id, sid))
        if require_candidate_set and pair not in candidate_pairs:
            return None
        if not scope or int(scope.get("eligible") or 0) != 1:
            return None
        if not ad or ad.get("ad_source") != "campaign":
            return None
        if not dm or dm["primary"]["status"] not in ("confirmed", "projected"):
            return None
        if dm["secondary"]["status"] != "confirmed" or dm["secondary"]["meets_limit"] is not True:
            return None
        raw_scope_cap = scope.get("max_spend_usd")
        scope_cap = float(raw_scope_cap) if raw_scope_cap is not None else budget_usd
        lim = visible_limits.get((sid, ad_id))
        ad_cap = float(lim["max_spend_usd"]) if (lim and lim.get("max_spend_usd") is not None) else scope_cap
        if lim and lim.get("remaining_capacity") is not None and int(lim["remaining_capacity"]) <= 0:
            ad_cap = 0.0
        if amt > min(scope_cap, ad_cap) + 1e-6:
            return None
        scope_totals[sid] = scope_totals.get(sid, 0.0) + float(amt)
        if scope_totals[sid] > scope_cap + 1e-6:
            return None
        total += float(amt)
        validated.append({
            "ad_variant_id": ad_id,
            "scope": {"scope_id": sid},
            "allocation_usd": _clean_num(amt),
        })

    if total > budget_usd + 1e-6:
        return None
    return validated


def _sanitize_creative_recs(raw: Any, valid_source_ids: set[str], ads_by_id: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        ad_id = item.get("ad_variant_id")
        if ad_id is not None and ad_id not in ads_by_id:
            ad_id = None
        element_value = item.get("element")
        proposed_value = item.get("proposed_change")
        if not isinstance(element_value, str) or not isinstance(proposed_value, str):
            continue
        element = element_value.strip()
        proposed = proposed_value.strip()
        if not element or not proposed:
            continue
        rec: dict[str, Any] = {
            "ad_variant_id": ad_id,
            "element": element,
            "proposed_change": proposed,
        }
        if item.get("reference"):
            rec["reference"] = str(item["reference"]).strip()
        if item.get("reason"):
            rec["reason"] = str(item["reason"]).strip()
        if item.get("source_id") and str(item["source_id"]) in valid_source_ids:
            rec["source_id"] = str(item["source_id"])
        out.append(rec)
    return out


def _sanitize_comparisons(
    raw: Any,
    valid_source_ids: set[str],
    unallocated_usd: int | float,
) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        status = str(item.get("status") or "").strip().lower()
        if status not in ("analyzed", "proposed"):
            continue
        raw_arms = item.get("arms")
        raw_varied = item.get("varied")
        raw_held_fixed = item.get("held_fixed")
        if not isinstance(raw_arms, list) or not all(isinstance(x, str) and x.strip() for x in raw_arms):
            continue
        if not isinstance(raw_varied, list) or not all(isinstance(x, str) and x.strip() for x in raw_varied):
            continue
        if not isinstance(raw_held_fixed, list) or not all(isinstance(x, str) and x.strip() for x in raw_held_fixed):
            continue
        arms = [x.strip() for x in raw_arms]
        varied = [x.strip() for x in raw_varied]
        held_fixed = [x.strip() for x in raw_held_fixed]
        if not arms:
            continue
        comp: dict[str, Any] = {
            "status": status,
            "comparison_id": None,
            "arms": arms,
            "varied": varied,
            "held_fixed": held_fixed,
        }
        if status == "analyzed":
            cid = item.get("comparison_id")
            if not cid or str(cid) not in valid_source_ids:
                continue
            comp["comparison_id"] = str(cid)
            comp["finding"] = str(item.get("finding") or "").strip()
        else:
            comp["decision_rule"] = str(item.get("decision_rule") or "").strip()
            if (
                isinstance(item.get("estimated_cost_usd"), (int, float))
                and not isinstance(item.get("estimated_cost_usd"), bool)
            ):
                est = float(item["estimated_cost_usd"])
                comp["estimated_cost_usd"] = _clean_num(est)
                comp["available_for_test_usd"] = unallocated_usd
                comp["fits_budget"] = float(unallocated_usd) + 1e-6 >= est
            if isinstance(item.get("fits_deadline"), bool):
                comp["fits_deadline"] = item["fits_deadline"]
        out.append(comp)
    return out


def _sanitize_evidence_refs(
    raw: Any,
    valid_source_ids: set[str],
    fallback_refs: list[dict[str, str]],
) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    seen: set[str] = set()
    if isinstance(raw, list):
        for item in raw:
            if not isinstance(item, dict):
                continue
            raw_sid = item.get("source_id")
            raw_detail = item.get("detail")
            if not isinstance(raw_sid, str) or not isinstance(raw_detail, str):
                continue
            sid = raw_sid.strip()
            detail = raw_detail.strip()
            if sid in valid_source_ids and detail and sid not in seen:
                seen.add(sid)
                out.append({"source_id": sid, "detail": detail})
    for fb in fallback_refs:
        if fb["source_id"] not in seen:
            seen.add(fb["source_id"])
            out.append(fb)
    return out


def _validate_llm_json_shape(raw: Any) -> bool:
    """Reject malformed top-level LLM JSON before field-level sanitization."""
    if not isinstance(raw, dict):
        return False
    required_arrays = (
        "creative_recommendations",
        "comparisons",
        "evidence_refs",
    )
    if any(not isinstance(raw.get(key), list) for key in required_arrays):
        return False
    if not isinstance(raw.get("rationale"), str):
        return False
    override = raw.get("allocation_override")
    if override is not None and not isinstance(override, list):
        return False
    return True


def run_case(
    request: dict[str, str],
    store: Any,
    llm_client: LLMClient | None,
    use_llm: bool = True,
) -> dict[str, Any]:
    """Run full deterministic + LLM pipeline for a single case and return verified CSV row + trace."""
    context = store.build_case_evidence(request)
    opt = evaluate_and_optimize(context)
    budget_usd = float(request["budget_usd"])
    ads_by_id = {a["ad_id"]: a for a in context["ads"]}

    model = llm_client.model if llm_client else ""
    if model == "openai/gpt-oss-120b":
        image_paths: list[Path] = []
    else:
        max_images = 2 if model == "qwen/qwen3.8-27b" else 6
        image_paths = _select_jpg_paths(context, store.dataset_dir, max_images=max_images) if use_llm else []
    user_text = _build_user_prompt(context, opt, [p.name for p in image_paths])

    llm_meta: dict[str, Any] = {
        "used_llm": False,
        "model": model or "deterministic",
        "fallback_used": False,
        "error": None,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "latency_ms": 0,
        "attached_images": [p.name for p in image_paths],
    }

    if use_llm and llm_client and llm_client.is_configured():
        res = llm_client.chat_json(SYSTEM_PROMPT, user_text, image_paths=image_paths)
        llm_meta["used_llm"] = True
        llm_meta["usage"] = res["usage"]
        llm_meta["latency_ms"] = res["latency_ms"]
        llm_meta["attached_images"] = res.get("attached_images", llm_meta["attached_images"])
        if res["ok"] and isinstance(res["data"], dict):
            if _validate_llm_json_shape(res["data"]):
                raw_out = res["data"]
            else:
                llm_meta["fallback_used"] = True
                llm_meta["error"] = "LLM JSON did not match the required response schema."
                raw_out = _deterministic_fallback(context, opt)
        else:
            llm_meta["fallback_used"] = True
            llm_meta["error"] = res.get("error")
            raw_out = _deterministic_fallback(context, opt)
    else:
        llm_meta["fallback_used"] = True
        raw_out = _deterministic_fallback(context, opt)

    # Validate allocations (keep deterministic unless valid override returned)
    override = validate_plan(
        raw_out.get("allocation_override"),
        context,
        opt,
        require_candidate_set=True,
    ) if isinstance(raw_out.get("allocation_override"), list) else None
    proposed = override if override is not None else opt["allocations"]
    allocations = validate_plan(proposed, context, opt, require_candidate_set=True)
    if allocations is None:
        allocations = validate_plan(opt["allocations"], context, opt, require_candidate_set=True) or []
    unallocated = _clean_num(max(0.0, round(budget_usd - sum(a["allocation_usd"] for a in allocations), 2)))

    fallback_refs = _deterministic_evidence_refs(context, opt)
    creative_recs = _sanitize_creative_recs(raw_out.get("creative_recommendations"), context["valid_source_ids"], ads_by_id)
    comparisons = _sanitize_comparisons(raw_out.get("comparisons"), context["valid_source_ids"], unallocated)
    evidence_refs = _sanitize_evidence_refs(raw_out.get("evidence_refs"), context["valid_source_ids"], fallback_refs)

    rationale = str(raw_out.get("rationale") or "").strip()
    if not rationale:
        rationale = _deterministic_fallback(context, opt)["rationale"]
    # Ensure single-line clean whitespace for CSV safety
    rationale = re.sub(r"\s+", " ", rationale).strip()

    row = {
        "case_id": request["case_id"],
        "allocations_json": json.dumps(allocations, ensure_ascii=False, separators=(",", ":")),
        "unallocated_budget_usd": str(unallocated),
        "decision_metrics_json": json.dumps(opt["decision_metrics"], ensure_ascii=False, separators=(",", ":")),
        "creative_recommendations_json": json.dumps(creative_recs, ensure_ascii=False, separators=(",", ":")),
        "comparisons_json": json.dumps(comparisons, ensure_ascii=False, separators=(",", ":")),
        "evidence_refs_json": json.dumps(evidence_refs, ensure_ascii=False, separators=(",", ":")),
        "rationale": rationale,
    }

    trace = {
        "case_id": request["case_id"],
        "campaign_id": request["campaign_id"],
        "as_of": request["as_of"],
        "objective": request["objective"],
        "budget_usd": budget_usd,
        "valid_source_count": len(context["valid_source_ids"]),
        "deliveries_visible": len(context["deliveries"]),
        "ab_tests_visible": len(context["ab_tests"]),
        "video_segments_deliveries": len(context["video_segments"]),
        "llm": llm_meta,
        "allocations": allocations,
        "unallocated_budget_usd": unallocated,
        "creative_count": len(creative_recs),
        "comparisons_count": len(comparisons),
        "evidence_refs_count": len(evidence_refs),
    }

    return {"row": row, "trace": trace}
