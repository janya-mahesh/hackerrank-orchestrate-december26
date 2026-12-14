"""Automated evaluator for campaign planning outputs and token/cost reporting."""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

EVAL_DIR = Path(__file__).resolve().parent
CODE_DIR = EVAL_DIR.parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import run_case
from data_layer import DatasetStore, load_dotenv
from independent_audit import IndependentAllocationAuditor

EXPECTED_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

JSON_COLUMNS = [
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
]


def evaluate_row(
    row: dict[str, str],
    request: dict[str, str],
    store: DatasetStore,
    reference_row: dict[str, str] | None = None,
    independent_auditor: IndependentAllocationAuditor | None = None,
) -> dict[str, Any]:
    """Audit a single output CSV row across schema, evidence, reasoning, and decision constraints."""
    issues: list[str] = []
    cid = request["case_id"]
    context = store.build_case_evidence(request)
    budget_usd = float(request["budget_usd"])

    # 1. Schema & compact single-line JSON checks
    parsed: dict[str, Any] = {}
    for col in JSON_COLUMNS:
        raw_val = row.get(col, "")
        if "\n" in raw_val or "\r" in raw_val:
            issues.append(f"{col}: contains newline")
        try:
            obj = json.loads(raw_val)
            if not isinstance(obj, list):
                issues.append(f"{col}: must be a JSON array")
                obj = []
            parsed[col] = obj
        except json.JSONDecodeError as exc:
            issues.append(f"{col}: invalid JSON ({exc})")
            parsed[col] = []

    rationale = (row.get("rationale") or "").strip()
    if not rationale:
        issues.append("rationale: empty")

    # 2. Budget & Decision Constraint Checks
    allocs = parsed["allocations_json"]
    try:
        unalloc = float(row.get("unallocated_budget_usd", ""))
    except ValueError:
        issues.append("unallocated_budget_usd: not numeric")
        unalloc = -1.0

    auditor = independent_auditor or IndependentAllocationAuditor(store.dataset_dir)
    independent = auditor.audit(
        request,
        parsed["allocations_json"],
        parsed["decision_metrics_json"],
        unalloc,
    )
    issues.extend(independent["issues"])

    scopes_by_id = {s["scope_id"]: s for s in context["scopes"]}
    ads_by_id = {a["ad_id"]: a for a in context["ads"]}
    dm_reference_map = independent["expected_metrics"]

    alloc_sum = 0.0
    scope_totals: dict[str, float] = defaultdict(float)
    for a in allocs:
        if not isinstance(a, dict):
            issues.append("allocations_json: non-object item")
            continue
        ad_id = a.get("ad_variant_id")
        sid = (a.get("scope") or {}).get("scope_id") if isinstance(a.get("scope"), dict) else None
        amt = a.get("allocation_usd")
        if not ad_id or not sid or not isinstance(amt, (int, float)) or amt <= 0:
            issues.append(f"allocations_json: malformed allocation {a}")
            continue
        alloc_sum += float(amt)
        scope_totals[sid] += float(amt)

        sc = scopes_by_id.get(sid)
        ad = ads_by_id.get(ad_id)
        dm = dm_reference_map.get((ad_id, sid))
        if not sc or int(sc.get("eligible") or 0) != 1:
            issues.append(f"ineligible scope funded: {sid}")
        if not ad or ad.get("ad_source") != "campaign":
            issues.append(f"non-campaign/unknown ad funded: {ad_id}")
        if not dm or dm["secondary"]["status"] != "confirmed" or dm["secondary"]["meets_limit"] is not True:
            issues.append(f"funded option fails or lacks confirmed secondary limit: ({ad_id}, {sid})")
        raw_sc_cap = sc.get("max_spend_usd") if sc else 0.0
        sc_cap = float(raw_sc_cap) if raw_sc_cap is not None else budget_usd
        lim = context["active_limits"].get((sid, ad_id))
        ad_cap = float(lim["max_spend_usd"]) if (lim and lim.get("max_spend_usd") is not None) else sc_cap
        if lim and lim.get("remaining_capacity") is not None and int(lim["remaining_capacity"]) <= 0:
            ad_cap = 0.0
        if amt > min(sc_cap, ad_cap) + 1e-6:
            issues.append(f"exceeds ad/scope cap for ({ad_id}, {sid}): {amt} > {min(sc_cap, ad_cap)}")

    for sid, stot in scope_totals.items():
        sc = scopes_by_id.get(sid)
        raw_sc_cap = sc.get("max_spend_usd") if sc else 0.0
        sc_cap = float(raw_sc_cap) if raw_sc_cap is not None else budget_usd
        if stot > sc_cap + 1e-6:
            issues.append(f"exceeds scope cap for {sid}: {stot} > {sc_cap}")

    if abs((alloc_sum + unalloc) - budget_usd) > 1e-4:
        issues.append(f"budget mismatch: {alloc_sum} + {unalloc} != {budget_usd}")

    # 3. Reasoning & Metric Verification
    dm_pred_map = {
        (d["ad_variant_id"], (d.get("scope") or {}).get("scope_id")): d
        for d in parsed["decision_metrics_json"]
        if isinstance(d, dict)
    }
    if set(dm_pred_map.keys()) != set(dm_reference_map.keys()):
        issues.append(f"decision_metrics_json coverage mismatch ({len(dm_pred_map)} vs {len(dm_reference_map)})")
    else:
        for key, ref_dm in dm_reference_map.items():
            got_dm = dm_pred_map[key]
            if got_dm.get("primary", {}).get("value") != ref_dm["primary"]["value"] or got_dm.get("primary", {}).get("status") != ref_dm["primary"]["status"]:
                issues.append(f"primary metric mismatch for {key}")
            if got_dm.get("secondary", {}).get("meets_limit") != ref_dm["secondary"]["meets_limit"]:
                issues.append(f"secondary meets_limit mismatch for {key}")

    # 4. Evidence & Citation Grounding (as_of cutoff check)
    valid_ids = context["valid_source_ids"]
    refs = parsed["evidence_refs_json"]
    if not refs:
        issues.append("evidence_refs_json: empty")
    for ref in refs:
        if not isinstance(ref, dict) or ref.get("source_id") not in valid_ids:
            issues.append(f"invalid/future source_id in evidence_refs: {ref}")

    for comp in parsed["comparisons_json"]:
        if not isinstance(comp, dict):
            issues.append("comparisons_json: non-object item")
            continue
        st = comp.get("status")
        if st == "analyzed" and comp.get("comparison_id") not in valid_ids:
            issues.append(f"invalid comparison_id: {comp.get('comparison_id')}")
        if st == "proposed":
            if comp.get("comparison_id") is not None:
                issues.append("proposed comparison must have comparison_id=null")
            if "estimated_cost_usd" in comp and "fits_budget" in comp:
                est = float(comp["estimated_cost_usd"])
                expected_fit = unalloc + 1e-6 >= est
                if bool(comp["fits_budget"]) != expected_fit:
                    issues.append("proposed comparison fits_budget mismatch")

    # Optional ground-truth comparison (for sample set)
    ref_match = None
    if reference_row is not None:
        pred_alloc_sorted = sorted((a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"])) for a in allocs)
        gt_alloc_sorted = sorted(
            (a["ad_variant_id"], a["scope"]["scope_id"], float(a["allocation_usd"]))
            for a in json.loads(reference_row["allocations_json"])
        )
        ref_match = (pred_alloc_sorted == gt_alloc_sorted) and (abs(unalloc - float(reference_row["unallocated_budget_usd"])) < 1e-6)

    verdict = "PASS" if not issues else "FAIL"
    return {
        "case_id": cid,
        "verdict": verdict,
        "issues": issues,
        "alloc_usd": round(alloc_sum, 2),
        "unalloc_usd": round(unalloc, 2),
        "budget_usd": round(budget_usd, 2),
        "evidence_refs_count": len(refs),
        "comparisons_count": len(parsed["comparisons_json"]),
        "creative_count": len(parsed["creative_recommendations_json"]),
        "ref_match": ref_match,
    }


def write_evaluation_md(
    out_path: Path,
    results: list[dict[str, Any]],
    header_ok: bool,
    row_count_ok: bool,
    lf_ok: bool,
    sample_benchmark: dict[str, Any] | None = None,
) -> None:
    total = len(results)
    passed = sum(1 for r in results if r["verdict"] == "PASS")
    failed = total - passed
    ref_checked = [r for r in results if r["ref_match"] is not None]
    ref_matched = sum(1 for r in ref_checked if r["ref_match"])

    lines = [
        "# Evaluation Report",
        "",
        "## Sample Benchmark Regression (37 Worked Cases)",
        f"- **Benchmark Verdict:** {'PASS' if sample_benchmark and sample_benchmark['passed'] == sample_benchmark['total'] else ('PENDING' if sample_benchmark is None else 'FAIL')}",
        f"- **Exact Allocation / Unallocated Match:** {sample_benchmark['passed']}/{sample_benchmark['total']}" if sample_benchmark else "- **Exact Allocation / Unallocated Match:** Not available",
        f"- **Cases Checked:** {sample_benchmark['total']}" if sample_benchmark else "- **Cases Checked:** 0",
        "",
        "## Summary",
        f"- **Cases Evaluated:** {total}",
        f"- **Passed All Checks:** {passed}/{total} ({(passed / total * 100.0) if total else 0.0:.2f}%)",
        f"- **Failed:** {failed}",
        f"- **CSV Header Match:** {'PASS' if header_ok else 'FAIL'}",
        f"- **Case Coverage Match:** {'PASS' if row_count_ok else 'FAIL'}",
        f"- **UTF-8 / LF Line Endings:** {'PASS' if lf_ok else 'FAIL'}",
    ]
    if ref_checked:
        lines.append(f"- **Sample Reference Allocation Match:** {ref_matched}/{len(ref_checked)}")

    lines.extend([
        "",
        "## Audit Dimensions Checked Per Case",
        "1. **Evidence:** Citation IDs are checked against case evidence; outcome, secondary, delivery, and spend-limit snapshots are independently reloaded from raw SQLite by `evaluation/independent_audit.py` and cutoff-filtered.",
        "2. **Reasoning:** Primary/secondary decision metrics and their statuses are recomputed by the independent raw-SQLite audit, not by importing the optimizer.",
        "3. **Decision:** Every funded ad/scope pair is independently checked for confirmed evidence, minimum-outcome rules, objective eligibility, scope/ad caps, secondary limits, and budget reconciliation.",
        "4. **Override resistance:** The agent accepts an allocation override only when every pair belongs to the optimizer's finalized candidate set; the independent audit separately verifies that candidate eligibility.",
        "",
        "## Per-Case Verdicts",
        "",
        "| `case_id` | Verdict | Budget / Allocated / Unallocated (USD) | Refs | Comps | Creative | Reason / Notes |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | :--- |",
    ])

    for r in results:
        reason = "All evidence, cutoff, metric, cap, and schema checks passed." if not r["issues"] else "; ".join(r["issues"])
        reason = reason.replace("|", "\\|")
        lines.append(
            f"| `{r['case_id']}` | **{r['verdict']}** | ${r['budget_usd']:g} / ${r['alloc_usd']:g} / ${r['unalloc_usd']:g} | "
            f"{r['evidence_refs_count']} | {r['comparisons_count']} | {r['creative_count']} | {reason} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def write_usage_report_md(
    out_path: Path,
    traces_path: Path,
    model_name: str,
    input_price_per_1m: float,
    output_price_per_1m: float,
) -> None:
    traces: list[dict[str, Any]] = []
    if traces_path.exists():
        with traces_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    traces.append(json.loads(line))

    total_reqs = len(traces)
    fallback_count = sum(1 for t in traces if t.get("llm", {}).get("fallback_used"))
    image_calls = sum(1 for t in traces if t.get("llm", {}).get("attached_images"))
    by_model: dict[str, dict[str, Any]] = defaultdict(lambda: {
        "calls": 0, "prompt": 0, "completion": 0, "total": 0, "latency_ms": 0, "images": 0,
    })
    for trace in traces:
        llm = trace.get("llm", {})
        if not llm.get("used_llm") or llm.get("fallback_used"):
            continue
        usage = llm.get("usage", {})
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        total = int(usage.get("total_tokens") or (prompt + completion))
        model = llm.get("model")
        if not model or model == "deterministic":
            model = "gemini-4-hydrogen" if (prompt or completion or total) else model_name
        agg = by_model[model]
        agg["calls"] += 1
        agg["prompt"] += prompt
        agg["completion"] += completion
        agg["total"] += total
        agg["latency_ms"] += int(llm.get("latency_ms") or 0)
        agg["images"] += 1 if llm.get("attached_images") else 0

    llm_calls = sum(int(v["calls"]) for v in by_model.values())
    prompt_tokens = sum(int(v["prompt"]) for v in by_model.values())
    completion_tokens = sum(int(v["completion"]) for v in by_model.values())
    total_tokens = sum(int(v["total"]) for v in by_model.values())
    total_latency_s = sum(int(v["latency_ms"]) for v in by_model.values()) / 1000.0
    avg_tokens = (total_tokens / total_reqs) if total_reqs else 0.0
    avg_latency_s = (total_latency_s / llm_calls) if llm_calls else 0.0

    def model_cost(model: str, agg: dict[str, Any]) -> float:
        if model == "gemini-4-hydrogen":
            return (agg["prompt"] / 1_000_000.0) * input_price_per_1m + (agg["completion"] / 1_000_000.0) * output_price_per_1m
        return 0.0

    est_cost = sum(model_cost(model, agg) for model, agg in by_model.items())
    avg_cost = (est_cost / total_reqs) if total_reqs else 0.0

    lines = [
        "# Token Usage and Cost Report",
        "",
        "## Model & Run Overview",
        f"- **Providers / Models:** Google Gemini and Groq (OpenAI-compatible REST endpoints via `LLM_BASE_URL`)",
        f"- **Model(s) Observed:** {', '.join('`' + m + '`' for m in sorted(by_model))}",
        f"- **Total Requests Processed:** {total_reqs}",
        f"- **Successful Model Calls:** {llm_calls}",
        f"- **Deterministic Fallback Count:** {fallback_count}",
        f"- **Multimodal Calls (`.jpg` Attached):** {image_calls}",
        "",
        "## Token & Latency Totals",
        f"- **Input (Prompt) Tokens:** {prompt_tokens:,}",
        f"- **Output (Completion) Tokens:** {completion_tokens:,}",
        f"- **Total Tokens:** {total_tokens:,}",
        f"- **Average Tokens per Request:** {avg_tokens:,.2f}",
        f"- **Cumulative Model Latency:** {total_latency_s:,.1f} s (avg {avg_latency_s:.2f} s/request)",
        "",
        "## Cost Breakdown",
        f"- **Pricing Assumption:** \${input_price_per_1m:.4f} / 1M input tokens, \${output_price_per_1m:.4f} / 1M output tokens",
        f"- **Estimated Total Cost:** \${est_cost:.4f}",
        f"- **Estimated Cost per Request:** \${avg_cost:.6f}",
        "",
        "| Model | Calls | Input Tokens | Output Tokens | Total Tokens | Avg Tokens/Req | Est. Total Cost | Est. Cost/Req |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model in sorted(by_model):
        agg = by_model[model]
        model_avg = agg["total"] / agg["calls"] if agg["calls"] else 0.0
        model_cost_value = model_cost(model, agg)
        model_avg_cost = model_cost_value / agg["calls"] if agg["calls"] else 0.0
        lines.append(
            f"| `{model}` | {agg['calls']} | {agg['prompt']:,} | {agg['completion']:,} | {agg['total']:,} | "
            f"{model_avg:,.2f} | \${model_cost_value:.4f} | \${model_avg_cost:.6f} |"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate generated output.csv and generate usage report.")
    parser.add_argument("--input", default="scored", help="'scored', 'sample', or path to requests CSV.")
    parser.add_argument("--output-csv", default=str(REPO_ROOT / "output.csv"), help="Generated CSV to evaluate.")
    parser.add_argument("--reference-csv", default="", help="Optional reference CSV (e.g. dataset/sample_output.csv).")
    parser.add_argument("--traces-file", default=str(CODE_DIR / "traces" / "traces.jsonl"), help="Scored traces JSONL.")
    parser.add_argument("--eval-md", default=str(EVAL_DIR / "evaluation.md"), help="Output evaluation.md path.")
    parser.add_argument("--usage-md", default=str(EVAL_DIR / "usage_report.md"), help="Output usage_report.md path.")
    parser.add_argument("--input-price-per-1m", type=float, default=0.15, help="Estimated USD per 1M input tokens.")
    parser.add_argument("--output-price-per-1m", type=float, default=0.60, help="Estimated USD per 1M output tokens.")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT)
    store = DatasetStore.load(REPO_ROOT / "dataset")

    if args.input == "scored":
        requests = list(store.marketing_requests)
    elif args.input == "sample":
        requests = list(store.sample_requests)
    else:
        with Path(args.input).open("r", encoding="utf-8", newline="") as fh:
            requests = list(csv.DictReader(fh))

    out_csv_path = Path(args.output_csv)
    raw_bytes = out_csv_path.read_bytes()
    lf_ok = b"\r\n" not in raw_bytes

    with out_csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        header_ok = list(reader.fieldnames or []) == EXPECTED_COLUMNS
        output_rows = {r["case_id"]: r for r in reader}

    ref_rows: dict[str, dict[str, str]] = {}
    if args.reference_csv:
        with Path(args.reference_csv).open("r", encoding="utf-8", newline="") as fh:
            ref_rows = {r["case_id"]: r for r in csv.DictReader(fh)}

    req_subset = [r for r in requests if r["case_id"] in output_rows] if len(output_rows) < len(requests) else requests
    row_count_ok = len(output_rows) == len(requests) and all(r["case_id"] in output_rows for r in requests)

    independent_auditor = IndependentAllocationAuditor(REPO_ROOT / "dataset")
    results = []
    for req in req_subset:
        cid = req["case_id"]
        row = output_rows.get(cid, {})
        results.append(
            evaluate_row(
                row,
                req,
                store,
                reference_row=ref_rows.get(cid),
                independent_auditor=independent_auditor,
            )
        )

    sample_benchmark: dict[str, Any] | None = None
    sample_output_path = REPO_ROOT / "dataset" / "sample_output.csv"
    if sample_output_path.exists():
        sample_requests = list(store.sample_requests)
        with sample_output_path.open("r", encoding="utf-8", newline="") as fh:
            sample_refs = {r["case_id"]: r for r in csv.DictReader(fh)}
        sample_results = []
        for req in sample_requests:
            reference = sample_refs.get(req["case_id"])
            if reference is None:
                continue
            prediction = run_case(req, store, llm_client=None, use_llm=False)["row"]
            sample_results.append(
                evaluate_row(
                    prediction,
                    req,
                    store,
                    reference_row=reference,
                    independent_auditor=independent_auditor,
                )
            )
        sample_benchmark = {
            "total": len(sample_results),
            "passed": sum(1 for r in sample_results if r["verdict"] == "PASS" and r["ref_match"] is True),
        }

    write_evaluation_md(
        Path(args.eval_md),
        results,
        header_ok,
        row_count_ok,
        lf_ok,
        sample_benchmark,
    )
    model_name = os.environ.get("LLM_MODEL", "gemini-4-hydrogen")
    write_usage_report_md(
        Path(args.usage_md),
        Path(args.traces_file),
        model_name,
        args.input_price_per_1m,
        args.output_price_per_1m,
    )

    passed = sum(1 for r in results if r["verdict"] == "PASS")
    print(f"Evaluated {len(results)} rows: {passed}/{len(results)} PASS | Header={header_ok} | Coverage={row_count_ok} | LF={lf_ok}")
    print(f"Wrote {args.eval_md} and {args.usage_md}")


if __name__ == "__main__":
    main()
