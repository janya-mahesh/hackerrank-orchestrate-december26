# Ad-Campaign Planning & Budget-Allocation Agent

End-to-end solution for the HackerRank Orchestrate December 2026 challenge (*Are the Campaigns Working?*).

## Architecture

The system separates **deterministic calculation and guardrail enforcement** from **multimodal LLM synthesis**:

1. **Deterministic Data & Cutoff Layer (`data_layer.py`)**
   - Loads `dataset/marketing_requests.csv`, `dataset/campaign_briefs/*.md`, and all 8 SQLite databases into indexed in-memory tables.
   - Enforces strict `as_of` cutoff filtering (`delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`).
   - Resolves versioned outcome/secondary snapshots (taking the latest snapshot visible by `as_of`) and marks reports with `NULL` counts or `settles_on > as_of` as `pending`.
   - Generates a per-case `valid_source_ids` whitelist to prevent citation hallucination.

2. **Deterministic Metric & Allocation Optimizer (`optimizer.py`)**
   - Pools multiple deliveries belonging to the same `(ad_variant_id, scope_id)` pair.
   - Computes exact primary objectives (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), including signed finance contribution terms and full-budget reservation projections where specified.
   - Checks secondary guardrails (`<=` and `>=`) and effective spend caps (`min(scope.max_spend_usd, ad_limit.max_spend_usd)` and `remaining_capacity`).
   - Fails closed when a minimum-outcome or explicit per-ad contribution rule cannot be parsed; it does not silently substitute zero or fund a candidate with incomplete rule inputs.
   - Solves budget allocation via greedy efficiency ranking across eligible `(ad_variant_id, scope_id)` pairs, leaving unsupported budget in `unallocated_budget_usd`.

3. **Multimodal LLM Synthesis & Verification (`llm_client.py`, `agent.py`)**
   - Uses Python's standard library (`urllib.request`) to call the configured OpenAI-compatible endpoint (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`) with structured JSON output (`response_format: {"type": "json_object"}`).
   - Selectively attaches `.jpg` creative assets from `dataset/media/` only when the request involves visual or creative inspection.
   - Generates `creative_recommendations_json`, `comparisons_json` (analyzed A/B tests and proposed follow-up designs with test budget/deadline checks), `evidence_refs_json`, and `rationale`.
   - Routes deterministic, fallback, and LLM allocation plans through one strict `validate_plan()` gate that requires optimizer-candidate membership, confirmed evidence, scope/ad eligibility, per-pair and combined scope caps, duplicate-pair rejection, finite positive amounts, and budget reconciliation.
   - Rejects malformed top-level LLM JSON before field access and strictly validates nested string/list types in creative recommendations, A/B comparisons, and evidence references.
   - Builds case-specific deterministic fallback creative and proposed-test fields from grounded ad copy, CTA, funded pairs, and observed A/B evidence, without inventing approval or metrics.
   - Validates every output against deterministic caps, budgets, and `valid_source_ids`, with deterministic fallback on repeated API failures.
4. **Resumable Runner & Evaluator (`main.py`, `evaluation/main.py`)**
   - `main.py` supports `--rpm` rate-limit pacing, JSONL checkpointing (`cache/runs.jsonl`), trace logging (`traces/traces.jsonl`), and deterministic UTF-8/LF `output.csv` generation.
   - `evaluation/main.py` audits schema validity, `as_of` compliance, metric arithmetic, cap/budget constraints, and citation grounding, producing `evaluation/evaluation.md` and `evaluation/usage_report.md`. Allocation and metric checks are reconstructed from raw SQLite tables by `evaluation/independent_audit.py`, which does not import optimizer or data-layer transforms.
   - The evaluator also runs the deterministic agent on all 37 worked sample requests and compares those predictions with `dataset/sample_output.csv`; it does not compare the reference file to itself.

## Setup

No third-party `pip` packages are required—the solution runs purely on Python 3.9+ standard library.

Create a `.env` file at the repository root (see `.env.example`):

```env
LLM_BASE_URL=https://generativelanguage.googleapis.com/v1beta/openai
LLM_API_KEY=your_api_key_here
LLM_MODEL=gemini-4-hydrogen
```

## Reproduce `output.csv` and Evaluation Reports

Run from the repository root:

```bash
python3 code/main.py --rpm 30
python3 code/evaluation/main.py
```

(On Windows, replace `python3` with `py` or `python`.)

## How Comparisons & Nondeterminism Are Handled

- **Completed A/B comparisons (`ab_tests.sqlite`):** Filtered by `reported_on <= as_of`, pooled across multi-delivery arms, and summarized with isolated vs. confounded variables so credit is only attributed to elements that were truly isolated.
- **Proposed tests:** Structured with `arms`, `varied`, `held_fixed`, `decision_rule`, plus `estimated_cost_usd`, `available_for_test_usd`, `fits_budget`, and `fits_deadline` when specified in the request.
- **Reproducibility & Nondeterminism:** All numeric metrics, cutoff filtering, secondary limit checks, and default allocations are 100% deterministic in Python. LLM nondeterminism is confined to natural-language `rationale`, `creative_recommendations_json`, and `comparisons_json` wording, and every run checkpoints raw outputs to `cache/runs.jsonl` and `traces/traces.jsonl`.
