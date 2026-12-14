"""Resumable CLI runner for generating `output.csv` across marketing requests."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import run_case, _needs_visual_attachments, _select_jpg_paths
from data_layer import DatasetStore, load_dotenv
from llm_client import LLMClient

OUTPUT_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]


def _load_checkpoint(cache_path: Path, retry_fallbacks: bool = False) -> dict[str, dict[str, Any]]:
    cached: dict[str, dict[str, Any]] = {}
    if not cache_path.exists():
        return cached
    with cache_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                cid = rec.get("row", {}).get("case_id")
                if not cid:
                    continue
                if retry_fallbacks and rec.get("trace", {}).get("llm", {}).get("fallback_used"):
                    continue
                cached[cid] = rec
            except json.JSONDecodeError:
                continue
    return cached


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the HackerRank Orchestrate marketing campaign agent.")
    parser.add_argument("--input", default="scored", help="'scored', 'sample', or path to requests CSV.")
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"), help="Output CSV path.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max rows to process (0 = all).")
    parser.add_argument("--rpm", type=float, default=30.0, help="Max LLM requests per minute (0 = unlimited).")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent worker threads (default 1).")
    parser.add_argument("--cache-file", default="", help="Optional JSONL checkpoint file path.")
    parser.add_argument("--traces-file", default=str(CODE_DIR / "traces" / "traces.jsonl"), help="Output JSONL traces path.")
    parser.add_argument("--reset-cache", action="store_true", help="Ignore and overwrite existing checkpoint cache.")
    parser.add_argument("--no-llm", action="store_true", help="Run deterministic pipeline without LLM calls.")
    parser.add_argument("--only-visual", action="store_true", help="Process only remaining fallback rows that attach .jpg images.")
    parser.add_argument("--stop-on-daily-quota", action="store_true", default=True, help="Abort batch if daily API quota is exhausted.")
    args = parser.parse_args()

    load_dotenv(REPO_ROOT)
    dataset_dir = REPO_ROOT / "dataset"
    store = DatasetStore.load(dataset_dir)

    if args.input == "scored":
        requests = list(store.marketing_requests)
        default_cache = CODE_DIR / "cache" / "runs.jsonl"
    elif args.input == "sample":
        requests = list(store.sample_requests)
        default_cache = CODE_DIR / "cache" / "sample_runs.jsonl"
    else:
        in_path = Path(args.input)
        with in_path.open("r", encoding="utf-8", newline="") as fh:
            requests = list(csv.DictReader(fh))
        default_cache = CODE_DIR / "cache" / f"{in_path.stem}_runs.jsonl"

    if args.limit and args.limit > 0:
        requests = requests[: args.limit]

    cache_path = Path(args.cache_file) if args.cache_file else default_cache
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    traces_path = Path(args.traces_file)
    traces_path.parent.mkdir(parents=True, exist_ok=True)

    if args.reset_cache and cache_path.exists():
        cache_path.unlink()

    llm_client = None if args.no_llm else LLMClient(rpm=args.rpm)
    use_llm = bool(not args.no_llm and llm_client and llm_client.is_configured())
    results_by_id = _load_checkpoint(
        cache_path,
        retry_fallbacks=use_llm and not args.only_visual,
    )
    pending = [r for r in requests if r["case_id"] not in results_by_id]
    if args.only_visual:
        visual_pending = []
        for req in requests:
            cached = results_by_id.get(req["case_id"])
            if not cached or not cached.get("trace", {}).get("llm", {}).get("fallback_used"):
                continue
            context = store.build_case_evidence(req)
            if _needs_visual_attachments(req["question"]):
                model = llm_client.model if llm_client else ""
                max_images = 2 if model == "qwen/qwen3.8-27b" else 6
                if model != "openai/gpt-oss-120b" and _select_jpg_paths(context, store.dataset_dir, max_images=max_images):
                    visual_pending.append(req)
        pending = visual_pending
    if not args.no_llm and not use_llm:
        print("Warning: LLM credentials incomplete; running deterministic fallback.", file=sys.stderr)

    print(
        f"Total target rows: {len(requests)} | Cached: {len(requests) - len(pending)} | Remaining: {len(pending)} | LLM enabled: {use_llm} | RPM: {args.rpm}",
        flush=True,
    )

    lock = threading.Lock()
    rate_lock = threading.Lock()
    if llm_client is not None:
        orig_wait = llm_client.limiter.wait

        def thread_safe_wait() -> None:
            with rate_lock:
                orig_wait()

        llm_client.limiter.wait = thread_safe_wait  # type: ignore[method-assign]

    completed_now = 0
    t_start = time.monotonic()

    def process_one(req: dict[str, str]) -> dict[str, Any]:
        return run_case(req, store, llm_client, use_llm=use_llm)

    if pending:
        with cache_path.open("a", encoding="utf-8", newline="\n") as cache_fh:
            if args.workers <= 1:
                for req in pending:
                    res = process_one(req)
                    results_by_id[req["case_id"]] = res
                    cache_fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                    cache_fh.flush()
                    completed_now += 1
                    if completed_now % 10 == 0 or completed_now == len(pending):
                        elapsed = time.monotonic() - t_start
                        llm_info = res["trace"]["llm"]
                        print(
                            f"[{completed_now}/{len(pending)}] {req['case_id']} | tokens={llm_info['usage']['total_tokens']} | fallback={llm_info['fallback_used']} | elapsed={elapsed:.1f}s",
                            flush=True,
                        )
            else:
                with ThreadPoolExecutor(max_workers=args.workers) as pool:
                    fut_map = {pool.submit(process_one, req): req for req in pending}
                    for fut in as_completed(fut_map):
                        req = fut_map[fut]
                        res = fut.result()
                        with lock:
                            results_by_id[req["case_id"]] = res
                            cache_fh.write(json.dumps(res, ensure_ascii=False) + "\n")
                            cache_fh.flush()
                            completed_now += 1
                            if completed_now % 10 == 0 or completed_now == len(pending):
                                elapsed = time.monotonic() - t_start
                                llm_info = res["trace"]["llm"]
                                print(
                                    f"[{completed_now}/{len(pending)}] {req['case_id']} | tokens={llm_info['usage']['total_tokens']} | fallback={llm_info['fallback_used']} | elapsed={elapsed:.1f}s",
                                    flush=True,
                                )

    # Write final CSV in exact input order using UTF-8 and LF line endings
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=OUTPUT_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for req in requests:
            rec = results_by_id[req["case_id"]]
            writer.writerow(rec["row"])

    # Write ordered traces JSONL (no secrets)
    with traces_path.open("w", encoding="utf-8", newline="\n") as tfh:
        for req in requests:
            rec = results_by_id[req["case_id"]]
            tfh.write(json.dumps(rec["trace"], ensure_ascii=False) + "\n")

    print(f"Wrote {len(requests)} rows to {out_path} and traces to {traces_path}", flush=True)


if __name__ == "__main__":
    main()
