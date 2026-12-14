"""Deterministic data loader and strict `as_of` cutoff filter for the campaign planning agent."""

from __future__ import annotations

import csv
import os
import re
import sqlite3
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def load_dotenv(repo_root: Path) -> None:
    """Load key=value pairs from `.env` at repo_root into `os.environ` without logging secrets."""
    env_path = repo_root / ".env"
    if not env_path.exists():
        return
    with env_path.open("r", encoding="utf-8-sig") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            if line.startswith("export "):
                line = line[len("export "):].strip()
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.strip()
            if len(val) >= 2 and ((val[0] == val[-1] == '"') or (val[0] == val[-1] == "'")):
                val = val[1:-1]
            if key:
                os.environ.setdefault(key, val)


def _id_num(identifier: str) -> int:
    """Extract trailing integer from IDs like `outcome-report_1669` for deterministic tie-breaking."""
    m = re.search(r"(\d+)$", identifier or "")
    return int(m.group(1)) if m else 0


def _split_media_paths(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [line.strip() for line in str(raw).splitlines() if line.strip()]


@dataclass
class DatasetStore:
    """In-memory indexed store of all CSV, markdown brief, and SQLite dataset tables."""

    dataset_dir: Path
    marketing_requests: list[dict[str, str]] = field(default_factory=list)
    sample_requests: list[dict[str, str]] = field(default_factory=list)
    briefs_by_campaign: dict[str, dict[str, str]] = field(default_factory=dict)
    ads_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    ads_by_campaign: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    scopes_by_case: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    scope_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    limits_by_scope_ad: dict[tuple[str, str], list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    deliveries_by_scope: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    delivery_by_id: dict[str, dict[str, Any]] = field(default_factory=dict)
    outcomes_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    secondaries_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    ab_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    ab_by_comparison: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))
    segments_by_delivery: dict[str, list[dict[str, Any]]] = field(default_factory=lambda: defaultdict(list))

    @classmethod
    def load(cls, dataset_dir: Path) -> "DatasetStore":
        store = cls(dataset_dir=dataset_dir)
        store._load_csvs()
        store._load_briefs()
        store._load_sqlite_tables()
        return store

    def _load_csvs(self) -> None:
        req_path = self.dataset_dir / "marketing_requests.csv"
        if req_path.exists():
            with req_path.open("r", encoding="utf-8", newline="") as fh:
                self.marketing_requests = list(csv.DictReader(fh))
        sample_path = self.dataset_dir / "sample_marketing_requests.csv"
        if sample_path.exists():
            with sample_path.open("r", encoding="utf-8", newline="") as fh:
                self.sample_requests = list(csv.DictReader(fh))

    def _load_briefs(self) -> None:
        briefs_dir = self.dataset_dir / "campaign_briefs"
        if not briefs_dir.exists():
            return
        for path in sorted(briefs_dir.glob("*.md")):
            text = path.read_text(encoding="utf-8")
            m = re.search(r"Campaign ID\*\*?\s*`?(campaign_\d+)`?", text)
            if m:
                self.briefs_by_campaign[m.group(1)] = {
                    "filename": path.name,
                    "text": text.strip(),
                }

    def _fetch_all(self, db_name: str, table_name: str) -> list[dict[str, Any]]:
        conn = sqlite3.connect(str(self.dataset_dir / db_name))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(f'SELECT * FROM "{table_name}"').fetchall()
            return [dict(row) for row in rows]
        finally:
            conn.close()

    def _load_sqlite_tables(self) -> None:
        for row in self._fetch_all("ads.sqlite", "ads"):
            row["media_files"] = _split_media_paths(row.get("media_path"))
            self.ads_by_id[row["ad_id"]] = row
            self.ads_by_campaign[row["campaign_id"]].append(row)

        for row in self._fetch_all("case_scopes.sqlite", "case_scopes"):
            self.scopes_by_case[row["case_id"]].append(row)
            self.scope_by_id[row["scope_id"]] = row

        for row in self._fetch_all("ad_limits.sqlite", "ad_limits"):
            self.limits_by_scope_ad[(row["scope_id"], row["ad_id"])].append(row)

        for row in self._fetch_all("delivery_report.sqlite", "delivery_report"):
            self.deliveries_by_scope[row["scope_id"]].append(row)
            self.delivery_by_id[row["delivery_id"]] = row

        for row in self._fetch_all("outcome_reports.sqlite", "outcome_reports"):
            self.outcomes_by_delivery[row["delivery_id"]].append(row)

        for row in self._fetch_all("secondary_reports.sqlite", "secondary_reports"):
            self.secondaries_by_delivery[row["delivery_id"]].append(row)

        for row in self._fetch_all("ab_tests.sqlite", "ab_tests"):
            self.ab_by_delivery[row["delivery_id"]].append(row)
            self.ab_by_comparison[row["comparison_id"]].append(row)

        for row in self._fetch_all("video_segment_metrics.sqlite", "video_segment_metrics"):
            self.segments_by_delivery[row["delivery_id"]].append(row)

    def build_case_evidence(self, request: dict[str, str]) -> dict[str, Any]:
        """Build a strictly `as_of`-filtered evidence dictionary for a single request row."""
        case_id = request["case_id"]
        campaign_id = request["campaign_id"]
        as_of = request["as_of"]
        success_event = request["success_event"]
        secondary_metric = request["secondary_metric"]

        valid_source_ids: set[str] = {case_id}
        scopes = self.scopes_by_case.get(case_id, [])
        scope_ids = {s["scope_id"] for s in scopes}
        valid_source_ids.update(scope_ids)

        visible_deliveries: list[dict[str, Any]] = []
        visible_limits: dict[tuple[str, str], dict[str, Any]] = {}
        all_visible_limit_rows: list[dict[str, Any]] = []
        visible_segments_by_delivery: dict[str, list[dict[str, Any]]] = {}
        comparison_ids_touched: set[str] = set()

        for scope in scopes:
            sid = scope["scope_id"]
            # Filter deliveries strictly on or before as_of
            dels = [
                d for d in self.deliveries_by_scope.get(sid, [])
                if (d.get("delivery_date") or "") <= as_of
            ]
            dels.sort(key=lambda d: (d.get("delivery_date") or "", _id_num(d["delivery_id"])))
            for d in dels:
                did = d["delivery_id"]
                valid_source_ids.add(did)

                # Filter outcome_reports by reported_on <= as_of and resolve latest snapshot per (event, stage)
                raw_outs = [
                    o for o in self.outcomes_by_delivery.get(did, [])
                    if (o.get("reported_on") or "") <= as_of
                ]
                latest_outs: dict[tuple[str, str], dict[str, Any]] = {}
                for o in raw_outs:
                    key = (o["event"], o["stage"])
                    prev = latest_outs.get(key)
                    if prev is None or (o["reported_on"], _id_num(o["report_id"])) > (
                        prev["reported_on"], _id_num(prev["report_id"])
                    ):
                        latest_outs[key] = o

                resolved_outs: list[dict[str, Any]] = []
                for o in latest_outs.values():
                    valid_source_ids.add(o["report_id"])
                    settles_on = o.get("settles_on")
                    is_pending = (o.get("count") is None) or bool(settles_on and settles_on > as_of)
                    resolved_outs.append({
                        "report_id": o["report_id"],
                        "event": o["event"],
                        "stage": o["stage"],
                        "count": None if is_pending else o["count"],
                        "status": "pending" if is_pending else "confirmed",
                        "reported_on": o["reported_on"],
                        "settles_on": settles_on,
                        "measurement_definition": o.get("measurement_definition"),
                    })

                # Filter secondary_reports by reported_on <= as_of and resolve latest snapshot per metric
                raw_secs = [
                    s for s in self.secondaries_by_delivery.get(did, [])
                    if (s.get("reported_on") or "") <= as_of
                ]
                latest_secs: dict[str, dict[str, Any]] = {}
                for s in raw_secs:
                    key = s["metric"]
                    prev = latest_secs.get(key)
                    if prev is None or (s["reported_on"], _id_num(s["report_id"])) > (
                        prev["reported_on"], _id_num(prev["report_id"])
                    ):
                        latest_secs[key] = s

                resolved_secs: list[dict[str, Any]] = []
                for s in latest_secs.values():
                    valid_source_ids.add(s["report_id"])
                    settles_on = s.get("settles_on")
                    num = s.get("numerator")
                    den = s.get("denominator")
                    if settles_on and settles_on > as_of:
                        status = "pending"
                        rate = None
                    elif num is None:
                        status = "pending" if settles_on else "unavailable"
                        rate = None
                    elif den is None or den == 0:
                        status = "unavailable"
                        rate = None
                    else:
                        status = "confirmed"
                        rate = round((float(num) / float(den)) * 100.0, 2)
                    resolved_secs.append({
                        "report_id": s["report_id"],
                        "metric": s["metric"],
                        "numerator": num if status == "confirmed" else None,
                        "denominator": den,
                        "rate_pct": rate,
                        "window_days": s.get("window_days"),
                        "status": status,
                        "reported_on": s["reported_on"],
                        "settles_on": settles_on,
                    })

                # Video segment metrics <= as_of
                segs = [
                    seg for seg in self.segments_by_delivery.get(did, [])
                    if (seg.get("reported_on") or "") <= as_of
                ]
                segs.sort(key=lambda sg: (sg["segment_start_ms"], _id_num(sg["segment_report_id"])))
                if segs:
                    for seg in segs:
                        valid_source_ids.add(seg["segment_report_id"])
                    visible_segments_by_delivery[did] = segs

                for ab in self.ab_by_delivery.get(did, []):
                    if (ab.get("reported_on") or "") <= as_of:
                        comparison_ids_touched.add(ab["comparison_id"])

                visible_deliveries.append({
                    "delivery_id": did,
                    "scope_id": sid,
                    "ad_id": d["ad_id"],
                    "delivery_date": d["delivery_date"],
                    "impressions": d["impressions"],
                    "clicks": d["clicks"],
                    "interactions": d["interactions"],
                    "video_starts": d["video_starts"],
                    "spend_usd": float(d["spend_usd"]),
                    "outcomes": resolved_outs,
                    "secondaries": resolved_secs,
                })

            # Ad limits visible at as_of (both reported_on <= as_of and effective_on <= as_of)
            for (l_sid, l_ad_id), rows in self.limits_by_scope_ad.items():
                if l_sid != sid:
                    continue
                active_rows = [
                    r for r in rows
                    if (r.get("reported_on") or "") <= as_of and (r.get("effective_on") or "") <= as_of
                ]
                if active_rows:
                    active_rows.sort(
                        key=lambda r: (r.get("effective_on") or "", r.get("reported_on") or "", _id_num(r["limit_id"]))
                    )
                    latest_lim = active_rows[-1]
                    visible_limits[(l_sid, l_ad_id)] = latest_lim
                    for r in active_rows:
                        valid_source_ids.add(r["limit_id"])
                        all_visible_limit_rows.append(r)

        # Build visible A/B comparisons
        visible_ab_tests: list[dict[str, Any]] = []
        del_map = {d["delivery_id"]: d for d in visible_deliveries}
        for cid in sorted(comparison_ids_touched, key=_id_num):
            arm_rows = [
                r for r in self.ab_by_comparison.get(cid, [])
                if (r.get("reported_on") or "") <= as_of
            ]
            if not arm_rows:
                continue
            arms_by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
            for r in arm_rows:
                arms_by_id[r["arm_id"]].append(r)

            # Ensure all referenced deliveries are visible by as_of
            arms_summary: list[dict[str, Any]] = []
            for arm_id in sorted(arms_by_id.keys()):
                rows = arms_by_id[arm_id]
                dids = [r["delivery_id"] for r in rows]
                arm_dels = []
                for did in dids:
                    if did in del_map:
                        arm_dels.append(del_map[did])
                    else:
                        raw_d = self.delivery_by_id.get(did)
                        if raw_d and (raw_d.get("delivery_date") or "") <= as_of:
                            arm_dels.append(self._summarize_raw_delivery(raw_d, as_of))
                arms_summary.append({
                    "arm_id": arm_id,
                    "delivery_ids": dids,
                    "assignment_method": rows[0].get("assignment_method"),
                    "changed_element": rows[0].get("changed_element"),
                    "held_fixed": rows[0].get("held_fixed"),
                    "deliveries": arm_dels,
                })
            valid_source_ids.add(cid)
            visible_ab_tests.append({
                "comparison_id": cid,
                "reported_on": arm_rows[0].get("reported_on"),
                "arms": arms_summary,
            })

        # Collect ads for this campaign (plus any ad present in visible deliveries)
        campaign_ads = list(self.ads_by_campaign.get(campaign_id, []))
        seen_ad_ids = {a["ad_id"] for a in campaign_ads}
        for d in visible_deliveries:
            if d["ad_id"] not in seen_ad_ids and d["ad_id"] in self.ads_by_id:
                campaign_ads.append(self.ads_by_id[d["ad_id"]])
                seen_ad_ids.add(d["ad_id"])
        for a in campaign_ads:
            valid_source_ids.add(a["ad_id"])

        # Peer deliveries (campaign ads with ad_source == 'peer' that have deliveries under this campaign's case scopes or matching ad_ids)
        peer_deliveries: list[dict[str, Any]] = []
        for a in campaign_ads:
            if a.get("ad_source") == "peer":
                for d in self.delivery_by_id.values():
                    if d["ad_id"] == a["ad_id"] and (d.get("delivery_date") or "") <= as_of:
                        valid_source_ids.add(d["delivery_id"])
                        peer_deliveries.append(self._summarize_raw_delivery(d, as_of, valid_source_ids))

        return {
            "request": request,
            "brief": self.briefs_by_campaign.get(campaign_id, {"filename": "", "text": ""}),
            "scopes": scopes,
            "ads": campaign_ads,
            "deliveries": visible_deliveries,
            "peer_deliveries": peer_deliveries,
            "active_limits": visible_limits,
            "all_visible_limits": all_visible_limit_rows,
            "ab_tests": visible_ab_tests,
            "video_segments": visible_segments_by_delivery,
            "valid_source_ids": valid_source_ids,
            "success_event": success_event,
            "secondary_metric": secondary_metric,
        }

    def _summarize_raw_delivery(
        self, d: dict[str, Any], as_of: str, valid_source_ids: set[str] | None = None
    ) -> dict[str, Any]:
        did = d["delivery_id"]
        raw_outs = [o for o in self.outcomes_by_delivery.get(did, []) if (o.get("reported_on") or "") <= as_of]
        latest_outs: dict[tuple[str, str], dict[str, Any]] = {}
        for o in raw_outs:
            key = (o["event"], o["stage"])
            prev = latest_outs.get(key)
            if prev is None or (o["reported_on"], _id_num(o["report_id"])) > (
                prev["reported_on"], _id_num(prev["report_id"])
            ):
                latest_outs[key] = o
        outs = []
        for o in latest_outs.values():
            if valid_source_ids is not None:
                valid_source_ids.add(o["report_id"])
            settles_on = o.get("settles_on")
            is_pending = (o.get("count") is None) or bool(settles_on and settles_on > as_of)
            outs.append({
                "report_id": o["report_id"],
                "event": o["event"],
                "stage": o["stage"],
                "count": None if is_pending else o["count"],
                "status": "pending" if is_pending else "confirmed",
                "reported_on": o["reported_on"],
                "settles_on": settles_on,
                "measurement_definition": o.get("measurement_definition"),
            })
        raw_secs = [s for s in self.secondaries_by_delivery.get(did, []) if (s.get("reported_on") or "") <= as_of]
        latest_secs: dict[str, dict[str, Any]] = {}
        for s in raw_secs:
            key = s["metric"]
            prev = latest_secs.get(key)
            if prev is None or (s["reported_on"], _id_num(s["report_id"])) > (
                prev["reported_on"], _id_num(prev["report_id"])
            ):
                latest_secs[key] = s
        secs = []
        for s in latest_secs.values():
            if valid_source_ids is not None:
                valid_source_ids.add(s["report_id"])
            settles_on = s.get("settles_on")
            num = s.get("numerator")
            den = s.get("denominator")
            if settles_on and settles_on > as_of:
                status, rate = "pending", None
            elif num is None:
                status, rate = ("pending" if settles_on else "unavailable"), None
            elif den in (None, 0):
                status, rate = "unavailable", None
            else:
                status, rate = "confirmed", round((float(num) / float(den)) * 100.0, 2)
            secs.append({
                "report_id": s["report_id"],
                "metric": s["metric"],
                "numerator": num if status == "confirmed" else None,
                "denominator": den,
                "rate_pct": rate,
                "window_days": s.get("window_days"),
                "status": status,
                "reported_on": s["reported_on"],
                "settles_on": settles_on,
            })
        return {
            "delivery_id": did,
            "scope_id": d["scope_id"],
            "ad_id": d["ad_id"],
            "delivery_date": d["delivery_date"],
            "impressions": d["impressions"],
            "clicks": d["clicks"],
            "interactions": d["interactions"],
            "video_starts": d["video_starts"],
            "spend_usd": float(d["spend_usd"]),
            "outcomes": outs,
            "secondaries": secs,
        }
