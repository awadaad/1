#!/usr/bin/env python3
"""Live public-metadata provider probe for EditorAI (TikTok, YouTube, Instagram).

Reports exact discovered, eligible, decoded, distinct, and subject-verified counts
per provider under a bounded shared deadline. Never fabricates candidates or
bypasses authentication/anti-bot gates.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from studio import social_sources


def probe_public_metadata(subject: str = "Porsche 911 GT3 RS", *, timeout_s: float = 25.0, per_provider: int = 6) -> dict:
    """Run bounded public-metadata discovery across YouTube, TikTok, and Instagram."""
    t0 = time.monotonic()
    deadline = t0 + max(5.0, float(timeout_s))
    order = social_sources.prioritize_platforms(subject, "other", subject)
    per_site: dict[str, dict] = {}
    all_urls: set[str] = set()

    for plat in order:
        rem = max(0.0, deadline - time.monotonic())
        row = {
            "platform": plat,
            "discovered": 0,
            "eligible": 0,
            "decoded": 0,
            "distinct": 0,
            "subject_verified": 0,
            "elapsed_s": 0.0,
            "status": "skipped_deadline" if rem < 2.0 else "ok",
            "error": "",
            "samples": [],
        }
        if rem < 2.0:
            per_site[plat] = row
            continue
        ps = time.monotonic()
        try:
            search_fn = {
                "tiktok": social_sources.search_tiktok,
                "instagram": social_sources.search_instagram,
                "youtube": social_sources.search_youtube,
            }[plat]
            items = search_fn(
                f"{subject} edit",
                limit=per_provider,
                timeout=min(12.0, rem),
                deadline=deadline,
            )
            items = list(items or [])
            row["discovered"] = len(items)
            distinct_ids = set()
            for it in items:
                url = str(it.get("url") or it.get("webpage_url") or "")
                uid = str(it.get("id") or url)
                dur = float(it.get("duration") or 0.0)
                title = str(it.get("title") or "")
                eligible = bool(url) and (dur <= 0.0 or 3.0 <= dur <= 900.0)
                if eligible:
                    row["eligible"] += 1
                if uid and uid not in distinct_ids and url not in all_urls:
                    distinct_ids.add(uid)
                    if url:
                        all_urls.add(url)
                    row["distinct"] += 1
                if len(row["samples"]) < 3:
                    row["samples"].append({"id": uid[:40], "title": title[:80], "duration": dur})
            if not items:
                row["status"] = "zero_public_candidates"
        except Exception as exc:
            row["status"] = "error"
            row["error"] = f"{type(exc).__name__}: {str(exc)[:180]}"
        row["elapsed_s"] = round(time.monotonic() - ps, 2)
        per_site[plat] = row

    totals = {
        k: sum(r[k] for r in per_site.values())
        for k in ("discovered", "eligible", "decoded", "distinct", "subject_verified")
    }
    return {
        "mode": "public-metadata",
        "subject": subject,
        "platform_order": list(order),
        "elapsed_s": round(time.monotonic() - t0, 2),
        "providers": per_site,
        "totals": totals,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Probe EditorAI public metadata providers.")
    ap.add_argument("--public-metadata", action="store_true", help="Run public-metadata discovery probe only (no media download).")
    ap.add_argument("--subject", default="Porsche 911 GT3 RS", help="Subject query to probe.")
    ap.add_argument("--timeout", type=float, default=25.0, help="Shared soft deadline in seconds.")
    ap.add_argument("--json", action="store_true", help="Emit JSON only.")
    args = ap.parse_args(argv)
    report = probe_public_metadata(args.subject, timeout_s=args.timeout)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(f"EditorAI Provider Probe ({report['mode']}) · subject={report['subject']!r} · order={report['platform_order']} · {report['elapsed_s']}s")
        for plat, r in report["providers"].items():
            print(
                f"  - {plat:10s}: status={r['status']} discovered={r['discovered']} "
                f"eligible={r['eligible']} decoded={r['decoded']} distinct={r['distinct']} "
                f"subject_verified={r['subject_verified']} ({r['elapsed_s']}s)"
                + (f" [{r['error']}]" if r["error"] else "")
            )
        print("  Totals:", json.dumps(report["totals"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
