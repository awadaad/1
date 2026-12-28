#!/usr/bin/env python3
"""23-category subject classification, platform routing & music-mood audit probe.

Verifies:
1. Song titles never leak into visual subject classification or platform priority.
2. Documentary/interview storytelling is never overpowered by aggressive music.
3. Platform routing obeys default (TikTok -> YouTube -> Instagram), luxury ->
   Instagram first, interviews/documentaries -> YouTube first, sports -> TikTok
   first, and respects explicit platform restrictions.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import editor_ai as e
from studio import director, picker, social_sources

CASES = (
    # (label, opts, expected_category_not, expected_platform_first, max_music_energy)
    ("documentary_story", {"name": "Apollo 11 Documentary", "topic": "Apollo 11 documentary", "pace": "slow", "_music_brief": "documentary portrait, calm storytelling"}, "car", "youtube", 0.45),
    ("interview_profile", {"name": "Architect Interview", "topic": "Architect interview", "pace": "slow", "_music_brief": "quiet sit-down interview portrait"}, "car", "youtube", 0.45),
    ("luxury_watch_ad", {"name": "CIRCA", "topic": "CIRCA luxury watch", "_campaign": {"category": "product"}, "_music_brief": "luxury watch discovery"}, "rap", "instagram", 0.65),
    ("supercar_porsche", {"name": "Porsche 911 GT3 RS", "topic": "Porsche 911 GT3 RS", "_music_brief": "night headlights to driving"}, "football", "instagram", 0.99),
    ("football_athlete", {"name": "Cristiano Ronaldo", "topic": "Cristiano Ronaldo football", "_music_brief": "skills edit"}, "car", "tiktok", 0.99),
    ("basketball_star", {"name": "LeBron James", "topic": "LeBron James nba", "_music_brief": "dunk highlights"}, "car", "tiktok", 0.99),
    ("combat_sports", {"name": "Khabib Nurmagomedov", "topic": "UFC fight highlights", "_music_brief": "mma combat"}, "car", "tiktok", 0.99),
    ("rap_song_isolation", {"name": "Central Cee", "topic": "Central Cee", "song": "Porsche Ferrari Drift", "_music_brief": "Central Cee edit song: Porsche Ferrari Drift"}, "car", "tiktok", 0.99),
    ("unknown_song_isolation", {"name": "Ada Lovelace", "topic": "Ada Lovelace", "song": "Lamborghini Phonk", "_music_brief": "Ada Lovelace edit song: Lamborghini Phonk"}, "car", "tiktok", 0.99),
    ("fashion_editorial", {"name": "Milan Runway", "topic": "Milan luxury fashion", "_music_brief": "fashion editorial"}, "football", "instagram", 0.85),
    ("film_cinema", {"name": "Oppenheimer", "topic": "Oppenheimer movie scene", "_music_brief": "cinematic film tribute"}, "car", "youtube", 0.85),
    ("history_doc", {"name": "Ancient Rome", "topic": "Ancient Rome historical documentary", "pace": "slow", "_music_brief": "calm historical documentary"}, "car", "youtube", 0.45),
    ("tech_product", {"name": "Quantum Chip", "topic": "tech showcase", "_music_brief": "minimal product tech"}, "football", "youtube", 0.85),
    ("gaming_esports", {"name": "Valorant Finals", "topic": "esports gameplay", "_music_brief": "gaming montage"}, "car", "youtube", 0.99),
    ("gym_fitness", {"name": "Chris Bumstead", "topic": "gym workout", "_music_brief": "fitness aesthetic"}, "film", "instagram", 0.99),
    ("travel_visual", {"name": "Kyoto Autumn", "topic": "Kyoto travel aesthetic", "pace": "slow", "_music_brief": "calm travel visual"}, "car", "instagram", 0.55),
    ("piano_emotional", {"name": "Tribute", "topic": "emotional tribute", "pace": "slow", "_music_brief": "sad emotional slow tribute"}, "car", "tiktok", 0.40),
    ("drill_artist", {"name": "Digga D", "topic": "UK drill rapper", "_music_brief": "drill edit"}, "car", "tiktok", 0.99),
    ("beauty_brand", {"name": "Atelier Serum", "topic": "luxury beauty", "_music_brief": "minimal beauty editorial"}, "football", "instagram", 0.75),
    ("podcast_clip", {"name": "Founder Podcast", "topic": "founder podcast conversation", "pace": "slow", "_music_brief": "calm podcast story"}, "car", "youtube", 0.45),
    ("architecture_minimal", {"name": "Tadao Ando", "topic": "Tadao Ando", "pace": "slow", "_music_brief": "calm minimal architecture"}, "car", "tiktok", 0.45),
    ("explicit_platform_lock", {"name": "CIRCA", "topic": "CIRCA watch", "platforms": "youtube", "_music_brief": "luxury watch platforms:youtube"}, "rap", "youtube", 0.85),
    ("default_open_subject", {"name": "Nova Craft", "topic": "Nova Craft", "_music_brief": "Nova Craft"}, "car", "tiktok", 0.85),
)


def run_probe() -> dict:
    results = []
    passed = 0
    for label, opts, forbidden_cat, exp_first, max_energy in CASES:
        cat, cat_src = e.subject_evidence(opts)
        req_plats = None
        if opts.get("platforms") and opts["platforms"] != "all":
            req_plats = e._resolve_platforms(opts["platforms"])
        plat_order = social_sources.prioritize_platforms(
            opts.get("name", ""), cat, opts.get("_music_brief", ""), requested_platforms=req_plats
        )
        # Strip song title from music-direction brief for documentary/calm check
        clean_brief = f"{opts.get('topic','')} {opts.get('pace','')} {opts.get('_music_brief','')}"
        prof = picker.direction(clean_brief, motion=0.35, reference_bpm=None, trends=[])
        ok = (
            cat != forbidden_cat
            and bool(plat_order)
            and plat_order[0] == exp_first
            and float(prof["energy"]) <= max_energy
        )
        if label == "default_open_subject":
            ok = ok and plat_order == ("tiktok", "youtube", "instagram")
        if ok:
            passed += 1
        results.append({
            "case": label,
            "ok": ok,
            "category": cat,
            "category_source": cat_src,
            "platform_order": list(plat_order),
            "expected_first": exp_first,
            "music_energy": round(float(prof["energy"]), 3),
            "music_genres": prof["genres"],
        })
    return {"total": len(CASES), "passed": passed, "failed": len(CASES) - passed, "results": results}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run 23-category EditorAI subject & music audit.")
    ap.add_argument("--require-fix", action="store_true", help="Exit nonzero if any audit case fails.")
    ap.add_argument("--json", action="store_true", help="Print JSON report.")
    args = ap.parse_args(argv)
    rep = run_probe()
    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print(f"Subject Probe: {rep['passed']}/{rep['total']} passed")
        for r in rep["results"]:
            if not r["ok"]:
                print("  FAIL:", r)
    if args.require_fix and rep["failed"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
