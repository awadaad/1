"""Thorough unit tests for studio/edit_styles.py and blueprint upgrades to momentum & director."""
import math
import unittest
from unittest import mock

from studio import director, edit_styles, momentum
from studio.speech import Cancelled


class ArchetypeRegistryTests(unittest.TestCase):
    def test_all_seven_archetypes_complete_and_isolated(self):
        expected = {
            "velocity_flow",
            "dark_aura",
            "hard_phonk",
            "cinematic_emotional",
            "sports_hype",
            "automotive_ramp",
            "kinetic_minimal",
        }
        self.assertEqual(set(edit_styles.list_blueprints()), expected)
        required_keys = {
            "id",
            "display_name",
            "legacy_preset",
            "legacy_palette",
            "audio_style",
            "target_bpm_range",
            "energy_profile",
            "beat_structure",
            "shot_duration_curve",
            "transition_palette",
            "camera_grammar",
            "speed_ramp_profile",
            "color_grade",
            "glow_flash_rules",
            "typography",
            "loop_behavior",
            "director_taste",
        }
        for name in expected:
            bp = edit_styles.get_blueprint(name)
            self.assertTrue(required_keys.issubset(bp.keys()), name)
            self.assertEqual(bp["id"], name)
            self.assertEqual(set(bp["shot_duration_curve"]), set(edit_styles.ARC_PHASES))
            self.assertEqual(set(bp["camera_grammar"]), set(edit_styles.ARC_PHASES))
            self.assertEqual(set(bp["speed_ramp_profile"]), set(edit_styles.ARC_PHASES))
            for phase, (lo, tg, hi) in bp["shot_duration_curve"].items():
                self.assertLess(0.0, lo)
                self.assertLessEqual(lo, tg)
                self.assertLessEqual(tg, hi)
            # Safe margins for TikTok/Reels overlays
            self.assertGreaterEqual(bp["typography"]["safe_bottom_pct"], 0.20)
            self.assertGreaterEqual(bp["typography"]["safe_right_pct"], 0.14)

        # Deep-copy isolation check
        a = edit_styles.get_blueprint("velocity_flow")
        a["color_grade"]["contrast"] = 999.0
        b = edit_styles.get_blueprint("velocity_flow")
        self.assertNotEqual(b["color_grade"]["contrast"], 999.0)

    def test_short_aliases_resolve_cleanly(self):
        cases = {
            "velocity": "velocity_flow",
            "aura": "dark_aura",
            "phonk": "hard_phonk",
            "cinematic": "cinematic_emotional",
            "sports": "sports_hype",
            "car": "automotive_ramp",
            "minimal": "kinetic_minimal",
            "football": "sports_hype",
            "luxury": "kinetic_minimal",
        }
        for alias, target in cases.items():
            self.assertEqual(edit_styles.resolve_archetype_name(alias), target)
        self.assertIsNone(edit_styles.resolve_archetype_name("nonexistent_xyz"))


class SelectBlueprintFusionTests(unittest.TestCase):
    def test_same_person_adapts_to_contrasting_songs(self):
        # Same footballer with three contrasting songs -> three distinct, musically accurate styles
        slow_piano = edit_styles.select_blueprint(
            subject="Lionel Messi",
            category="football",
            brief="",
            music_energy=0.22,
            bpm=78.0,
            song_vibe={
                "bpm": 78.0,
                "energy": 0.22,
                "drop_sharpness": 0.18,
                "has_quiet_intro": True,
                "mood": "emotional",
                "genre_hints": ["piano", "slowed"],
            },
            song_title="Interstellar Piano (Slowed + Reverb)",
        )
        self.assertEqual(slow_piano["id"], "cinematic_emotional")
        self.assertFalse(slow_piano["glow_flash_rules"]["allow_flash"])

        phonk_track = edit_styles.select_blueprint(
            subject="Lionel Messi",
            category="football",
            brief="",
            music_energy=0.92,
            bpm=152.0,
            song_vibe={
                "bpm": 152.0,
                "energy": 0.92,
                "drop_sharpness": 0.90,
                "has_quiet_intro": False,
                "mood": "aggressive",
                "genre_hints": ["phonk", "drill"],
            },
            song_title="Murder In My Mind (Phonk)",
        )
        self.assertEqual(phonk_track["id"], "hard_phonk")

        dark_synth = edit_styles.select_blueprint(
            subject="Lionel Messi",
            category="football",
            brief="",
            music_energy=0.48,
            bpm=108.0,
            song_vibe={
                "bpm": 108.0,
                "energy": 0.48,
                "drop_sharpness": 0.65,
                "has_quiet_intro": True,
                "mood": "dark",
                "genre_hints": ["dark synth", "reese"],
            },
            song_title="Midnight Shadow (Dark Synth)",
        )
        self.assertEqual(dark_synth["id"], "dark_aura")

        hype_sports = edit_styles.select_blueprint(
            subject="Lionel Messi",
            category="football",
            brief="",
            music_energy=0.84,
            bpm=142.0,
            song_vibe={
                "bpm": 142.0,
                "energy": 0.84,
                "drop_sharpness": 0.85,
                "has_quiet_intro": True,
                "mood": "hype",
                "genre_hints": ["trap", "stadium"],
            },
            song_title="Champions Anthem",
        )
        self.assertEqual(hype_sports["id"], "sports_hype")

    def test_explicit_preset_and_exclusions_enforced(self):
        bp = edit_styles.select_blueprint(
            subject="Porsche GT3 RS",
            category="car",
            brief="no flashes no glow",
            music_energy=0.85,
            bpm=140.0,
            explicit_preset="phonk",
        )
        self.assertEqual(bp["id"], "hard_phonk")
        self.assertFalse(bp["glow_flash_rules"]["allow_flash"])
        self.assertEqual(bp["glow_flash_rules"]["max_flashes_per_edit"], 0)
        self.assertFalse(bp["glow_flash_rules"]["allow_glow"])
        self.assertEqual(bp["color_grade"]["halation"], 0.0)
        self.assertNotIn("flash", bp["transition_palette"]["drop"])
        self.assertTrue(all("flash" not in e for e in bp["director_taste"]["allowed_effects"]))

        # Excluding explicit preset falls back to next best non-excluded style
        excluded_bp = edit_styles.select_blueprint(
            subject="Kobe Bryant",
            category="basketball",
            brief="no aura without sports",
            music_energy=0.75,
            bpm=134.0,
            explicit_preset="sports",
            exclusions=("sports_hype", "aura"),
        )
        self.assertNotIn(excluded_bp["id"], ("sports_hype", "dark_aura"))

    def test_edit_dna_and_explain_style_decision(self):
        dna = {
            "median_shot_s": 0.36,
            "pace_tier": "fast",
            "hashtags": ["#velocityedit", "#tiktokedit"],
        }
        bp = edit_styles.select_blueprint(
            subject="Cristiano Ronaldo",
            category="football",
            brief="",
            music_energy=0.86,
            bpm=148.0,
            song_vibe={"bpm": 148.0, "energy": 0.86, "drop_sharpness": 0.88, "mood": "hype"},
            edit_dna=dna,
        )
        summary = edit_styles.explain_style_decision(bp)
        self.assertTrue(summary.startswith(bp["id"] + " ("))
        self.assertIn("football", summary)
        self.assertIn("148 BPM", summary)
        self.assertIn("velocity", summary.lower())

    def test_car_and_minimal_category_routing(self):
        car_bp = edit_styles.select_blueprint("BMW M4", "car", "", music_energy=0.72, bpm=128.0)
        self.assertEqual(car_bp["id"], "automotive_ramp")
        min_bp = edit_styles.select_blueprint("Editorial Watch", "luxury", "clean minimal", music_energy=0.45, bpm=112.0)
        self.assertEqual(min_bp["id"], "kinetic_minimal")
        self.assertFalse(min_bp["glow_flash_rules"]["allow_flash"])
        self.assertFalse(min_bp["glow_flash_rules"]["allow_glow"])


class PlanArcBeatsTests(unittest.TestCase):
    def test_full_viral_arc_phases_and_loop_out(self):
        cuts = [0.0, 1.1, 2.0, 3.0, 4.0, 4.3, 4.6, 4.9, 5.2, 6.4, 7.0, 7.6, 8.8]
        strengths = [0.6, 0.5, 0.65, 0.7, 1.0, 0.8, 0.75, 0.82, 0.7, 0.4, 0.95, 0.6]
        bp = edit_styles.select_blueprint("Subject", "other", "velocity edit", music_energy=0.82, bpm=136.0)
        plan = edit_styles.plan_arc_beats(cuts, strengths, duration=8.8, drop_t=4.0, blueprint=bp)
        self.assertEqual(len(plan), len(cuts) - 1)
        phases = [slot["phase"] for slot in plan]
        self.assertEqual(phases[0], "hook")
        self.assertEqual(phases[-1], "outro_loop")
        self.assertEqual(phases[4], "drop")
        self.assertEqual(phases[3], "riser")
        self.assertIn("cascade", phases)
        self.assertIn("breathe", phases)
        self.assertIn("climax", phases)
        # Seamless loop-out matching hook
        loop_target = plan[-1]["loop_target"]
        self.assertIsNotNone(loop_target)
        self.assertEqual(loop_target["match_slot"], 0)
        self.assertIn("loop_match_hook", plan[-1]["fx_tags"])
        # Drop impact highest
        self.assertGreaterEqual(plan[4]["impact_strength"], 0.85)
        # Required choreography keys present on every slot
        for slot in plan:
            for key in (
                "phase", "speed_curve", "zoom_move", "transition_in",
                "transition_dir", "impact_strength", "fx_tags", "hold_contrast",
            ):
                self.assertIn(key, slot)

    def test_dynamic_adaptation_quiet_intro_vs_sharp_drop(self):
        cuts = [0.0, 1.0, 2.0, 3.0, 4.0, 4.5, 5.0, 6.2, 7.0, 8.0]
        strengths = [0.5, 0.5, 0.6, 0.7, 1.0, 0.75, 0.7, 0.4, 0.9]
        bp = edit_styles.get_blueprint("velocity_flow")
        quiet_plan = edit_styles.plan_arc_beats(
            cuts, strengths, 8.0, 4.0, bp,
            song_vibe={"energy": 0.28, "drop_sharpness": 0.25, "has_quiet_intro": True, "mood": "emotional", "vocal_ratio": 0.7},
        )
        hard_plan = edit_styles.plan_arc_beats(
            cuts, strengths, 8.0, 4.0, bp,
            song_vibe={"energy": 0.90, "drop_sharpness": 0.92, "has_quiet_intro": False, "mood": "aggressive", "vocal_ratio": 0.1},
        )
        # Quiet intro / emotional vibe softens opening energy & drop impact vs aggressive sharp drop
        self.assertLess(quiet_plan[0]["target_energy"], hard_plan[0]["target_energy"])
        self.assertLess(quiet_plan[4]["impact_strength"], hard_plan[4]["impact_strength"])
        self.assertNotIn("impact_shake", quiet_plan[4]["fx_tags"])
        self.assertEqual(quiet_plan[0]["speed_curve"], "smooth_float")

    def test_kinetic_minimal_has_zero_flashes_and_straight_cuts(self):
        cuts = [i * 0.6 for i in range(13)]
        strengths = [0.6] * 12
        strengths[4] = 1.0
        bp = edit_styles.get_blueprint("kinetic_minimal")
        plan = edit_styles.plan_arc_beats(cuts, strengths, 7.2, 2.4, bp)
        self.assertTrue(all(slot["transition_in"] == "hard" for slot in plan))
        self.assertTrue(all("flash" not in t for slot in plan for t in slot["fx_tags"]))
        self.assertTrue(all("halation" not in slot["fx_tags"] for slot in plan))
        # Uniform beat cuts still trigger deliberate contrast hold flags
        self.assertTrue(any(slot["is_contrast_hold"] for slot in plan))

    def test_short_edits_and_missing_drop(self):
        bp = edit_styles.get_blueprint("dark_aura")
        for n_cuts in (2, 3, 4, 5):
            cuts = [i * 1.0 for i in range(n_cuts)]
            plan = edit_styles.plan_arc_beats(cuts, [0.6] * (n_cuts - 1), cuts[-1], None, bp)
            self.assertEqual(len(plan), n_cuts - 1)
            self.assertEqual(plan[0]["phase"], "hook")
            if n_cuts >= 3:
                self.assertEqual(plan[-1]["phase"], "outro_loop")


class RankShotForSlotTests(unittest.TestCase):
    def test_energy_and_peak_matching(self):
        peak_closeup = {
            "source": 0, "t": 3.0, "motion": 0.95, "action_peak": 1.0, "surge": 0.85,
            "face": 0.8, "detail": 0.9, "framing_quality": 0.9, "subject_visibility": 0.95, "framing": "closeup",
        }
        calm_wide = {
            "source": 1, "t": 1.0, "motion": 0.15, "action_peak": 0.0, "surge": 0.0,
            "face": 0.25, "detail": 0.85, "framing_quality": 0.9, "subject_visibility": 0.85, "framing": "wide",
        }
        drop_slot = {"phase": "drop", "target_energy": 0.96, "target_framing": "closeup", "impact_strength": 1.0, "blueprint_id": "sports_hype"}
        breathe_slot = {"phase": "breathe", "target_energy": 0.28, "target_framing": "wide", "impact_strength": 0.15, "blueprint_id": "sports_hype"}

        self.assertGreater(
            edit_styles.rank_shot_for_slot(peak_closeup, drop_slot),
            edit_styles.rank_shot_for_slot(calm_wide, drop_slot),
        )
        self.assertGreater(
            edit_styles.rank_shot_for_slot(calm_wide, breathe_slot),
            edit_styles.rank_shot_for_slot(peak_closeup, breathe_slot),
        )

    def test_visual_contrast_penalizes_jump_cut_and_rewards_scale_contrast(self):
        prev = {"source": 0, "t": 4.0, "framing": "wide", "angle": "front", "motion": 0.6, "phase": "build"}
        same_jump = {"source": 0, "t": 4.5, "framing": "wide", "angle": "front", "motion": 0.8, "action_peak": 0.8, "detail": 0.8}
        fresh_cu = {"source": 1, "t": 2.0, "framing": "closeup", "angle": "low", "motion": 0.8, "action_peak": 0.8, "detail": 0.8}
        slot = {"phase": "cascade", "target_energy": 0.88, "target_framing": "closeup", "impact_strength": 0.8}

        self.assertGreater(
            edit_styles.rank_shot_for_slot(fresh_cu, slot, used_sources=[0], prev_shot=prev),
            edit_styles.rank_shot_for_slot(same_jump, slot, used_sources=[0], prev_shot=prev),
        )

    def test_motivated_riser_to_drop_runup_and_bad_clip_rejection(self):
        prev_riser = {"source": 2, "t": 5.0, "framing": "wide", "motion": 0.7, "phase": "riser"}
        runup_drop = {"source": 2, "t": 6.0, "framing": "closeup", "motion": 0.95, "action_peak": 1.0, "detail": 0.9}
        bad_clip = {"source": 3, "t": 1.0, "motion": 0.95, "action_peak": 1.0, "bad": True}
        drop_slot = {"phase": "drop", "target_energy": 0.96, "target_framing": "closeup", "impact_strength": 1.0}

        score_good = edit_styles.rank_shot_for_slot(runup_drop, drop_slot, used_sources={2: 1}, prev_shot=prev_riser)
        score_bad = edit_styles.rank_shot_for_slot(bad_clip, drop_slot)
        self.assertGreater(score_good, 4.0)
        self.assertLess(score_bad, 0.0)
        self.assertTrue(math.isfinite(score_good))


class ProDirectorAndMomentumUpgradeTests(unittest.TestCase):
    def setUp(self):
        self.cards = [
            {"n": 1, "source": 0, "at": 1.0, "fits": ["hook", "establish"], "framing": "wide", "motion": 0.35},
            {"n": 2, "source": 1, "at": 2.5, "fits": ["build", "riser"], "framing": "medium", "motion": 0.65},
            {"n": 3, "source": 2, "at": 4.2, "fits": ["drop", "payoff", "climax"], "framing": "closeup", "motion": 0.95},
            {"n": 4, "source": 3, "at": 6.0, "fits": ["climax", "payoff"], "framing": "closeup", "motion": 0.90},
            {"n": 5, "source": 0, "at": 8.0, "fits": ["outro_loop", "resolution"], "framing": "wide", "motion": 0.30},
        ]

    def test_pro_director_prompt_schema_and_validation(self):
        bp = edit_styles.select_blueprint(
            "Max Verstappen", "car", "no flashes", music_energy=0.78, bpm=132.0, explicit_preset="automotive_ramp"
        )
        spec = edit_styles.build_pro_director_prompt({"subject": "Max Verstappen", "duration_s": 10.0, "drop_t": 3.5}, bp, self.cards)
        self.assertIn("Automotive Ramp", spec["prompt"])
        self.assertIn("NO flashes", spec["prompt"])
        self.assertEqual(spec["card_ids"], [1, 2, 3, 4, 5])
        self.assertFalse(spec["schema"]["additionalProperties"])
        self.assertTrue(all("flash" not in e for e in spec["allowed_effects"]))

        valid_reply = {
            "narrative_intent": "Open on wide roller, build via macro detail, unleash drop burst, loop on rear taillight.",
            "arc_picks": {"hook": 1, "build": 2, "drop": 3, "climax": 4, "outro_loop": 5},
            "shot_order": [1, 2, 3, 4, 5],
            "effect_motivations": [
                {"card_id": 3, "effect": "velocity_snap", "motivation": "Matches peak exhaust tunnel acceleration."},
            ],
            "pacing_note": "tunnel_speed_ramp",
        }
        got = director.direct_with_blueprint(self.cards, {"subject": "Max Verstappen"}, bp, lambda p, images=None: valid_reply, image="sheet")
        self.assertIsNotNone(got)
        self.assertEqual(got["arc_picks"]["drop"], 3)
        self.assertEqual(got["blueprint_id"], "automotive_ramp")

        # Reject hallucinated card IDs, forbidden flash effect, extra keys, and duplicate shot_order
        for bad in (
            dict(valid_reply, extra="hack"),
            dict(valid_reply, shot_order=[1, 1, 3]),
            dict(valid_reply, arc_picks=dict(valid_reply["arc_picks"], drop=99)),
            dict(valid_reply, effect_motivations=[{"card_id": 3, "effect": "subtle_flash", "motivation": "Excluded flash"}]),
            dict(valid_reply, pacing_note="invented_pacing"),
        ):
            self.assertIsNone(director.validate_pro_direction(bad, self.cards, bp))

        with self.assertRaises(Cancelled):
            director.direct_with_blueprint(self.cards, {}, bp, mock.Mock(side_effect=Cancelled))

    def test_apply_blueprint_effects_preserves_source_clock_and_exclusions(self):
        bp = edit_styles.select_blueprint("Athlete", "football", "no flashes no glow", explicit_preset="hard_phonk")
        cuts = [0.0, 1.0, 2.0, 2.5, 3.5]
        choreo = edit_styles.plan_arc_beats(cuts, [0.5, 0.7, 1.0, 0.6], 3.5, 2.0, bp)
        plan = [
            {"src": 0, "s": 1.0, "span": 1.0, "dur": 1.0, "t0": 0.0, "card_id": 1},
            {"src": 1, "s": 2.0, "span": 1.0, "dur": 1.0, "t0": 1.0, "dialogue": True},
            {"src": 2, "s": 3.0, "span": 0.5, "dur": 0.5, "t0": 2.0, "card_id": 3},
            {"src": 3, "s": 4.0, "span": 1.0, "dur": 1.0, "t0": 2.5, "card_id": 5},
        ]
        clock_before = [(p["src"], p["s"], p["span"], p["dur"], p["t0"]) for p in plan]
        direction = {
            "effect_motivations": [
                {"card_id": 3, "effect": "impact_shake", "motivation": "Drop slam"},
            ]
        }
        director.apply_blueprint_effects(plan, choreo, direction=direction, blueprint=bp)
        clock_after = [(p["src"], p["s"], p["span"], p["dur"], p["t0"]) for p in plan]
        self.assertEqual(clock_before, clock_after)
        self.assertNotIn("arc_phase", plan[1])  # dialogue shot untouched
        self.assertEqual(plan[2]["arc_phase"], "drop")
        self.assertEqual(plan[2]["directed_effect"], "impact_shake")
        self.assertNotEqual(plan[2]["transition_in"], "flash")
        self.assertTrue(all("flash" not in t and t != "halation" for t in plan[2]["fx_tags"]))

    def test_momentum_drop_cascade_and_contrast_holds(self):
        cuts = [i * 0.5 for i in range(17)]  # 0.0 .. 8.0 every 0.5s (120 BPM)
        strengths = [0.5] * 16
        strengths[4] = 1.0  # drop at 2.0s

        # 1. hard_phonk creates tight micro-beat drop cascade right after 2.0s
        phonk_bp = edit_styles.get_blueprint("hard_phonk")
        c_cuts, c_str = momentum.build_drop_cascade(
            cuts, strengths, drop_t=2.0, period=0.5, blueprint=phonk_bp, duration=8.0, fps=60,
            events=[(2.13, 0.92), (2.26, 0.88)],
        )
        self.assertGreater(len(c_cuts), len(cuts))
        self.assertEqual(len(c_str), len(c_cuts) - 1)
        # Pre-drop cuts remain untouched
        self.assertEqual([t for t in c_cuts if t <= 2.0], [0.0, 0.5, 1.0, 1.5, 2.0])
        # Post-drop cascade contains tight micro-cuts < 0.35s
        post_durs = [b - a for a, b in zip(c_cuts, c_cuts[1:]) if 2.0 <= a < 4.0]
        self.assertTrue(any(d < 0.35 for d in post_durs))

        # 2. cinematic_emotional has cascade_beats == 0 -> leaves cuts untouched
        emo_bp = edit_styles.get_blueprint("cinematic_emotional")
        e_cuts, e_str = momentum.build_drop_cascade(cuts, strengths, drop_t=2.0, period=0.5, blueprint=emo_bp, duration=8.0, fps=60)
        self.assertEqual(e_cuts, cuts)

        # 3. apply_contrast_holds creates anticipation & breathe holds while preserving drop & cascade
        vel_bp = edit_styles.get_blueprint("velocity_flow")
        v_cuts, v_str = momentum.build_drop_cascade(cuts, strengths, drop_t=2.0, period=0.5, blueprint=vel_bp, duration=8.0, fps=60)
        h_cuts, h_str, audit = momentum.apply_contrast_holds(
            v_cuts, v_str, period=0.5, drop_t=2.0, blueprint=vel_bp, phrases=[2.0, 6.0], fps=60,
        )
        self.assertEqual(len(h_str), len(h_cuts) - 1)
        self.assertIn(2.0, h_cuts)
        self.assertIn(6.0, h_cuts)
        self.assertIsNotNone(audit["anticipation_hold"])
        # Cascade cuts inside [drop_t, drop_t + cascade_beats * period] survived contrast holding
        cascade_end = 2.0 + vel_bp["beat_structure"]["cascade_beats"] * 0.5
        cascade_before = [t for t in v_cuts if 2.0 <= t <= cascade_end]
        for t in cascade_before:
            self.assertIn(t, h_cuts)

    def test_drop_cascade_prevents_micro_blips_at_148_bpm(self):
        # Exact rsq8_v4 scenario: 148 BPM (period=0.405s), drop at 6.0s
        period = 60.0 / 148.0  # 0.4054s
        auto_bp = edit_styles.get_blueprint("automotive_ramp")

        # Case A: Existing 1-beat cuts (already 0.405s apart) must NOT be split into 0.12s-0.20s micro-blips
        cuts_1beat = [round(i * period, 4) for i in range(25)]
        drop_t = cuts_1beat[14]  # ~5.676s
        strengths_1 = [0.6] * (len(cuts_1beat) - 1)
        strengths_1[14] = 1.0
        events = [(drop_t + 0.13, 0.95), (drop_t + 0.21, 0.92), (drop_t + 0.54, 0.90)]
        c1, s1 = momentum.build_drop_cascade(
            cuts_1beat, strengths_1, drop_t=drop_t, period=period,
            blueprint=auto_bp, duration=cuts_1beat[-1], fps=60, events=events,
        )
        self.assertEqual(len(s1), len(c1) - 1)
        post_durs_1 = [b - a for a, b in zip(c1, c1[1:]) if a >= drop_t - 1e-6]
        self.assertTrue(all(d >= 0.24 - 1e-6 for d in post_durs_1), post_durs_1)

        # Case B: 2-beat gaps (0.81s) after drop split cleanly into readable 0.26s-0.44s cascade cuts (capped <= 5 added)
        cuts_2beat = [round(i * 2 * period, 4) for i in range(13)]
        drop_t2 = cuts_2beat[5]  # ~4.054s
        strengths_2 = [0.6] * (len(cuts_2beat) - 1)
        strengths_2[5] = 1.0
        c2, s2 = momentum.build_drop_cascade(
            cuts_2beat, strengths_2, drop_t=drop_t2, period=period,
            blueprint=auto_bp, duration=cuts_2beat[-1], fps=60,
        )
        added_count = len(c2) - len(cuts_2beat)
        self.assertGreaterEqual(added_count, 2)
        self.assertLessEqual(added_count, 5)
        cascade_durs_2 = [b - a for a, b in zip(c2, c2[1:]) if a >= drop_t2 - 1e-6 and b <= drop_t2 + 4 * period + 0.02]
        self.assertGreaterEqual(len(cascade_durs_2), 4)
        self.assertTrue(all(0.24 - 1e-6 <= d <= 0.44 + 1e-3 for d in cascade_durs_2), cascade_durs_2)

        # Case C: Explicit 1/4-beat on slow 72 BPM track (0.25*0.833=0.208s >= 0.20s) still never < 0.20s
        slow_period = 60.0 / 72.0
        slow_cuts = [round(i * slow_period, 4) for i in range(12)]
        slow_bp = {"beat_structure": {"cascade_beats": 3, "cascade_subdivision": 0.25}}
        c3, _ = momentum.build_drop_cascade(
            slow_cuts, [0.5] * (len(slow_cuts) - 1), drop_t=slow_cuts[4], period=slow_period,
            blueprint=slow_bp, duration=slow_cuts[-1], fps=60,
        )
        slow_durs = [b - a for a, b in zip(c3, c3[1:]) if a >= slow_cuts[4] - 1e-6]
        self.assertTrue(all(d >= 0.20 - 1e-6 for d in slow_durs), slow_durs)

    def test_archetype_and_custom_cascade_curves_readable_with_intro_contrast(self):
        for name in ("automotive_ramp", "velocity_flow", "dark_aura", "hard_phonk", "sports_hype"):
            bp = edit_styles.get_blueprint(name)
            bs = bp["beat_structure"]
            self.assertGreaterEqual(bs["cascade_beats"], 3, name)
            self.assertLessEqual(bs["cascade_beats"], 5, name)
            self.assertGreaterEqual(bs["cascade_subdivision"], 0.5, name)
            for phase, (lo, tg, hi) in bp["shot_duration_curve"].items():
                self.assertGreaterEqual(lo, 0.24, f"{name}.{phase}")
            intro_vs_drop = bp["shot_duration_curve"]["hook"][1] / bp["shot_duration_curve"]["drop"][1]
            self.assertGreaterEqual(intro_vs_drop, 1.5, name)

            # Fast 148 BPM dynamic scaling also preserves >= 0.24s floor and <= 5 cascade_beats
            fast_bp = edit_styles.select_blueprint("Audi RSQ8", "car", "", music_energy=0.88, bpm=148.0, explicit_preset=name)
            self.assertLessEqual(fast_bp["beat_structure"]["cascade_beats"], 5)
            for phase, (lo, tg, hi) in fast_bp["shot_duration_curve"].items():
                self.assertGreaterEqual(lo, 0.24, f"fast.{name}.{phase}")

        custom = edit_styles.synthesize_custom_style(
            "Audi RSQ8 Black", "car", "dark automotive ramp",
            song_vibe={"bpm": 148.0, "energy": 0.90, "drop_sharpness": 0.92, "mood": "aggressive"},
        )
        for phase, (lo, tg, hi) in custom["shot_duration_curve"].items():
            self.assertGreaterEqual(lo, 0.24, f"custom.{phase}")
        self.assertGreaterEqual(
            custom["shot_duration_curve"]["hook"][1] / custom["shot_duration_curve"]["drop"][1],
            1.5,
        )
        # Modern car/dark/velocity edits must NOT use muddy cross-dissolves by default
        self.assertEqual(custom["transition_weights"]["dissolve"], 0.0)
        self.assertNotIn("dissolve", custom["transition_palette"].values())
        self.assertNotIn("dissolve", custom["transition_palette"]["build"])
        self.assertNotIn("dissolve", custom["transition_palette"]["cascade"])
        da = edit_styles.get_blueprint("dark_aura")
        self.assertNotIn("dissolve", da["transition_palette"]["build"])
        self.assertNotEqual(da["transition_palette"]["breathe"], "dissolve")
        self.assertNotEqual(da["transition_palette"]["outro_loop"], "dissolve")

    def test_parse_style_cues_and_moment_bias_extensions(self):
        subj, opts = momentum.parse_style_cues("Porsche GT3 car edit no flashes")
        self.assertEqual(opts.get("blueprint_hint"), "automotive_ramp")
        self.assertTrue(opts.get("no_flash"))

        feat = {"mot": 0.9, "detail": 0.85, "face": 0.4, "peak": 1.0, "surge": 0.8, "rise": 0.3, "fall": 0.2}
        self.assertGreater(momentum.moment_bias(feat, "sports_hype", "payoff"), 0.5)
        self.assertGreater(momentum.moment_bias(feat, "hard_phonk", "payoff"), 0.5)
        self.assertGreater(momentum.moment_bias(feat, "automotive_ramp", "payoff"), 0.4)


class AIDirectorOrchestratorTests(unittest.TestCase):
    def test_stage1_reference_dna_weights_top_performers_and_enforces_restraint(self):
        refs = [
            # Viral 4M-view dark aura edit with restrained clean cuts
            {
                "platform": "tiktok", "views": 4_200_000, "likes": 520_000, "engagement_rate": 0.124,
                "inferred_style": "dark_aura", "shot_intro": 1.6, "shot_main": 0.72, "shot_drop": 0.55,
                "clean_cut_ratio": 0.78, "has_text": True,
            },
            # Low-view over-effected phonk edit should NOT dominate over viral top performer
            {
                "platform": "youtube", "views": 1_200, "likes": 25, "engagement_rate": 0.02,
                "inferred_style": "hard_phonk", "shot_intro": 0.35, "shot_main": 0.22, "shot_drop": 0.18,
                "clean_cut_ratio": 0.20,
            },
        ]
        orch = director.AIDirectorOrchestrator()
        dna = orch.synthesize_reference_blueprint(references=refs)
        self.assertEqual(dna["dominant_style"], "dark_aura")
        self.assertGreater(dna["intro_vs_drop_contrast"], 1.4)
        self.assertGreaterEqual(dna["restraint_profile"]["clean_cut_ratio"], 0.65)
        self.assertIn("tiktok", dna["platforms"])
        self.assertEqual(dna["color_mood"], "dark_aura")

    def test_stage2_master_plan_offline_fallback_and_ai_validation(self):
        refs = [
            {"platform": "tiktok", "views": 2_500_000, "likes": 300_000, "inferred_style": "sports_hype", "clean_cut_ratio": 0.72},
        ]
        # Offline deterministic fallback
        offline = director.AIDirectorOrchestrator(ask=None)
        ref_dna = offline.synthesize_reference_blueprint(references=refs)
        plan_emo = offline.direct_master_plan(
            subject="Lionel Messi",
            category="football",
            song_vibe={"bpm": 76.0, "energy": 0.22, "drop_sharpness": 0.20, "has_quiet_intro": True, "mood": "emotional", "genre_hints": ["piano"]},
            top_reference_dna=ref_dna,
            footage_summary={"clips": 6, "has_dialogue": True},
            song_title="Emotional Piano Slowed",
        )
        self.assertEqual(plan_emo["source"], "deterministic")
        self.assertEqual(plan_emo["style_id"], "cinematic_emotional")
        self.assertEqual(plan_emo["restraint_budget"]["max_flashes"], 0)
        self.assertGreaterEqual(plan_emo["restraint_budget"]["clean_cut_ratio"], 0.75)
        self.assertTrue(plan_emo["audio_direction"]["duck_for_vocals"])

        # Online AI Director validated plan (and rejection of over-effected / forbidden flash plan)
        good_ai = {
            "narrative_arc": "Stadium tunnel calm builds into decisive strike on drop, ending on composed hero pose.",
            "style_id": "sports_hype",
            "pacing_strategy": "pre_contact_freeze_slam",
            "restraint_budget": {
                "clean_cut_ratio": 0.72,
                "max_flashes": 0,
                "max_shakes": 2,
                "max_fx_per_shot": 2,
                "allow_halation": True,
                "hold_phases": ["hook", "breathe"],
                "slam_phases": ["drop", "climax"],
            },
            "phase_criteria": {
                "hook": "Wide stadium tunnel entrance",
                "build": "Footwork and dribble tension",
                "riser": "Pre-strike backswing hold",
                "drop": "Ball strike goal impact slam",
                "climax": "Crowd roar closeup celebration",
                "outro_loop": "Calm jersey pose echoing tunnel",
            },
            "color_direction": "dark_teal_orange",
            "audio_direction": {"riser_into_drop": True, "impact_on_drop": True, "duck_for_vocals": False, "sfx_restraint": "balanced"},
        }
        online = director.AIDirectorOrchestrator(ask=lambda prompt: good_ai)
        plan_ai = online.direct_master_plan(
            subject="Mbappe", category="football",
            song_vibe={"bpm": 144.0, "energy": 0.85, "drop_sharpness": 0.88, "mood": "hype"},
            top_reference_dna=ref_dna, footage_summary={"clips": 8}, brief="no flashes",
        )
        self.assertEqual(plan_ai["source"], "ai_director")
        self.assertEqual(plan_ai["restraint_budget"]["clean_cut_ratio"], 0.72)
        self.assertEqual(plan_ai["restraint_budget"]["max_flashes"], 0)

        # Reject invalid AI reply requesting flashes when excluded or low clean_cut_ratio (<0.55)
        bad_ai = dict(good_ai, restraint_budget=dict(good_ai["restraint_budget"], clean_cut_ratio=0.10, max_flashes=2))
        fallback = director.AIDirectorOrchestrator(ask=lambda prompt: bad_ai).direct_master_plan(
            subject="Mbappe", category="football",
            song_vibe={"bpm": 144.0, "energy": 0.85, "mood": "hype"},
            top_reference_dna=ref_dna, footage_summary={"clips": 8}, brief="no flashes",
        )
        self.assertEqual(fallback["source"], "deterministic")
        self.assertGreaterEqual(fallback["restraint_budget"]["clean_cut_ratio"], 0.55)
        self.assertEqual(fallback["restraint_budget"]["max_flashes"], 0)

    def test_stage3_and_stage4_restraint_enforcement_and_self_critique(self):
        orch = director.AIDirectorOrchestrator()
        ref_dna = orch.synthesize_reference_blueprint(references=[
            {"platform": "tiktok", "views": 3_000_000, "likes": 350_000, "inferred_style": "velocity_flow", "clean_cut_ratio": 0.70, "shot_intro": 1.2, "shot_drop": 0.4},
        ])
        master = orch.direct_master_plan(
            subject="Athlete", category="football",
            song_vibe={"bpm": 136.0, "energy": 0.82, "drop_sharpness": 0.85, "mood": "hype"},
            top_reference_dna=ref_dna, footage_summary={"clips": 6}, brief="",
        )
        cuts = [0.0, 1.1, 2.0, 3.0, 4.0, 4.35, 4.7, 5.05, 6.2, 6.9, 7.8]
        strengths = [0.55, 0.50, 0.65, 0.72, 1.0, 0.78, 0.60, 0.82, 0.40, 0.92]
        choreo = edit_styles.plan_arc_beats(cuts, strengths, 7.8, 4.0, master["blueprint"])

        candidates = [
            {"source": i % 5, "t": 1.0 + i * 0.7, "motion": 0.25 + 0.08 * (i % 8), "action_peak": 1.0 if i in (4, 8) else 0.2,
             "framing": ("wide", "medium", "closeup")[i % 3], "detail": 0.85, "face": 0.6, "framing_quality": 0.88,
             "description": "stadium goal impact" if i == 4 else "dribble setup"}
            for i in range(14)
        ]
        seq = orch.direct_shot_sequence(candidates, choreo, master)
        self.assertEqual(len(seq["assignments"]), len(choreo))
        self.assertGreaterEqual(seq["distinct_sources"], 3)
        self.assertGreater(seq["narrative_coherence"], 0.6)

        # Build shot plan from sequence and enforce Stage 4a FX restraint budget
        shot_plan = [
            {"src": a["source"], "s": a["t"], "span": choreo[i]["dur"], "dur": choreo[i]["dur"], "t0": choreo[i]["t0"]}
            for i, a in enumerate(seq["assignments"])
        ]
        clock_before = [(p["src"], p["s"], p["span"], p["dur"], p["t0"]) for p in shot_plan]
        res = orch.direct_fx_motivation(shot_plan, choreo, master)
        self.assertEqual(clock_before, [(p["src"], p["s"], p["span"], p["dur"], p["t0"]) for p in shot_plan])
        fx_rep = res["fx_report"]
        self.assertGreaterEqual(fx_rep["clean_cut_ratio"], master["restraint_budget"]["clean_cut_ratio"] - 0.12)
        self.assertLessEqual(fx_rep["flashes_used"], master["restraint_budget"]["max_flashes"])
        self.assertLessEqual(fx_rep["shakes_used"], master["restraint_budget"]["max_shakes"])
        self.assertTrue(all(len(p.get("fx_tags") or ()) <= master["restraint_budget"]["max_fx_per_shot"] for p in shot_plan))

        # Stage 4b: Restrained cut must decisively beat an over-effected, flat, spammy cut
        good_crit = orch.critique_against_reference_dna(shot_plan, ref_dna, master)
        busy_plan = [
            {
                "src": 0, "s": 0.5, "span": 0.5, "dur": 0.5, "t0": i * 0.5,
                "arc_phase": "cascade", "transition_in": "flash", "flash": True, "rgb": True,
                "zoom_move": "shake",
                "fx_tags": ["drop_flash", "impact_shake", "chromatic_split", "radial_blur", "halation"],
            }
            for i in range(10)
        ]
        bad_crit = orch.critique_against_reference_dna(busy_plan, ref_dna, master)
        self.assertTrue(good_crit["passed"], good_crit)
        self.assertFalse(bad_crit["passed"], bad_crit)
        self.assertGreater(good_crit["overall_score"], bad_crit["overall_score"] + 25.0)
        self.assertGreater(bad_crit["over_effecting_penalty"], 20.0)

    def test_critique_deduplicates_legacy_flags_against_fx_tags(self):
        # Regression: drop_flash + flash=True and chromatic_split + rgb=True on the same shot must count as 2 FX, not 4.
        orch = director.AIDirectorOrchestrator()
        master = orch.direct_master_plan(
            subject="Athlete", category="football",
            song_vibe={"bpm": 140.0, "energy": 0.85, "drop_sharpness": 0.85, "mood": "hype"},
            top_reference_dna=None, footage_summary={"clips": 4},
        )
        plan = [
            {"src": 0, "dur": 1.2, "t0": 0.0, "arc_phase": "hook", "transition_in": "hard", "fx_tags": []},
            {"src": 1, "dur": 0.9, "t0": 1.2, "arc_phase": "riser", "transition_in": "hard", "fx_tags": ["anticipation_hold"]},
            {
                "src": 2, "dur": 0.45, "t0": 2.1, "arc_phase": "drop", "transition_in": "zoom_in",
                "flash": True, "rgb": True, "fx_tags": ["drop_flash", "chromatic_split"],
            },
            {"src": 3, "dur": 1.1, "t0": 2.55, "arc_phase": "outro_loop", "transition_in": "hard", "fx_tags": ["loop_match_hook"]},
        ]
        crit = orch.critique_against_reference_dna(plan, master["reference_dna"], master)
        self.assertEqual(crit["metrics"]["max_fx_per_shot"], 2)
        self.assertEqual(crit["over_effecting_penalty"], 0.0)
        self.assertTrue(crit["passed"], crit)


class OpenEndedCustomStyleSynthesisTests(unittest.TestCase):
    def test_arbitrary_custom_styles_never_clamped_to_seven_buckets(self):
        opium = edit_styles.synthesize_custom_style(
            "Playboi Carti", "rap", "opium glitch edit",
            song_vibe={"bpm": 144.0, "energy": 0.85, "drop_sharpness": 0.85, "mood": "dark"},
        )
        twixtor = edit_styles.synthesize_custom_style(
            "Gojo Satoru", "anime", "twixtor anime velocity edit",
            song_vibe={"bpm": 138.0, "energy": 0.82, "drop_sharpness": 0.80, "mood": "energetic"},
        )
        y2k = edit_styles.synthesize_custom_style(
            "Skater", "other", "y2k digicam montage",
            song_vibe={"bpm": 112.0, "energy": 0.55, "drop_sharpness": 0.50, "mood": "smooth"},
        )

        # Open-ended labels are NOT collapsed into the 7 legacy archetype names
        self.assertNotIn(opium["style_label"], edit_styles.ARCHETYPE_NAMES)
        self.assertIn("opium", opium["style_label"])
        self.assertNotIn(twixtor["style_label"], edit_styles.ARCHETYPE_NAMES)
        self.assertIn("twixtor", twixtor["style_label"])
        self.assertNotIn(y2k["style_label"], edit_styles.ARCHETYPE_NAMES)
        self.assertIn("y2k", y2k["style_label"])

        # Continuous genomes genuinely differ across custom styles
        self.assertGreater(opium["color_params"]["contrast"], y2k["color_params"]["contrast"])
        self.assertGreater(y2k["color_params"]["grain"], twixtor["color_params"]["grain"])
        self.assertTrue(twixtor["speed_ramp_params"]["prefer_twixtor_smooth"])
        self.assertGreater(twixtor["speed_ramp_params"]["ramp_intensity"], y2k["speed_ramp_params"]["ramp_intensity"])

        # Downstream arc choreography, shot ranking, and explanation all work seamlessly
        cuts = [0.0, 1.0, 2.0, 2.8, 3.3, 3.8, 4.3, 5.5, 6.5]
        for genome in (opium, twixtor, y2k):
            self.assertIn("color_params", genome)
            self.assertIn("transition_weights", genome)
            self.assertIn("speed_ramp_params", genome)
            self.assertGreaterEqual(genome["restraint_budget"]["clean_cut_ratio"], 0.55)
            arc = edit_styles.plan_arc_beats(cuts, [0.6] * (len(cuts) - 1), 6.5, 2.8, genome)
            self.assertEqual(len(arc), len(cuts) - 1)
            self.assertEqual(arc[0]["phase"], "hook")
            self.assertEqual(arc[-1]["phase"], "outro_loop")
            summary = edit_styles.explain_style_decision(genome)
            self.assertIn(genome["style_label"], summary)

    def test_measured_sqlite_reference_profiles_drive_continuous_genome(self):
        # Measured SQLite reference_profiles (studio/references.py format)
        ref_profiles = [
            {
                "title": "Gritty 35mm Monochrome Street Edit",
                "tags": ["street35mm", "monochrome"],
                "views": 1_800_000,
                "likes": 210_000,
                "profile": {
                    "shot_main": 1.35, "shot_intro": 2.2, "observed_hold_max": 3.0,
                    "lum": 62.0, "sat": 22.0, "bw": 0.92, "hue": 20.0, "clean_cut_ratio": 0.88,
                    "ai": {"zoom": 0.25, "speedramps": 0.20, "glow": 0.10, "color": "stark 35mm monochrome"},
                },
            },
            {
                "title": "High-Contrast Film Portrait",
                "tags": ["street35mm", "film"],
                "views": 900_000,
                "likes": 110_000,
                "profile": {
                    "shot_main": 1.25, "shot_intro": 2.0, "observed_hold_max": 2.6,
                    "lum": 70.0, "sat": 30.0, "bw": 0.80, "hue": 25.0, "clean_cut_ratio": 0.84,
                },
            },
        ]
        genome = edit_styles.synthesize_custom_style(
            "Subject", "other", "",
            song_vibe={"bpm": 110.0, "energy": 0.50, "mood": "dark"},
            reference_profiles=ref_profiles,
        )
        self.assertEqual(genome["synthesis_mode"], "reference_learned")
        self.assertIn("street35mm", genome["style_label"])
        self.assertGreater(genome["color_params"]["bw_prob"], 0.65)
        self.assertLess(genome["color_params"]["saturation"], 0.45)
        self.assertGreaterEqual(genome["restraint_budget"]["clean_cut_ratio"], 0.78)
        self.assertGreater(genome["shot_duration_curve"]["hook"][1], 1.7)

    def test_orchestrator_master_plan_accepts_open_ended_ai_style_label(self):
        schema = director.master_plan_schema()
        self.assertNotIn("enum", schema["properties"]["style_id"])
        self.assertEqual(schema["properties"]["style_id"]["type"], "string")

        ai_reply = {
            "narrative_arc": "Digicam street opener builds into glitch speed-ramp drop, resolving on calm frame.",
            "style_id": "opium_glitch_flow",
            "pacing_strategy": "build_to_drop_cascade",
            "restraint_budget": {
                "clean_cut_ratio": 0.70, "max_flashes": 1, "max_shakes": 2,
                "max_fx_per_shot": 2, "allow_halation": True,
                "hold_phases": ["hook", "breathe"], "slam_phases": ["drop", "climax"],
            },
            "phase_criteria": {
                "hook": "Moody wide night flash silhouette",
                "build": "Raw camcorder handheld movement",
                "riser": "Locked gaze hold before bass",
                "drop": "Sharp kinetic burst on exact beat",
                "climax": "Close-up intense expression",
                "outro_loop": "Calm dark fade matching hook",
            },
            "color_direction": "crimson_noir",
            "audio_direction": {"riser_into_drop": True, "impact_on_drop": True, "duck_for_vocals": False, "sfx_restraint": "balanced"},
        }
        orch = director.AIDirectorOrchestrator(ask=lambda prompt: ai_reply)
        master = orch.direct_master_plan(
            subject="Artist", category="rap",
            song_vibe={"bpm": 145.0, "energy": 0.85, "mood": "dark"},
            top_reference_dna=[{"platform": "tiktok", "views": 2_000_000, "likes": 250_000, "tags": ["opium"], "shot_main": 0.48}],
            footage_summary={"clips": 6}, brief="opium glitch edit",
        )
        self.assertEqual(master["source"], "ai_director")
        self.assertEqual(master["style_id"], "opium_glitch_flow")
        self.assertEqual(master["style_label"], "opium_glitch_flow")
        self.assertEqual(master["synthesis_mode"], "hybrid_reference_ai")
        self.assertEqual(master["blueprint"]["style_label"], "opium_glitch_flow")


if __name__ == "__main__":
    unittest.main()
