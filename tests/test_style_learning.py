"""Causal style routing checks. These are engineering tests, not viewer scores."""
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import editor_ai as editor
from studio import acquisition, campaign, competition, director, treatments, style_learning as learning, telegram_ux


def post(site, creator, title, ident, views=100):
    return dict(site=site,channel=creator,title=title,id=str(ident),views=views)


def plan(rows, *, category="football", subject="Ava Star", labels=None, lock=None, blocked=()):
    agent=director.AIDirectorOrchestrator()
    dna=agent.synthesize_reference_blueprint([],dict(labels=labels or {}))
    chosen=agent.direct_master_plan(subject=subject,category=category,song_vibe={},top_reference_dna=dna,
             footage_summary=dict(avg_motion=3),brief="",song_title="Test",explicit_preset=lock,
             exclusions=blocked,reference_profiles=rows)
    return chosen,dna


def profile(shot,shape=None,*,kind="brief match",group=None):
    return dict(mode="local-authorized",relevance=kind,source_group=group,
                techniques=dict(shot=shot,cut_arc=shape or [2,3,7,2],motion_arc=shape or [1,2,4,1]))


class Learning(unittest.TestCase):
    def test_domain_coverage_and_no_music_contamination(self):
        names={"combat":"boxing","gaming":"gameplay","animation":"anime","film":"actress",
               "travel":"hotel","food":"restaurant","beauty":"makeup","architecture":"real estate",
               "nature":"wildlife","sports":"tennis","documentary":"podcast"}
        self.assertEqual(set(names),set(learning.DOMAINS))
        self.assertEqual(set(acquisition.PURPOSES),set(campaign.CATEGORIES))
        self.assertEqual(set(learning.CUES),set(treatments.STYLES))
        for key,name in names.items():
            self.assertEqual(editor.subject_category(dict(name=name,song="BMW")),key)
        for key in acquisition.PURPOSES:
            with self.subTest(key=key):
                pick,_=plan([],category=key,subject="New Subject")
                self.assertIn(key,pick["blueprint"]["categories"])
                self.assertGreaterEqual(pick["considered"],2)
                self.assertGreater(len(acquisition.query_plan("Example",key)),1)
                learned,dna=plan([profile(.56),profile(.6)],category=key)
                self.assertEqual(dna["measurements"],2)
                self.assertIn("beat_spacing",learned["blueprint"])
                self.assertTrue(all(.15<=x<=1 for x in learned["blueprint"]["arc"]))

    def test_independent_labels_can_nominate_a_treatment_but_cannot_supply_a_timeline(self):
        data=[post("yt","anna","Ava Star football #velocityedit",1),
              post("tiktok","bruno","Ava Star football velocity edit",2),
              post("instagram","carol","Ava Star football #cinematicedit",3,10**11)]
        labels=learning.caption_lessons(data,"Ava Star",editor.CATEGORY_RE)
        self.assertEqual(labels["category"],"football")
        self.assertEqual(labels["hint_counts"],{"velocity_flow":2})
        decision,dna=plan([],labels=labels)
        self.assertEqual(decision["blueprint"]["id"],"velocity_flow")
        self.assertNotIn("measured_shot_s",dna)
        self.assertNotIn("beat_spacing",decision["blueprint"])
        self.assertNotIn("measurements",dna)

    def test_repost_spam_unrelated_terms_and_unsupported_stills_do_not_vote(self):
        rows=[post("tiktok","one","Ava Star velocity edit",i) for i in range(10)]
        rows+= [post("yt","two","Ava Star without velocity edit",4),
                post("instagram","three","Boris velocity edit",5),
                post("yt","four","Ava Star velocity edit tutorial",6),
                post("yt","","Ava Star velocity edit",7)]
        self.assertFalse(learning.caption_lessons(rows,"Ava Star")["hints"])
        self.assertFalse(learning.measured_lessons([profile(.5,kind="cross-style inspiration"),
                                                  profile(.8,kind="scene-unestablished lexical advisory")]))
        self.assertFalse(learning.measured_lessons([dict(techniques=dict(shot=.4,pace_shots=2,
                              pace_coverage=.65,cut_arc=[1,1,1,2],motion_arc=[1,2,float("nan"),4]))]))
        self.assertFalse(learning.measured_lessons([dict(shot=float("nan"))]))

    def test_song_tags_do_not_create_a_visual_category_or_editing_technique(self):
        rows=[post("yt","anna","Ava Star edit song: Coffee velocity",1),
              post("instagram","bruno","Ava Star montage track=Coffee velocity",2)]
        labels=learning.caption_lessons(rows,"Ava Star",editor.CATEGORY_RE)
        self.assertEqual(labels["creators"],2)
        self.assertIsNone(labels["category"])
        self.assertFalse(labels["hints"])
        def ranking(brief):
            return treatments.rank_treatments("other","Ava Star",brief,{},{},set(),{})
        self.assertEqual(ranking("portrait"),ranking("portrait track: BMW phonk velocity"))

    def test_explicit_and_exclusions_survive_contrary_trends(self):
        labels={"hints":{"velocity_flow":1.},"hint_counts":{"velocity_flow":3}}
        chosen,_=plan([profile(.5)],labels=labels,lock="cinematic_emotional")
        self.assertEqual(chosen["blueprint"]["id"],"cinematic_emotional")
        self.assertNotIn("beat_spacing",chosen["blueprint"])
        chosen,_=plan([profile(.5)],labels=labels,blocked=("velocity",))
        self.assertNotEqual(chosen["blueprint"]["id"],"velocity_flow")

    def test_dedup_consensus_outlier_and_transfer_weight(self):
        rows=[profile(.52,group="race"),profile(5.,group="race"),profile(.48),profile(5.5)]
        stats=learning.measured_lessons(rows)
        self.assertEqual(stats["measurements"],3)
        self.assertEqual(stats["measured_shot_s"],.52)
        self.assertLess(learning.measured_lessons([profile(.55,kind="category match")])["weight"],
                        learning.measured_lessons([profile(.55)])["weight"])
        self.assertEqual(learning.measured_lessons([profile(.5),profile(3.,kind="category match")])["measured_shot_s"],.5)
        self.assertLess(learning.measured_lessons([profile(.3),profile(4.)])["weight"],
                        learning.measured_lessons([profile(.5),profile(.53)])["weight"])

    def test_opposite_real_temporal_profiles_shift_emphasis_without_replicating_cuts(self):
        early=plan([profile(.7,[12,3,1,1])]*2)[0]["blueprint"]
        late=plan([profile(.7,[1,1,3,12])]*2)[0]["blueprint"]
        self.assertLess(early["beat_spacing"][0],late["beat_spacing"][0])
        self.assertGreater(early["beat_spacing"][3],late["beat_spacing"][3])
        self.assertNotEqual(early["arc"],late["arc"])

    def test_measured_cadence_changes_actual_beat_selection(self):
        def generate(target):
            style=dict(shot=.5,slow_pace=False,_measured_spacing=dict(seconds=target,weight=.87,scale=[1.]*4))
            music=dict(beats=np.arange(.5,16,.5),period=.5,strength=[1.]*32,rms=[.25]*33,start=0,drop=8)
            with patch.object(editor,"load_ref_db",return_value=type("R",(),{"ok":False})):
                cuts,_=editor.montage_cuts(16,style,music,random.Random(22))
            self.assertEqual((cuts[0],cuts[-1]),(0,16))
            self.assertTrue(all(b>a for a,b in zip(cuts,cuts[1:])))
            self.assertIn(8.,cuts)
            return cuts
        self.assertGreater(len(generate(.49)),len(generate(1.75)))

    def test_real_authorized_videos_teach_a_new_subject_and_do_not_leak_into_other_domains(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            library=root/"reference-library"
            (library/"food").mkdir(parents=True)
            for i,interval in enumerate((6,10)):
                dest=library/"food"/f"reference_{i}.mp4"
                out=cv2.VideoWriter(str(dest),cv2.VideoWriter_fourcc(*"mp4v"),10,(160,96))
                self.assertTrue(out.isOpened())
                try:
                    for tick in range(80):
                        f=np.zeros((96,160,3),np.uint8)
                        f[:,:,(tick//interval)%3]=130+i*35
                        cv2.circle(f,(tick*2,50),13,(244,244,244),-1)
                        out.write(f)
                finally:out.release()
            with (patch.object(editor,"CACHE",root),patch.object(editor,"DATA",root),
                  patch.object(editor,"_search",return_value=[]),patch.dict(editor.AI,ok=False),
                  patch.dict(os.environ,EDITOR_REFERENCE_LIBRARY=str(library))):
                first=editor.find_inspiration("Pesto edit",root,None,topic="Pesto",category="food")
                with patch.object(editor,"measure_clip",side_effect=AssertionError("cache must be reused")):
                    second=editor.find_inspiration("Mocha edit",root,None,topic="Mocha",category="food")
                    unrelated=editor.find_inspiration("New York edit",root,None,topic="New York",category="travel")
                for info in (first,second):
                    self.assertEqual(info["category_votes"],2)
                    self.assertEqual(info["watched"],0)
                    learned=info["style_learning"]
                    self.assertEqual(learned["scope"],"category")
                    self.assertAlmostEqual(learned["measured_shot_s"],.8,delta=.1)
                    self.assertEqual(plan(info["reference_profiles"],category="food")[1]["measurements"],2)
                self.assertNotIn("measurements",unrelated["style_learning"])

    def test_receipt_distinguishes_captions_and_numerical_evidence(self):
        learn={"measurements":2,"scope":"category","measured_shot_s":.75,"hint_counts":{"velocity_flow":3}}
        data=dict(creative_plan=dict(learned=learn,treatment="velocity_flow"),research=dict(
             platforms={"tiktok":{"count":5},"youtube":{"count":0,"status":"restricted"}}))
        msg=telegram_ux.explain_edit(data)
        self.assertIn("2 category",msg)
        self.assertIn("3 creators",msg)
        self.assertIn("0.75s median",msg)
        self.assertIn("TikTok 5",msg)


    def test_only_comparable_automatic_measured_cuts_break_technical_ties(self):
        def result(distance,scope="subject",matched=True):
            return dict(creative_plan=dict(automatic_cadence=matched,learned=dict(weight=.72,
                    measurements=3,measured_shot_s=.95,scope=scope)),
                    director_critique=dict(passed=True,reference_distance=distance))
        self.assertTrue(competition.closer_reference_cadence(result(.7),result(.11)))
        self.assertFalse(competition.closer_reference_cadence(result(.7),result(.69)))
        self.assertFalse(competition.closer_reference_cadence(result(.7),result(.11,matched=False)))
        self.assertFalse(competition.closer_reference_cadence(result(.7),result(.11,scope="category")))
        self.assertFalse(competition.closer_reference_cadence(result(.7),result(float("nan"))))

    def test_older_platform_buttons_keep_their_meaning(self):
        self.assertEqual(telegram_ux.parse_ux_callback("ui:set:platforms:1"),{"kind":"platforms","value":"youtube"})
        self.assertEqual(telegram_ux.parse_ux_callback("ui:set:platforms:2"),{"kind":"platforms","value":"tiktok"})
