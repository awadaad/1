"""Preview selection, emotional pacing and audience data must affect real decisions."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

import numpy as np

from studio import acquisition, audition, campaign, competition, critic, director, outcomes, sections
from studio.speech import Cancelled


def angle(seed, moving=False):
    rng=np.random.default_rng(seed)
    bank=rng.integers(30,220,size=(16,27,48,3),dtype=np.uint8)
    if not moving:
        bank[:]=bank[0]
    return {"_proxy":bank}


class PreviewTests(unittest.TestCase):
    def test_macro_focus_ignores_drifting_glare_and_rejects_ambiguity(self):
        frames=np.zeros((8,27,48,3),np.uint8)
        row={"_proxy":frames}
        def focus():
            return audition.stable_detail(row,0,1.5,.32)
        self.assertIsNone(focus())
        frames[:,5:22:2,13:21]=175
        for i,frame in enumerate(frames):
            frame[:,32+i]=255
        self.assertAlmostEqual(focus(),.35,delta=.055)
        frames[:]=0
        frames[:,5:22:2,8:16]=175
        frames[:,5:22:2,32:40]=175
        self.assertIsNone(focus())

    def test_locked_first_shot_and_unique_windows(self):
        src=[angle(i,i%3==0) for i in range(8)]
        events=[]
        seq,receipt=audition.audition(src,[1]*4,np.zeros((4,8)),[0,1,2,3],[(j,1.) for j in range(8)],
                    forced={0:0},music=dict(drop=2.),previous_openings=(0,),
                    observe=lambda label,strip,d:events.append((label,strip.shape)))
        self.assertEqual(seq[0],0)
        self.assertEqual(len(set(seq)),4)
        self.assertEqual(receipt["payoff_slot"],2)
        self.assertGreater(len(events),1)
        self.assertTrue(all(shape==(4,3,27,48,3) for _,shape in events))
        self.assertFalse(receipt["alternate_opening"])

    def test_campaign_compares_different_openers_and_protects_the_last_role(self):
        roles=["hero","detail","signature","action","reveal"]
        n=len(roles)
        src=[angle(i) for i in range(n)]
        cost=np.array([[-campaign.shot_priority(i,n,r,0) for r in roles] for i in range(n)])
        options={(i,j):dict(src=j,s=.5,span=1.) for i in range(n) for j in range(n)}
        def choose(prior):
            return audition.audition(src,[1]*n,cost,tuple(range(n)),options,campaign_roles=roles,
                                       previous_openings=prior)
        first,_=choose(())
        second,report=choose((first[0],))
        self.assertNotEqual(first[0],second[0])
        self.assertTrue(report["alternate_opening"])
        self.assertIn(roles[second[-1]],("hero","wide","reveal"))
        self.assertEqual(len(set(second)),n)
        # A bad opener can't win just because it is new.
        for j in range(n):
            if j!=first[0]:
                src[j]["_proxy"][:]=0
        self.assertEqual(choose((first[0],))[0][0],first[0])

    def test_no_invented_frames_and_cancellation(self):
        args=[[],[1,1,1],np.zeros((3,4)),(0,1,2),[(i,1.) for i in range(4)]]
        for bank in (None,np.empty((0,27,48,3)),np.zeros((12,3,3,3))):
            args[0]=[dict(_proxy=bank)]*4
            seq,record=audition.audition(*args)
            self.assertEqual(seq,args[3])
            self.assertEqual(record["status"],"insufficient visual evidence")
        args[0]=[angle(i) for i in range(4)]
        self.assertRaises(Cancelled,audition.audition,*args,cancel=Mock(side_effect=Cancelled()))
        self.assertEqual(audition.audition(*args,forced={0:1})[0],args[3])

    def test_critic_prefers_clear_opener_on_identical_technical_rank(self):
        good=np.random.default_rng(42).integers(27,215,(120,24,32),dtype=np.uint8)
        bad=good.copy()
        bad[:23]=14
        plan=dict(treatment="precision",cuts=[0,1,2,3],energy_arc=[.5,.4,.9,.4])
        watch=dict(joins=[],mean_cost=.02)
        a,b=[critic.editorial_review(x,30,watch,plan) for x in (good,bad)]
        self.assertGreater(a["visible_opening"],b["visible_opening"])
        self.assertLess(competition.review_cost(dict(watch=watch,editorial=a)),
                        competition.review_cost(dict(watch=watch,editorial=b)))

    def test_song_quarters_follow_the_chosen_excerpt_only(self):
        energy=np.repeat([.24,.41,.62,.85,.85,.62,.41,.24],100)
        def get(start,env=energy):
            return sections.classify_song_vibe(dict(start=start,L=4,dur=8,acc=dict(energy=env)))["arc"]
        self.assertEqual(get(0),get(4)[::-1])
        self.assertGreater(get(0)[-1],get(0)[0])
        self.assertIsNone(get(0,np.ones(800)))
        self.assertIsNone(get(8))
        self.assertIsNone(get(7))
        self.assertIsNone(get(0,np.full(800,np.nan)))

    def test_next_cut_prefers_an_untried_coherent_direction(self):
        options=[dict(key="precision",score=4.,signals={}),dict(key="kinetic_minimal",score=3.8,signals={}),
                 dict(key="luxury_reveal",score=.5,signals={})]
        engine=director.AIDirectorOrchestrator(ask=None)
        with patch("studio.treatments.rank_treatments",return_value=options):
            result=engine.direct_master_plan("CIRCA","product",{},None,dict(avg_motion=.3),
                                             variant=1,previous_treatments=("kinetic_minimal",))
            self.assertEqual(result["blueprint"]["treatment"],"precision")


class RetentionTests(unittest.TestCase):
    def sample(self,i):
        platform="tiktok"
        return dict(viewer="a",trial_job=str(i),category="product",duration=15.,aspect="vertical",
                    treatment="luxury_reveal" if i<3 else "precision",approach="hero" if i<3 else "detail",
                    outcomes={platform:dict(platform=platform,views=200,hold=90 if i<3 else 62,
                                            complete=65 if i<3 else 32)})

    def test_separate_platforms_users_lengths_aspects_and_minimum_exposure(self):
        def collect(rows):
            return outcomes.collect(rows,"a","product",15,"vertical")
        rows=[self.sample(i) for i in range(6)]
        self.assertGreater(collect(rows)["treatment"]["luxury_reveal"],0)
        self.assertLess(collect(rows)["approach"]["detail"],0)
        self.assertLessEqual(collect(rows)["approach"]["hero"],.04)
        self.assertEqual(collect(rows[:5]+[rows[0]]*20)["examples"],0)
        last=rows[-1]
        for update in ({"viewer":"b"},{"duration":22},{"category":"sports"},{"aspect":"landscape"},
                       {"outcomes":None},{"outcomes":"not a receipt"},
                       {"outcomes":{"tiktok":dict(last["outcomes"]["tiktok"],views=99)}},
                       {"outcomes":{"youtube":dict(last["outcomes"]["tiktok"],platform="youtube")}}):
            self.assertEqual(collect(rows[:-1]+[dict(last,**update)])["examples"],0)

    def test_outcome_parse_and_receipt(self):
        import editor_ai as e
        for line in ("/result yt 500 20 25","/result youtube 500 20 25",
                     "/result youtube 0 90 7","/result youtube 500 nan 10","/result youtube 500 97 20 more"):
            self.assertIsNone(outcomes.parse(line))
        with tempfile.TemporaryDirectory() as td,patch.object(e,"FEEDBACK_PATH",Path(td)/"test.jsonl"):
            b=e.Bot.__new__(e.Bot)
            b.bot_key="bot"; b.outbox=Mock(); b.send=Mock()
            e.feedback_record(dict(kind="edit",edit="a",trial_job="j",viewer=e.viewer_key(3),duration=8))
            receipt=dict(message=22,review=dict(trial="j",chat=3,bot="bot"))
            for override in (None,dict(receipt,message=18),dict(receipt,review=dict(trial="k",chat=3,bot="bot")),
                             dict(receipt,review=dict(trial="j",chat=3,bot="second"))):
                b.outbox.latest_receipt.return_value=override
                b.record_outcome(3,"/result instagram 5000 75 40",22)
                self.assertNotIn("outcomes",e.feedback_rows()[0])
            b.outbox.latest_receipt.return_value=receipt
            for score in [43,35]:
                b.record_outcome(3,f"/result instagram 5000 75% {score}%",22)
            self.assertEqual(e.feedback_rows()[0]["outcomes"]["instagram"]["complete"],35)
            self.assertEqual(e.feedback_rows(e.viewer_key(99)),[])


class ReserveTests(unittest.TestCase):
    def test_transport_bound_diversity_cannot_substitute_for_verification(self):
        rows=[("clip",dict(vid=str(i//2),video_only_verified=True,decoded_duration=8.,sha256=f"{i:064x}"))
              for i in range(6)]
        reserve=acquisition.candidate_reserve
        self.assertTrue(reserve(rows,30.,8.)["sufficient"])
        for update in (dict(video_only_verified=False),dict(decoded_duration=float("nan")),dict(vid="0"),
                       dict(sha256=rows[0][1]["sha256"]),dict(acquisition_review=dict(quality="rejected"))):
            self.assertFalse(reserve([(p,dict(meta,**update)) for p,meta in rows],30.,8.)["sufficient"])
        self.assertEqual(acquisition.verified_coverage([m for _,m in rows],30.,8.)["seconds"],0.)
