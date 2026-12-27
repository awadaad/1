import unittest
from studio import telegram_ux as ui


class TelegramControls(unittest.TestCase):
    def test_round_trip_every_setting(self):
        for key,options in ui.CHOICES.items():
            menu=ui.apply_menu_callback({},'ui:open:'+key)
            for i,expected in enumerate(options):
                data=menu['reply_markup']['inline_keyboard'][i][0]['callback_data']
                self.assertEqual(ui.apply_menu_callback({},data)['cfg'],{key:expected})

    def test_reject_invalid_actions(self):
        for value in (None,'ui:set:token:0','ui:set:length:8','ui:cancel:../../','ui:5:','ui:3:'+'x'*64):
            self.assertIsNone(ui.parse_ux_callback(value))

    def test_queue_and_ratings_keep_identity(self):
        job={'_queue_id':'a'*32,'items':[{'name':'Example'}]}
        button=ui.build_queue_keyboard(queued=[job])['inline_keyboard'][0][0]
        self.assertEqual(ui.parse_ux_callback(button['callback_data'])[1]['job_id'],job['_queue_id'])
        self.assertEqual(ui.parse_ux_callback('ui:4:receipt'),('rate',dict(oid='receipt',stars=4)))
        rows=ui.build_delivery_keyboard('abc',hq_size_mb=100)['inline_keyboard']
        self.assertFalse(any(c['callback_data']=='hq:abc' for row in rows for c in row))

    def test_remix_does_not_change_song_or_consume_pending_choices(self):
        import editor_ai as editor
        from unittest.mock import Mock
        import time
        bot=object.__new__(editor.Bot)
        bot.pending_opts={1:("song: Future Arrival",time.time())}
        bot.snapshot_settings=Mock(return_value=dict(editor.DEFAULTS,v=1,song="New default"))
        prior=dict(editor.DEFAULTS,v=1,song="Old default")
        context=dict(title="Trial",name="A",settings_snapshot=prior,overrides={"style":"smooth","pace":"fast","format":"vertical","key":"ignore"})
        job=bot.build_job(1,[],"slow landscape song: Light Rain from 0:04.125",paths=["video.mp4"],remake=context)
        self.assertNotIn("Future Arrival",job['text'])
        self.assertEqual(job['settings_snapshot'],prior)
        overrides=job['remake_context']['overrides']
        self.assertNotIn('key',overrides)
        opts=ui.apply_remix(editor.parse_opts(job["text"]),overrides)
        self.assertEqual([opts[k] for k in ('format','pace','intent','song','song_at')],
                         ['vertical','fast','smooth','Light Rain',4.125])
        self.assertTrue(opts['no_flash'])
        self.assertEqual(ui.remix_settings(overrides,{'flip_format':True},'vertical')['format'],'landscape')

    def test_rating_history_is_chat_local_and_survives_bad_data(self):
        from unittest.mock import patch
        from pathlib import Path
        import tempfile
        import editor_ai as e
        with tempfile.TemporaryDirectory() as root,patch.object(e,'FEEDBACK_PATH',Path(root)/'feedback.jsonl'):
            e.FEEDBACK_PATH.write_text('42\n[]\nnull\n{"kind":"rating","edit":[]}\nnot json\n')
            for person in (1,2):
                for i in range(16):
                    key=f'{person}-{i}'
                    e.feedback_record(dict(kind='edit',edit=key,viewer=e.viewer_key(person),
                                       transitions={'flash':2 if i<8 else 1, 'hard':'bad'}))
                    e.feedback_record(dict(kind='rating',edit=key,viewer=e.viewer_key(person),
                                           rating=5 if (i<8)==(person==1) else 1))
            for bad in (True,99,"5",{},None):
                e.feedback_record(dict(kind='rating',edit='1-0',viewer=e.viewer_key(1),rating=bad))
            e.feedback_record(dict(kind='rating',edit='1-0',viewer=e.viewer_key(2),rating=1))
            self.assertEqual(e.feedback_rows(e.viewer_key(1))[0]['rating'],5)
            self.assertEqual(len(e.feedback_rows(e.viewer_key(1))),16)
            self.assertEqual(e.feedback_weights(),{})
            self.assertEqual(e.feedback_weights(viewer=e.viewer_key(1)),{'flash':1.4})
            self.assertEqual(e.feedback_weights(viewer=e.viewer_key(2)),{'flash':.6})
            self.assertEqual(e.feedback_weights(viewer=e.viewer_key(3)),{})

    def test_why_button_uses_the_rendered_result(self):
        parsed=ui.apply_menu_callback({},'ui:why:abc')
        self.assertEqual(parsed,dict(kind='why',payload={'oid':'abc'}))
        details=ui.explain_edit(dict(sound=dict(title='Demo',section=99,windows_compared=23,
                path='hidden_path',section_reason='recurring musical section',research=dict(replay_peaks=2)),
                excerpt=dict(start_sample=4*48000),creative_plan=dict(treatment='dark_aura',approach='delayed'),
                competition=dict(metrics=dict(soundtrack=dict(verified=True),lufs=-14.,true_peak=-1.2),winner=1,trials=3)))
        for text in ('Dark Aura','Demo from 4.000s','23 windows','2 replay peaks','Verified','version 2','LUFS'):
            self.assertIn(text,details)
        self.assertNotIn('hidden',details)
