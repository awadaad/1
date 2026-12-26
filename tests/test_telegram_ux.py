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
