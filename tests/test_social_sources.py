import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from studio import social_sources as social


class Catalog(unittest.TestCase):
    def test_local_authorization_and_canonical_url(self):
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,EDITOR_DATA=td):
            row=dict(id='12345678901234567',title='Test Name',platform='tiktok',authorized=True,
                     url='https://www.tiktok.com/@demo/video/12345678901234567')
            rows=[row,dict(row,authorized=False),dict(row,url='https://example.net/')]
            (Path(td)/'social-catalog.json').write_text(json.dumps(rows))
            self.assertEqual(len(social.search_tiktok('Test Name')),1)
            self.assertFalse(social.search_tiktok('Test Name',deadline=0))
            self.assertFalse(social.search_tiktok('Test Name edit'))

    def test_metadata_deduplicates_views(self):
        a=dict(id='abcde',views=100,platform='instagram')
        b=social.extract_edit_dna([a,dict(a,views=200)])
        self.assertEqual(b['sample_count'],1)
        self.assertEqual(b['top_performers'][0]['views'],200)

    def test_supply_useful_visual_purposes_for_nonpeople(self):
        from studio import acquisition
        for kind,phrase in (('product','product demonstration'),('technology','hardware close up'),
                            ('fashion','lookbook'),('dance','full body')):
            q=acquisition.query_plan('Example',kind,'Example song: interview')
            self.assertEqual(q[0]['query'],'Example')
            self.assertTrue(any(phrase in entry['query'] for entry in q))
            self.assertFalse(any('interview' in entry['query'] for entry in q))

    def test_public_provider_outage_is_scoped_and_actionable(self):
        import editor_ai as editor
        import subprocess
        import time
        reason=b'ERROR: ProxyError (Tunnel connection failed: 403 Forbidden) private text'
        failed=subprocess.CompletedProcess([],1,stdout=b'{"entries":[null]}',stderr=reason)
        with (tempfile.TemporaryDirectory() as td,patch.object(editor,'acquisition_subject_context',return_value={}),
              patch.object(editor,'_ytdlp',return_value=['yt-dlp']),patch.object(editor,'sh',return_value=failed) as read,
              patch.object(editor,'person_locale',side_effect=AssertionError("stop after a rejected search")),
              patch.dict(editor.YT_BLOCK,bot=False)):
            with self.assertRaises(editor.UserError) as error:
                editor.gather_footage('Test Label',td,brief='Test Label product ad',platforms='youtube',
                                      deadline=time.monotonic()+9)
            self.assertIn('proxy',str(error.exception))
            self.assertIn('input folder',str(error.exception))
            self.assertNotIn('private text',str(error.exception))
            read.assert_called_once()
            self.assertLessEqual(read.call_args.kwargs['timeout'],9.)
            self.assertTrue({'--simulate','--skip-download'}.issubset(read.call_args.args[0]))
            # A different request can be healthy.
            read.return_value=subprocess.CompletedProcess([],0,stdout=b'{"entries":[null,{"id":"AAA_1234567","duration":"bad"},{"id":"AAA_1234568","duration":36}]}',stderr=b'')
            self.assertEqual([x['id'] for x in editor._search('new')],['AAA_1234568'])

    def test_catalog_search_does_not_depend_on_the_downloader(self):
        import editor_ai as editor
        with tempfile.TemporaryDirectory() as td,patch.dict(os.environ,EDITOR_DATA=td),patch.object(
                editor,'_ytdlp',side_effect=AssertionError("local only")):
            row=dict(id='12345678901234567',title='Test Name',platform='tiktok',authorized=True,
                     url='https://www.tiktok.com/@demo/video/12345678901234567')
            (Path(td)/'social-catalog.json').write_text(json.dumps([row]))
            self.assertEqual(editor._search("Test Name",site="tiktok")[0]['id'],row['id'])
