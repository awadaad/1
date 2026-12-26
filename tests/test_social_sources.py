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
