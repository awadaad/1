import unittest
from pathlib import Path
import tempfile
from unittest.mock import patch
import os
import pilot
import updater


class Infrastructure(unittest.TestCase):
    def test_corruption_names_file(self):
        s=pilot.Snapshot(pilot.HERE)
        damaged=dict(s.payload)
        damaged['editor_ai.py']+=b' '
        with self.assertRaisesRegex(updater.Failure,'editor_ai.py'):
            updater.verify(damaged,s.version,s.key)

    def test_partial_audio_pack_never_activated(self):
        with tempfile.TemporaryDirectory() as td, patch.dict(os.environ,clear=True):
            home=Path(td)
            (home/'Tracks').mkdir()
            with self.assertRaises(updater.Failure):pilot.use_originals(home,home/'owner')
            self.assertNotIn('EDITOR_ORIGINALS_LIBRARY',os.environ)
            os.environ['EDITOR_MUSIC_LIBRARY']=td
            pilot.use_originals(home,home/'owner')
            self.assertNotIn('EDITOR_ORIGINALS_LIBRARY',os.environ)
