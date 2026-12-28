"""Offline infrastructure tests for .gitattributes, startup diagnostics, and Windows snapshots."""
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import subprocess
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pilot
import publish_review as pub
import updater as u
import windows_prerequisites as prereq


REPO_ROOT = Path(__file__).resolve().parent.parent


class GitAttributesTests(unittest.TestCase):
    def test_gitattributes_rules_and_lf_endings(self):
        attr = REPO_ROOT / '.gitattributes'
        self.assertTrue(attr.is_file(), '.gitattributes must exist at repository root')
        raw = attr.read_bytes()
        self.assertNotIn(b'\r\n', raw, '.gitattributes itself must use LF line endings')
        text = raw.decode('utf-8')
        self.assertIn('* text=auto eol=lf', text)
        self.assertIn('*.bat text eol=crlf', text)
        for marker in ('*.mp4 binary', '*.mp3 binary', '*.png binary', '*.onnx binary', '*.pth binary', '*.zip binary'):
            self.assertIn(marker, text)

    def test_git_clone_with_autocrlf_true_preserves_lf_crlf_and_sha256sums(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            src = base / 'origin'
            src.mkdir()
            (src / '.gitattributes').write_bytes((REPO_ROOT / '.gitattributes').read_bytes())
            (src / 'app.py').write_bytes(b'VERSION = "10.0.0-dev"\nprint("hello")\n')
            (src / 'README.md').write_bytes(b'# EditorAI\n\nLine two.\n')
            (src / 'launch.bat').write_bytes(b'@echo off\r\necho ready\r\n')
            tracked = ('.gitattributes', 'README.md', 'app.py', 'launch.bat')
            manifest = ''.join(
                f"{hashlib.sha256((src / name).read_bytes()).hexdigest()}  {name}\n"
                for name in sorted(tracked)
            ).encode('ascii')
            (src / 'SHA256SUMS').write_bytes(manifest)

            env = dict(os.environ, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM='1')
            git_base = ['git', '-c', 'core.autocrlf=true', '-c', 'user.name=Test', '-c', 'user.email=test@example.com']
            subprocess.run([*git_base, 'init', '-q', '--template='], cwd=src, env=env, check=True)
            subprocess.run([*git_base, 'add', '.'], cwd=src, env=env, check=True)
            subprocess.run([*git_base, 'commit', '--no-gpg-sign', '-qm', 'init'], cwd=src, env=env, check=True)

            clone = base / 'clone'
            subprocess.run([*git_base, 'clone', '-q', str(src), str(clone)], cwd=base, env=env, check=True)

            self.assertNotIn(b'\r\n', (clone / 'app.py').read_bytes())
            self.assertNotIn(b'\r\n', (clone / 'README.md').read_bytes())
            self.assertNotIn(b'\r\n', (clone / 'SHA256SUMS').read_bytes())
            self.assertIn(b'\r\n', (clone / 'launch.bat').read_bytes())

            for line in (clone / 'SHA256SUMS').read_text(encoding='ascii').splitlines():
                expected_hex, _, name = line.partition('  ')
                actual_hex = hashlib.sha256((clone / name).read_bytes()).hexdigest()
                self.assertEqual(actual_hex, expected_hex, f'Checksum drifted after clone for {name}')

            status = subprocess.check_output(['git', 'status', '--porcelain'], cwd=clone, env=env, text=True)
            self.assertEqual(status.strip(), '')


class StartupDiagnosticsTests(unittest.TestCase):
    def test_healthy_environment_and_populated_music_library(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'EditorAI'
            music = data / 'music-library'
            music.mkdir(parents=True)
            (music / 'track1.mp3').write_bytes(b'fake-mp3-bytes')
            (music / 'track2.wav').write_bytes(b'fake-wav-bytes')

            ollama_models = root / 'ollama-models'
            tag_file = ollama_models / 'manifests-v2' / 'ollama.com' / 'library' / 'qwen3-vl' / '8b'
            tag_file.parent.mkdir(parents=True)
            tag_file.write_bytes(b'{}')

            tools = {
                'ffmpeg': r'C:\tools\ffmpeg.exe',
                'ffprobe': r'C:\tools\ffprobe.exe',
                'deno': r'C:\tools\deno.exe',
                'node': None,
                'ollama': r'C:\tools\ollama.exe',
                'nvidia-smi': r'C:\Windows\System32\nvidia-smi.exe',
            }

            def fake_run(cmd, **kwargs):
                exe = PureWindowsPath(cmd[0]).name.lower()
                if exe == 'ffmpeg.exe':
                    return SimpleNamespace(
                        returncode=0,
                        stdout=' V....D h264_nvenc NVIDIA NVENC H.264 encoder\n V....D hevc_nvenc NVIDIA NVENC HEVC\n',
                    )
                if exe == 'nvidia-smi.exe':
                    return SimpleNamespace(
                        returncode=0,
                        stdout='NVIDIA GeForce RTX 3080 Ti, 12288, 11264, 566.14\n',
                    )
                return SimpleNamespace(returncode=1, stdout='')

            env = {'PATH': '', 'OLLAMA_MODELS': str(ollama_models)}
            lines = []
            with patch.object(prereq.sys, 'version_info', (3, 12, 10)), \
                 patch.object(prereq.struct, 'calcsize', return_value=8):
                diag = prereq.print_startup_diagnostics(
                    data_dir=data,
                    out=lines.append,
                    environ=env,
                    run=fake_run,
                    which=tools.get,
                    query_ollama_api=lambda: (True, ['qwen3-vl:8b']),
                )

            self.assertTrue(diag['python']['ok'])
            self.assertTrue(diag['ffmpeg']['ok'])
            self.assertTrue(diag['ffmpeg']['nvenc'])
            self.assertTrue(diag['js_runtime']['ok'])
            self.assertTrue(diag['ollama']['ok'])
            self.assertEqual(diag['ollama']['qwen3_vl_tags'], ['qwen3-vl:8b'])
            self.assertTrue(diag['gpu']['available'])
            self.assertEqual(diag['gpu']['gpus'][0]['total_mib'], 12288)
            self.assertEqual(diag['music_library']['track_count'], 2)
            self.assertFalse(diag['music_library']['uses_starter_beats'])

            rendered = '\n'.join(lines)
            self.assertIn('[OK] Python 3.12 x64', rendered)
            self.assertIn('h264_nvenc', rendered)
            self.assertIn('Deno available', rendered)
            self.assertIn('qwen3-vl:8b', rendered)
            self.assertIn('RTX 3080 Ti', rendered)
            self.assertIn('2 track(s) found', rendered)

    def test_degraded_environment_actionable_hints_and_starter_beats_notice(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / 'EditorAI'
            data.mkdir()

            tools = {
                'ffmpeg': r'C:\tools\ffmpeg.exe',
                'ffprobe': r'C:\tools\ffprobe.exe',
                'deno': None,
                'node': None,
                'ollama': r'C:\tools\ollama.exe',
                'nvidia-smi': None,
            }

            def fake_run(cmd, **kwargs):
                return SimpleNamespace(returncode=0, stdout=' V....D libx264 H.264 software encoder\n')

            env = {'PATH': '', 'OLLAMA_MODELS': str(root / 'empty-ollama')}
            lines = []
            with patch.object(prereq.sys, 'version_info', (3, 11, 9)), \
                 patch.object(prereq.struct, 'calcsize', return_value=8):
                diag = pilot.startup_diagnostics(
                    data,
                    out=lines.append,
                    environ=env,
                    run=fake_run,
                    which=tools.get,
                    query_ollama_api=lambda: (False, []),
                )

            self.assertFalse(diag['python']['ok'])
            self.assertTrue(diag['ffmpeg']['ok'])
            self.assertFalse(diag['ffmpeg']['nvenc'])
            self.assertFalse(diag['js_runtime']['ok'])
            self.assertFalse(diag['ollama']['ok'])
            self.assertFalse(diag['gpu']['available'])
            self.assertEqual(diag['music_library']['track_count'], 0)
            self.assertTrue(diag['music_library']['uses_starter_beats'])

            rendered = '\n'.join(lines)
            self.assertIn('[MISSING] Python 3.12 x64', rendered)
            self.assertIn('libx264', rendered)
            self.assertIn('DenoLand.Deno', rendered)
            self.assertIn('ollama pull qwen3-vl:8b', rendered)
            self.assertIn('CPU fallback', rendered)
            self.assertIn('built-in starter beats', rendered)

    def test_originals_in_startup_checks_honor_library_precedence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            (root/'Original.flac').write_bytes(b'fixture')
            def check(**override):
                env=dict(PATH='',EDITOR_ORIGINALS_LIBRARY=str(root),**override)
                info=prereq.collect_startup_diagnostics(root/'data',environ=env,
                    which=lambda name:None,query_ollama_api=lambda:(False,[]))
                return info['music_library']
            self.assertIn("1 EditorAI Originals",check()['detail'])
            self.assertFalse(check()['uses_starter_beats'])
            self.assertEqual(check(EDITOR_MUSIC_LIBRARY=str(root/'other'))['originals_count'],0)
            self.assertIn("disabled",check(EDITOR_NO_STARTER_BEAT="true")['detail'])

    def test_ollama_offline_manifest_discovery_finds_local_qwen_tags(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            models_dir = root / 'models'
            tag = models_dir / 'manifests' / 'registry.ollama.ai' / 'library' / 'qwen3-vl' / '4b'
            tag.parent.mkdir(parents=True)
            tag.write_bytes(b'{}')

            env = {'PATH': '', 'OLLAMA_MODELS': str(models_dir)}
            diag = prereq.collect_startup_diagnostics(
                data_dir=root / 'EditorAI',
                environ=env,
                which=lambda t: r'C:\Ollama\ollama.exe' if t == 'ollama' else None,
                query_ollama_api=lambda: (False, []),
            )
            self.assertTrue(diag['ollama']['ok'])
            self.assertEqual(diag['ollama']['qwen3_vl_tags'], ['qwen3-vl:4b'])
            self.assertIn('service stopped, auto-starts on edit', diag['ollama']['detail'])


class WindowsSnapshotAndRepoIdentityTests(unittest.TestCase):
    def _build_snapshot_dir(self, folder: Path):
        files = set(u.REQUIRED) | {
            'compatibility.json',
            'engine_bridge.py',
            'updater.py',
            'speech.txt',
            'cuda.txt',
            'studio/speech.py',
            'studio/runtime_smoke.py',
            '.gitattributes',
        }
        for name in sorted(files):
            target = folder / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name == 'editor_ai.py':
                target.write_bytes(b'VERSION = "10.0.0-dev"\n')
            elif name == 'compatibility.json':
                target.write_bytes(json.dumps({
                    'version': '10.0-dev',
                    'python': '3.12',
                    'data_schema': 1,
                    'bootstrap': 3,
                }).encode('utf-8'))
            elif name.endswith('.bat'):
                target.write_bytes(b'@echo off\r\necho ok\r\n')
            elif name == '.gitattributes':
                target.write_bytes((REPO_ROOT / '.gitattributes').read_bytes())
            else:
                target.write_bytes(f'# {name}\n'.encode('utf-8'))
        sums = ''.join(
            f"{hashlib.sha256((folder / name).read_bytes()).hexdigest()}  {name}\n"
            for name in sorted(files)
        ).encode('ascii')
        (folder / 'SHA256SUMS').write_bytes(sums)
        return files

    def test_repo_identity_and_release_limits(self):
        self.assertEqual(u.REPO, 'awadaad/lplplwok')
        self.assertEqual(u.URL, 'https://github.com/awadaad/lplplwok.git')
        self.assertEqual(pub.REPO, 'awadaad/lplplwok')
        self.assertEqual(pub.URL, 'https://github.com/awadaad/lplplwok.git')
        self.assertGreaterEqual(u.MAX_RELEASE_FILES, 512)
        self.assertEqual(u.filename('.gitattributes'), '.gitattributes')
        good = dict(id=1500521373, private=False, visibility='public', full_name=u.REPO, clone_url=u.URL)
        with patch.object(u.Github, 'api', side_effect=[good, []]):
            self.assertEqual(u.Github().releases(), {})

    def test_mixed_manifest_failures_name_changed_files_and_preserve_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = self._build_snapshot_dir(folder)
            batch = 'start_editor_bot.bat'
            (folder / batch).write_bytes((folder / batch).read_bytes().replace(b'\r\n', b'\n'))
            for name in ('README.md', 'editor_ai.py'):
                (folder / name).write_bytes(b'unexpected payload\n')
            original = (folder / 'SHA256SUMS').read_bytes()
            with patch.object(pilot, 'FILES', files), self.assertRaises(u.Failure) as raised:
                pilot.Snapshot(folder)
            msg = str(raised.exception)
            self.assertIn('Changed files (2) README.md, editor_ai.py', msg)
            self.assertIn('CRLF/LF line-ending drift (1) start_editor_bot.bat', msg)
            self.assertNotIn('unexpected payload', msg)
            self.assertEqual((folder / 'SHA256SUMS').read_bytes(), original)
            self.assertEqual((folder / 'editor_ai.py').read_bytes(), b'unexpected payload\n')

    def test_only_archive_names_are_printed_for_unknown_manifest_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = self._build_snapshot_dir(folder)
            manifest = folder / 'SHA256SUMS'
            manifest.write_bytes(manifest.read_bytes().replace(b'  README.md\n', b'  hidden-note.py\n'))
            with patch.object(pilot, 'FILES', files), self.assertRaises(u.Failure) as raised:
                pilot.Snapshot(folder)
            msg = str(raised.exception)
            self.assertIn('Files absent from manifest (1) README.md', msg)
            self.assertIn('Manifest entries missing from this build (1)', msg)
            self.assertNotIn('hidden-note', msg)

    def test_pilot_snapshot_verifies_windows_lf_crlf_and_detects_crlf_drift(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            files = self._build_snapshot_dir(folder)
            with patch.object(pilot, 'FILES', files):
                snap = pilot.Snapshot(folder)
                self.assertEqual(snap.version, '10.0-dev')
                self.assertEqual(snap.files(snap.key), snap.payload)
                self.assertIn('.gitattributes', snap.payload)

                # Simulate broken Windows autocrlf checkout mutating a .py file to CRLF.
                (folder / 'editor_ai.py').write_bytes(b'VERSION = "10.0.0-dev"\r\n')
                with self.assertRaisesRegex(u.Failure, r'Release manifest mismatch.*CRLF/LF'):
                    pilot.Snapshot(folder)

                # Simulate arbitrary content tampering (not line-ending drift).
                (folder / 'editor_ai.py').write_bytes(b'VERSION = "10.0.0-dev"\n# tampered\n')
                with self.assertRaisesRegex(u.Failure, r'^Release manifest mismatch.*Changed files \(1\) editor_ai\.py'):
                    pilot.Snapshot(folder)

                # write_manifest regenerates exact LF SHA256SUMS matching every file.
                hashes = pub.write_manifest(folder, files)
                self.assertEqual(set(hashes), files)
                self.assertNotIn(b'\r\n', (folder / 'SHA256SUMS').read_bytes())
                refreshed = pilot.Snapshot(folder)
                self.assertEqual(refreshed.version, '10.0-dev')


if __name__ == '__main__':
    unittest.main()
