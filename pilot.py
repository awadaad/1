"""Run a trusted extracted development snapshot in a foreground supervisor."""
import hashlib
import json
import os
from pathlib import Path
import struct
import sys

HERE = Path(__file__).resolve().parent
if __name__ == '__main__':
    sys.path.insert(0, str(HERE))

import updater as u
import windows_prerequisites as prereq
from publish_review import FILES

VISION = {
    'sface-LICENSE.txt': (11358, 'cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30'),  # pragma: allowlist secret
    'sface.onnx': (38696353, '0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79'),  # pragma: allowlist secret
    'yunet-LICENSE.txt': (1085, 'c83b8120c50ccbd4c4f96edf53141bdd566ebb8f8e9227e415326aa1b1aba958'),  # pragma: allowlist secret
    'yunet.onnx': (232589, '8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4'),  # pragma: allowlist secret
}


def use_vision(folder):
    """Provide optional OpenCV Zoo weights to the isolated child without modifying its cache."""
    pack = folder / 'Vision'
    if not pack.exists():
        return
    u.safe(pack)
    for name, (size, digest) in VISION.items():
        path = u.safe(pack / name)
        u.check(path.is_file() and path.stat().st_size == size, 'Missing or incomplete vision file: ' + name)
        with path.open('rb') as f:
            u.check(hashlib.file_digest(f, 'sha256').hexdigest() == digest, 'Changed vision file: ' + name)
    os.environ['EDITOR_VISION_PACK'] = str(pack.resolve())


def install_vision(folder, fetch=None):
    """Optional one-time installation, limited to OpenCV Zoo's published files."""
    import tempfile
    from urllib.request import urlopen
    dest = u.safe(folder / 'Vision')
    if dest.exists():
        use_vision(folder)
        return
    fetch = fetch or urlopen
    models = {
        'yunet': ('face_detection_yunet', 'face_detection_yunet_2023mar'),
        'sface': ('face_recognition_sface', 'face_recognition_sface_2021dec'),
    }
    with tempfile.TemporaryDirectory(dir=folder) as temp:
        pack = Path(temp) / 'Vision'
        pack.mkdir()
        for key, (group, model) in models.items():
            for filename, url in [
                (key + '-LICENSE.txt', f'https://raw.githubusercontent.com/opencv/opencv_zoo/main/models/{group}/LICENSE'),
                (key + '.onnx', f'https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/{group}/{model}.onnx'),
            ]:
                size, expected = VISION[filename]
                print('Checking OpenCV Zoo', filename, flush=True)
                with fetch(url, timeout=100) as response:
                    u.check(response.geturl().startswith('https://'), 'Expected secure model download')
                    payload = response.read(size + 1)
                u.check(len(payload) == size and hashlib.sha256(payload).hexdigest() == expected,
                        'Unexpected OpenCV file. Nothing installed.')
                (pack / filename).write_bytes(payload)
        u.check(not dest.exists(), 'Vision directory changed. Run again.')
        pack.rename(dest)
    use_vision(folder)


class Snapshot:
    label = 'Read extracted development snapshot'

    def __init__(self, folder):
        self.payload = {}
        for name in sorted(FILES | {'SHA256SUMS'}):
            path = folder
            for part in u.filename(name).split('/'):
                path = u.safe(path / part)
            self.payload[name] = path.read_bytes()
        self.digest = hashlib.sha256(self.payload['SHA256SUMS']).hexdigest()
        self.key = self.digest[:40]
        self.version = json.loads(self.payload['compatibility.json'])['version']
        u.verify(self.payload, self.version, self.key)

    def files(self, key):
        u.check(key == self.key, 'Unexpected snapshot')
        return self.payload

    def install(self, root):
        # Same slot depth as published engines so the bridge shares engine-guard.
        marker = u.safe(root / ('pilot-' + self.key + '.json'))
        expected = [self.version, self.key, self.digest]
        if marker.exists():
            u.check(json.loads(marker.read_text()) == expected, 'Unexpected pilot record')
            return u.local(root, expected)
        selection = u.safe(root / 'selection.json')
        installed = {}
        if selection.exists():
            state = json.loads(selection.read_text(encoding='utf8'))
            u.validate_selection(state)
            installed = state['installed']
        record = u.prepare(root, self, self.version, self.key, installed)
        u.check(record == expected, 'Snapshot changed during installation')
        u.save(marker, record)
        return u.local(root, record)


class PilotControl(u.Control):
    restart = 'start_v10.bat'

    def switch(self, action, version=None):
        u.check(action == 'run', 'Pilot version changes are disabled.')
        marker=u.safe(self.root/('pilot-'+self.source.name+'.json'))
        record=json.loads(marker.read_text(encoding='utf-8'))
        u.check(isinstance(record,list) and len(record)==3 and record[1]==self.source.name,
                'Unexpected pilot activation record.')
        self.activate(self.source,record[0],record=tuple(record))
        return self.source.name[:12]

    def describe(self, state):
        return 'EditorAI v10 pilot · local snapshot ' + state

    def controls(self, msg):
        if u.private_sender(msg) == self.owner:
            self.send(self.describe(self.source.name[:12]) +
                      '\nTo change builds, send /stopbot and start the desired launcher.')


def disable_console_quick_edit():
    """Disable Windows Console QuickEdit so accidental clicks never freeze stdout."""
    if os.name != 'nt':
        return False
    try:
        import ctypes
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        if handle in (0, -1, 0xFFFFFFFF):
            return False
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return False
        new_mode = (mode.value & ~0x0040) | 0x0080  # clear ENABLE_QUICK_EDIT_MODE, set ENABLE_EXTENDED_FLAGS
        return bool(kernel32.SetConsoleMode(handle, new_mode))
    except Exception:
        return False


def startup_diagnostics(data, *, out=None, **kwargs):
    """Print actionable startup checks (Python, FFmpeg/NVENC, JS runtime, Ollama, GPU VRAM, music-library)."""
    return prereq.print_startup_diagnostics(data_dir=data, out=out or u.announce, **kwargs)


def run(home, folder, data, check_only=False):
    disable_console_quick_edit()
    u.check(sys.version_info[:2] == (3, 12) and struct.calcsize('P') == 8,
            'Use 64-bit Python 3.12.')
    root = u.safe(home / 'EditorAI-versions')
    u.check(not data.is_relative_to(root) and not root.is_relative_to(data),
            'Keep data and versions separate.')
    with u.locked(root):
        with u.locked(u.safe(root / 'engine-guard')):
            u.require_windows_media_tools()
            use_vision(folder)
            startup_diagnostics(data)
            schema = u.safe(data / 'editor-schema.txt')
            u.check(not schema.exists() or schema.read_text().strip() == '1', 'Unsupported data schema')
            snapshot = Snapshot(folder)
            slot = snapshot.install(root)
            if check_only:
                u.health(slot)
                with u.phase(7, snapshot.version, 'Render two synthetic cuts and verify audio and frames'):
                    u.execute([str(u.python(slot)), '-B', 'benchmark.py'], slot/'app', 1800,
                              stage='Offline render check')
                return 0
            if not u.safe(root / 'telegram.json').exists():
                u.setup(root, data, pilot=True)
        u.announce('Running v10 pilot. Keep this window open. Send /stopbot before closing.')
        return u.serve(root, data, slot, control=PilotControl)


if __name__ == '__main__':
    disable_console_quick_edit()
    try:
        u.check(sys.argv[1:] in ([], ['--check'], ['--diagnostics'], ['--install-vision']),
                'Use --check, --diagnostics or --install-vision.')
        home = Path(os.getenv('LOCALAPPDATA') or Path.home()).resolve()
        data = Path(os.getenv('EDITOR_DATA') or home / 'EditorAI').resolve()
        if sys.argv[1:] == ['--install-vision']:
            Snapshot(HERE)
            install_vision(HERE)
            print('OpenCV face tools verified. Restart EditorAI to use them.')
            sys.exit(0)
        if sys.argv[1:] == ['--diagnostics']:
            use_vision(HERE)
            diag = startup_diagnostics(data, out=print)
            sys.exit(0 if (diag['python']['ok'] and diag['ffmpeg']['ok']) else 1)
        sys.exit(run(home, HERE, data, sys.argv[1:] == ['--check']))
    except u.Failure as err:
        print(err)
    except OSError as err:
        print(u.file_issue(err))
    except (ValueError, KeyError, TypeError, IndexError, EOFError):
        print('Invalid snapshot or local configuration. Check the extracted files and pairing.')
    sys.exit(1)
