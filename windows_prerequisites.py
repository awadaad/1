"""Install and verify external Windows programs for EditorAI.

Python packages and model weights are provisioned by the managed launcher.
This tool does not read Telegram configuration or invoke the launcher.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import shutil
import struct
import subprocess
import sys
import urllib.error
import urllib.request

NO_CONSOLE = getattr(subprocess, 'CREATE_NO_WINDOW', 0)
AUDIO_EXTENSIONS = frozenset(('.mp3', '.wav', '.flac', '.m4a', '.ogg', '.opus', '.aac', '.aiff'))

# Exact WinGet community source IDs; never accept package names from Telegram.
PROGRAMS = (
    ('Git', 'Git.Git', 'git', ('--version',)),
    ('GitHub CLI', 'GitHub.cli', 'gh', ('--version',)),
    ('FFmpeg', 'Gyan.FFmpeg', 'ffmpeg', ('-version',)),
    ('ffprobe', None, 'ffprobe', ('-version',)),
    ('Deno', 'DenoLand.Deno', 'deno', ('--version',)),
    ('Ollama', 'Ollama.Ollama', 'ollama', ('--version',)),
)


def recover_installed_ffmpeg(environ):
    """Reuse the extracted launcher's exact fallback, never a cache-sourced module."""
    if all(shutil.which(tool,path=environ.get('PATH','')) for tool in ('ffmpeg','ffprobe')):
        return 'configured'
    source=Path(__file__).resolve().with_name('updater.py')
    try:
        if source.is_symlink() or source.is_junction() or not source.is_file():
            return 'unavailable'
        # Same trusted extracted source that the BAT invokes; explicit path
        # works with -I and doesn't import a same-named module from elsewhere.
        return runpy.run_path(str(source))['recover_ffmpeg_path'](environ)
    except (OSError,ValueError,TypeError,KeyError):
        return 'unavailable'


def refresh_path(environ=os.environ):
    """Refresh PATH after WinGet installs without writing any persistent settings."""
    if os.name == 'nt':
        import winreg
        paths = []
        for hive, key in ((winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\Session Manager\Environment'),
                          (winreg.HKEY_CURRENT_USER, 'Environment')):
            try:
                with winreg.OpenKey(hive, key) as handle:
                    paths.append(winreg.QueryValueEx(handle, 'Path')[0])
            except OSError:
                pass
        links = os.path.join(environ.get('LOCALAPPDATA', ''), 'Microsoft', 'WinGet', 'Links')
        ollama = os.path.join(environ.get('LOCALAPPDATA', ''), 'Programs', 'Ollama')
        environ['PATH'] = os.pathsep.join([environ.get('PATH', ''), links, ollama] + paths)
        environ['PATH'] = os.path.expandvars(environ['PATH'])
        recover_installed_ffmpeg(environ)


def executable_works(executable, args, run=subprocess.run, which=shutil.which):
    path = which(executable)
    if not path:
        return False
    try:
        result = run([path, *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     timeout=30, check=False)
        return result.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def install_programs(install=False, run=subprocess.run, which=shutil.which, refresh=refresh_path, out=print):
    """Return False if any required executable is missing after the attempt."""
    refresh()
    if sys.version_info[:2] != (3, 12) or struct.calcsize('P') != 8:
        out('Python 3.12, 64-bit is required.')
        return False
    if install and not which('winget'):
        out('Windows Package Manager (winget) is missing. Install or repair App Installer first.')
        return False
    for label, package, executable, args in PROGRAMS:
        if executable_works(executable, args, run, which):
            out(label + ': available')
            continue
        if not install or package is None:
            out(label + ': missing or not working')
            continue
        out('Installing ' + label + ' with WinGet...')
        try:
            result = run([which('winget'), 'install', '--id', package, '--exact', '--source', 'winget',
                          '--silent', '--disable-interactivity', '--accept-package-agreements',
                          '--accept-source-agreements'], timeout=1800, check=False)
            if result.returncode:
                out(label + ': installer exited with code ' + str(result.returncode))
        except (OSError, subprocess.TimeoutExpired):
            out(label + ': installer failed or timed out')
        refresh()
    missing = [label for label, _, exe, args in PROGRAMS if not executable_works(exe, args, run, which)]
    if missing:
        out('Still unavailable: ' + ', '.join(missing) + '. Check WinGet output and rerun.')
        return False
    out('External programs are available. Python libraries and local models are installed separately by the launcher.')
    out('A detected GPU driver does not prove CUDA or Ollama inference is working.')
    return True


def _run_probe(cmd, *, run=None, timeout=5):
    """Run a bounded read-only probe command without opening a console window."""
    try:
        if run is not None:
            result = run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, timeout=timeout, check=False)
            raw = getattr(result, 'stdout', '')
            if isinstance(raw, bytes):
                raw = raw.decode('utf-8', errors='replace')
            return int(getattr(result, 'returncode', 1)), str(raw or '')
        proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, creationflags=NO_CONSOLE)
        try:
            raw, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return 124, ''
        return proc.returncode, (raw or b'').decode('utf-8', errors='replace')
    except (OSError, subprocess.SubprocessError, ValueError):
        return 1, ''


def _safe_home(environ):
    """Return user home directory or None if environment omits home variables."""
    for key in ('USERPROFILE', 'HOME'):
        value = environ.get(key)
        if value:
            return Path(value)
    try:
        return Path.home()
    except RuntimeError:
        return None


def _discover_local_ollama_models(environ):
    """Inspect local Ollama manifest directories without starting or hanging the CLI."""
    root_raw = environ.get('OLLAMA_MODELS')
    if root_raw:
        root = Path(root_raw)
    else:
        home = _safe_home(environ)
        if home is None:
            return []
        root = home / '.ollama' / 'models'
    found = set()
    if not root.is_dir():
        return []
    for store in ('manifests-v2', 'manifests'):
        base = root / store
        if not base.is_dir():
            continue
        try:
            for host_dir in base.iterdir():
                if not host_dir.is_dir() or host_dir.is_symlink():
                    continue
                for ns_dir in host_dir.iterdir():
                    if not ns_dir.is_dir() or ns_dir.is_symlink():
                        continue
                    for model_dir in ns_dir.iterdir():
                        if not model_dir.is_dir() or model_dir.is_symlink():
                            continue
                        for tag_file in model_dir.iterdir():
                            if tag_file.is_symlink() or not tag_file.is_file():
                                continue
                            name = model_dir.name if ns_dir.name == 'library' else f'{ns_dir.name}/{model_dir.name}'
                            found.add(f'{name}:{tag_file.name}')
        except OSError:
            continue
    return sorted(found)


def _query_ollama_api(ollama_url='http://127.0.0.1:11434', timeout=0.6):
    """Query local Ollama /api/tags without proxies or redirects."""
    url = ollama_url.rstrip('/') + '/api/tags'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=timeout) as response:
            if getattr(response, 'status', 200) != 200:
                return False, []
            payload = json.loads(response.read(262144).decode('utf-8', errors='replace'))
        models = payload.get('models') if isinstance(payload, dict) else None
        if not isinstance(models, list):
            return True, []
        names = [m['name'] for m in models if isinstance(m, dict) and isinstance(m.get('name'), str)]
        return True, sorted(set(names))
    except (OSError, urllib.error.URLError, ValueError):
        return False, []


def _count_music_tracks(music_dir, limit=5000):
    """Count regular non-symlink audio tracks in the owner's music-library folder."""
    root = Path(music_dir)
    if not root.is_dir():
        return 0
    count = 0
    try:
        for base, dirs, files in os.walk(root, followlinks=False):
            dirs[:] = sorted(d for d in dirs if not (Path(base) / d).is_symlink())
            for name in files:
                path = Path(base) / name
                if path.suffix.casefold() not in AUDIO_EXTENSIONS:
                    continue
                try:
                    if not path.is_symlink() and path.is_file() and path.stat().st_size > 0:
                        count += 1
                        if count >= limit:
                            return count
                except OSError:
                    continue
    except OSError:
        return count
    return count


def collect_startup_diagnostics(data_dir=None, *, environ=None, run=None, which=None,
                                query_ollama_api=None, ollama_url='http://127.0.0.1:11434'):
    """Collect structured, actionable startup checks for EditorAI on Windows."""
    env = os.environ if environ is None else environ
    path_str = env.get('PATH', '')
    find = which or (lambda tool: shutil.which(tool, path=path_str))

    # 1. Python 3.12 x64
    ver_parts = tuple(sys.version_info[:3])
    py_ver = '.'.join(str(x) for x in ver_parts)
    py_bits = struct.calcsize('P') * 8
    py_ok = sys.version_info[:2] == (3, 12) and py_bits == 64
    py_info = dict(
        ok=py_ok,
        version=py_ver,
        bits=py_bits,
        detail=f'{py_ver} ({py_bits}-bit)',
        action='' if py_ok else 'Install 64-bit Python 3.12: winget install --id Python.Python.3.12 --exact --architecture x64',
    )

    # 2. FFmpeg + ffprobe + NVENC
    ffmpeg_path = find('ffmpeg')
    ffprobe_path = find('ffprobe')
    nvenc_encoders = []
    if ffmpeg_path:
        rc, out_text = _run_probe([ffmpeg_path, '-hide_banner', '-encoders'], run=run, timeout=5)
        if rc == 0 and out_text:
            for enc in ('h264_nvenc', 'hevc_nvenc', 'av1_nvenc'):
                if enc in out_text:
                    nvenc_encoders.append(enc)
    nvenc_ok = 'h264_nvenc' in nvenc_encoders
    ffmpeg_ok = bool(ffmpeg_path and ffprobe_path)
    if ffmpeg_ok:
        nvenc_note = (f"NVENC available ({', '.join(nvenc_encoders)})" if nvenc_ok
                      else 'NVENC unavailable (will fall back to software libx264)')
        ffmpeg_detail = f'ffmpeg & ffprobe available; {nvenc_note}'
        ffmpeg_action = '' if nvenc_ok else 'Update NVIDIA drivers or use an NVENC-capable GPU for hardware H.264 encoding.'
    else:
        missing_media = [name for name, p in (('ffmpeg', ffmpeg_path), ('ffprobe', ffprobe_path)) if not p]
        ffmpeg_detail = f"missing {', '.join(missing_media)}"
        ffmpeg_action = 'Run install_prerequisites.bat or add FFmpeg bin (ffmpeg + ffprobe) to PATH.'
    ffmpeg_info = dict(
        ok=ffmpeg_ok,
        ffmpeg_path=ffmpeg_path,
        ffprobe_path=ffprobe_path,
        nvenc=nvenc_ok,
        encoders=nvenc_encoders,
        detail=ffmpeg_detail,
        action=ffmpeg_action,
    )

    # 3. Deno / Node JS runtime for yt-dlp
    deno_path = find('deno')
    if not deno_path and which is None and environ is None:
        home = _safe_home(env)
        if home is not None:
            candidate = home / '.deno' / 'bin' / ('deno.exe' if os.name == 'nt' else 'deno')
            if candidate.is_file() and not candidate.is_symlink():
                deno_path = str(candidate)
    node_path = find('node')
    js_ok = bool(deno_path or node_path)
    if deno_path and node_path:
        js_detail = f'Deno ({deno_path}) and Node ({node_path}) available'
    elif deno_path:
        js_detail = f'Deno available ({deno_path})'
    elif node_path:
        js_detail = f'Node available ({node_path}); Deno recommended for yt-dlp'
    else:
        js_detail = 'missing (neither Deno nor Node found on PATH)'
    js_info = dict(
        ok=js_ok,
        deno=deno_path,
        node=node_path,
        detail=js_detail,
        action='' if js_ok else 'Install Deno via install_prerequisites.bat (winget install --id DenoLand.Deno --exact) or install Node.js for yt-dlp.',
    )

    # 4. GPU VRAM via nvidia-smi
    smi_path = find('nvidia-smi')
    gpus = []
    if smi_path:
        rc, out_text = _run_probe(
            [smi_path, '--query-gpu=name,memory.total,memory.free,driver_version',
             '--format=csv,noheader,nounits'],
            run=run, timeout=5,
        )
        if rc == 0 and out_text:
            for line in out_text.splitlines():
                parts = [p.strip() for p in line.split(',')]
                if len(parts) >= 4:
                    try:
                        total_mib = int(float(parts[1]))
                        free_mib = int(float(parts[2]))
                    except ValueError:
                        continue
                    gpus.append(dict(name=parts[0], total_mib=total_mib, free_mib=free_mib, driver=parts[3]))
    if gpus:
        primary = gpus[0]
        total_gib = primary['total_mib'] / 1024.0
        free_gib = primary['free_mib'] / 1024.0
        rec_tag = 'qwen3-vl:30b or qwen3-vl:8b' if total_gib >= 20 else ('qwen3-vl:8b' if total_gib >= 8 else 'qwen3-vl:4b')
        gpu_detail = (f"{primary['name']} ({total_gib:.1f} GiB total, {free_gib:.1f} GiB free, "
                      f"driver {primary['driver']}; recommended local VLM: {rec_tag})")
        gpu_action = ''
    else:
        gpu_detail = 'No NVIDIA GPU detected via nvidia-smi (CPU fallback mode)'
        gpu_action = 'Install NVIDIA drivers if an NVIDIA GPU is present; otherwise EditorAI will run on CPU.'
    gpu_info = dict(available=bool(gpus), gpus=gpus, detail=gpu_detail, action=gpu_action)

    # 5. Ollama + installed Qwen3-VL tags
    ollama_path = find('ollama')
    if not ollama_path and os.name == 'nt' and env.get('LOCALAPPDATA'):
        cand = Path(env['LOCALAPPDATA']) / 'Programs' / 'Ollama' / 'ollama.exe'
        try:
            if cand.is_file() and not cand.is_symlink():
                ollama_path = str(cand)
        except OSError:
            pass
    local_models = _discover_local_ollama_models(env) if (environ is not None or which is None) else []
    if query_ollama_api is not None:
        service_reachable, api_models = query_ollama_api()
    elif ollama_path or env.get('OLLAMA_HOST'):
        service_reachable, api_models = _query_ollama_api(env.get('OLLAMA_HOST') or ollama_url)
    else:
        service_reachable, api_models = False, []
    all_models = sorted(set(local_models) | set(api_models))
    qwen_tags = [m for m in all_models if m.lower().startswith('qwen3-vl:')]
    ollama_ok = bool((ollama_path or service_reachable) and qwen_tags)
    if not ollama_path and not service_reachable:
        ollama_detail = 'Ollama not found'
        ollama_action = 'Install Ollama via install_prerequisites.bat (winget install --id Ollama.Ollama --exact), then pull qwen3-vl:8b.'
    else:
        svc_state = 'service running' if service_reachable else 'service stopped, auto-starts on edit'
        if qwen_tags:
            ollama_detail = f"installed ({svc_state}); Qwen3-VL tags: {', '.join(qwen_tags)}"
            ollama_action = ''
        else:
            ollama_detail = f'installed ({svc_state}); no Qwen3-VL tags installed'
            ollama_action = 'Pull a local vision model: ollama pull qwen3-vl:8b (or qwen3-vl:4b for <=8 GB VRAM).'
    ollama_info = dict(
        ok=ollama_ok,
        cli_path=ollama_path,
        service_reachable=service_reachable,
        qwen3_vl_tags=qwen_tags,
        all_models=all_models,
        detail=ollama_detail,
        action=ollama_action,
    )

    # 6. Music library status
    if data_dir is not None:
        base_data = Path(data_dir)
    else:
        default_root = env.get('LOCALAPPDATA') or _safe_home(env) or Path.cwd()
        base_data = Path(env.get('EDITOR_DATA') or Path(default_root) / 'EditorAI')
    music_dir = Path(env.get('EDITOR_MUSIC_LIBRARY') or base_data / 'music-library')
    track_count = _count_music_tracks(music_dir)
    disabled = env.get('EDITOR_NO_STARTER_BEAT','').strip().lower() in ('1','true','yes','on')
    originals = env.get('EDITOR_ORIGINALS_LIBRARY')
    shipped = (_count_music_tracks(Path(originals)) if originals and not disabled
               and not track_count and not env.get('EDITOR_MUSIC_LIBRARY') else 0)
    uses_starter = not (track_count or shipped or disabled)
    if track_count > 0:
        music_detail = f'{track_count} track(s) found in {music_dir}'
        music_action = ''
    elif shipped:
        music_detail = f'{shipped} EditorAI Originals available. Add your own tracks in {music_dir}'
        music_action = ''
    else:
        suffix = 'starter beats disabled' if disabled else 'will use built-in starter beats'
        music_detail = f'0 tracks in {music_dir} — {suffix}'
        music_action = f'Add MP3/WAV/FLAC tracks to {music_dir} (or set EDITOR_MUSIC_LIBRARY) to use your own songs.'
    music_info = dict(
        path=str(music_dir),
        track_count=track_count,
        originals_count=shipped,
        uses_starter_beats=uses_starter,
        detail=music_detail,
        action=music_action,
    )

    return dict(
        python=py_info,
        ffmpeg=ffmpeg_info,
        js_runtime=js_info,
        ollama=ollama_info,
        gpu=gpu_info,
        music_library=music_info,
    )


def format_startup_diagnostics(diag):
    """Format collected startup diagnostics into concise, actionable lines."""
    lines = ['EditorAI startup checks:']
    rows = [
        ('Python 3.12 x64', 'OK' if diag['python']['ok'] else 'MISSING', diag['python']['detail'], diag['python']['action']),
        ('FFmpeg + NVENC',
         'OK' if diag['ffmpeg']['ok'] and diag['ffmpeg']['nvenc'] else ('WARN' if diag['ffmpeg']['ok'] else 'MISSING'),
         diag['ffmpeg']['detail'], diag['ffmpeg']['action']),
        ('JS runtime (yt-dlp)', 'OK' if diag['js_runtime']['ok'] else 'WARN', diag['js_runtime']['detail'], diag['js_runtime']['action']),
        ('Ollama + Qwen3-VL', 'OK' if diag['ollama']['ok'] else 'WARN', diag['ollama']['detail'], diag['ollama']['action']),
        ('GPU VRAM', 'OK' if diag['gpu']['available'] else 'INFO', diag['gpu']['detail'], diag['gpu']['action']),
        ('Music library', 'OK' if diag['music_library']['track_count'] or diag['music_library'].get('originals_count') else 'INFO',
         diag['music_library']['detail'], diag['music_library']['action']),
    ]
    for label, status, detail, action in rows:
        lines.append(f'  [{status}] {label}: {detail}')
        if action:
            lines.append(f'         Action: {action}')
    return lines


def print_startup_diagnostics(data_dir=None, *, out=print, **kwargs):
    """Collect and print actionable startup diagnostics, returning the structured report."""
    diag = collect_startup_diagnostics(data_dir=data_dir, **kwargs)
    for line in format_startup_diagnostics(diag):
        out(line)
    return diag


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--install', action='store_true', help='Install missing programs using WinGet')
    parser.add_argument('--diagnostics', action='store_true', help='Print actionable startup diagnostics only')
    parser.add_argument('--data', default=None, help='EditorAI data directory for music-library check')
    args = parser.parse_args()
    if args.diagnostics:
        refresh_path()
        diag = print_startup_diagnostics(data_dir=args.data)
        return 0 if (diag['python']['ok'] and diag['ffmpeg']['ok']) else 1
    if os.name != 'nt':
        parser.error('This prerequisite installer requires Windows.')
    ok = install_programs(install=args.install)
    print_startup_diagnostics(data_dir=args.data)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
