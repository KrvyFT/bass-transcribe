#!/usr/bin/env python3
"""Bootstrap and self-test the Python environment for bass-transcribe.

Checks whether the active Python environment or a dedicated cache venv
(~/.cache/bass-transcribe/venv) has working numpy, librosa, soundfile, and pillow.
With --ensure, creates the dedicated venv and installs missing dependencies from
requirements.txt without touching system Python (safe under PEP 668 / Arch Linux)
and without depending on UVR or external projects.
"""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQ_FILE = ROOT / 'requirements.txt'
MODULES = ('numpy', 'librosa', 'soundfile', 'PIL')
MOD_TO_PKG = {'numpy': 'numpy', 'librosa': 'librosa', 'soundfile': 'soundfile', 'PIL': 'pillow'}

SELF_TEST_CODE = r"""
import io, json
results = {}
for mod, pkg in [('numpy', 'numpy'), ('librosa', 'librosa'), ('soundfile', 'soundfile'), ('PIL', 'pillow')]:
    try:
        __import__(mod)
        results[pkg] = 'ready'
    except Exception as e:
        results[pkg] = f'missing: {e}'

if all(v == 'ready' for v in results.values()):
    try:
        import numpy as np, soundfile as sf, librosa
        from PIL import Image
        buf = io.BytesIO()
        sig = np.zeros(2048, dtype=np.float32)
        sf.write(buf, sig, 16000, format='WAV', subtype='PCM_16')
        buf.seek(0)
        y, sr = sf.read(buf, dtype='float32')
        assert sr == 16000 and len(y) == 2048
        _ = librosa.midi_to_hz(28)
        img = Image.new('RGB', (8, 8), (0, 0, 0))
        assert img.size == (8, 8)
    except Exception as e:
        results['_selftest'] = f'failed: {e}'
print(json.dumps(results))
"""


def default_cache_dir() -> Path:
    if sys.platform == 'win32' and os.environ.get('LOCALAPPDATA'):
        return Path(os.environ['LOCALAPPDATA']) / 'bass-transcribe'
    base = Path(os.environ.get('XDG_CACHE_HOME', str(Path.home() / '.cache')))
    return base / 'bass-transcribe'


def req_sha256() -> str:
    if not REQ_FILE.is_file():
        return ''
    return hashlib.sha256(REQ_FILE.read_bytes()).hexdigest()


def probe_python(py_exe: Path) -> tuple[bool, dict]:
    if not py_exe.is_file() or not os.access(py_exe, os.X_OK):
        return False, {pkg: 'missing' for pkg in MOD_TO_PKG.values()}
    p = subprocess.run([str(py_exe), '-c', SELF_TEST_CODE], capture_output=True, text=True, timeout=60)
    if p.returncode != 0 or not p.stdout.strip():
        return False, {'_error': (p.stderr or p.stdout).strip()[-400:]}
    try:
        res = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception as e:
        return False, {'_error': f'Invalid probe output: {e}'}
    ok = '_selftest' not in res and all(res.get(pkg) == 'ready' for pkg in MOD_TO_PKG.values())
    return ok, res


def detect_optional_tools() -> dict[str, bool]:
    return {
        'ffmpeg': shutil.which('ffmpeg') is not None,
    }


def venv_python(venv_dir: Path) -> Path:
    unix_py = venv_dir / 'bin' / 'python'
    if unix_py.exists():
        return unix_py
    win_py = venv_dir / 'Scripts' / 'python.exe'
    return win_py if win_py.exists() else unix_py


def maybe_reexec_in_cache_venv(required_modules: tuple[str, ...] = ('numpy', 'librosa', 'soundfile')) -> None:
    """If the active Python lacks audio deps, transparently delegate to this skill's own cached venv if present."""
    try:
        for mod in required_modules:
            __import__(mod)
        return
    except ImportError:
        pass
    if os.environ.get('_BASS_CACHE_VENV_REEXEC') == '1':
        return
    v_py = venv_python(default_cache_dir() / 'venv')
    if v_py.is_file() and os.access(v_py, os.X_OK):
        try:
            if v_py.resolve() == Path(sys.executable).resolve():
                return
        except OSError:
            pass
        env = dict(os.environ, _BASS_CACHE_VENV_REEXEC='1')
        res = subprocess.run([str(v_py), *sys.argv], env=env)
        sys.exit(res.returncode)


def main() -> None:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check', action='store_true', help='Only inspect environment status without creating/installing')
    p.add_argument('--ensure', action='store_true', help='Create dedicated cache venv and install missing requirements if needed')
    p.add_argument('--cache-dir', type=Path, help='Override cache directory (default: ~/.cache/bass-transcribe)')
    p.add_argument('--force-venv', action='store_true', help='Always use dedicated cache venv even if active Python has deps')
    a = p.parse_args()

    cache_dir = (a.cache_dir or default_cache_dir()).expanduser().resolve()
    venv_dir = cache_dir / 'venv'
    meta_file = cache_dir / 'environment.json'
    opt_tools = detect_optional_tools()
    req_hash = req_sha256()

    # 1. Check dedicated venv first if it already exists
    v_py = venv_python(venv_dir)
    if v_py.is_file():
        saved_hash = None
        if meta_file.is_file():
            try:
                saved_hash = json.loads(meta_file.read_text(encoding='utf-8')).get('requirements_sha256')
            except Exception:
                saved_hash = None
        ok, deps = probe_python(v_py)
        if ok and (saved_hash == req_hash or not a.ensure):
            out = {
                'status': 'ready',
                'environment': 'dedicated_venv',
                'python': str(v_py),
                'dependencies': deps,
                'optional_tools': opt_tools,
            }
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return

    # 2. Check active Python environment (unless --force-venv)
    if not a.force_venv:
        active_py = Path(sys.executable)
        ok, deps = probe_python(active_py)
        if ok:
            out = {
                'status': 'ready',
                'environment': 'active_python',
                'python': str(active_py),
                'dependencies': deps,
                'optional_tools': opt_tools,
            }
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return
    else:
        ok, deps = False, {pkg: 'missing' for pkg in MOD_TO_PKG.values()}

    if not a.ensure:
        out = {
            'status': 'missing_dependencies',
            'environment': 'none',
            'python': sys.executable,
            'dedicated_venv': str(venv_dir),
            'dependencies': deps,
            'optional_tools': opt_tools,
            'hint': f'Run: python3 "{Path(__file__).resolve()}" --ensure',
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        sys.exit(1)

    # 3. Ensure dedicated venv & install requirements.txt
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        if not v_py.is_file():
            r_venv = subprocess.run([sys.executable, '-m', 'venv', str(venv_dir)], capture_output=True, text=True, timeout=120)
            if r_venv.returncode != 0:
                raise RuntimeError(f'venv creation failed: {(r_venv.stderr or r_venv.stdout).strip()[-400:]}')
            v_py = venv_python(venv_dir)
        cmd = [str(v_py), '-m', 'pip', 'install', '-r', str(REQ_FILE)] if REQ_FILE.is_file() else [
            str(v_py), '-m', 'pip', 'install', *MOD_TO_PKG.values()
        ]
        r_pip = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        if r_pip.returncode != 0:
            raise RuntimeError(f'pip install failed: {(r_pip.stderr or r_pip.stdout).strip()[-600:]}')
        ok, deps = probe_python(v_py)
        if not ok:
            raise RuntimeError(f'Self-test failed after install: {deps}')
        meta_file.write_text(
            json.dumps(
                {
                    'python': str(v_py),
                    'requirements_sha256': req_hash,
                    'dependencies': deps,
                },
                indent=2,
            ) + '\n',
            encoding='utf-8',
        )
        out = {
            'status': 'ready',
            'environment': 'dedicated_venv',
            'python': str(v_py),
            'dependencies': deps,
            'optional_tools': opt_tools,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
    except Exception as e:
        out = {
            'status': 'error',
            'environment': 'dedicated_venv',
            'python': str(v_py),
            'error': str(e),
            'dependencies': deps,
            'optional_tools': opt_tools,
        }
        print(json.dumps(out, ensure_ascii=False, indent=2))
        sys.exit(1)


if __name__ == '__main__':
    main()
