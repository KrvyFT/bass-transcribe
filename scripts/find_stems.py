#!/usr/bin/env python3
"""List candidate bass and backing stems, preferring lossless stems when deduplicating."""
import argparse, json, os, re, sys, unicodedata
from pathlib import Path

AUDIO = {'.wav', '.flac', '.mp3', '.m4a', '.ogg', '.opus', '.aiff', '.aif', '.aac'}
LOSSLESS_RANK = {'.wav': 0, '.flac': 1, '.aiff': 2, '.aif': 3}
LOSSLESS = set(LOSSLESS_RANK)
NEG = re.compile(
    r'no[\s_\-]*bass|without[\s_\-]*bass|bass[\s_\-]*(?:less|removed)|instrumental|backing|'
    r'伴奏|无贝斯|無貝斯|去贝斯|去貝斯|ベースなし|ベース抜き',
    re.I,
)
POS = re.compile(r'(?<![a-z])bass(?![a-z])|ベース|贝斯|貝斯|低音吉他', re.I)


def norm(s: str) -> str:
    return unicodedata.normalize('NFKC', s).casefold()


def key(s: str) -> str:
    s = norm(s)
    s = re.sub(r'^\d+[ _.-]+', '', s)
    s = NEG.sub('', s)
    s = POS.sub('', s)
    return re.sub(r'[\W_]+', '', s)


def detect_audio_python() -> str:
    candidates = [
        os.environ.get('BASS_TRANSCRIBE_PYTHON'),
        str(Path.home() / 'Projects/UVR6/.venv/bin/python'),
        sys.executable,
    ]
    for c in candidates:
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return str(Path(c))
    return sys.executable


def deduplicate_same_stem(candidates: list[Path], main_folder: Path) -> list[Path]:
    """If all candidates share the same normalized song key (e.g. WAV + MP3 of the same stem),
    prefer lossless formats and the main folder over subdirectories."""
    if len(candidates) <= 1:
        return candidates
    keys = {key(p.stem) for p in candidates}
    if len(keys) != 1:
        return candidates
    lossless = [p for p in candidates if p.suffix.lower() in LOSSLESS]
    pool = lossless if lossless else candidates
    if len(pool) == 1:
        return pool
    ranked = sorted(
        pool,
        key=lambda p: (
            0 if p.parent == main_folder else 1,
            LOSSLESS_RANK.get(p.suffix.lower(), 99),
            len(p.name),
        ),
    )
    # Only collapse if top candidate is strictly preferable (e.g. lossless vs lossy, or main dir vs work copy)
    if len(lossless) == 1:
        return lossless
    main_only = [p for p in pool if p.parent == main_folder]
    if len(main_only) == 1:
        return main_only
    by_ext = [p for p in pool if p.suffix.lower() == ranked[0].suffix.lower()]
    if len(by_ext) == 1:
        return by_ext
    return pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    a = parser.parse_args()
    source = a.source.expanduser().resolve()
    if not source.exists():
        parser.error('source does not exist')
    folder = source if source.is_dir() else source.parent
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in AUDIO)
    # Include known separator subdirectories only, not arbitrary recursive music libraries.
    for name in ('stems', 'separated', 'output', 'work'):
        d = folder / name
        if d.is_dir():
            files.extend(sorted(p for p in d.iterdir() if p.is_file() and p.suffix.lower() in AUDIO))

    bass: list[Path] = []
    backing: list[Path] = []
    for p in files:
        name = norm(p.stem)
        if NEG.search(name):
            backing.append(p)
        elif POS.search(name):
            bass.append(p)

    eligible = bass
    if source.is_file():
        if source in bass:
            eligible = [source]
        elif not (NEG.search(norm(source.stem)) or POS.search(norm(source.stem))):
            matching = [p for p in bass if key(p.stem) == key(source.stem)]
            # A generic work/bass.wav can belong to a prior unrelated song; don't assume if ambiguous.
            eligible = matching or ([p for p in bass if norm(p.stem) == 'bass'] if len(bass) == 1 else [])

    eligible = deduplicate_same_stem(eligible, folder)
    unique = eligible[0] if len(eligible) == 1 else None
    status = 'reuse' if unique else ('ambiguous' if bass else 'no_bass_stem')
    backing_dedup = deduplicate_same_stem(backing, folder)
    print(
        json.dumps(
            {
                'status': status,
                'bass_stem': str(unique) if unique else None,
                'bass_candidates': [str(p) for p in bass],
                'backing_candidates': [str(p) for p in backing],
                'preferred_backing': str(backing_dedup[0]) if len(backing_dedup) == 1 else None,
                'audio_files': [str(p) for p in files],
                'recommended_python': detect_audio_python(),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == '__main__':
    main()
