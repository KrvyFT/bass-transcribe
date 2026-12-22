#!/usr/bin/env python3
"""Slice isolated bass into 8-bar multimodal audition packets using the full multi-tempo / multi-meter / multi-key timeline:
- bars_XXX_YYY_click.wav : Stereo (L = isolated bass, R = bar/beat click following exact tempo/meter changes + optional light mix)
- bars_XXX_YYY_oct12.wav : Stereo (L = +12 semitone octave-up bass for clear low-end pitch check, R = click)
- bars_XXX_YYY_cqt.png   : High-res RMS envelope + CQT spectrogram + dynamic beat/16th grid + tempo/meter/key badges
"""
import argparse, json, math, os, sys
from pathlib import Path


def _ensure_audio_venv() -> None:
    try:
        import librosa, numpy, soundfile  # noqa: F401
        from PIL import Image  # noqa: F401
        return
    except ImportError:
        pass
    if os.environ.get('_BASS_VENV_REEXEC') == '1':
        return
    for cand in (
        os.environ.get('BASS_TRANSCRIBE_PYTHON'),
        str(Path.home() / 'Projects/UVR6/.venv/bin/python'),
    ):
        if cand and Path(cand).is_file() and os.access(cand, os.X_OK):
            if Path(cand).resolve() != Path(sys.executable).resolve():
                os.execve(cand, [cand, *sys.argv], dict(os.environ, _BASS_VENV_REEXEC='1'))


_ensure_audio_venv()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import timeline as tl  # noqa: E402

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
OPEN_STRINGS = {23: 'B0(23)', 26: 'D1(26)', 28: 'E1(28)', 33: 'A1(33)', 38: 'D2(38)', 43: 'G2(43)', 55: 'G3(55)'}


def midi_label(m: int) -> str:
    return OPEN_STRINGS.get(m, f'{NOTE_NAMES[m % 12]}{m // 12 - 1}({m})')


def build_colormap():
    import numpy as np
    anchors = np.array([
        [0.00, 8, 8, 20],
        [0.25, 48, 18, 92],
        [0.50, 145, 35, 105],
        [0.75, 230, 110, 25],
        [0.92, 250, 215, 75],
        [1.00, 255, 255, 230],
    ], dtype=np.float64)
    xs = np.linspace(0.0, 1.0, 256)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(xs, anchors[:, 0], anchors[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


def synth_click_track(n_samples: int, sr: int, start_sec: float, bar_events: list[tuple[float, bool]]):
    import numpy as np
    click = np.zeros(n_samples, dtype=np.float32)
    dur_hi = int(0.028 * sr)
    dur_lo = int(0.020 * sr)
    t_hi = np.arange(dur_hi, dtype=np.float32) / sr
    t_lo = np.arange(dur_lo, dtype=np.float32) / sr
    burst_hi = 0.55 * np.sin(2.0 * math.pi * 1760.0 * t_hi) * np.exp(-t_hi * 110.0)
    burst_lo = 0.30 * np.sin(2.0 * math.pi * 880.0 * t_lo) * np.exp(-t_lo * 140.0)
    for t_sec, is_downbeat in bar_events:
        idx = int(round((t_sec - start_sec) * sr))
        burst = burst_hi if is_downbeat else burst_lo
        if 0 <= idx < n_samples:
            end = min(n_samples, idx + len(burst))
            click[idx:end] += burst[: end - idx]
    return click


def parse_bar_range(spec: str | None, min_bar: int, max_bar: int) -> tuple[int, int]:
    if not spec:
        return min_bar, max_bar
    if '-' in spec:
        a, b = spec.split('-', 1)
        lo, hi = int(a), int(b)
    else:
        lo = hi = int(spec)
    return max(min_bar, lo), min(max_bar, hi)


def render_cqt_png(
    y_seg,
    sr: int,
    seg_start: float,
    seg_end: float,
    bar_lines: list[dict],
    beat_times: list[float],
    sub16_times: list[float],
    silence_db: float,
    out_png: Path,
    lut,
) -> None:
    import librosa, numpy as np
    from PIL import Image, ImageDraw

    W_LEFT, W_PLOT, W_RIGHT = 68, 1440, 20
    H_TOP, H_ENV, H_GAP, H_CQT, H_BOT = 30, 100, 14, 432, 28
    W = W_LEFT + W_PLOT + W_RIGHT
    H = H_TOP + H_ENV + H_GAP + H_CQT + H_BOT

    hop = 128
    midi_min, midi_max = 23, 71
    bins_per_octave = 24
    n_bins = (midi_max - midi_min) * 2
    fmin = float(librosa.midi_to_hz(midi_min))
    cqt = np.abs(librosa.cqt(y_seg, sr=sr, hop_length=hop, fmin=fmin, n_bins=n_bins, bins_per_octave=bins_per_octave))
    cqt_db = librosa.amplitude_to_db(np.maximum(cqt, 1e-8), ref=float(np.max(cqt)) if np.max(cqt) > 0 else 1.0)
    norm_img = np.clip((cqt_db + 58.0) / 58.0, 0.0, 1.0)[::-1, :]
    rgb_cqt = lut[(norm_img * 255.0).astype(np.uint8)]
    cqt_pil = Image.fromarray(rgb_cqt, mode='RGB').resize((W_PLOT, H_CQT), resample=Image.Resampling.BILINEAR)

    canvas = Image.new('RGB', (W, H), (14, 15, 22))
    canvas.paste(cqt_pil, (W_LEFT, H_TOP + H_ENV + H_GAP))
    draw = ImageDraw.Draw(canvas)

    dur = max(1e-6, seg_end - seg_start)

    def x_of(t: float) -> int:
        return W_LEFT + int(round((t - seg_start) / dur * (W_PLOT - 1)))

    def y_of_midi(m: float) -> int:
        frac = (midi_max - m) / (midi_max - midi_min)
        return H_TOP + H_ENV + H_GAP + int(round(np.clip(frac, 0.0, 1.0) * (H_CQT - 1)))

    rms = librosa.feature.rms(y=y_seg, frame_length=512, hop_length=hop, center=True)[0]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-10), ref=float(np.max(rms)) if np.max(rms) > 0 else 1.0)
    rms_t = seg_start + librosa.frames_to_time(np.arange(len(rms_db)), sr=sr, hop_length=hop)
    env_top, env_bot = H_TOP, H_TOP + H_ENV
    draw.rectangle([W_LEFT, env_top, W_LEFT + W_PLOT - 1, env_bot], outline=(55, 60, 78))

    def y_of_db(db_val: float) -> int:
        frac = 1.0 - np.clip((db_val + 55.0) / 55.0, 0.0, 1.0)
        return env_top + int(round(frac * (H_ENV - 1)))

    gate_y = y_of_db(min(-12.0, max(-50.0, silence_db)))
    draw.line([(W_LEFT, gate_y), (W_LEFT + W_PLOT - 1, gate_y)], fill=(140, 70, 70), width=1)
    draw.text((6, gate_y - 6), 'gate', fill=(190, 110, 110))
    draw.text((6, env_top + 2), 'RMS dB', fill=(180, 190, 210))

    pts = [(x_of(float(t)), y_of_db(float(v))) for t, v in zip(rms_t, rms_db) if seg_start <= t <= seg_end]
    if len(pts) >= 2:
        draw.line(pts, fill=(90, 220, 165), width=2)

    cqt_top = H_TOP + H_ENV + H_GAP
    cqt_bot = cqt_top + H_CQT - 1
    for t in sub16_times:
        if seg_start <= t <= seg_end:
            x = x_of(t)
            draw.line([(x, cqt_top), (x, cqt_top + 8)], fill=(75, 85, 110), width=1)
            draw.line([(x, cqt_bot - 8), (x, cqt_bot)], fill=(75, 85, 110), width=1)

    for t in beat_times:
        if seg_start <= t <= seg_end:
            x = x_of(t)
            for y0 in range(cqt_top, cqt_bot, 8):
                draw.line([(x, y0), (x, min(cqt_bot, y0 + 4))], fill=(95, 115, 150), width=1)
            draw.line([(x, env_top), (x, env_bot)], fill=(50, 60, 80), width=1)

    for info in bar_lines:
        t = info['time']
        if seg_start - 1e-3 <= t <= seg_end + 1e-3:
            x = x_of(max(seg_start, min(seg_end, t)))
            color = (255, 195, 70) if info['is_change'] else (70, 235, 255)
            draw.line([(x, env_top), (x, cqt_bot)], fill=color, width=2)
            label = f'M{info["measure"]}'
            if info['badge']:
                label += ' ' + info['badge']
            draw.text((x + 4, 8), label, fill=color)
            draw.text((x + 4, cqt_bot + 6), f'{info["measure"]} ({t:.2f}s)', fill=(160, 200, 220))

    for m in range(midi_min, midi_max + 1):
        y_px = y_of_midi(m)
        if m in OPEN_STRINGS:
            for x0 in range(W_LEFT, W_LEFT + W_PLOT, 10):
                draw.line([(x0, y_px), (min(W_LEFT + W_PLOT - 1, x0 + 5), y_px)], fill=(130, 185, 255), width=1)
            draw.text((4, y_px - 6), midi_label(m), fill=(185, 215, 255))
        elif m % 12 == 0:
            draw.line([(W_LEFT, y_px), (W_LEFT + W_PLOT - 1, y_px)], fill=(60, 70, 95), width=1)
            draw.text((4, y_px - 6), midi_label(m), fill=(130, 140, 165))

    sr_p = 11025
    y_p = librosa.resample(y_seg, orig_sr=sr, target_sr=sr_p)
    f0, _, prob = librosa.pyin(y_p, fmin=29.0, fmax=440.0, sr=sr_p, frame_length=2048, hop_length=128, fill_na=np.nan)
    t_p = seg_start + librosa.frames_to_time(np.arange(len(f0)), sr=sr_p, hop_length=128)
    for t_val, hz_val, pr_val in zip(t_p, f0, prob):
        if np.isfinite(hz_val) and pr_val >= 0.20 and seg_start <= t_val <= seg_end:
            m_val = float(librosa.hz_to_midi(hz_val))
            if midi_min <= m_val <= midi_max:
                xp, yp = x_of(float(t_val)), y_of_midi(m_val)
                draw.rectangle([xp - 1, yp - 1, xp + 1, yp + 1], fill=(50, 255, 180))

    draw.rectangle([W_LEFT, cqt_top, W_LEFT + W_PLOT - 1, cqt_bot], outline=(85, 95, 120))
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_png), format='PNG')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bass', nargs='?', type=Path, help='Isolated bass WAV (defaults to source in --grid)')
    p.add_argument('--grid', type=Path, default=Path('work/grid.json'))
    p.add_argument('--mix', type=Path, help='Optional aligned backing/drums track to blend lightly into click channel')
    p.add_argument('--out-dir', type=Path, default=Path('work/chunks'))
    p.add_argument('--chunk-bars', type=int, default=8, help='Bars per audition chunk (default: 8)')
    p.add_argument('--bars', help='Optional bar range to slice, e.g. 1-16 or 0-8')
    p.add_argument('--no-octave', action='store_true', help='Skip +12st octave-up WAV generation')
    a = p.parse_args()

    if not a.grid.is_file():
        p.error(f'Grid file not found: {a.grid}. Run analyze_bass.py first.')
    grid = json.loads(a.grid.read_text())

    bass_path = a.bass or Path(grid['source'])
    if not bass_path.is_file():
        p.error(f'Bass audio not found: {bass_path}')
    mix_path = a.mix or (Path(grid['mix_source']) if grid.get('mix_source') else None)

    import librosa, numpy as np, soundfile as sf

    sr = 22050
    y_bass, _ = librosa.load(str(bass_path), sr=sr, mono=True)
    dur = len(y_bass) / sr
    peak = float(np.max(np.abs(y_bass)))
    if peak > 1e-8:
        y_bass = (y_bass / peak * 0.82).astype(np.float32)

    y_mix = None
    if mix_path and mix_path.is_file():
        y_mix, _ = librosa.load(str(mix_path), sr=sr, mono=True)
        m_peak = float(np.max(np.abs(y_mix)))
        if m_peak > 1e-8:
            y_mix = (y_mix / m_peak * 0.20).astype(np.float32)

    # Always reconstruct full dynamic timeline (tempo_changes, meter_changes, key_changes, anchors, pickup_beats)
    bars = tl.build_timeline(grid, default_anchor_sec=float(grid.get('first_downbeat', 0.0)), total_duration=dur)
    b_map = {b['measure']: b for b in bars}
    silence_db = float(grid.get('silence_gate_db', -38.0))
    m_all = [b['measure'] for b in bars]
    min_bar, max_bar = min(m_all), max(m_all)
    lo_bar, hi_bar = parse_bar_range(a.bars, min_bar, max_bar)

    # Track where meter/tempo/key changes occur for visual badges
    change_badges: dict[int, str] = {}
    prev_b = None
    for b in bars:
        parts = []
        if prev_b is None or b['sig'] != prev_b['sig']:
            parts.append(f'{b["sig"][0]}/{b["sig"][1]}')
        if prev_b is None or abs(b['bpm'] - prev_b['bpm']) > 0.05 or b['anchored']:
            parts.append(f'{b["effective_bpm"]:.0f}bpm')
        if prev_b is None or b['key_fifths'] != prev_b['key_fifths']:
            k = b['key_fifths']
            parts.append(f'K{k:+d}' if k else 'K0')
        if parts:
            change_badges[b['measure']] = ' '.join(parts)
        prev_b = b

    lut = build_colormap()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    chunks_meta = []

    cur = lo_bar
    while cur <= hi_bar:
        if cur == 0 and lo_bar == 0:
            end_b = min(hi_bar, max(1, a.chunk_bars))
        else:
            end_b = min(hi_bar, cur + a.chunk_bars - 1)
        if cur not in b_map or end_b not in b_map:
            break

        t0 = max(0.0, b_map[cur]['start_sec'])
        t1 = min(dur, b_map[end_b]['end_sec'])
        if t1 - t0 < 0.05:
            break

        s0, s1 = int(round(t0 * sr)), min(len(y_bass), int(round(t1 * sr)))
        seg_bass = y_bass[s0:s1]

        bar_lines: list[dict] = []
        click_events: list[tuple[float, bool]] = []
        beat_times: list[float] = []
        sub16_times: list[float] = []

        for b_num in range(cur, end_b + 1):
            b = b_map[b_num]
            bs, be = b['start_sec'], b['end_sec']
            badge = change_badges.get(b_num, '')
            is_chg = b_num in change_badges and b_num != cur
            bar_lines.append({'measure': b_num, 'time': bs, 'badge': badge, 'is_change': is_chg})

            bar_dur = max(1e-6, be - bs)
            if b['sig'][1] == 8 and b['sig'][0] >= 6 and b['sig'][0] % 3 == 0:
                # Compound meter (6/8, 9/8, 12/8): click dotted-quarter beats
                n_beats = b['sig'][0] // 3
                step_sec = bar_dur / max(1, n_beats)
                sub_div = 3
            else:
                n_beats = max(1, int(round(b['quarters'])))
                step_sec = bar_dur / n_beats
                sub_div = 4

            for bi in range(n_beats):
                bt = bs + bi * step_sec
                if t0 - 1e-3 <= bt <= t1 + 1e-3:
                    click_events.append((bt, bi == 0 and b_num >= 1))
                    beat_times.append(bt)
                for si in range(1, sub_div):
                    st = bt + si * (step_sec / sub_div)
                    if t0 <= st <= t1:
                        sub16_times.append(st)

        click_ch = synth_click_track(len(seg_bass), sr, t0, click_events)
        if y_mix is not None and s0 < len(y_mix):
            m_seg = y_mix[s0 : min(len(y_mix), s1)]
            if len(m_seg) < len(click_ch):
                m_seg = np.pad(m_seg, (0, len(click_ch) - len(m_seg)))
            click_ch = np.clip(click_ch + m_seg[: len(click_ch)], -0.98, 0.98)

        tag = f'bars_{cur:03d}_{end_b:03d}'
        click_wav = a.out_dir / f'{tag}_click.wav'
        sf.write(str(click_wav), np.stack([seg_bass, click_ch], axis=1), sr, subtype='PCM_16')

        oct_wav = None
        if not a.no_octave:
            oct_wav = a.out_dir / f'{tag}_oct12.wav'
            pad_n = min(int(0.08 * sr), s0, len(y_bass) - s1)
            padded = y_bass[s0 - pad_n : s1 + pad_n] if pad_n > 0 else seg_bass
            shifted = librosa.effects.pitch_shift(padded, sr=sr, n_steps=12.0)
            shifted = shifted[pad_n : pad_n + len(seg_bass)] if pad_n > 0 else shifted[: len(seg_bass)]
            sh_peak = float(np.max(np.abs(shifted)))
            if sh_peak > 1e-8:
                shifted = (shifted / sh_peak * 0.80).astype(np.float32)
            sf.write(str(oct_wav), np.stack([shifted, click_ch], axis=1), sr, subtype='PCM_16')

        cqt_png = a.out_dir / f'{tag}_cqt.png'
        render_cqt_png(seg_bass, sr, t0, t1, bar_lines, beat_times, sub16_times, silence_db, cqt_png, lut)

        chunk_hints = [h for h in grid.get('pitch_hints', []) if h['end'] > t0 + 0.01 and h['start'] < t1 - 0.01]
        chunk_ghosts = [g for g in grid.get('percussive_ghost_hints', []) if g['end'] > t0 + 0.01 and g['start'] < t1 - 0.01]
        chunks_meta.append(
            {
                'id': tag,
                'bar_start': cur,
                'bar_end': end_b,
                'start_seconds': round(t0, 4),
                'end_seconds': round(t1, 4),
                'start_bpm': b_map[cur]['effective_bpm'],
                'start_meter': b_map[cur]['sig'],
                'start_key_fifths': b_map[cur]['key_fifths'],
                'click_wav': str(click_wav),
                'oct12_wav': str(oct_wav) if oct_wav else None,
                'cqt_png': str(cqt_png),
                'hint_count': len(chunk_hints),
                'ghost_hint_count': len(chunk_ghosts),
                'pitch_hints': chunk_hints,
                'percussive_ghost_hints': chunk_ghosts,
            }
        )
        cur = end_b + 1

    manifest = {
        'source': str(bass_path.resolve()),
        'bpm': grid.get('bpm'),
        'time_signature': grid.get('time_signature'),
        'key_fifths': grid.get('key_fifths', 0),
        'first_downbeat': grid.get('first_downbeat', 0.0),
        'tempo_changes': grid.get('tempo_changes', []),
        'meter_changes': grid.get('meter_changes', []),
        'key_changes': grid.get('key_changes', []),
        'chunk_count': len(chunks_meta),
        'audition_guide': (
            'Click channel dynamically tracks every tempo_change, meter_change, and anchor timestamp. '
            'Listen to click_wav (L=bass, R=click), oct12_wav (L=+12st bass) for dark low notes, '
            'and inspect cqt_png (amber lines highlight tempo/meter/key changes).'
        ),
        'chunks': chunks_meta,
    }
    manifest_path = a.out_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(f'{manifest_path}: generated {len(chunks_meta)} dynamic multimodal audition chunks (bars {lo_bar}..{hi_bar})')


if __name__ == '__main__':
    main()
