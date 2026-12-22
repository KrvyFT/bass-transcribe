#!/usr/bin/env python3
"""Slice isolated bass into 8-bar multimodal audition packets for listening + CQT visual inspection:
- bars_XXX_YYY_click.wav : Stereo (L = isolated bass, R = bar/beat click + optional light mix)
- bars_XXX_YYY_oct12.wav : Stereo (L = +12 semitone octave-up bass for clear low-end pitch check, R = click)
- bars_XXX_YYY_cqt.png   : High-res RMS envelope + CQT spectrogram + beat/16th grid + pYIN overlay (Pillow, no matplotlib)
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

NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
OPEN_STRINGS = {23: 'B0(23)', 26: 'D1(26)', 28: 'E1(28)', 33: 'A1(33)', 38: 'D2(38)', 43: 'G2(43)', 55: 'G3(55)'}


def midi_label(m: int) -> str:
    return OPEN_STRINGS.get(m, f'{NOTE_NAMES[m % 12]}{m // 12 - 1}({m})')


def build_colormap():
    import numpy as np
    # Inferno-style 256-entry RGB LUT: black -> deep blue -> magenta -> orange -> bright yellow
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


def synth_click_track(n_samples: int, sr: int, start_sec: float, bar_events: list[tuple[float, bool]]) -> 'numpy.ndarray':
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
    bar_lines: list[tuple[int, float]],
    beat_times: list[float],
    sub16_times: list[float],
    silence_db: float,
    out_png: Path,
    lut,
) -> None:
    import librosa, numpy as np
    from PIL import Image, ImageDraw

    W_LEFT, W_PLOT, W_RIGHT = 68, 1440, 20
    H_TOP, H_ENV, H_GAP, H_CQT, H_BOT = 26, 100, 14, 432, 28
    W = W_LEFT + W_PLOT + W_RIGHT
    H = H_TOP + H_ENV + H_GAP + H_CQT + H_BOT

    hop = 128
    midi_min, midi_max = 23, 71  # B0 to B4 (48 semitones)
    bins_per_octave = 24
    n_bins = (midi_max - midi_min) * 2
    fmin = float(librosa.midi_to_hz(midi_min))
    cqt = np.abs(librosa.cqt(y_seg, sr=sr, hop_length=hop, fmin=fmin, n_bins=n_bins, bins_per_octave=bins_per_octave))
    cqt_db = librosa.amplitude_to_db(np.maximum(cqt, 1e-8), ref=float(np.max(cqt)) if np.max(cqt) > 0 else 1.0)
    norm_img = np.clip((cqt_db + 58.0) / 58.0, 0.0, 1.0)
    # Flip vertically so high pitch is at top
    norm_img = norm_img[::-1, :]
    idx_img = (norm_img * 255.0).astype(np.uint8)
    rgb_cqt = lut[idx_img]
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

    # RMS envelope in top panel
    rms = librosa.feature.rms(y=y_seg, frame_length=512, hop_length=hop, center=True)[0]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-10), ref=float(np.max(rms)) if np.max(rms) > 0 else 1.0)
    rms_t = seg_start + librosa.frames_to_time(np.arange(len(rms_db)), sr=sr, hop_length=hop)
    env_top, env_bot = H_TOP, H_TOP + H_ENV
    draw.rectangle([W_LEFT, env_top, W_LEFT + W_PLOT - 1, env_bot], outline=(55, 60, 78))

    def y_of_db(db_val: float) -> int:
        frac = 1.0 - np.clip((db_val + 55.0) / 55.0, 0.0, 1.0)
        return env_top + int(round(frac * (H_ENV - 1)))

    # Shade silent/rest frames in envelope panel
    gate_y = y_of_db(min(-12.0, max(-50.0, silence_db)))
    draw.line([(W_LEFT, gate_y), (W_LEFT + W_PLOT - 1, gate_y)], fill=(140, 70, 70), width=1)
    draw.text((6, gate_y - 6), 'gate', fill=(190, 110, 110))
    draw.text((6, env_top + 2), 'RMS dB', fill=(180, 190, 210))

    pts = [(x_of(float(t)), y_of_db(float(v))) for t, v in zip(rms_t, rms_db) if seg_start <= t <= seg_end]
    if len(pts) >= 2:
        draw.line(pts, fill=(90, 220, 165), width=2)

    # 16th-note subtle ticks at top/bottom of CQT
    cqt_top = H_TOP + H_ENV + H_GAP
    cqt_bot = cqt_top + H_CQT - 1
    for t in sub16_times:
        if seg_start <= t <= seg_end:
            x = x_of(t)
            draw.line([(x, cqt_top), (x, cqt_top + 8)], fill=(75, 85, 110), width=1)
            draw.line([(x, cqt_bot - 8), (x, cqt_bot)], fill=(75, 85, 110), width=1)

    # Quarter-note beat vertical lines
    for t in beat_times:
        if seg_start <= t <= seg_end:
            x = x_of(t)
            for y0 in range(cqt_top, cqt_bot, 8):
                draw.line([(x, y0), (x, min(cqt_bot, y0 + 4))], fill=(95, 115, 150), width=1)
            draw.line([(x, env_top), (x, env_bot)], fill=(50, 60, 80), width=1)

    # Bar downbeat lines + bar labels
    for bar_num, t in bar_lines:
        if seg_start - 1e-3 <= t <= seg_end + 1e-3:
            x = x_of(max(seg_start, min(seg_end, t)))
            draw.line([(x, env_top), (x, cqt_bot)], fill=(70, 235, 255), width=2)
            draw.text((x + 4, 6), f'Bar {bar_num}', fill=(120, 245, 255))
            draw.text((x + 4, cqt_bot + 6), f'M{bar_num} ({t:.2f}s)', fill=(160, 200, 220))

    # Horizontal pitch lines (every semitone subtle, open strings highlighted)
    for m in range(midi_min, midi_max + 1):
        y_px = y_of_midi(m)
        if m in OPEN_STRINGS:
            for x0 in range(W_LEFT, W_LEFT + W_PLOT, 10):
                draw.line([(x0, y_px), (min(W_LEFT + W_PLOT - 1, x0 + 5), y_px)], fill=(130, 185, 255), width=1)
            draw.text((4, y_px - 6), midi_label(m), fill=(185, 215, 255))
        elif m % 12 == 0:
            draw.line([(W_LEFT, y_px), (W_LEFT + W_PLOT - 1, y_px)], fill=(60, 70, 95), width=1)
            draw.text((4, y_px - 6), midi_label(m), fill=(130, 140, 165))

    # Overlay pYIN f0 contour dots in cyan-green so octave jumps to 2nd harmonic are visually obvious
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

    bpm = float(grid['bpm'])
    meter = grid['time_signature']
    anchor = float(grid['first_downbeat'])
    pickup_beats = float(grid.get('pickup_beats', 0.0) or 0.0)
    silence_db = float(grid.get('silence_gate_db', -38.0))
    quarter_sec = 60.0 / bpm
    quarters_per_bar = meter[0] * 4.0 / meter[1]
    bar_sec = quarter_sec * quarters_per_bar

    total_full_bars = max(1, int(math.ceil((dur - anchor) / bar_sec)))
    has_pickup = anchor > 0.08 and (pickup_beats > 0 or any(h.get('start', 1e9) < anchor - 0.04 for h in grid.get('pitch_hints', [])))
    min_bar = 0 if has_pickup else 1
    lo_bar, hi_bar = parse_bar_range(a.bars, min_bar, total_full_bars)

    def bar_start_time(b_num: int) -> float:
        if b_num == 0:
            return max(0.0, anchor - pickup_beats * quarter_sec) if pickup_beats > 0 else 0.0
        return anchor + (b_num - 1) * bar_sec

    def bar_end_time(b_num: int) -> float:
        if b_num == 0:
            return anchor
        return min(dur, anchor + b_num * bar_sec)

    lut = build_colormap()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    chunks_meta = []

    cur = lo_bar
    while cur <= hi_bar:
        if cur == 0 and lo_bar == 0:
            end_b = min(hi_bar, max(1, a.chunk_bars))
        else:
            end_b = min(hi_bar, cur + a.chunk_bars - 1)

        t0 = max(0.0, bar_start_time(cur))
        t1 = min(dur, bar_end_time(end_b))
        if t1 - t0 < 0.05:
            break

        s0, s1 = int(round(t0 * sr)), min(len(y_bass), int(round(t1 * sr)))
        seg_bass = y_bass[s0:s1]

        # Collect bar downbeats, quarter beats, and 16th ticks inside [t0, t1]
        bar_lines: list[tuple[int, float]] = []
        click_events: list[tuple[float, bool]] = []
        beat_times: list[float] = []
        sub16_times: list[float] = []

        for b_num in range(cur, end_b + 1):
            bs = bar_start_time(b_num)
            be = bar_end_time(b_num)
            if t0 - 1e-3 <= bs <= t1 + 1e-3:
                bar_lines.append((b_num, bs))
            if b_num == 0:
                # Beats leading up to anchor backwards
                n_q = int(math.ceil((be - bs) / quarter_sec))
                for q in range(n_q + 1):
                    bt = be - q * quarter_sec
                    if bs - 1e-3 <= bt < be - 1e-3:
                        click_events.append((bt, False))
                        beat_times.append(bt)
                        for s16 in range(1, 4):
                            st = bt + s16 * (quarter_sec / 4.0)
                            if st < be:
                                sub16_times.append(st)
            else:
                n_beats = int(round(quarters_per_bar)) if abs(quarters_per_bar - round(quarters_per_bar)) < 1e-6 else meter[0]
                step_sec = bar_sec / max(1, n_beats)
                for bi in range(n_beats):
                    bt = bs + bi * step_sec
                    if t0 - 1e-3 <= bt <= t1 + 1e-3:
                        click_events.append((bt, bi == 0))
                        beat_times.append(bt)
                    for s16 in range(1, 4):
                        st = bt + s16 * (step_sec / 4.0)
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
        stereo_click = np.stack([seg_bass, click_ch], axis=1)
        sf.write(str(click_wav), stereo_click, sr, subtype='PCM_16')

        oct_wav = None
        if not a.no_octave:
            oct_wav = a.out_dir / f'{tag}_oct12.wav'
            pad_n = min(int(0.08 * sr), s0, len(y_bass) - s1)
            padded = y_bass[s0 - pad_n : s1 + pad_n] if pad_n > 0 else seg_bass
            shifted = librosa.effects.pitch_shift(padded, sr=sr, n_steps=12.0)
            if pad_n > 0:
                shifted = shifted[pad_n : pad_n + len(seg_bass)]
            else:
                shifted = shifted[: len(seg_bass)]
            sh_peak = float(np.max(np.abs(shifted)))
            if sh_peak > 1e-8:
                shifted = (shifted / sh_peak * 0.80).astype(np.float32)
            stereo_oct = np.stack([shifted, click_ch], axis=1)
            sf.write(str(oct_wav), stereo_oct, sr, subtype='PCM_16')

        cqt_png = a.out_dir / f'{tag}_cqt.png'
        render_cqt_png(seg_bass, sr, t0, t1, bar_lines, beat_times, sub16_times, silence_db, cqt_png, lut)

        chunk_hints = [
            h for h in grid.get('pitch_hints', []) if h['end'] > t0 + 0.01 and h['start'] < t1 - 0.01
        ]
        chunk_ghosts = [
            g for g in grid.get('percussive_ghost_hints', []) if g['end'] > t0 + 0.01 and g['start'] < t1 - 0.01
        ]
        chunks_meta.append(
            {
                'id': tag,
                'bar_start': cur,
                'bar_end': end_b,
                'start_seconds': round(t0, 4),
                'end_seconds': round(t1, 4),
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
        'bpm': bpm,
        'time_signature': meter,
        'first_downbeat': anchor,
        'pickup_beats': pickup_beats,
        'chunk_count': len(chunks_meta),
        'audition_guide': (
            'Listen to click_wav (L=bass, R=bar/beat click) for groove, rests, and articulations; '
            'listen to oct12_wav (L=+12st bass) when low B0-A1 pitch is dark/ambiguous; '
            'inspect cqt_png for exact 16th-note attacks, silence gate rests, and fundamental vs 2nd-harmonic octave checks.'
        ),
        'chunks': chunks_meta,
    }
    manifest_path = a.out_dir / 'manifest.json'
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    print(f'{manifest_path}: generated {len(chunks_meta)} multimodal audition chunks (bars {lo_bar}..{hi_bar})')


if __name__ == '__main__':
    main()
