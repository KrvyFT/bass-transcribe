#!/usr/bin/env python3
"""Zero-SoundFont bass synthesizer & stereo A/B verification tool for gpt6.3a auditory closed-loop review.

1. Synthesizes work/events.json directly with a harmonic electric bass model (slides, slap/pop, ghost, staccato, chords).
2. Aligns synthesized audio against work/bass.wav using --grid / --downbeat.
3. Exports stereo A/B WAVs (Left = original isolated bass, Right = synthesized score + light beat click),
   both full-track and 8-bar chunks so gpt6.3a can hear pitch clashes, octave mismatches, or rest bleed instantly.
4. Outputs an objective per-measure acoustic discrepancy report (missed attacks, sustain over silence, pitch clashes).
"""
import argparse, json, math, os, sys, wave
from fractions import Fraction
from pathlib import Path


def _ensure_audio_venv() -> None:
    try:
        import librosa, numpy, soundfile  # noqa: F401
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

D = 960


def _ticks(n) -> int:
    return int(Fraction(str(n)).limit_denominator(960) * D)


def write_wav_pcm16(path: Path, data, sr: int) -> None:
    import numpy as np
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(data, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    n_ch = 1 if pcm.ndim == 1 else pcm.shape[1]
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(n_ch)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def build_score_schedule(obj: dict, anchor_sec: float = 0.0):
    """Map measures, beats, and events to absolute seconds (measure 1 downbeat = anchor_sec)."""
    bpm0 = float(obj['bpm'])
    sig0 = obj['time_signature']
    pickup_beats = float(obj.get('pickup_beats', 0.0) or 0.0)
    pickup_ticks = _ticks(pickup_beats) if pickup_beats > 0 else 0

    meters = {1: sig0}
    for c in obj.get('meter_changes', []):
        meters[int(c['measure'])] = c['time_signature']
    tempos = {1: bpm0}
    for c in obj.get('tempo_changes', []):
        tempos[int(c['measure'])] = float(c['bpm'])

    events = obj.get('events', [])
    max_m = max(
        [1, int(obj.get('measure_count', 0)), *meters, *tempos]
        + [int(e['measure']) for e in events if int(e['measure']) >= 1]
    )

    # Measure 1 starts at tick = pickup_ticks, which corresponds to time = anchor_sec
    starts = [0]
    m_nums = []
    sigs = []
    bpms = []
    cur_sig = sig0
    cur_bpm = bpm0
    if pickup_ticks > 0:
        m_nums.append(0)
        sigs.append(sig0)
        bpms.append(bpm0)
        starts.append(pickup_ticks)

    for m in range(1, max_m + 1):
        cur_sig = meters.get(m, cur_sig)
        cur_bpm = tempos.get(m, cur_bpm)
        m_nums.append(m)
        sigs.append(cur_sig)
        bpms.append(cur_bpm)
        starts.append(starts[-1] + _ticks(Fraction(cur_sig[0] * 4, cur_sig[1])))

    # Compute exact start/end seconds for each measure relative to measure 1 = anchor_sec
    m_to_idx = {m: i for i, m in enumerate(m_nums)}
    m1_idx = m_to_idx[1]
    bar_sec_starts = [0.0] * (len(m_nums) + 1)
    bar_sec_starts[m1_idx] = anchor_sec
    for i in range(m1_idx, len(m_nums)):
        dur_quarters = (starts[i + 1] - starts[i]) / D
        bar_sec_starts[i + 1] = bar_sec_starts[i] + dur_quarters * (60.0 / bpms[i])
    for i in range(m1_idx - 1, -1, -1):
        dur_quarters = (starts[i + 1] - starts[i]) / D
        bar_sec_starts[i] = bar_sec_starts[i + 1] - dur_quarters * (60.0 / bpms[i])

    def tick_to_sec(tk: int) -> float:
        # Piecewise linear across measures
        if tk <= 0:
            q = tk / D
            return bar_sec_starts[0] + q * (60.0 / bpms[0])
        for i in range(len(m_nums)):
            if starts[i] <= tk < starts[i + 1]:
                frac = (tk - starts[i]) / max(1, starts[i + 1] - starts[i])
                return bar_sec_starts[i] + frac * (bar_sec_starts[i + 1] - bar_sec_starts[i])
        over_q = (tk - starts[-1]) / D
        return bar_sec_starts[-1] + over_q * (60.0 / bpms[-1])

    scheduled = []
    for e in events:
        m = int(e['measure'])
        idx = m_to_idx[m]
        st_tk = starts[idx] + _ticks(Fraction(str(e['beat'])) - 1)
        en_tk = st_tk + _ticks(e['duration'])
        scheduled.append(
            dict(
                e,
                start_tick=st_tk,
                end_tick=en_tk,
                start_sec=tick_to_sec(st_tk),
                end_sec=tick_to_sec(en_tk),
            )
        )
    scheduled.sort(key=lambda x: (x['start_tick'], x['midi']))

    # Link previous note on same string for slide pitch-glide synthesis
    prev_by_str: dict[int, dict] = {}
    for ev in scheduled:
        st = ev.get('string')
        tk = ev.get('tech', 'normal')
        if tk in ('slide_up', 'slide_down') and st in prev_by_str:
            prv = prev_by_str[st]
            if abs(prv['end_tick'] - ev['start_tick']) <= 30:
                ev['_glide_from_midi'] = prv['midi']
        if st is not None:
            prev_by_str[st] = ev

    bars_info = []
    for i, m in enumerate(m_nums):
        bars_info.append(
            {
                'measure': m,
                'start_sec': bar_sec_starts[i],
                'end_sec': bar_sec_starts[i + 1],
                'sig': sigs[i],
                'bpm': bpms[i],
            }
        )
    return bars_info, scheduled


def synth_bass_track(bars_info: list[dict], scheduled: list[dict], total_sec: float, sr: int = 22050, with_click: bool = False):
    import numpy as np

    n_total = max(int(round(total_sec * sr)) + 1, sr)
    audio = np.zeros(n_total, dtype=np.float32)
    rng = np.random.default_rng(42)

    for ev in scheduled:
        t0 = ev['start_sec']
        t1 = ev['end_sec']
        if t1 <= 0.0 or t0 >= total_sec:
            continue
        tk = ev.get('tech', 'normal')
        dur = max(0.02, t1 - t0)
        eff_dur = (
            min(dur, 0.055) if tk == 'ghost'
            else dur * 0.52 if tk == 'staccato'
            else dur * 0.96
        )
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(n_total, int(round((t0 + eff_dur + 0.015) * sr)))
        n = s1 - s0
        if n < 16:
            continue
        t = np.arange(n, dtype=np.float32) / sr

        if tk == 'ghost':
            # Percussive muted string thump
            f_proxy = 440.0 * (2.0 ** ((ev['midi'] - 69.0) / 12.0))
            noise = rng.standard_normal(n).astype(np.float32)
            # Simple 3-tap lowpass smoothing on noise
            noise = np.convolve(noise, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode='same')
            env = np.exp(-t * 65.0) * np.minimum(1.0, t / 0.003)
            wave_seg = 0.42 * (0.65 * noise + 0.35 * np.sin(2.0 * math.pi * f_proxy * t)) * env
            audio[s0:s1] += wave_seg.astype(np.float32)
            continue

        f_target = 440.0 * (2.0 ** ((ev['midi'] - 69.0) / 12.0))
        freq = np.full(n, f_target, dtype=np.float32)

        if '_glide_from_midi' in ev:
            f_from = 440.0 * (2.0 ** ((ev['_glide_from_midi'] - 69.0) / 12.0))
            glide_len = min(n, max(16, int(0.085 * sr), n // 3))
            ratio = np.linspace(0.0, 1.0, glide_len, dtype=np.float32)
            freq[:glide_len] = f_from * ((f_target / f_from) ** ratio)
        elif tk in ('slide_in_up', 'slide_in_down'):
            semi = -2.0 if tk == 'slide_in_up' else 2.0
            f_from = f_target * (2.0 ** (semi / 12.0))
            glide_len = min(n, max(16, int(0.065 * sr)))
            ratio = np.linspace(0.0, 1.0, glide_len, dtype=np.float32)
            freq[:glide_len] = f_from * ((f_target / f_from) ** ratio)

        if tk in ('slide_out_down', 'slide_out_up') and n > 32:
            semi = -2.5 if tk == 'slide_out_down' else 2.5
            f_to = f_target * (2.0 ** (semi / 12.0))
            g_start = (n * 2) // 3
            ratio = np.linspace(0.0, 1.0, n - g_start, dtype=np.float32)
            freq[g_start:] = f_target * ((f_to / f_target) ** ratio)

        if tk == 'vibrato':
            freq = freq * (1.0 + 0.008 * np.sin(2.0 * math.pi * 5.5 * t))

        phase = np.cumsum(2.0 * math.pi * freq / sr, dtype=np.float64)
        # Rich electric bass harmonic spectrum so fundamentals AND octaves are crystal clear
        bright = 1.45 if tk in ('slap', 'pop', 'accent') else (0.75 if tk == 'palm_mute' else 1.0)
        harm_decay = np.exp(-t * (6.5 if tk == 'palm_mute' else 3.2))
        sig = (
            1.00 * np.sin(phase)
            + 0.75 * np.sin(2.0 * phase)
            + 0.38 * bright * harm_decay * np.sin(3.0 * phase)
            + 0.18 * bright * harm_decay * np.sin(4.0 * phase)
            + (0.12 * harm_decay * np.sin(5.0 * phase) if tk in ('slap', 'pop') else 0.0)
        ).astype(np.float32)

        atk = 0.004 if tk in ('slap', 'pop') else (0.012 if tk in ('hammer', 'pull') else 0.006)
        env = np.minimum(1.0, t / atk) * np.exp(-t * (2.4 if tk == 'palm_mute' else 0.85))
        rel_samples = min(n // 3, max(8, int(0.014 * sr)))
        env[-rel_samples:] *= np.linspace(1.0, 0.0, rel_samples, dtype=np.float32)
        gain = 0.50 if tk in ('slap', 'pop', 'accent') else (0.36 if tk in ('hammer', 'pull') else 0.42)
        audio[s0:s1] += (sig * env * gain).astype(np.float32)

    peak = float(np.max(np.abs(audio)))
    if peak > 1e-8:
        audio = (audio / peak * 0.78).astype(np.float32)

    if with_click:
        dur_hi = int(0.022 * sr)
        dur_lo = int(0.016 * sr)
        t_hi = np.arange(dur_hi, dtype=np.float32) / sr
        t_lo = np.arange(dur_lo, dtype=np.float32) / sr
        b_hi = 0.24 * np.sin(2.0 * math.pi * 1760.0 * t_hi) * np.exp(-t_hi * 120.0)
        b_lo = 0.13 * np.sin(2.0 * math.pi * 880.0 * t_lo) * np.exp(-t_lo * 150.0)
        for b in bars_info:
            if b['measure'] < 1:
                continue
            quarters = b['sig'][0] * 4.0 / b['sig'][1]
            n_beats = max(1, int(round(quarters)))
            step = (b['end_sec'] - b['start_sec']) / n_beats
            for bi in range(n_beats):
                bt = b['start_sec'] + bi * step
                idx = int(round(bt * sr))
                burst = b_hi if bi == 0 else b_lo
                if 0 <= idx < n_total:
                    end_i = min(n_total, idx + len(burst))
                    audio[idx:end_i] += burst[: end_i - idx]
        audio = np.clip(audio, -0.98, 0.98)

    return audio


def analyze_discrepancies(y_orig, sr: int, bars_info: list[dict], scheduled: list[dict], silence_db: float):
    """Compare original isolated bass against score events measure-by-measure."""
    import librosa, numpy as np

    hop = 256
    rms = librosa.feature.rms(y=y_orig, frame_length=1024, hop_length=hop, center=True)[0]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-10), ref=float(np.max(rms)) if np.max(rms) > 0 else 1.0)
    frame_t = librosa.frames_to_time(np.arange(len(rms_db)), sr=sr, hop_length=hop)

    # Pitch trace at 11025Hz for semitone/octave clash detection
    sr_p = 11025
    y_p = librosa.resample(y_orig, orig_sr=sr, target_sr=sr_p)
    f0_l, prob_l, t_l = [], [], []
    chunk = sr_p * 20
    pad = 4096
    for st in range(0, len(y_p), chunk):
        sp = min(st + chunk, len(y_p))
        lo, hi = max(0, st - pad), min(len(y_p), sp + pad)
        f0, _, pr = librosa.pyin(y_p[lo:hi], fmin=29.0, fmax=440.0, sr=sr_p, frame_length=2048, hop_length=128, fill_na=np.nan)
        tp = lo / sr_p + librosa.frames_to_time(np.arange(len(f0)), sr=sr_p, hop_length=128)
        keep = (tp >= st / sr_p) & (tp < sp / sr_p)
        f0_l.extend(f0[keep])
        prob_l.extend(pr[keep])
        t_l.extend(tp[keep])
    f0_arr = np.asarray(f0_l)
    prob_arr = np.asarray(prob_l)
    tp_arr = np.asarray(t_l)

    # Build frame-level score occupancy mask on frame_t
    score_active = np.zeros(len(frame_t), dtype=bool)
    for ev in scheduled:
        eff_end = ev['start_sec'] + (
            min(ev['end_sec'] - ev['start_sec'], 0.08) if ev.get('tech') == 'ghost'
            else (ev['end_sec'] - ev['start_sec']) * (0.55 if ev.get('tech') == 'staccato' else 0.95)
        )
        score_active |= (frame_t >= ev['start_sec'] - 0.025) & (frame_t <= eff_end + 0.025)

    bar_reports = []
    for b in bars_info:
        b0, b1 = b['start_sec'], b['end_sec']
        if b1 <= 0.0 or b0 >= len(y_orig) / sr:
            continue
        f_mask = (frame_t >= max(0.0, b0)) & (frame_t < b1)
        if not f_mask.any():
            continue
        aud_act = rms_db[f_mask] >= (silence_db + 5.5)
        aud_sil = rms_db[f_mask] <= (silence_db - 1.5)
        sc_act = score_active[f_mask]

        missed_ratio = float(np.mean(aud_act & (~sc_act)))
        bleed_ratio = float(np.mean(sc_act & aud_sil))

        # Check pitch alignment for non-ghost notes inside this measure
        bar_evs = [
            e for e in scheduled
            if e['measure'] == b['measure'] and e.get('tech', 'normal') != 'ghost'
        ]
        pitch_flags = []
        for ev in bar_evs:
            pm = (
                (tp_arr >= ev['start_sec'] + 0.025)
                & (tp_arr <= ev['end_sec'] - 0.01)
                & np.isfinite(f0_arr)
                & (prob_arr >= 0.25)
            )
            if np.sum(pm) < 2:
                continue
            med_midi = float(librosa.hz_to_midi(float(np.median(f0_arr[pm]))))
            diff = round(med_midi - ev['midi'], 1)
            # Flag non-zero semitone clash (ignoring +12st harmonic lock unless persistent, still note octave diff)
            pc_diff = abs((round(med_midi) - ev['midi']) % 12)
            pc_diff = min(pc_diff, 12 - pc_diff)
            if pc_diff >= 1:
                pitch_flags.append(
                    f'beat {ev["beat"]}: score MIDI {ev["midi"]} vs audio pYIN ~{round(med_midi)} ({diff:+.1f} st)'
                )
            elif abs(abs(diff) - 12.0) <= 1.2 and round(med_midi) < ev['midi']:
                pitch_flags.append(
                    f'beat {ev["beat"]}: score MIDI {ev["midi"]} may be +1 octave too high (audio fundamental ~{round(med_midi)})'
                )

        issues = []
        if missed_ratio >= 0.18:
            issues.append(f'audible bass during notated rest ({missed_ratio * 100:.0f}% of bar)')
        if bleed_ratio >= 0.22:
            issues.append(f'score sustains across audio silence ({bleed_ratio * 100:.0f}% of bar)')
        issues.extend(pitch_flags)

        severity = round(missed_ratio * 2.0 + bleed_ratio * 1.5 + 0.6 * len(pitch_flags), 3)
        if issues:
            bar_reports.append(
                {
                    'measure': b['measure'],
                    'start_seconds': round(b0, 3),
                    'end_seconds': round(b1, 3),
                    'severity': severity,
                    'missed_audio_ratio': round(missed_ratio, 3),
                    'rest_bleed_ratio': round(bleed_ratio, 3),
                    'issues': issues,
                }
            )

    bar_reports.sort(key=lambda x: (-x['severity'], x['measure']))
    return bar_reports


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('events', type=Path, help='Verified work/events.json')
    p.add_argument('--bass', type=Path, help='Original isolated bass WAV (defaults to source in --grid if present)')
    p.add_argument('--grid', type=Path, default=Path('work/grid.json'), help='work/grid.json for downbeat alignment')
    p.add_argument('--downbeat', type=float, help='Override measure 1 first downbeat in seconds')
    p.add_argument('--out-dir', type=Path, default=Path('work/ab'), help='Output directory for stereo A/B chunks & report')
    p.add_argument('--chunk-bars', type=int, default=8, help='Bars per stereo A/B verification chunk')
    p.add_argument('--bars', help='Optional bar range to render, e.g. 1-16')
    a = p.parse_args()

    obj = json.loads(a.events.read_text())
    if isinstance(obj, list):
        obj = {'events': obj}

    grid = json.loads(a.grid.read_text()) if a.grid and a.grid.is_file() else {}
    anchor = a.downbeat if a.downbeat is not None else float(grid.get('first_downbeat', 0.0))
    silence_db = float(grid.get('silence_gate_db', -38.0))
    bass_path = a.bass or (Path(grid['source']) if grid.get('source') else None)

    bars_info, scheduled = build_score_schedule(obj, anchor_sec=anchor)
    score_end = max([b['end_sec'] for b in bars_info] + [0.5])

    sr = 22050
    a.out_dir.mkdir(parents=True, exist_ok=True)

    if bass_path and bass_path.is_file():
        import librosa, numpy as np
        y_orig, _ = librosa.load(str(bass_path), sr=sr, mono=True)
        peak = float(np.max(np.abs(y_orig)))
        if peak > 1e-8:
            y_orig = (y_orig / peak * 0.78).astype(np.float32)
        total_sec = max(len(y_orig) / sr, score_end)
        y_synth = synth_bass_track(bars_info, scheduled, total_sec, sr=sr, with_click=True)
        if len(y_orig) < len(y_synth):
            y_orig_pad = np.pad(y_orig, (0, len(y_synth) - len(y_orig)))
        else:
            y_orig_pad = y_orig[: len(y_synth)]

        full_ab = a.out_dir / 'full_ab_stereo.wav'
        write_wav_pcm16(full_ab, np.stack([y_orig_pad, y_synth], axis=1), sr)

        # Slice 8-bar stereo A/B chunks
        m_list = [b['measure'] for b in bars_info]
        lo_m, hi_m = min(m_list), max(m_list)
        if a.bars:
            if '-' in a.bars:
                s_lo, s_hi = a.bars.split('-', 1)
                lo_m, hi_m = max(lo_m, int(s_lo)), min(hi_m, int(s_hi))
            else:
                lo_m = hi_m = int(a.bars)

        b_map = {b['measure']: b for b in bars_info}
        chunk_files = []
        cur = lo_m
        while cur <= hi_m:
            end_b = min(hi_m, max(1, a.chunk_bars) if (cur == 0 and lo_m == 0) else (cur + a.chunk_bars - 1))
            if cur in b_map and end_b in b_map:
                t0 = max(0.0, b_map[cur]['start_sec'])
                t1 = min(total_sec, b_map[end_b]['end_sec'])
                s0, s1 = int(round(t0 * sr)), int(round(t1 * sr))
                if s1 > s0 + 16:
                    c_path = a.out_dir / f'bars_{cur:03d}_{end_b:03d}_ab.wav'
                    write_wav_pcm16(c_path, np.stack([y_orig_pad[s0:s1], y_synth[s0:s1]], axis=1), sr)
                    chunk_files.append(
                        {'bars': f'{cur}-{end_b}', 'start_seconds': round(t0, 3), 'end_seconds': round(t1, 3), 'ab_wav': str(c_path)}
                    )
            cur = end_b + 1

        flagged = analyze_discrepancies(y_orig, sr, bars_info, scheduled, silence_db)
        report = {
            'bass_source': str(bass_path.resolve()),
            'first_downbeat': anchor,
            'full_ab_stereo_wav': str(full_ab),
            'channel_layout': 'Left = original isolated bass, Right = synthesized score + subtle beat click',
            'ab_chunks': chunk_files,
            'flagged_measure_count': len(flagged),
            'flagged_measures': flagged,
        }
        rep_path = a.out_dir / 'report.json'
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        print(f'{full_ab} ({len(chunk_files)} stereo A/B chunks in {a.out_dir})')
        if flagged:
            print(f'Acoustic A/B check flagged {len(flagged)} measure(s) to re-listen:')
            for item in flagged[:10]:
                print(f'  M{item["measure"]} ({item["start_seconds"]:.2f}-{item["end_seconds"]:.2f}s): {"; ".join(item["issues"])}')
        else:
            print('Acoustic A/B check: 0 flagged measures (still verify key sections by ear in stereo A/B chunks).')
    else:
        # Standalone synthesis preview when original bass WAV is not passed
        y_synth = synth_bass_track(bars_info, scheduled, score_end + 0.2, sr=sr, with_click=False)
        preview = a.out_dir / 'synth_preview.wav'
        write_wav_pcm16(preview, y_synth, sr)
        print(f'{preview}: standalone synthesized bass preview ({score_end:.2f}s)')


if __name__ == '__main__':
    main()
