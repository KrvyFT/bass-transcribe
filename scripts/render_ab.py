#!/usr/bin/env python3
"""Zero-SoundFont bass synthesizer & stereo A/B verification tool for gpt6.3a auditory closed-loop review.

Supports multi-tempo (tempo_changes with optional at_seconds anchors), multi-meter (meter_changes),
multi-key (key_changes), and pickup bars via shared timeline.py.
Also emits sync_points_44100 in report.json for Guitar Pro 8 BackingTrack alignment.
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
sys.path.insert(0, str(Path(__file__).resolve().parent))
import timeline as tl  # noqa: E402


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
    bars_info = tl.build_timeline(obj, default_anchor_sec=anchor_sec)
    b_map = {b['measure']: b for b in bars_info}

    scheduled = []
    for e in obj.get('events', []):
        m = int(e['measure'])
        b = b_map[m]
        st_tk = b['start_tick'] + tl.ticks(Fraction(str(e['beat'])) - 1)
        en_tk = st_tk + tl.ticks(e['duration'])
        scheduled.append(
            dict(
                e,
                start_tick=st_tk,
                end_tick=en_tk,
                start_sec=tl.tick_to_sec(st_tk, bars_info),
                end_sec=tl.tick_to_sec(en_tk, bars_info),
            )
        )
    scheduled.sort(key=lambda x: (x['start_tick'], x['midi']))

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
        eff_dur = min(dur, 0.055) if tk == 'ghost' else (dur * 0.52 if tk == 'staccato' else dur * 0.96)
        s0 = max(0, int(round(t0 * sr)))
        s1 = min(n_total, int(round((t0 + eff_dur + 0.015) * sr)))
        n = s1 - s0
        if n < 16:
            continue
        t = np.arange(n, dtype=np.float32) / sr

        if tk == 'ghost':
            f_proxy = 440.0 * (2.0 ** ((ev['midi'] - 69.0) / 12.0))
            noise = rng.standard_normal(n).astype(np.float32)
            noise = np.convolve(noise, np.array([0.25, 0.5, 0.25], dtype=np.float32), mode='same')
            env = np.exp(-t * 65.0) * np.minimum(1.0, t / 0.003)
            audio[s0:s1] += (0.42 * (0.65 * noise + 0.35 * np.sin(2.0 * math.pi * f_proxy * t)) * env).astype(np.float32)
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
            if b['sig'][1] == 8 and b['sig'][0] >= 6 and b['sig'][0] % 3 == 0:
                n_beats = b['sig'][0] // 3
            else:
                n_beats = max(1, int(round(b['quarters'])))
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


def analyze_discrepancies(
    y_orig,
    sr: int,
    bars_info: list[dict],
    scheduled: list[dict],
    silence_db: float,
    cache_path: Path | None = None,
    bar_filter: tuple[int, int] | None = None,
):
    import librosa, numpy as np

    hop = 256
    sr_p = 11025
    cached = None
    if cache_path and cache_path.is_file():
        try:
            z = np.load(str(cache_path))
            if int(z['sr']) == sr and int(z['orig_len']) == len(y_orig):
                cached = z
        except Exception:
            cached = None

    if cached is not None:
        rms_db = cached['rms_db']
        frame_t = cached['frame_t']
        f0_arr = cached['f0_arr']
        prob_arr = cached['prob_arr']
        tp_arr = cached['tp_arr']
    else:
        rms = librosa.feature.rms(y=y_orig, frame_length=1024, hop_length=hop, center=True)[0]
        rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-10), ref=float(np.max(rms)) if np.max(rms) > 0 else 1.0)
        frame_t = librosa.frames_to_time(np.arange(len(rms_db)), sr=sr, hop_length=hop)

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
        f0_arr, prob_arr, tp_arr = np.asarray(f0_l), np.asarray(prob_l), np.asarray(t_l)
        if cache_path is not None:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    str(cache_path),
                    sr=np.array(sr),
                    orig_len=np.array(len(y_orig)),
                    rms_db=rms_db,
                    frame_t=frame_t,
                    f0_arr=f0_arr,
                    prob_arr=prob_arr,
                    tp_arr=tp_arr,
                )
            except Exception:
                pass

    score_active = np.zeros(len(frame_t), dtype=bool)
    for ev in scheduled:
        eff_end = ev['start_sec'] + (
            min(ev['end_sec'] - ev['start_sec'], 0.08) if ev.get('tech') == 'ghost'
            else (ev['end_sec'] - ev['start_sec']) * (0.55 if ev.get('tech') == 'staccato' else 0.95)
        )
        score_active |= (frame_t >= ev['start_sec'] - 0.025) & (frame_t <= eff_end + 0.025)

    bar_reports = []
    for b in bars_info:
        if bar_filter is not None and not (bar_filter[0] <= b['measure'] <= bar_filter[1]):
            continue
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

        bar_evs = [e for e in scheduled if e['measure'] == b['measure'] and e.get('tech', 'normal') != 'ghost']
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
            pc_diff = abs((round(med_midi) - ev['midi']) % 12)
            pc_diff = min(pc_diff, 12 - pc_diff)
            if pc_diff >= 1:
                pitch_flags.append(f'beat {ev["beat"]}: score MIDI {ev["midi"]} vs audio pYIN ~{round(med_midi)} ({diff:+.1f} st)')
            elif abs(abs(diff) - 12.0) <= 1.2 and round(med_midi) < ev['midi']:
                pitch_flags.append(f'beat {ev["beat"]}: score MIDI {ev["midi"]} may be +1 octave too high (audio ~{round(med_midi)})')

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
                    'effective_bpm': b['effective_bpm'],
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
    p.add_argument('--grid', type=Path, default=Path('work/grid.json'), help='work/grid.json for downbeat/anchor alignment')
    p.add_argument('--downbeat', type=float, help='Override measure 1 first downbeat in seconds')
    p.add_argument('--out-dir', type=Path, default=Path('work/ab'), help='Output directory for stereo A/B chunks & report')
    p.add_argument('--chunk-bars', type=int, default=16, help='Bars per stereo A/B verification chunk (default: 16 to cut round-trips)')
    p.add_argument('--bars', help='Optional bar range to render & check incrementally, e.g. 1-16')
    p.add_argument('--sr', type=int, default=16000, help='Output sample rate in Hz (default: 16000; preserves 8kHz bandwidth without bloating size)')
    p.add_argument('--no-cache', action='store_true', help='Ignore cached original-bass RMS/pYIN analysis')
    p.add_argument('--no-full', action='store_true', help='Skip writing full_ab_stereo.wav to save disk space and time')
    a = p.parse_args()

    obj = json.loads(a.events.read_text())
    if isinstance(obj, list):
        obj = {'events': obj}

    grid = json.loads(a.grid.read_text()) if a.grid and a.grid.is_file() else {}
    # Inherit anchors / tempo_changes / meter_changes / key_changes from grid if omitted in events.json
    for fld in ('tempo_changes', 'meter_changes', 'key_changes', 'anchors', 'pickup_beats'):
        if fld not in obj and fld in grid:
            obj[fld] = grid[fld]
    if 'first_downbeat' not in obj and 'first_downbeat' in grid:
        obj['first_downbeat'] = grid['first_downbeat']

    anchor = a.downbeat if a.downbeat is not None else float(obj.get('first_downbeat', 0.0))
    if a.downbeat is not None:
        obj['first_downbeat'] = a.downbeat
    silence_db = float(grid.get('silence_gate_db', -38.0))
    bass_path = a.bass or (Path(grid['source']) if grid.get('source') else None)

    bars_info, scheduled = build_score_schedule(obj, anchor_sec=anchor)
    sync_points = tl.compute_sync_points(bars_info, sample_rate=44100)
    score_end = max([b['end_sec'] for b in bars_info] + [0.5])

    sr = max(12000, int(a.sr))
    a.out_dir.mkdir(parents=True, exist_ok=True)

    if bass_path and bass_path.is_file():
        import librosa, numpy as np
        y_orig, _ = librosa.load(str(bass_path), sr=sr, mono=True)
        peak = float(np.max(np.abs(y_orig)))
        if peak > 1e-8:
            y_orig = (y_orig / peak * 0.78).astype(np.float32)
        total_sec = max(len(y_orig) / sr, score_end)

        m_list = [b['measure'] for b in bars_info]
        lo_m, hi_m = min(m_list), max(m_list)
        bar_filter = None
        if a.bars:
            if '-' in a.bars:
                s_lo, s_hi = a.bars.split('-', 1)
                lo_m, hi_m = max(lo_m, int(s_lo)), min(hi_m, int(s_hi))
            else:
                lo_m = hi_m = int(a.bars)
            bar_filter = (lo_m, hi_m)

        # Incremental mode: when --bars is specified, only synthesize events intersecting [lo_m, hi_m]
        sched_render = (
            [e for e in scheduled if lo_m - 1 <= e['measure'] <= hi_m + 1]
            if bar_filter is not None
            else scheduled
        )
        y_synth = synth_bass_track(bars_info, sched_render, total_sec, sr=sr, with_click=True)
        y_orig_pad = np.pad(y_orig, (0, len(y_synth) - len(y_orig))) if len(y_orig) < len(y_synth) else y_orig[: len(y_synth)]

        full_ab = None
        if not a.no_full and bar_filter is None:
            full_ab = a.out_dir / 'full_ab_stereo.wav'
            write_wav_pcm16(full_ab, np.stack([y_orig_pad, y_synth], axis=1), sr)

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

        cache_file = None if a.no_cache else (a.out_dir / '.orig_analysis_cache.npz')
        flagged = analyze_discrepancies(
            y_orig, sr, bars_info, sched_render, silence_db,
            cache_path=cache_file, bar_filter=bar_filter,
        )
        report = {
            'bass_source': str(bass_path.resolve()),
            'sample_rate': sr,
            'first_downbeat': anchor,
            'bar_range': f'{lo_m}-{hi_m}',
            'full_ab_stereo_wav': str(full_ab) if full_ab else None,
            'channel_layout': 'Left = original isolated bass, Right = synthesized score + subtle beat click',
            'sync_points_44100': sync_points,
            'ab_chunks': chunk_files,
            'flagged_measure_count': len(flagged),
            'flagged_measures': flagged,
        }
        rep_name = f'report_{lo_m:03d}_{hi_m:03d}.json' if bar_filter is not None else 'report.json'
        rep_path = a.out_dir / rep_name
        rep_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
        label = str(full_ab) if full_ab else str(rep_path)
        print(f'{label} ({len(chunk_files)} stereo A/B chunks @ {sr}Hz, {len(sync_points)} sync points in {a.out_dir})')
        if flagged:
            print(f'Acoustic A/B check flagged {len(flagged)} measure(s) to re-listen:')
            for item in flagged[:10]:
                print(f'  M{item["measure"]} ({item["start_seconds"]:.2f}-{item["end_seconds"]:.2f}s): {"; ".join(item["issues"])}')
        else:
            print('Acoustic A/B check: 0 flagged measures (still verify key sections by ear in stereo A/B chunks).')
    else:
        y_synth = synth_bass_track(bars_info, scheduled, score_end + 0.2, sr=sr, with_click=False)
        preview = a.out_dir / 'synth_preview.wav'
        write_wav_pcm16(preview, y_synth, sr)
        print(f'{preview}: standalone synthesized bass preview ({score_end:.2f}s)')


if __name__ == '__main__':
    main()
