#!/usr/bin/env python3
"""Create a multi-tempo / multi-meter / multi-key candidate time grid, rest-aware pitch hints,
octave warnings, and sliding-window tempo-change candidates."""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap as bs  # noqa: E402
bs.maybe_reexec_in_cache_venv(('numpy', 'librosa', 'soundfile'))
import timeline as tl  # noqa: E402


def _quantize_16th(val: float) -> float:
    return round(round(val * 4.0) / 4.0, 4)


def detect_tempo_segments(onset_env, sr: int, hop: int, dur: float, window_sec: float = 16.0, step_sec: float = 8.0):
    """Estimate local BPM in overlapping windows and flag likely tempo changes."""
    import librosa, numpy as np

    fps = sr / hop
    if dur < window_sec * 1.2:
        return [], False
    windows = []
    t = 0.0
    while t < dur - 4.0:
        t_end = min(dur, t + window_sec)
        if t_end - t < 6.0:
            break
        f0 = int(round(t * fps))
        f1 = min(len(onset_env), int(round(t_end * fps)))
        env_seg = onset_env[f0:f1]
        if len(env_seg) < 16 or float(np.max(env_seg)) < 1e-6:
            t += step_sec
            continue
        tempo_fn = getattr(librosa.feature, 'tempo', None) or librosa.beat.tempo
        est = tempo_fn(onset_envelope=env_seg, sr=sr, hop_length=hop)
        bpm_w = float(np.asarray(est).reshape(-1)[0])
        windows.append({'start': round(t, 2), 'end': round(t_end, 2), 'bpm_est': round(bpm_w, 2)})
        t += step_sec

    if len(windows) < 2:
        return windows, False

    def rel_diff_ignoring_octave(a: float, b: float) -> float:
        ratios = [b / max(1e-6, a), (2 * b) / max(1e-6, a), b / max(1e-6, 2 * a)]
        return min(abs(r - 1.0) for r in ratios)

    bpms = [w['bpm_est'] for w in windows]
    has_change = False
    for i in range(1, len(bpms)):
        if rel_diff_ignoring_octave(bpms[i - 1], bpms[i]) >= 0.08:
            has_change = True
            break
    # Merge adjacent windows within 6% (exact ratio, so 90->180/190 still splits into clear sections)
    segments = []
    cur = dict(windows[0], bpms=[windows[0]['bpm_est']])
    for w in windows[1:]:
        if abs(w['bpm_est'] - (sum(cur['bpms']) / len(cur['bpms']))) / max(1.0, w['bpm_est']) <= 0.06:
            cur['end'] = w['end']
            cur['bpms'].append(w['bpm_est'])
        else:
            segments.append({'start': cur['start'], 'end': cur['end'], 'bpm_est': round(sum(cur['bpms']) / len(cur['bpms']), 1)})
            cur = dict(w, bpms=[w['bpm_est']])
    segments.append({'start': cur['start'], 'end': cur['end'], 'bpm_est': round(sum(cur['bpms']) / len(cur['bpms']), 1)})
    return segments, has_change


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bass', type=Path)
    p.add_argument('--mix', type=Path, help='Optional aligned full mix / no-bass / drums for timing only')
    p.add_argument('--out', type=Path, default=Path('work/grid.json'))
    p.add_argument('--bpm', type=float, help='Manually verified base BPM (measure 1)')
    p.add_argument('--meter', help='Verified base time signature, e.g. 4/4')
    p.add_argument('--key-fifths', type=int, help='Verified base key signature (-7..+7, e.g. 5 for B major, -3 for Eb major)')
    p.add_argument('--downbeat', type=float, help='Verified first full-bar downbeat in seconds; pickups remain before it')
    p.add_argument('--pickup-beats', type=float, help='Optional pickup length in quarter-note beats before --downbeat')
    p.add_argument('--tuning', help='Optional tuning preset (e.g. EADG, BEADG, AEADG) to set low-frequency pitch floor')
    p.add_argument('--open-midi', help='Optional custom open-string MIDI pitches (e.g. 43,38,33,28,21)')
    p.add_argument('--tempo-map', type=Path, help='Optional JSON with tempo_changes, meter_changes, key_changes, anchors, pickup_beats')
    a = p.parse_args()

    try:
        import librosa, numpy as np
    except ImportError:
        boot = Path(__file__).resolve().parent / 'bootstrap.py'
        p.error(f'Missing audio dependencies in the current Python environment. Run once: python3 "{boot}" --ensure')

    tmap = tl.load_tempo_map_overrides(a.tempo_map)

    sr_hi = 22050
    hop_hi = 256
    y_hi, _ = librosa.load(str(a.bass), sr=sr_hi, mono=True)
    if len(y_hi) < 4096 or not np.isfinite(y_hi).all() or float(np.max(np.abs(y_hi))) < 1e-8:
        p.error('Input too short, silent, or invalid.')
    dur = len(y_hi) / sr_hi

    timing_hi = y_hi
    if a.mix:
        timing_hi, _ = librosa.load(str(a.mix), sr=sr_hi, mono=True)
        if abs(len(timing_hi) / sr_hi - dur) > 0.15:
            p.error('Mix/drums and bass do not have matching durations; align first.')

    onset_env_timing = librosa.onset.onset_strength(y=timing_hi, sr=sr_hi, hop_length=hop_hi)
    bpm_auto, beat_frames = librosa.beat.beat_track(onset_envelope=onset_env_timing, sr=sr_hi, hop_length=hop_hi, trim=False)
    bpm_auto = float(np.asarray(bpm_auto).reshape(-1)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sr_hi, hop_length=hop_hi)

    tempo_segments, multi_tempo_detected = detect_tempo_segments(onset_env_timing, sr_hi, hop_hi, dur)

    bpm = a.bpm if a.bpm is not None else (float(tmap['bpm']) if tmap.get('bpm') else bpm_auto)
    if not 20 <= bpm <= 400:
        p.error('No reliable tempo candidate; provide --bpm after listening to audio.')

    if a.meter:
        try:
            meter = [int(x) for x in a.meter.split('/')]
        except ValueError:
            p.error('Expected meter like 4/4.')
    elif tmap.get('time_signature'):
        meter = [int(x) for x in tmap['time_signature']]
    else:
        meter = [4, 4]
    tl.validate_meter(meter)

    key_fifths = a.key_fifths if a.key_fifths is not None else int(tmap.get('key_fifths', 0))
    tl.validate_key_fifths(key_fifths)

    pickup_beats = a.pickup_beats if a.pickup_beats is not None else float(tmap.get('pickup_beats', 0.0) or 0.0)

    if a.downbeat is not None:
        anchor = float(a.downbeat)
    elif tmap.get('first_downbeat') is not None:
        anchor = float(tmap['first_downbeat'])
    else:
        anchor = float(beat_times[0]) if len(beat_times) else 0.0
    if not 0 <= anchor < dur:
        p.error('First downbeat must be in audio range.')

    tempo_changes = list(tmap.get('tempo_changes', []))
    meter_changes = list(tmap.get('meter_changes', []))
    key_changes = list(tmap.get('key_changes', []))
    anchors = list(tmap.get('anchors', []))
    beat_groups = tmap.get('beat_groups')

    timeline_obj = {
        'bpm': bpm,
        'time_signature': meter,
        'beat_groups': beat_groups,
        'key_fifths': key_fifths,
        'first_downbeat': anchor,
        'pickup_beats': pickup_beats,
        'tempo_changes': tempo_changes,
        'meter_changes': meter_changes,
        'key_changes': key_changes,
        'anchors': anchors,
    }
    bars = tl.build_timeline(timeline_obj, default_anchor_sec=anchor, total_duration=dur)
    downbeats = [round(b['start_sec'], 6) for b in bars if b['measure'] >= 1]
    sync_points = tl.compute_sync_points(bars, sample_rate=44100)

    # Estimate tempo drift between bar timeline and detected beat_times (using shared bar_beat_schedule)
    drift_ms = 0.0
    if len(beat_times) >= 8:
        beat_grid = []
        for b in bars:
            if b['measure'] < 1:
                continue
            b_beats, _ = tl.bar_beat_schedule(b)
            beat_grid.extend(b_beats)
        bg = np.asarray(beat_grid)
        diffs = [float(np.min(np.abs(bg - bt))) * 1000.0 for bt in beat_times if bt >= anchor - 0.1]
        if diffs:
            drift_ms = round(float(np.percentile(diffs, 85)), 1)

    # Backtracked onset detection at 22.05kHz for sharper transient localization
    bass_env = librosa.onset.onset_strength(y=y_hi, sr=sr_hi, hop_length=hop_hi)
    onset_frames = librosa.onset.onset_detect(onset_envelope=bass_env, sr=sr_hi, hop_length=hop_hi, backtrack=True)
    onsets = librosa.frames_to_time(onset_frames, sr=sr_hi, hop_length=hop_hi)

    _, opens = tl.resolve_opens(tmap, a.tuning, a.open_midi)
    pyin_fmin = tl.min_pitch_hz_for_opens(opens)

    # Pitch & harmonic octave analysis at 11.025kHz
    sr = 11025
    hop = 128
    frame = 2048
    y = librosa.resample(y_hi, orig_sr=sr_hi, target_sr=sr)
    times_l, hzs_l, probs_l = [], [], []
    chunk = sr * 20
    pad = frame * 2
    for start in range(0, len(y), chunk):
        stop = min(start + chunk, len(y))
        lo = max(0, start - pad)
        hi = min(len(y), stop + pad)
        f0, _, prob = librosa.pyin(
            y[lo:hi], fmin=pyin_fmin, fmax=440.0, sr=sr, frame_length=frame, hop_length=hop, fill_na=np.nan
        )
        t_arr = lo / sr + librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
        keep = (t_arr >= start / sr) & (t_arr < stop / sr)
        times_l.extend(t_arr[keep])
        hzs_l.extend(f0[keep])
        probs_l.extend(prob[keep])

    times = np.asarray(times_l)
    hzs = np.asarray(hzs_l)
    probs = np.asarray(probs_l)

    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=hop, center=True)[0]
    n_frames = min(len(times), len(rms))
    times, hzs, probs, rms = times[:n_frames], hzs[:n_frames], probs[:n_frames], rms[:n_frames]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-10), ref=float(np.max(rms)) if np.max(rms) > 0 else 1.0)
    p98_db = float(np.percentile(rms_db, 98))
    p10_db = float(np.percentile(rms_db, 10))
    dynamic_range = p98_db - p10_db
    if dynamic_range < 10.0:
        # Continuous / compressed bass without a true 10% silence floor: never gate above active notes
        silence_db = p98_db - 30.0
    else:
        silence_db = min(p98_db - 12.0, max(p10_db + 4.5, p98_db - 38.0))

    spec_mag = np.abs(librosa.stft(y, n_fft=frame, hop_length=hop, center=True))[:, :n_frames]
    fft_freqs = librosa.fft_frequencies(sr=sr, n_fft=frame)
    spec_hi = np.abs(librosa.stft(y_hi, n_fft=1024, hop_length=hop_hi, center=True))
    freqs_hi = librosa.fft_frequencies(sr=sr_hi, n_fft=1024)
    times_hi = librosa.frames_to_time(np.arange(spec_hi.shape[1]), sr=sr_hi, hop_length=hop_hi)
    mask_all_hi = (freqs_hi >= 40.0) & (freqs_hi <= 8000.0)
    mask_hf_hi = (freqs_hi >= 1800.0) & (freqs_hi <= 8000.0)
    mask_pop_hi = (freqs_hi >= 2600.0) & (freqs_hi <= 8000.0)
    e_all_hi = np.sum(spec_hi[mask_all_hi, :] ** 2, axis=0) + 1e-12
    hf_ratio_curve = np.sum(spec_hi[mask_hf_hi, :] ** 2, axis=0) / e_all_hi
    pop_ratio_curve = np.sum(spec_hi[mask_pop_hi, :] ** 2, axis=0) / e_all_hi
    env_times_hi = librosa.frames_to_time(np.arange(len(bass_env)), sr=sr_hi, hop_length=hop_hi)
    flatness = librosa.feature.spectral_flatness(y=y_hi, n_fft=1024, hop_length=hop_hi)[0]
    flat_times = librosa.frames_to_time(np.arange(len(flatness)), sr=sr_hi, hop_length=hop_hi)

    def sub_octave_ratio(seg_mask, f0_hz: float) -> float:
        sub_hz = f0_hz * 0.5
        if sub_hz < pyin_fmin:
            return 0.0
        b_f0 = int(np.argmin(np.abs(fft_freqs - f0_hz)))
        b_sub = int(np.argmin(np.abs(fft_freqs - sub_hz)))
        lo1, hi1 = max(0, b_f0 - 1), min(spec_mag.shape[0], b_f0 + 2)
        lo0, hi0 = max(0, b_sub - 1), min(spec_mag.shape[0], b_sub + 2)
        e_f0 = float(np.median(np.max(spec_mag[lo1:hi1, seg_mask], axis=0)))
        e_sub = float(np.median(np.max(spec_mag[lo0:hi0, seg_mask], axis=0)))
        return round(e_sub / (e_f0 + 1e-9), 3)

    markers = sorted(set([0.0, *map(float, onsets), dur]))
    rough = []
    ghost_hints = []

    for raw_start, raw_end in zip(markers, markers[1:]):
        idx = np.where((times >= raw_start) & (times < raw_end))[0]
        if len(idx) == 0:
            continue
        active = rms_db[idx] >= silence_db
        if not active.any():
            continue

        sub_spans = []
        cur_s = None
        silent_run = 0
        for k, is_act in zip(idx, active):
            if is_act:
                if cur_s is None:
                    cur_s = k
                silent_run = 0
                cur_last = k
            elif cur_s is not None:
                silent_run += 1
                if silent_run >= 3:
                    sub_spans.append((cur_s, cur_last))
                    cur_s = None
                    silent_run = 0
        if cur_s is not None:
            sub_spans.append((cur_s, cur_last))

        refined_spans = []
        for s_i, e_i in sub_spans:
            cur_a = s_i
            cur_midi = None
            cand_midi = None
            cand_start = None
            cand_len = 0
            is_split = False
            for k in range(s_i, e_i + 1):
                if np.isfinite(hzs[k]) and probs[k] >= 0.25:
                    mk = int(round(float(librosa.hz_to_midi(hzs[k]))))
                    if cur_midi is None:
                        cur_midi = mk
                    elif abs(mk - cur_midi) >= 1:
                        if cand_midi == mk:
                            cand_len += 1
                        else:
                            cand_midi = mk
                            cand_start = k
                            cand_len = 1
                        if cand_len >= 4 and cand_start is not None and cand_start > cur_a + 2:
                            refined_spans.append((cur_a, cand_start - 1, is_split))
                            cur_a = cand_start
                            cur_midi = mk
                            cand_midi = None
                            cand_len = 0
                            is_split = True
                    else:
                        cand_midi = None
                        cand_len = 0
            refined_spans.append((cur_a, e_i, is_split))

        for s_i, e_i, is_pitch_split in refined_spans:
            seg_peak = float(np.max(rms_db[s_i : e_i + 1]))
            tail_gate = max(silence_db, seg_peak - 24.0)
            while e_i > s_i and rms_db[e_i] < tail_gate:
                e_i -= 1
            seg_start = float(times[s_i]) if s_i > idx[0] else float(raw_start)
            seg_end = min(float(raw_end), float(times[e_i]) + hop / sr)
            if seg_end - seg_start < 0.025:
                continue

            steady_mask = (
                (times >= seg_start + min(0.025, (seg_end - seg_start) * 0.25))
                & (times <= seg_end)
                & np.isfinite(hzs)
                & (probs >= 0.15)
            )
            if not steady_mask.any():
                f_mask = (flat_times >= seg_start) & (flat_times <= seg_end)
                med_flat = float(np.median(flatness[f_mask])) if f_mask.any() else 0.0
                if seg_peak >= p98_db - 22.0 and (seg_end - seg_start) <= 0.22 and med_flat >= 0.015:
                    bar_h, beat_h, _ = tl.map_time_to_bar_beat(seg_start, bars)
                    ghost_hints.append(
                        {
                            'start': round(seg_start, 5),
                            'end': round(seg_end, 5),
                            'bar_hint': bar_h,
                            'beat_hint': _quantize_16th(beat_h) if bar_h >= 0 else beat_h,
                            'peak_db': round(seg_peak, 1),
                            'spectral_flatness': round(med_flat, 4),
                        }
                    )
                continue

            h = float(np.median(hzs[steady_mask]))
            m = float(librosa.hz_to_midi(h))
            midi_round = round(m)
            sub_ratio = sub_octave_ratio(steady_mask, h)
            bar_h, beat_h, eff_bpm = tl.map_time_to_bar_beat(seg_start, bars)
            dur_beats = (seg_end - seg_start) / (60.0 / eff_bpm)
            atk_mask_hi = (times_hi >= seg_start - 0.012) & (times_hi <= min(seg_end, seg_start + 0.050))
            atk_hf = float(np.max(hf_ratio_curve[atk_mask_hi])) if atk_mask_hi.any() else 0.0
            atk_pop = float(np.max(pop_ratio_curve[atk_mask_hi])) if atk_mask_hi.any() else 0.0
            env_mask_hi = (env_times_hi >= seg_start - 0.020) & (env_times_hi <= min(seg_end, seg_start + 0.035))
            atk_onset = float(np.max(bass_env[env_mask_hi])) if env_mask_hi.any() else 0.0
            item = {
                'start': round(seg_start, 5),
                'end': round(seg_end, 5),
                'hz': round(h, 3),
                'midi_hint': midi_round,
                'cents_from_hint': round((m - midi_round) * 100, 1),
                'voiced_probability': round(float(np.median(probs[steady_mask])), 3),
                'peak_db': round(seg_peak, 1),
                'bar_hint': bar_h,
                'beat_hint_raw': beat_h,
                'beat_hint_16th': _quantize_16th(beat_h) if bar_h >= 0 else beat_h,
                'duration_beats_16th': max(0.25, _quantize_16th(dur_beats)),
                '_atk_hf': atk_hf,
                '_atk_pop': atk_pop,
                '_atk_onset': atk_onset,
                '_is_pitch_split': is_pitch_split,
            }
            if sub_ratio >= 0.35 and midi_round - 12 >= min(opens):
                item['sub_octave_ratio'] = sub_ratio
                item['octave_warning'] = f'Strong sub-harmonic energy; listen to check MIDI {midi_round - 12} (-1 oct)'
            rough.append(item)

    # Post-pass: classify Slap / Pop and Hammer-on / Pull-off technique candidates relative to track baseline
    tech_counts: dict[str, int] = {}
    if rough:
        med_onset = max(1e-6, float(np.median([x['_atk_onset'] for x in rough])))
        med_hf = float(np.median([x['_atk_hf'] for x in rough]))
        for idx_n, cur in enumerate(rough):
            atk_hf = cur.pop('_atk_hf')
            atk_pop = cur.pop('_atk_pop')
            atk_onset = cur.pop('_atk_onset')
            is_psplit = cur.pop('_is_pitch_split')
            onset_rel = atk_onset / med_onset

            # 1. Hammer-on / Pull-off: legato pitch jump (1-5 semitones) with no/weak pluck onset
            if idx_n > 0:
                prv = rough[idx_n - 1]
                gap = cur['start'] - prv['end']
                dm = cur['midi_hint'] - prv['midi_hint']
                if -5 <= dm <= 5 and dm != 0 and gap <= 0.045:
                    if is_psplit:
                        tk = 'hammer' if dm > 0 else 'pull'
                        cur['tech_hint'] = tk
                        cur['tech_confidence'] = 0.82
                        cur['tech_reason'] = f'legato pitch change ({dm:+d} st) within continuous voiced span (no pluck onset)'
                        tech_counts[tk] = tech_counts.get(tk, 0) + 1
                        continue
                    elif gap <= 0.032 and abs(dm) <= 4 and onset_rel < 0.48 and atk_hf < max(0.08, med_hf * 1.3):
                        tk = 'hammer' if dm > 0 else 'pull'
                        cur['tech_hint'] = tk
                        cur['tech_confidence'] = round(max(0.55, min(0.80, 0.85 - onset_rel)), 2)
                        cur['tech_reason'] = f'soft-onset legato transition ({dm:+d} st, onset={onset_rel:.2f}x median)'
                        tech_counts[tk] = tech_counts.get(tk, 0) + 1
                        continue

            # 2. Slap / Pop: sharp metallic high-frequency fret-clank attack (1.8-8 kHz) + strong transient
            hf_thresh = max(0.06, min(0.22, med_hf * 2.2))
            if atk_hf >= hf_thresh and cur['peak_db'] >= p98_db - 18.0 and (onset_rel >= 1.10 or atk_hf >= 0.14):
                is_pop = cur['midi_hint'] >= 45 or (cur['midi_hint'] >= 40 and atk_pop >= 0.10)
                tk = 'pop' if is_pop else 'slap'
                conf = round(min(0.95, 0.55 + 1.2 * atk_hf + 0.12 * min(2.0, onset_rel - 0.8)), 2)
                cur['tech_hint'] = tk
                cur['tech_confidence'] = conf
                cur['tech_reason'] = f'bright percussive attack (hf={atk_hf:.2f}, pop_band={atk_pop:.2f}, onset={onset_rel:.2f}x)'
                tech_counts[tk] = tech_counts.get(tk, 0) + 1

    grid = {
        'source': str(a.bass.resolve()),
        'mix_source': str(a.mix.resolve()) if a.mix else None,
        'duration_seconds': round(dur, 6),
        'bpm': round(bpm, 4),
        'bpm_source': 'manual' if (a.bpm is not None or tmap.get('bpm')) else 'automatic_candidate',
        'alternative_bpm_candidates': [round(bpm / 2, 3), round(bpm * 2, 3)],
        'time_signature': meter,
        'beat_groups': beat_groups,
        'meter_source': 'manual' if (a.meter or tmap.get('time_signature')) else '4/4 hypothesis; verify by listening',
        'key_fifths': key_fifths,
        'first_downbeat': round(anchor, 6),
        'pickup_beats': pickup_beats,
        'downbeat_source': 'manual' if (a.downbeat is not None or tmap.get('first_downbeat') is not None) else 'first detected beat hypothesis; verify phase by listening',
        'tempo_changes': tempo_changes,
        'meter_changes': meter_changes,
        'key_changes': key_changes,
        'anchors': anchors,
        'tempo_segments_candidate': tempo_segments,
        'multi_tempo_warning': multi_tempo_detected and not tempo_changes,
        'tempo_drift_p85_ms': drift_ms,
        'silence_gate_db': round(silence_db, 2),
        'downbeats': downbeats,
        'sync_points_44100': sync_points,
        'bars': [
            {
                'measure': b['measure'],
                'start_sec': round(b['start_sec'], 5),
                'end_sec': round(b['end_sec'], 5),
                'sig': b['sig'],
                'bpm': b['bpm'],
                'effective_bpm': b['effective_bpm'],
                'key_fifths': b['key_fifths'],
                'anchored': b['anchored'],
            }
            for b in bars
        ],
        'detected_beat_times': [round(float(x), 6) for x in beat_times],
        'bass_onset_times': [round(float(x), 6) for x in onsets],
        'pitch_hints': rough,
        'percussive_ghost_hints': ghost_hints,
        'tech_hint_counts': tech_counts,
        'notes': (
            'Supports multi-tempo, multi-meter, multi-key, and anchored barlines via --tempo-map. '
            'Always verify tempo_segments_candidate by ear with slice_audition.py before transcribing.'
        ),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(grid, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    seg_note = (
        f' | MULTI-TEMPO detected ({len(tempo_segments)} segments): verify with --tempo-map!'
        if (multi_tempo_detected and not tempo_changes)
        else (f' | {len(tempo_changes)} tempo_changes, {len(meter_changes)} meter_changes, {len(key_changes)} key_changes' if (tempo_changes or meter_changes or key_changes) else '')
    )
    tech_note = (
        f' | tech hints: {", ".join(f"{k}={v}" for k, v in sorted(tech_counts.items()))}'
        if tech_counts
        else ''
    )
    print(
        f'{a.out}: base {bpm:.2f} BPM, {len(downbeats)} bars, '
        f'{len(rough)} rest-gated pitch hints, {len(ghost_hints)} ghost hints{tech_note}{seg_note}'
    )


if __name__ == '__main__':
    main()
