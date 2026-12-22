#!/usr/bin/env python3
"""Create a candidate time grid, rest-aware bass note/pitch hints, and octave/ghost diagnostics."""
import argparse, json, math, os, sys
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


def _map_to_bar_beat(t: float, anchor: float, bpm: float, quarters_per_bar: float, pickup_beats: float = 0.0):
    quarter_sec = 60.0 / bpm
    rel_quarters = (t - anchor) / quarter_sec
    if rel_quarters < -1e-4:
        if pickup_beats > 0 and rel_quarters >= -pickup_beats - 0.25:
            beat_in_pickup = 1.0 + (rel_quarters + pickup_beats)
            return 0, round(max(1.0, beat_in_pickup), 3)
        return 0, round(rel_quarters, 3)
    bar_idx = int(max(0.0, rel_quarters) // quarters_per_bar)
    beat = 1.0 + (max(0.0, rel_quarters) - bar_idx * quarters_per_bar)
    return bar_idx + 1, round(beat, 3)


def _quantize_16th(val: float) -> float:
    return round(round(val * 4.0) / 4.0, 4)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bass', type=Path)
    p.add_argument('--mix', type=Path, help='Optional aligned full mix / no-bass / drums for timing only')
    p.add_argument('--out', type=Path, default=Path('work/grid.json'))
    p.add_argument('--bpm', type=float, help='Manually verified BPM')
    p.add_argument('--meter', help='Verified time signature, e.g. 4/4')
    p.add_argument('--downbeat', type=float, help='Verified first full-bar downbeat in seconds; pickups remain before it')
    p.add_argument('--pickup-beats', type=float, default=0.0, help='Optional pickup length in quarter-note beats before --downbeat')
    a = p.parse_args()

    try:
        import librosa, numpy as np
    except ImportError:
        p.error('Install numpy, librosa, soundfile in a Python venv or set BASS_TRANSCRIBE_PYTHON.')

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

    bpm = a.bpm or bpm_auto
    if not 20 <= bpm <= 400:
        p.error('No reliable tempo candidate; provide --bpm after listening to audio.')

    try:
        meter = [int(x) for x in (a.meter or '4/4').split('/')]
    except ValueError:
        p.error('Expected meter like 4/4.')
    if len(meter) != 2 or meter[0] <= 0 or meter[1] not in (2, 4, 8, 16):
        p.error('Invalid time signature.')

    anchor = a.downbeat if a.downbeat is not None else (float(beat_times[0]) if len(beat_times) else 0.0)
    if not 0 <= anchor < dur:
        p.error('First downbeat must be in audio range.')

    quarters_per_bar = meter[0] * 4.0 / meter[1]
    quarter_sec = 60.0 / bpm
    spacing = quarter_sec * quarters_per_bar
    downbeats = [round(anchor + i * spacing, 6) for i in range(int((dur - anchor) / spacing) + 1)]

    # Estimate tempo drift between constant grid and detected beat_times
    drift_ms = 0.0
    if len(beat_times) >= 8:
        nearest_grid = anchor + np.round((beat_times - anchor) / quarter_sec) * quarter_sec
        diffs = np.abs(beat_times - nearest_grid) * 1000.0
        drift_ms = round(float(np.percentile(diffs, 85)), 1)

    # Backtracked onset detection at 22.05kHz for sharper transient localization
    bass_env = librosa.onset.onset_strength(y=y_hi, sr=sr_hi, hop_length=hop_hi)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=bass_env, sr=sr_hi, hop_length=hop_hi, backtrack=True
    )
    onsets = librosa.frames_to_time(onset_frames, sr=sr_hi, hop_length=hop_hi)

    # Pitch & harmonic octave analysis at 11.025kHz (optimal window for 30-420Hz fundamentals)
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
            y[lo:hi], fmin=29.0, fmax=440.0, sr=sr, frame_length=frame, hop_length=hop, fill_na=np.nan
        )
        t = lo / sr + librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=hop)
        keep = (t >= start / sr) & (t < stop / sr)
        times_l.extend(t[keep])
        hzs_l.extend(f0[keep])
        probs_l.extend(prob[keep])

    times = np.asarray(times_l)
    hzs = np.asarray(hzs_l)
    probs = np.asarray(probs_l)

    # Frame-aligned RMS dB and STFT magnitude for silence/rest gating and sub-octave harmonic checks
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=hop, center=True)[0]
    n_frames = min(len(times), len(rms))
    times, hzs, probs, rms = times[:n_frames], hzs[:n_frames], probs[:n_frames], rms[:n_frames]
    rms_db = librosa.amplitude_to_db(np.maximum(rms, 1e-10), ref=float(np.max(rms)))
    p98_db = float(np.percentile(rms_db, 98))
    p10_db = float(np.percentile(rms_db, 10))
    silence_db = max(p10_db + 4.5, p98_db - 38.0)

    spec_mag = np.abs(librosa.stft(y, n_fft=frame, hop_length=hop, center=True))[:, :n_frames]
    fft_freqs = librosa.fft_frequencies(sr=sr, n_fft=frame)
    flatness = librosa.feature.spectral_flatness(y=y_hi, n_fft=1024, hop_length=hop_hi)[0]
    flat_times = librosa.frames_to_time(np.arange(len(flatness)), sr=sr_hi, hop_length=hop_hi)

    def sub_octave_ratio(seg_mask, f0_hz: float) -> float:
        sub_hz = f0_hz * 0.5
        if sub_hz < 29.0:
            return 0.0
        b_f0 = int(np.argmin(np.abs(fft_freqs - f0_hz)))
        b_sub = int(np.argmin(np.abs(fft_freqs - sub_hz)))
        lo1, hi1 = max(0, b_f0 - 1), min(spec_mag.shape[0], b_f0 + 2)
        lo0, hi0 = max(0, b_sub - 1), min(spec_mag.shape[0], b_sub + 2)
        e_f0 = float(np.median(np.max(spec_mag[lo1:hi1, seg_mask], axis=0)))
        e_sub = float(np.median(np.max(spec_mag[lo0:hi0, seg_mask], axis=0)))
        return round(e_sub / (e_f0 + 1e-9), 3)

    # Split onset spans further when legato pitch jumps or when energy drops into silence (rest/staccato)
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

        # Locate first active frame and split on sustained silence gaps (>= 3 frames ~35ms)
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

        # Split each active span on stable legato pitch transitions (>= 4 frames at new semitone)
        refined_spans = []
        for s_i, e_i in sub_spans:
            cur_a = s_i
            cur_midi = None
            cand_midi = None
            cand_start = None
            cand_len = 0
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
                            refined_spans.append((cur_a, cand_start - 1))
                            cur_a = cand_start
                            cur_midi = mk
                            cand_midi = None
                            cand_len = 0
                    else:
                        cand_midi = None
                        cand_len = 0
            refined_spans.append((cur_a, e_i))

        for s_i, e_i in refined_spans:
            seg_peak = float(np.max(rms_db[s_i : e_i + 1]))
            # Trim tail decay below max(silence_db, seg_peak - 24dB) for accurate staccato/rest endings
            tail_gate = max(silence_db, seg_peak - 24.0)
            while e_i > s_i and rms_db[e_i] < tail_gate:
                e_i -= 1
            seg_start = float(times[s_i]) if s_i > idx[0] else float(raw_start)
            seg_end = min(float(raw_end), float(times[e_i]) + hop / sr)
            if seg_end - seg_start < 0.025:
                continue

            seg_slice = slice(s_i, e_i + 1)
            # Skip initial 25ms attack transient when taking pitch median
            steady_mask = (
                (times >= seg_start + min(0.025, (seg_end - seg_start) * 0.25))
                & (times <= seg_end)
                & np.isfinite(hzs)
                & (probs >= 0.15)
            )
            if not steady_mask.any():
                # Check if it's a sharp unpitched percussive transient (candidate ghost/dead note)
                f_mask = (flat_times >= seg_start) & (flat_times <= seg_end)
                med_flat = float(np.median(flatness[f_mask])) if f_mask.any() else 0.0
                if seg_peak >= p98_db - 22.0 and (seg_end - seg_start) <= 0.22 and med_flat >= 0.015:
                    bar_h, beat_h = _map_to_bar_beat(seg_start, anchor, bpm, quarters_per_bar, a.pickup_beats)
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
            bar_h, beat_h = _map_to_bar_beat(seg_start, anchor, bpm, quarters_per_bar, a.pickup_beats)
            dur_beats = (seg_end - seg_start) / quarter_sec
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
            }
            if sub_ratio >= 0.35 and midi_round - 12 >= 23:
                item['sub_octave_ratio'] = sub_ratio
                item['octave_warning'] = f'Strong sub-harmonic energy; listen to check MIDI {midi_round - 12} (-1 oct)'
            rough.append(item)

    grid = {
        'source': str(a.bass.resolve()),
        'mix_source': str(a.mix.resolve()) if a.mix else None,
        'duration_seconds': round(dur, 6),
        'bpm': round(bpm, 4),
        'bpm_source': 'manual' if a.bpm else 'automatic_candidate',
        'alternative_bpm_candidates': [round(bpm / 2, 3), round(bpm * 2, 3)],
        'time_signature': meter,
        'meter_source': 'manual' if a.meter else '4/4 hypothesis; verify by listening',
        'first_downbeat': round(anchor, 6),
        'pickup_beats': a.pickup_beats,
        'downbeat_source': 'manual' if a.downbeat is not None else 'first detected beat hypothesis; verify phase by listening',
        'tempo_drift_p85_ms': drift_ms,
        'silence_gate_db': round(silence_db, 2),
        'downbeats': downbeats,
        'detected_beat_times': [round(float(x), 6) for x in beat_times],
        'bass_onset_times': [round(float(x), 6) for x in onsets],
        'pitch_hints': rough,
        'percussive_ghost_hints': ghost_hints,
        'notes': (
            'Candidate grid and rest-gated hints only. Always slice audition chunks (slice_audition.py) '
            'and verify downbeat phase, meter, octaves, articulations, and rests by ear + CQT.'
        ),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(grid, ensure_ascii=False, indent=2) + '\n')
    drift_note = f', drift ~{drift_ms:.0f}ms (check live tempo!)' if drift_ms > 45 else ''
    print(
        f'{a.out}: ~{bpm:.2f} BPM, {len(downbeats)} candidate bars, '
        f'{len(rough)} rest-gated pitch hints, {len(ghost_hints)} ghost hints{drift_note}'
    )


if __name__ == '__main__':
    main()
