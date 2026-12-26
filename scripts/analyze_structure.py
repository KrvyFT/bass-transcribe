#!/usr/bin/env python3
"""Dedicated tempo, time-signature (with odd-meter beat_groups), and key-signature analyzer.

Designed for both standard pop/rock (4/4, 3/4, 6/8, steady BPM) and math rock
(odd/additive meters like 5/8, 7/8, 5/4, 9/8, 11/8, 13/8, mid-song meter/tempo/key changes).
Can emit a candidate tempo_map.json directly consumable by analyze_bass.py --tempo-map.
"""
import argparse, json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bootstrap as bs  # noqa: E402
bs.maybe_reexec_in_cache_venv(('numpy', 'librosa', 'soundfile'))
import timeline as tl  # noqa: E402

# Temperley / Krumhansl-Kessler key profiles (C=0 .. B=11)
MAJOR_PROFILE = [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
MINOR_PROFILE = [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]

# Pitch class (0..11) -> (display_name_major, key_fifths_major)
MAJOR_KEYS = {
    0: ('C major', 0),
    1: ('Db major', -5),
    2: ('D major', 2),
    3: ('Eb major', -3),
    4: ('E major', 4),
    5: ('F major', -1),
    6: ('F# major', 6),
    7: ('G major', 1),
    8: ('Ab major', -4),
    9: ('A major', 3),
    10: ('Bb major', -2),
    11: ('B major', 5),
}
MINOR_KEYS = {
    0: ('C minor', -3),
    1: ('C# minor', 4),
    2: ('D minor', -1),
    3: ('Eb minor', -6),
    4: ('E minor', 1),
    5: ('F minor', -4),
    6: ('F# minor', 3),
    7: ('G minor', -2),
    8: ('G# minor', 5),
    9: ('A minor', 0),
    10: ('Bb minor', -5),
    11: ('B minor', 2),
}

# Candidate bar lengths in eighth-note units -> (time_signature, candidate_beat_groups_list, is_standard)
METER_SPECS: dict[int, list[tuple[list[int], list[list[int]], bool]]] = {
    4: [([2, 4], [[2, 2]], True)],
    5: [([5, 8], [[2, 3], [3, 2]], False)],
    6: [
        ([3, 4], [[2, 2, 2]], True),
        ([6, 8], [[3, 3]], True),
    ],
    7: [([7, 8], [[2, 2, 3], [3, 2, 2], [2, 3, 2]], False)],
    8: [([4, 4], [[2, 2, 2, 2]], True)],
    9: [([9, 8], [[3, 3, 3], [2, 2, 2, 3], [3, 2, 2, 2], [2, 2, 3, 2]], False)],
    10: [([5, 4], [[2, 2, 2, 2, 2], [3, 3, 2, 2], [2, 2, 3, 3]], False)],
    11: [([11, 8], [[3, 3, 3, 2], [2, 2, 3, 2, 2], [3, 2, 3, 3], [2, 3, 3, 3]], False)],
    12: [([12, 8], [[3, 3, 3, 3]], True)],
    13: [([13, 8], [[3, 3, 3, 2, 2], [2, 2, 2, 2, 2, 3], [3, 2, 3, 2, 3]], False)],
    14: [([7, 4], [[2, 2, 2, 2, 2, 2, 2]], False)],
}


def _normalize_bpm(bpm: float, lo: float = 70.0, hi: float = 195.0) -> float:
    while bpm > 0 and bpm < lo:
        bpm *= 2.0
    while bpm > hi:
        bpm *= 0.5
    return bpm


def _estimate_local_tempos(onset_env, sr: int, hop: int, dur: float, mode: str) -> tuple[float, list[dict]]:
    """Estimate global BPM and tempo segments via sliding-window tempogram."""
    import librosa, numpy as np

    tempo_fn = getattr(librosa.feature, 'tempo', None) or librosa.beat.tempo
    global_est = float(np.asarray(tempo_fn(onset_envelope=onset_env, sr=sr, hop_length=hop)).reshape(-1)[0])
    global_bpm = round(_normalize_bpm(global_est), 2)

    win_sec = 10.0 if mode == 'math_rock' else 14.0
    step_sec = 4.0 if mode == 'math_rock' else 6.0
    if dur < win_sec * 1.25:
        return global_bpm, [{'start': 0.0, 'end': round(dur, 3), 'bpm': global_bpm}]

    fps = sr / hop
    raw_windows = []
    t = 0.0
    while t < dur - 3.0:
        t_end = min(dur, t + win_sec)
        if t_end - t < 5.0:
            break
        f0 = int(round(t * fps))
        f1 = min(len(onset_env), int(round(t_end * fps)))
        seg = onset_env[f0:f1]
        if len(seg) < 16 or float(np.max(seg)) < 1e-6:
            t += step_sec
            continue
        est = float(np.asarray(tempo_fn(onset_envelope=seg, sr=sr, hop_length=hop)).reshape(-1)[0])
        est = _normalize_bpm(est)
        # Disambiguate octave (0.5x, 2x) and compound-meter 3:2 harmonics (2/3, 3/2, 3/4, 4/3) against global_bpm
        for mult in (0.5, 2.0, 2.0 / 3.0, 1.5, 0.75, 4.0 / 3.0):
            if abs(est * mult - global_bpm) / max(1.0, global_bpm) <= 0.065:
                est = est * mult
                break
        raw_windows.append({'start': round(t, 3), 'end': round(t_end, 3), 'bpm': round(est, 2)})
        t += step_sec

    if not raw_windows:
        return global_bpm, [{'start': 0.0, 'end': round(dur, 3), 'bpm': global_bpm}]

    # Median smooth 3-window neighborhood to suppress isolated math-rock fill glitches
    smoothed = []
    for i, w in enumerate(raw_windows):
        nbrs = [raw_windows[k]['bpm'] for k in range(max(0, i - 1), min(len(raw_windows), i + 2))]
        smoothed.append(dict(w, bpm=round(float(np.median(nbrs)), 2)))

    tol = 0.055 if mode == 'math_rock' else 0.065
    segs = []
    cur = {'start': 0.0, 'end': smoothed[0]['end'], 'bpms': [smoothed[0]['bpm']]}
    for w in smoothed[1:]:
        mean_b = sum(cur['bpms']) / len(cur['bpms'])
        if abs(w['bpm'] - mean_b) / max(1.0, mean_b) <= tol:
            cur['end'] = w['end']
            cur['bpms'].append(w['bpm'])
        else:
            segs.append({'start': round(cur['start'], 3), 'end': round(w['start'], 3), 'bpm': round(float(np.median(cur['bpms'])), 2)})
            cur = {'start': w['start'], 'end': w['end'], 'bpms': [w['bpm']]}
    segs.append({'start': round(cur['start'], 3), 'end': round(dur, 3), 'bpm': round(float(np.median(cur['bpms'])), 2)})
    return segs[0]['bpm'], segs


def _best_beat_groups_and_phase(folded_profile, candidate_groups: list[list[int]], sig: list[int]):
    """Find best rotation (downbeat bin) and additive beat_groups for an L-bin eighth-note profile."""
    import numpy as np

    prof = np.asarray(folded_profile, dtype=np.float64)
    L = len(prof)
    mean_val = float(np.mean(prof))
    if mean_val <= 1e-9:
        return 0, candidate_groups[0], 0.0

    # Normalize by mean (scale-invariant across different bar lengths L!)
    p_rel = prof / mean_val
    best = (-1e9, 0, candidate_groups[0])
    for rot in range(L):
        r = np.roll(p_rel, -rot)
        downbeat_score = (float(r[0]) - 1.0) * 0.45
        for grp in candidate_groups:
            starts = []
            acc = 0
            for g in grp:
                starts.append(acc)
                acc += g
            non_starts = [k for k in range(L) if k not in starts]
            accent_mean = float(np.mean(r[starts]))
            weak_mean = float(np.mean(r[non_starts])) if non_starts else 0.0
            contrast = accent_mean - weak_mean
            score = downbeat_score + 0.35 * contrast
            if score > best[0]:
                best = (score, rot, grp)
    return best[1], best[2], round(float(best[0]), 4)


def _analyze_meter_segment(
    onset_env,
    rms_env,
    chroma_novelty,
    sr: int,
    hop: int,
    t_start: float,
    t_end: float,
    bpm: float,
    mode: str,
) -> dict:
    """Estimate time signature, additive beat_groups, and downbeat phase for a time segment."""
    import numpy as np

    # Cap fixed-grid meter evaluation window to 35s so tiny BPM errors (~0.5%) never drift out of phase
    if t_end - t_start > 35.0:
        mid_t = 0.5 * (t_start + t_end)
        t_start = max(t_start, mid_t - 17.5)
        t_end = min(t_end, t_start + 35.0)

    fps = sr / hop
    eighth_sec = 30.0 / max(20.0, bpm)
    seg_dur = t_end - t_start
    n_eighths = int(math.floor(seg_dur / eighth_sec))
    if n_eighths < 8:
        return {
            'time_signature': [4, 4],
            'beat_groups': None,
            'downbeat_offset_sec': round(t_start, 4),
            'confidence': 0.0,
            'candidates': [],
        }

    # Find optimal sub-eighth phase offset maximizing onset energy on the eighth-note tatum grid
    phase_steps = 12
    best_phase = 0.0
    best_phase_e = -1.0
    for pi in range(phase_steps):
        ph = (pi / phase_steps) * eighth_sec
        grid_t = t_start + ph + np.arange(n_eighths) * eighth_sec
        frames = np.clip(np.round(grid_t * fps).astype(int), 0, len(onset_env) - 1)
        e = float(np.mean(onset_env[frames]))
        if e > best_phase_e:
            best_phase_e = e
            best_phase = ph

    # Sample onset strength, tatum RMS energy, and harmonic novelty on the locked eighth-note tatum grid
    grid_t = t_start + best_phase + np.arange(n_eighths) * eighth_sec
    rad = max(1, int(round(0.18 * eighth_sec * fps)))
    tatum_frames = max(2, int(round(0.75 * eighth_sec * fps)))
    o_grid = np.zeros(n_eighths, dtype=np.float64)
    r_grid = np.zeros(n_eighths, dtype=np.float64)
    c_grid = np.zeros(n_eighths, dtype=np.float64)
    n_env = len(onset_env)
    n_rms = len(rms_env)
    n_chr = len(chroma_novelty)
    for idx, gt in enumerate(grid_t):
        fc = int(round(gt * fps))
        lo, hi = max(0, fc - rad), min(n_env, fc + rad + 1)
        o_grid[idx] = float(np.max(onset_env[lo:hi])) if hi > lo else 0.0
        lo_r, hi_r = max(0, fc), min(n_rms, fc + tatum_frames)
        r_grid[idx] = float(np.mean(rms_env[lo_r:hi_r])) if hi_r > lo_r else 0.0
        lo_c, hi_c = max(0, fc - rad), min(n_chr, fc + rad + 1)
        c_grid[idx] = float(np.max(chroma_novelty[lo_c:hi_c])) if hi_c > lo_c else 0.0

    # Remove slow bar-to-bar loudness / chord-register drift via local moving-average subtraction
    def local_detrend(vec):
        k = min(len(vec), 9)
        if k < 3:
            return (vec - np.mean(vec)) / (np.std(vec) + 1e-8)
        kernel = np.ones(k, dtype=np.float64) / k
        smooth = np.convolve(np.pad(vec, k // 2, mode='edge'), kernel, mode='valid')[: len(vec)]
        det = vec - smooth
        return det / (np.std(det) + 1e-8)

    o_norm = local_detrend(o_grid)
    r_norm = local_detrend(r_grid)
    c_norm = local_detrend(c_grid)
    combined = 0.48 * r_norm + 0.34 * o_norm + 0.18 * c_norm

    def autocorr_lag(vec, lag: int) -> float:
        if lag <= 0 or lag >= len(vec) - 2:
            return -1.0
        a = vec[:-lag]
        b = vec[lag:]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b))
        return float(np.dot(a, b) / denom) if denom > 1e-9 else 0.0

    # Allowed candidate bar lengths (in eighth notes)
    if mode == 'standard':
        candidate_lengths = [4, 6, 8, 12]
    else:
        candidate_lengths = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]

    raw_ac = {L: autocorr_lag(combined, L) for L in candidate_lengths if L < n_eighths - 2}
    scored = []
    for L, ac1 in raw_ac.items():
        # Include second-bar periodicity (lag 2*L) if segment is long enough
        ac2 = autocorr_lag(combined, 2 * L) if (2 * L < n_eighths - 2) else ac1
        periodicity = 0.70 * ac1 + 0.30 * ac2

        # Fold RMS+onset+chroma profile modulo L
        n_bars = n_eighths // L
        if n_bars < 1:
            continue
        folded_r = np.mean(r_grid[: n_bars * L].reshape(n_bars, L), axis=0)
        folded_o = np.mean(o_grid[: n_bars * L].reshape(n_bars, L), axis=0)
        folded_c = np.mean(c_grid[: n_bars * L].reshape(n_bars, L), axis=0)
        folded = (
            0.55 * (folded_r / (np.max(folded_r) + 1e-9))
            + 0.30 * (folded_o / (np.max(folded_o) + 1e-9))
            + 0.15 * (folded_c / (np.max(folded_c) + 1e-9))
        )

        # Parsimony: penalize trivial multiples (e.g. L=8 when L=4 is identical, L=12 when L=6 is identical)
        # ONLY if the half-length has equally strong or stronger autocorrelation
        half_pen = 0.0
        if L % 2 == 0 and (L // 2) in raw_ac:
            half_ac = raw_ac[L // 2]
            if half_ac >= ac1 - 0.03:
                # Exception: 4/4 (L=8) is strongly preferred over 2/4 (L=4) in standard/auto music
                if L == 8 and mode != 'math_rock':
                    half_pen = 0.0
                else:
                    half_pen = 0.09

        for sig, grp_list, is_std in METER_SPECS[L]:
            rot, best_grp, grp_score = _best_beat_groups_and_phase(folded, grp_list, sig)
            prior = 0.0
            if mode == 'auto':
                prior = 0.04 if sig == [4, 4] else (0.025 if is_std else 0.0)
            elif mode == 'standard':
                prior = 0.06 if sig == [4, 4] else 0.02
            else:
                # math_rock: minimal tie-breaker only between 4/4 and 2/4
                prior = 0.015 if sig == [4, 4] else 0.0

            # Only emit explicit beat_groups for odd/additive meters (not standard 4/4, 3/4, 2/4, 6/8, 12/8)
            emit_groups = None if (sig in ([4, 4], [3, 4], [2, 4], [6, 8], [12, 8])) else best_grp
            # For x/4 meters (5/4, 7/4), beat_groups in timeline.py must sum to sig[0] (quarter notes)
            if emit_groups is not None and sig[1] == 4:
                # Convert eighth-note groupings to quarter-note groupings if divisible by 2, else omit
                if all(g % 2 == 0 for g in emit_groups) and sum(g // 2 for g in emit_groups) == sig[0]:
                    emit_groups = [g // 2 for g in emit_groups]
                else:
                    emit_groups = None

            total_score = periodicity + 0.35 * grp_score + prior - half_pen
            downbeat_t = float(grid_t[rot]) if rot < len(grid_t) else float(t_start + best_phase)
            scored.append(
                {
                    'time_signature': sig,
                    'beat_groups': emit_groups,
                    'score': round(float(total_score), 4),
                    'autocorr': round(float(ac1), 4),
                    'downbeat_offset_sec': round(downbeat_t, 4),
                }
            )

    scored.sort(key=lambda x: -x['score'])
    if not scored:
        return {
            'time_signature': [4, 4],
            'beat_groups': None,
            'downbeat_offset_sec': round(t_start, 4),
            'confidence': 0.0,
            'candidates': [],
        }

    top = scored[0]
    margin = top['score'] - (scored[1]['score'] if len(scored) > 1 else 0.0)
    conf = round(max(0.0, min(1.0, 0.5 + 2.5 * margin)), 3)
    return {
        'time_signature': top['time_signature'],
        'beat_groups': top['beat_groups'],
        'downbeat_offset_sec': top['downbeat_offset_sec'],
        'confidence': conf,
        'candidates': scored[:3],
    }


def _estimate_key_from_chroma(chroma_vec) -> dict:
    """Match a 12-bin chroma vector against major/minor Krumhansl-Temperley profiles."""
    import numpy as np

    c = np.asarray(chroma_vec, dtype=np.float64)
    if float(np.sum(c)) <= 1e-9:
        return {'key_name': 'C major', 'key_fifths': 0, 'confidence': 0.0, 'candidates': []}

    c_z = (c - np.mean(c)) / (np.std(c) + 1e-9)
    maj = np.asarray(MAJOR_PROFILE, dtype=np.float64)
    maj_z = (maj - np.mean(maj)) / (np.std(maj) + 1e-9)
    min_p = np.asarray(MINOR_PROFILE, dtype=np.float64)
    min_z = (min_p - np.mean(min_p)) / (np.std(min_p) + 1e-9)

    cands = []
    for tonic in range(12):
        r_maj = float(np.dot(c_z, np.roll(maj_z, tonic)) / 12.0)
        name_m, fifths_m = MAJOR_KEYS[tonic]
        cands.append({'key_name': name_m, 'key_fifths': fifths_m, 'correlation': round(r_maj, 4)})

        r_min = float(np.dot(c_z, np.roll(min_z, tonic)) / 12.0)
        name_n, fifths_n = MINOR_KEYS[tonic]
        cands.append({'key_name': name_n, 'key_fifths': fifths_n, 'correlation': round(r_min, 4)})

    cands.sort(key=lambda x: -x['correlation'])
    top = cands[0]
    # Confidence based on correlation strength and margin over best non-relative key_fifths
    diff_fifths = next((x for x in cands[1:] if x['key_fifths'] != top['key_fifths']), cands[1])
    margin = top['correlation'] - diff_fifths['correlation']
    conf = round(max(0.0, min(1.0, 0.5 * max(0.0, top['correlation']) + 2.0 * max(0.0, margin))), 3)
    return {
        'key_name': top['key_name'],
        'key_fifths': top['key_fifths'],
        'correlation': top['correlation'],
        'confidence': conf,
        'candidates': cands[:3],
    }


def _detect_key_segments(chroma, rms, sr: int, hop: int, dur: float, mode: str) -> tuple[dict, list[dict]]:
    """Estimate global key and detect mid-song key modulations with hysteresis."""
    import numpy as np

    weights = np.maximum(rms, 0.0)
    if float(np.sum(weights)) <= 1e-9:
        weights = np.ones_like(weights)
    global_chroma = np.average(chroma, axis=1, weights=weights)
    global_key = _estimate_key_from_chroma(global_chroma)

    win_sec = 10.0 if mode == 'math_rock' else 14.0
    step_sec = 4.0 if mode == 'math_rock' else 6.0
    if dur < win_sec * 1.4:
        return global_key, [{'start': 0.0, 'end': round(dur, 3), 'key_name': global_key['key_name'], 'key_fifths': global_key['key_fifths'], 'confidence': global_key['confidence']}]

    fps = sr / hop
    win_keys = []
    t = 0.0
    while t < dur - 3.0:
        t_end = min(dur, t + win_sec)
        if t_end - t < 5.0:
            break
        f0 = int(round(t * fps))
        f1 = min(chroma.shape[1], int(round(t_end * fps)))
        w_seg = weights[f0:f1]
        if len(w_seg) < 8 or float(np.sum(w_seg)) <= 1e-9:
            t += step_sec
            continue
        c_seg = np.average(chroma[:, f0:f1], axis=1, weights=w_seg)
        k_est = _estimate_key_from_chroma(c_seg)
        win_keys.append({'start': round(t, 3), 'end': round(t_end, 3), **k_est})
        t += step_sec

    if not win_keys:
        return global_key, [{'start': 0.0, 'end': round(dur, 3), 'key_name': global_key['key_name'], 'key_fifths': global_key['key_fifths'], 'confidence': global_key['confidence']}]

    # Merge contiguous windows sharing the same key_fifths; require >=2 consecutive windows to confirm modulation
    segs = []
    cur = {
        'start': 0.0,
        'end': win_keys[0]['end'],
        'key_fifths': win_keys[0]['key_fifths'],
        'key_name': win_keys[0]['key_name'],
        'confs': [win_keys[0]['confidence']],
        'count': 1,
    }
    for wk in win_keys[1:]:
        if wk['key_fifths'] == cur['key_fifths']:
            cur['end'] = wk['end']
            cur['confs'].append(wk['confidence'])
            cur['count'] += 1
        else:
            segs.append(cur)
            cur = {
                'start': wk['start'],
                'end': wk['end'],
                'key_fifths': wk['key_fifths'],
                'key_name': wk['key_name'],
                'confs': [wk['confidence']],
                'count': 1,
            }
    segs.append(cur)

    # Absorb 1-window blips into neighbors to avoid false modulations on passing chords
    merged = []
    for s in segs:
        if s['count'] == 1 and merged:
            merged[-1]['end'] = s['end']
        elif merged and merged[-1]['key_fifths'] == s['key_fifths']:
            merged[-1]['end'] = s['end']
            merged[-1]['confs'].extend(s['confs'])
            merged[-1]['count'] += s['count']
        else:
            merged.append(s)
    if merged:
        merged[0]['start'] = 0.0
        merged[-1]['end'] = round(dur, 3)

    key_segments = [
        {
            'start': round(s['start'], 3),
            'end': round(s['end'], 3),
            'key_name': s['key_name'],
            'key_fifths': s['key_fifths'],
            'confidence': round(sum(s['confs']) / len(s['confs']), 3),
        }
        for s in merged
    ]
    return global_key, key_segments


def analyze_audio_structure(audio_path: Path, mode: str = 'auto', bpm_override: float | None = None) -> dict:
    import librosa, numpy as np

    sr = 22050
    hop = 256
    y, _ = librosa.load(str(audio_path), sr=sr, mono=True)
    if len(y) < 4096 or not np.isfinite(y).all() or float(np.max(np.abs(y))) < 1e-8:
        raise ValueError('Input audio is too short, silent, or invalid.')
    dur = len(y) / sr

    # 1. Onset & harmonic novelty envelopes
    onset_env = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop)
    tuning_est = float(librosa.estimate_tuning(y=y, sr=sr))
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, tuning=tuning_est)
    chroma_diff = np.maximum(0.0, np.diff(chroma, axis=1, prepend=chroma[:, :1]))
    chroma_novelty = np.sum(chroma_diff, axis=0)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop, center=True)[0]
    n_f = min(len(onset_env), chroma.shape[1], len(rms))
    onset_env = onset_env[:n_f]
    chroma = chroma[:, :n_f]
    chroma_novelty = chroma_novelty[:n_f]
    rms = rms[:n_f]

    # 2. Tempo & tempo segments
    if bpm_override is not None:
        if not 20.0 <= bpm_override <= 400.0:
            raise ValueError(f'Invalid --bpm override: {bpm_override}')
        base_bpm = round(float(bpm_override), 2)
        tempo_segments = [{'start': 0.0, 'end': round(dur, 3), 'bpm': base_bpm}]
    else:
        base_bpm, tempo_segments = _estimate_local_tempos(onset_env, sr, hop, dur, mode)

    # 3. Compound-meter (6/8, 12/8) dotted-quarter harmonic check:
    # librosa.feature.tempo often locks onto the dotted-quarter beat (2/3 of quarter BPM) on 6/8 / 12/8 songs.
    if bpm_override is None and len(tempo_segments) == 1:
        b0 = tempo_segments[0]['bpm']
        probe_s = min(15.0, dur * 0.15) if dur > 45.0 else 0.0
        probe_e = min(dur, probe_s + 30.0)
        res_base = _analyze_meter_segment(onset_env, rms, chroma_novelty, sr, hop, probe_s, probe_e, b0, mode)
        alt_bpm = round(b0 * 1.5, 2) if b0 * 1.5 <= 220.0 else round(b0 * 0.75, 2)
        res_alt = _analyze_meter_segment(onset_env, rms, chroma_novelty, sr, hop, probe_s, probe_e, alt_bpm, mode)
        alt_sig = res_alt['time_signature']
        base_top = res_base['candidates'][0] if res_base['candidates'] else {'autocorr': 0.0, 'score': 0.0}
        alt_top = res_alt['candidates'][0] if res_alt['candidates'] else {'autocorr': 0.0, 'score': 0.0}
        if alt_sig in ([6, 8], [12, 8], [9, 8]) and alt_top['score'] >= base_top['score'] + 0.08 and alt_top['autocorr'] >= base_top['autocorr'] + 0.08:
            base_bpm = alt_bpm
            tempo_segments[0]['bpm'] = alt_bpm

    # 4. Meter & odd-meter beat_groups per structural window (splitting long segments in math_rock/auto)
    meter_segments = []
    for tseg in tempo_segments:
        seg_s, seg_e, seg_bpm = tseg['start'], tseg['end'], tseg['bpm']
        seg_len = seg_e - seg_s
        whole_res = _analyze_meter_segment(onset_env, rms, chroma_novelty, sr, hop, seg_s, seg_e, seg_bpm, mode)
        # In math_rock mode, inspect sub-windows to catch mid-song meter changes;
        # in auto mode, only split if sub-windows show strong confident meter shifts.
        sub_win = 12.0 if mode == 'math_rock' else 24.0
        if seg_len >= sub_win * 1.8 and mode != 'standard':
            n_sub = max(2, int(round(seg_len / sub_win)))
            step = seg_len / n_sub
            sub_results = []
            for k in range(n_sub):
                a_t = seg_s + k * step
                b_t = seg_e if k == n_sub - 1 else (seg_s + (k + 1) * step)
                m_res = _analyze_meter_segment(onset_env, rms, chroma_novelty, sr, hop, a_t, b_t, seg_bpm, mode)
                # In auto mode, keep segment-dominant meter unless sub-window strongly contradicts it
                if mode == 'auto' and m_res['time_signature'] != whole_res['time_signature']:
                    top_ac = m_res['candidates'][0]['autocorr'] if m_res['candidates'] else 0.0
                    if top_ac < 0.40 or m_res['confidence'] < 0.65:
                        m_res = dict(whole_res, downbeat_offset_sec=m_res['downbeat_offset_sec'])
                sub_results.append({'start': round(a_t, 3), 'end': round(b_t, 3), 'bpm': seg_bpm, **m_res})
            for sr_item in sub_results:
                if (
                    meter_segments
                    and meter_segments[-1]['time_signature'] == sr_item['time_signature']
                    and meter_segments[-1]['beat_groups'] == sr_item['beat_groups']
                    and abs(meter_segments[-1]['bpm'] - sr_item['bpm']) <= 0.1
                ):
                    meter_segments[-1]['end'] = sr_item['end']
                else:
                    meter_segments.append(sr_item)
        else:
            meter_segments.append({'start': round(seg_s, 3), 'end': round(seg_e, 3), 'bpm': seg_bpm, **whole_res})

    # 4. Key & key modulations
    global_key, key_segments = _detect_key_segments(chroma, rms, sr, hop, dur, mode)

    # 5. Build a ready-to-use candidate tempo_map.json
    first_m = meter_segments[0]
    first_downbeat = first_m['downbeat_offset_sec']
    base_sig = first_m['time_signature']
    base_bg = first_m['beat_groups']
    base_key_fifths = key_segments[0]['key_fifths']

    # Build initial timeline to map change timestamps -> measure numbers
    tempo_changes = []
    meter_changes = []
    key_changes = []

    # Approximate measure mapping sequentially across segments
    cur_t = first_downbeat
    cur_m = 1
    cur_sig = base_sig
    cur_bpm = base_bpm

    def advance_to_time(target_t: float) -> int:
        nonlocal cur_t, cur_m
        bar_q = (cur_sig[0] * 4.0) / cur_sig[1]
        bar_sec = bar_q * (60.0 / cur_bpm)
        if target_t <= cur_t + 0.5 * bar_sec:
            return cur_m
        n_bars = max(1, int(round((target_t - cur_t) / max(1e-6, bar_sec))))
        cur_m += n_bars
        cur_t += n_bars * bar_sec
        return cur_m

    for seg in tempo_segments[1:]:
        m_idx = advance_to_time(seg['start'])
        tempo_changes.append({'measure': m_idx, 'bpm': seg['bpm'], 'at_seconds': seg['start']})
        cur_bpm = seg['bpm']
        cur_t = seg['start']

    # Re-walk for meter_changes using timeline
    tmp_map = {
        'bpm': base_bpm,
        'time_signature': base_sig,
        'beat_groups': base_bg,
        'key_fifths': base_key_fifths,
        'first_downbeat': first_downbeat,
        'tempo_changes': tempo_changes,
    }
    base_bars = tl.build_timeline(tmp_map, default_anchor_sec=first_downbeat, total_duration=dur)

    for mseg in meter_segments[1:]:
        m_idx, _, _ = tl.map_time_to_bar_beat(mseg['start'], base_bars)
        m_idx = max(2, m_idx)
        entry = {'measure': m_idx, 'time_signature': mseg['time_signature']}
        if mseg['beat_groups']:
            entry['beat_groups'] = mseg['beat_groups']
        if not meter_changes or meter_changes[-1]['measure'] != m_idx:
            meter_changes.append(entry)

    tmp_map['meter_changes'] = meter_changes
    refined_bars = tl.build_timeline(tmp_map, default_anchor_sec=first_downbeat, total_duration=dur)
    for kseg in key_segments[1:]:
        m_idx, _, _ = tl.map_time_to_bar_beat(kseg['start'], refined_bars)
        m_idx = max(2, m_idx)
        if not key_changes or key_changes[-1]['measure'] != m_idx:
            key_changes.append({'measure': m_idx, 'key_fifths': kseg['key_fifths']})

    tempo_map_candidate = {
        'bpm': base_bpm,
        'time_signature': base_sig,
        'key_fifths': base_key_fifths,
        'first_downbeat': first_downbeat,
        'tempo_changes': tempo_changes,
        'meter_changes': meter_changes,
        'key_changes': key_changes,
    }
    if base_bg:
        tempo_map_candidate['beat_groups'] = base_bg

    uncertainty_reasons = []
    first_cands = first_m.get('candidates', [])
    if first_m.get('confidence', 0.0) < 0.70:
        cand_desc = ', '.join(
            f'{c["time_signature"][0]}/{c["time_signature"][1]}'
            + (f' {c["beat_groups"]}' if c.get('beat_groups') else '')
            for c in first_cands[:3]
        )
        uncertainty_reasons.append(f'meter confidence is low ({first_m.get("confidence", 0.0):.2f}; top candidates: {cand_desc})')
    if len(meter_changes) >= 2:
        uncertainty_reasons.append(f'{len(meter_changes)} mid-song meter changes detected; confirm whether the song is steady meter or genuinely mixed-meter')
    if tempo_changes:
        uncertainty_reasons.append(f'{len(tempo_changes)} tempo change(s) detected')
    if global_key.get('confidence', 0.0) < 0.65:
        k_desc = ', '.join(c['key_name'] for c in global_key.get('candidates', [])[:3])
        uncertainty_reasons.append(f'key confidence is low ({global_key.get("confidence", 0.0):.2f}; top candidates: {k_desc})')
    needs_confirmation = bool(uncertainty_reasons)

    is_odd = base_sig[0] in (5, 7, 9, 11, 13) or any(m['time_signature'][0] in (5, 7, 9, 11, 13) for m in meter_segments)
    return {
        'source': str(audio_path.resolve()),
        'mode': mode,
        'duration_seconds': round(dur, 3),
        'tuning_offset_cents': round(tuning_est * 100.0, 1),
        'needs_user_confirmation': needs_confirmation,
        'uncertainty_reasons': uncertainty_reasons,
        'summary': {
            'bpm': base_bpm,
            'time_signature': base_sig,
            'beat_groups': base_bg,
            'key_name': key_segments[0]['key_name'],
            'key_fifths': base_key_fifths,
            'first_downbeat': first_downbeat,
            'has_odd_meter': is_odd,
            'has_tempo_changes': len(tempo_changes) > 0,
            'has_meter_changes': len(meter_changes) > 0,
            'has_key_changes': len(key_changes) > 0,
        },
        'global_key': global_key,
        'tempo_segments': tempo_segments,
        'meter_segments': meter_segments,
        'key_segments': key_segments,
        'tempo_map_candidate': tempo_map_candidate,
    }


def main() -> None:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('audio', type=Path, help='Input audio file (full mix preferred, or isolated bass/backing)')
    p.add_argument('--mode', choices=('auto', 'standard', 'math_rock'), default='auto',
                   help='Analysis profile: auto (default), standard (4/4,3/4,6/8,12/8), or math_rock (full odd/additive meters + finer change detection)')
    p.add_argument('--bpm', type=float, help='Optional known BPM to lock meter & beat_groups search')
    p.add_argument('--out', type=Path, help='Optional JSON path for full structure report')
    p.add_argument('--emit-tempo-map', type=Path, help='Optional path to write candidate tempo_map.json for analyze_bass.py --tempo-map')
    a = p.parse_args()

    if not a.audio.is_file():
        p.error(f'Audio file not found: {a.audio}')

    try:
        import librosa, numpy  # noqa: F401
    except ImportError:
        boot = Path(__file__).resolve().parent / 'bootstrap.py'
        p.error(f'Missing audio dependencies in the current Python environment. Run once: python3 "{boot}" --ensure')

    try:
        result = analyze_audio_structure(a.audio, mode=a.mode, bpm_override=a.bpm)
    except ValueError as e:
        p.error(str(e))

    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    if a.emit_tempo_map:
        a.emit_tempo_map.parent.mkdir(parents=True, exist_ok=True)
        a.emit_tempo_map.write_text(json.dumps(result['tempo_map_candidate'], ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

    s = result['summary']
    bg_str = f' groups={s["beat_groups"]}' if s['beat_groups'] else ''
    print(
        f'{a.audio.name}: {s["bpm"]} BPM | {s["time_signature"][0]}/{s["time_signature"][1]}{bg_str} | '
        f'{s["key_name"]} (fifths={s["key_fifths"]:+d}) | downbeat={s["first_downbeat"]}s'
    )
    if s['has_tempo_changes'] or s['has_meter_changes'] or s['has_key_changes']:
        tc = result['tempo_map_candidate']
        print(
            f'  Changes detected: {len(tc["tempo_changes"])} tempo, '
            f'{len(tc["meter_changes"])} meter, {len(tc["key_changes"])} key'
        )
    if result.get('needs_user_confirmation'):
        print('  Confirm with user before locking grid: ' + '; '.join(result['uncertainty_reasons']))
    if not a.out and not a.emit_tempo_map:
        print(json.dumps(result['summary'], ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
