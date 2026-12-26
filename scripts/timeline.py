#!/usr/bin/env python3
"""Shared timeline model for multi-tempo, multi-meter, multi-key, and anchored bass transcription.

Single source of truth used by analyze_bass.py, slice_audition.py, render_ab.py,
optimize_fingering.py, and build_bass_score.py.
"""
from fractions import Fraction
import json
from pathlib import Path

D = 960  # ticks per quarter note

TUNINGS = {
    'EADG': [43, 38, 33, 28],
    'DADG': [43, 38, 33, 26],
    'DROP_D': [43, 38, 33, 26],
    'EB': [42, 37, 32, 27],
    'HALF_STEP_DOWN': [42, 37, 32, 27],
    'DGCF': [41, 36, 31, 26],
    'D_STANDARD': [41, 36, 31, 26],
    'BEADG': [43, 38, 33, 28, 23],
    'AEADG': [43, 38, 33, 28, 21],
    'DROP_A': [43, 38, 33, 28, 21],
    'BEADGC': [48, 43, 38, 33, 28, 23],
}


def resolve_opens(obj: dict, tuning_arg: str | None = None, open_midi_arg: str | None = None) -> tuple[str, list[int]]:
    raw_open = open_midi_arg or obj.get('open_midi')
    tuning = (tuning_arg or obj.get('tuning', 'EADG')).upper()
    if raw_open:
        if isinstance(raw_open, str):
            opens = [int(x.strip()) for x in raw_open.split(',') if x.strip()]
        elif isinstance(raw_open, list):
            opens = [int(x) for x in raw_open]
        else:
            raise ValueError('open_midi must be a list of MIDI integers (string 1 highest to string N lowest)')
        if not 4 <= len(opens) <= 7 or any(not 12 <= v <= 72 for v in opens):
            raise ValueError(f'Invalid custom open_midi: {opens}')
        return tuning, opens
    if tuning not in TUNINGS:
        raise ValueError(f'Unknown tuning {tuning}; choose from {sorted(TUNINGS)} or set open_midi')
    return tuning, list(TUNINGS[tuning])


def min_pitch_hz_for_opens(opens: list[int] | None) -> float:
    """Return a safe pYIN fmin (Hz) covering the lowest open string with ~1.5 semitones of detune margin."""
    if not opens:
        return 29.0
    low_midi = min(opens)
    if low_midi >= 23:
        return 29.0
    return round(max(18.0, 440.0 * (2.0 ** ((low_midi - 1.5 - 69.0) / 12.0))), 2)


def ticks(n) -> int:
    q = Fraction(str(n)).limit_denominator(960) * D
    if q.denominator != 1:
        raise ValueError(f'Unsupported rhythmic precision: {n}; use standard fractions or triplets.')
    return int(q)


def validate_meter(sig) -> int:
    if (
        not isinstance(sig, list)
        or len(sig) != 2
        or any(type(x) is not int or x < 1 for x in sig)
        or sig[1] not in (1, 2, 4, 8, 16, 32)
    ):
        raise ValueError(f'Unsupported time signature: {sig}')
    return ticks(Fraction(sig[0] * 4, sig[1]))


def validate_key_fifths(fifths) -> int:
    if type(fifths) is not int or not -7 <= fifths <= 7:
        raise ValueError(f'key_fifths must be an integer between -7 and 7, got {fifths!r}')
    return fifths


def load_tempo_map_overrides(map_path: Path | None) -> dict:
    """Load an optional JSON file containing tempo_changes, meter_changes, key_changes, anchors, pickup_beats."""
    if not map_path:
        return {}
    data = json.loads(map_path.read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError(f'Tempo map must be a JSON object: {map_path}')
    return data


def validate_beat_groups(groups, sig: list[int]) -> list[int] | None:
    if groups is None:
        return None
    if (
        not isinstance(groups, list)
        or not groups
        or any(type(x) is not int or x < 1 for x in groups)
        or sum(groups) != sig[0]
    ):
        raise ValueError(f'beat_groups {groups!r} must be positive integers summing to numerator {sig[0]}')
    return list(groups)


def bar_beat_schedule(bar: dict) -> tuple[list[float], list[float]]:
    """Return (beat_times, sub_times) in seconds for a bar, respecting beat_groups and compound/odd meters."""
    bs, be = bar['start_sec'], bar['end_sec']
    bar_dur = max(1e-6, be - bs)
    sig = bar['sig']
    groups = bar.get('beat_groups')
    beat_times: list[float] = []
    sub_times: list[float] = []

    if groups:
        total_units = sum(groups)
        unit_sec = bar_dur / max(1, total_units)
        acc = 0
        for g in groups:
            bt = bs + acc * unit_sec
            beat_times.append(bt)
            for u in range(1, g):
                sub_times.append(bs + (acc + u) * unit_sec)
            acc += g
        return beat_times, sub_times

    if sig[1] == 8 and sig[0] >= 6 and sig[0] % 3 == 0:
        n_beats = sig[0] // 3
        step_sec = bar_dur / max(1, n_beats)
        sub_div = 3
    elif sig[1] == 8 and sig[0] % 2 == 1:
        # Odd 8th-note meters (3/8, 5/8, 7/8, ...): click true 8th-note units unless beat_groups is supplied
        n_beats = sig[0]
        step_sec = bar_dur / max(1, n_beats)
        sub_div = 2
    else:
        n_beats = max(1, int(round(bar['quarters'])))
        step_sec = bar_dur / n_beats
        sub_div = 4

    for bi in range(n_beats):
        bt = bs + bi * step_sec
        beat_times.append(bt)
        for si in range(1, sub_div):
            sub_times.append(bt + si * (step_sec / sub_div))
    return beat_times, sub_times


def normalize_changes(obj: dict) -> tuple[dict[int, list[int]], dict[int, float], dict[int, int], dict[int, float]]:
    """Extract validated (meters, tempos, keys, anchors) dictionaries keyed by 1-based measure number."""
    sig0 = obj.get('time_signature', [4, 4])
    validate_meter(sig0)
    bpm0 = float(obj.get('bpm', 0))
    if not 20 <= bpm0 <= 400:
        raise ValueError(f'Invalid base BPM: {bpm0}; expected 20-400')
    key0 = validate_key_fifths(obj.get('key_fifths', 0))

    meters: dict[int, list[int]] = {1: [int(sig0[0]), int(sig0[1])]}
    tempos: dict[int, float] = {1: bpm0}
    keys: dict[int, int] = {1: key0}
    anchors: dict[int, float] = {}

    if obj.get('first_downbeat') is not None:
        anchors[1] = float(obj['first_downbeat'])

    for c in obj.get('meter_changes', []):
        m = int(c['measure'])
        if m < 1:
            raise ValueError(f'meter_changes measure must be >= 1, got {m}')
        v = [int(c['time_signature'][0]), int(c['time_signature'][1])]
        validate_meter(v)
        meters[m] = v

    for c in obj.get('tempo_changes', []):
        m = int(c['measure'])
        v = float(c['bpm'])
        if m < 1 or not 20 <= v <= 400:
            raise ValueError(f'Invalid tempo change: {c}')
        tempos[m] = v
        if c.get('at_seconds') is not None:
            anchors[m] = float(c['at_seconds'])

    for c in obj.get('key_changes', []):
        m = int(c['measure'])
        if m < 1:
            raise ValueError(f'key_changes measure must be >= 1, got {m}')
        keys[m] = validate_key_fifths(c['key_fifths'])

    for c in obj.get('anchors', []):
        m = int(c['measure'])
        if m < 1:
            raise ValueError(f'anchors measure must be >= 1, got {m}')
        anchors[m] = float(c['at_seconds'])

    return meters, tempos, keys, anchors


def build_timeline(
    obj: dict,
    default_anchor_sec: float | None = None,
    total_duration: float | None = None,
    min_measure_count: int = 1,
) -> list[dict]:
    """Build per-measure timeline dicts with ticks, exact seconds, meter, BPM, effective BPM, and key_fifths.

    Each bar dict has:
      measure, start_tick, end_tick, start_sec, end_sec, sig, bpm, effective_bpm,
      key_fifths, anchored (bool), quarters (float)
    """
    meters, tempos, keys, anchors = normalize_changes(obj)
    if 1 not in anchors and default_anchor_sec is not None:
        anchors[1] = float(default_anchor_sec)
    elif 1 not in anchors:
        anchors[1] = 0.0

    pickup_beats_raw = obj.get('pickup_beats', 0) or 0
    pickup_ticks = ticks(pickup_beats_raw) if pickup_beats_raw else 0
    sig0 = meters[1]
    if pickup_ticks < 0 or pickup_ticks >= validate_meter(sig0):
        raise ValueError('pickup_beats must be >= 0 and shorter than one full bar')

    events = obj.get('events', [])
    sections = obj.get('sections', [])
    max_m = max(
        [
            1,
            int(min_measure_count),
            int(obj.get('measure_count', 0) or 0),
            *meters.keys(),
            *tempos.keys(),
            *keys.keys(),
            *anchors.keys(),
        ]
        + [int(e['measure']) for e in events if int(e['measure']) >= 1]
        + [int(s['measure']) for s in sections if int(s['measure']) >= 1]
    )
    if max_m > 10000:
        raise ValueError('Too many measures (> 10000)')

    beat_groups_map: dict[int, list[int] | None] = {
        1: validate_beat_groups(obj.get('beat_groups'), meters[1])
    }
    for c in obj.get('meter_changes', []):
        m = int(c['measure'])
        beat_groups_map[m] = validate_beat_groups(c.get('beat_groups'), meters[m])

    bars: list[dict] = []
    cur_tick = 0
    if pickup_ticks > 0:
        bars.append(
            {
                'measure': 0,
                'start_tick': 0,
                'end_tick': pickup_ticks,
                'sig': list(sig0),
                'beat_groups': beat_groups_map[1],
                'bpm': tempos[1],
                'effective_bpm': tempos[1],
                'key_fifths': keys[1],
                'anchored': False,
                'quarters': pickup_ticks / D,
            }
        )
        cur_tick = pickup_ticks

    cur_sig = meters[1]
    cur_bg = beat_groups_map[1]
    cur_bpm = tempos[1]
    cur_key = keys[1]
    for m in range(1, max_m + 1):
        if m in meters:
            cur_sig = meters[m]
            cur_bg = beat_groups_map.get(m)
        cur_bpm = tempos.get(m, cur_bpm)
        cur_key = keys.get(m, cur_key)
        bar_ticks = validate_meter(cur_sig)
        bars.append(
            {
                'measure': m,
                'start_tick': cur_tick,
                'end_tick': cur_tick + bar_ticks,
                'sig': list(cur_sig),
                'beat_groups': list(cur_bg) if cur_bg else None,
                'bpm': cur_bpm,
                'effective_bpm': cur_bpm,
                'key_fifths': cur_key,
                'anchored': m in anchors,
                'quarters': bar_ticks / D,
            }
        )
        cur_tick += bar_ticks

    # Ensure timeline extends past any event whose duration crosses the last measure boundary
    if events:
        m_to_bar = {b['measure']: b for b in bars}
        max_ev_end_tick = 0
        for e in events:
            em = int(e['measure'])
            if em in m_to_bar and 'beat' in e and 'duration' in e:
                st_tk = m_to_bar[em]['start_tick'] + ticks(Fraction(str(e['beat'])) - 1)
                en_tk = st_tk + ticks(e['duration'])
                if en_tk > max_ev_end_tick:
                    max_ev_end_tick = en_tk
        while bars[-1]['end_tick'] < max_ev_end_tick and len(bars) < 10000:
            next_m = bars[-1]['measure'] + 1
            if next_m in meters:
                cur_sig = meters[next_m]
                cur_bg = beat_groups_map.get(next_m)
            cur_bpm = tempos.get(next_m, cur_bpm)
            cur_key = keys.get(next_m, cur_key)
            bar_ticks = validate_meter(cur_sig)
            bars.append(
                {
                    'measure': next_m,
                    'start_tick': cur_tick,
                    'end_tick': cur_tick + bar_ticks,
                    'sig': list(cur_sig),
                    'beat_groups': list(cur_bg) if cur_bg else None,
                    'bpm': cur_bpm,
                    'effective_bpm': cur_bpm,
                    'key_fifths': cur_key,
                    'anchored': next_m in anchors,
                    'quarters': bar_ticks / D,
                }
            )
            cur_tick += bar_ticks

    # Assign start_sec / end_sec using nominal durations, re-anchored exactly at each anchor barline.
    m1_idx = next(i for i, b in enumerate(bars) if b['measure'] == 1)
    anchor_indices = sorted(i for i, b in enumerate(bars) if b['measure'] in anchors)

    # Validate anchor timestamps are strictly increasing
    for i1, i2 in zip(anchor_indices, anchor_indices[1:]):
        t1 = anchors[bars[i1]['measure']]
        t2 = anchors[bars[i2]['measure']]
        if t2 <= t1:
            raise ValueError(
                f'Anchor at measure {bars[i2]["measure"]} ({t2}s) must be > '
                f'measure {bars[i1]["measure"]} ({t1}s)'
            )

    # Solve segments between consecutive anchors
    for seg_i, idx_a in enumerate(anchor_indices):
        t_a = anchors[bars[idx_a]['measure']]
        if seg_i + 1 < len(anchor_indices):
            idx_b = anchor_indices[seg_i + 1]
            t_b = anchors[bars[idx_b]['measure']]
            nom_durs = [bars[k]['quarters'] * (60.0 / bars[k]['bpm']) for k in range(idx_a, idx_b)]
            nom_total = sum(nom_durs)
            scale = (t_b - t_a) / max(1e-9, nom_total)
            t_cur = t_a
            for k, nd in zip(range(idx_a, idx_b), nom_durs):
                bars[k]['start_sec'] = t_cur
                dur_k = nd * scale
                bars[k]['end_sec'] = t_cur + dur_k
                bars[k]['effective_bpm'] = round(bars[k]['quarters'] * 60.0 / max(1e-9, dur_k), 4)
                t_cur += dur_k
            # Snap exact endpoint to avoid floating accumulation
            bars[idx_b - 1]['end_sec'] = t_b
        else:
            # Final open-ended segment integrates forward at exact nominal BPM
            t_cur = t_a
            for k in range(idx_a, len(bars)):
                dur_k = bars[k]['quarters'] * (60.0 / bars[k]['bpm'])
                bars[k]['start_sec'] = t_cur
                bars[k]['end_sec'] = t_cur + dur_k
                bars[k]['effective_bpm'] = round(bars[k]['bpm'], 4)
                t_cur += dur_k

    # If audio extends beyond last computed bar, keep appending bars at final meter/bpm/key
    if total_duration is not None and total_duration > bars[-1]['end_sec'] + 1e-4:
        last_sig = list(bars[-1]['sig'])
        last_bpm = bars[-1]['bpm']
        last_key = bars[-1]['key_fifths']
        bar_ticks = validate_meter(last_sig)
        quarters = bar_ticks / D
        dur_bar = quarters * (60.0 / last_bpm)
        while bars[-1]['end_sec'] < total_duration - 1e-4 and len(bars) < 10000:
            next_m = bars[-1]['measure'] + 1
            t0 = bars[-1]['end_sec']
            bars.append(
                {
                    'measure': next_m,
                    'start_tick': bars[-1]['end_tick'],
                    'end_tick': bars[-1]['end_tick'] + bar_ticks,
                    'start_sec': t0,
                    'end_sec': t0 + dur_bar,
                    'sig': list(last_sig),
                    'beat_groups': list(bars[-1]['beat_groups']) if bars[-1].get('beat_groups') else None,
                    'bpm': last_bpm,
                    'effective_bpm': round(last_bpm, 4),
                    'key_fifths': last_key,
                    'anchored': False,
                    'quarters': quarters,
                }
            )

    # Pickup bar 0 runs backwards from Measure 1 anchor
    for i in range(m1_idx - 1, -1, -1):
        dur_k = bars[i]['quarters'] * (60.0 / bars[i]['bpm'])
        bars[i]['end_sec'] = bars[i + 1]['start_sec']
        bars[i]['start_sec'] = bars[i]['end_sec'] - dur_k
        bars[i]['effective_bpm'] = round(bars[i]['bpm'], 4)

    return bars


def tick_to_sec(tk: int, bars: list[dict]) -> float:
    if tk <= bars[0]['start_tick']:
        q = (tk - bars[0]['start_tick']) / D
        return bars[0]['start_sec'] + q * (60.0 / bars[0]['effective_bpm'])
    for b in bars:
        if b['start_tick'] <= tk < b['end_tick']:
            frac = (tk - b['start_tick']) / max(1, b['end_tick'] - b['start_tick'])
            return b['start_sec'] + frac * (b['end_sec'] - b['start_sec'])
    last = bars[-1]
    over_q = (tk - last['end_tick']) / D
    return last['end_sec'] + over_q * (60.0 / last['effective_bpm'])


def map_time_to_bar_beat(t: float, bars: list[dict]) -> tuple[int, float, float]:
    """Return (measure, beat_raw, effective_bpm_at_bar) for a timestamp in seconds."""
    if t < bars[0]['start_sec']:
        # Before start of pickup or Measure 1
        rel_q = (t - bars[0]['start_sec']) / (60.0 / bars[0]['effective_bpm'])
        return 0, round(rel_q, 3), bars[0]['effective_bpm']
    for b in bars:
        if b['start_sec'] <= t < b['end_sec']:
            frac = (t - b['start_sec']) / max(1e-9, b['end_sec'] - b['start_sec'])
            beat = 1.0 + frac * b['quarters']
            return b['measure'], round(beat, 3), b['effective_bpm']
    last = bars[-1]
    extra_q = (t - last['end_sec']) / (60.0 / last['effective_bpm'])
    return last['measure'], round(1.0 + last['quarters'] + extra_q, 3), last['effective_bpm']


def compute_sync_points(bars: list[dict], sample_rate: int = 44100) -> list[dict]:
    """Compute Guitar Pro 8 SyncPoint candidates at Measure 1 and every tempo/anchor change."""
    sps = []
    prev_eff = None
    prev_bpm = None
    for b in bars:
        if b['measure'] < 1:
            continue
        is_change = (
            b['measure'] == 1
            or b['anchored']
            or prev_bpm is None
            or abs(b['bpm'] - prev_bpm) > 0.05
            or (prev_eff is not None and abs(b['effective_bpm'] - prev_eff) > 0.5)
        )
        if is_change:
            sps.append(
                {
                    'measure': b['measure'],
                    'bar_index_0based': b['measure'] - 1,
                    'original_tempo': round(b['bpm'], 3),
                    'modified_tempo': round(b['effective_bpm'], 3),
                    'time_seconds': round(b['start_sec'], 6),
                    'frame_offset': int(round(b['start_sec'] * sample_rate)),
                }
            )
        prev_bpm = b['bpm']
        prev_eff = b['effective_bpm']
    return sps
