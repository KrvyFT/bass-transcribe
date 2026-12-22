#!/usr/bin/env python3
"""Validate bass events (monophonic + double-stop chords), write standard MusicXML+TAB and sounding MIDI."""
import argparse, json, math, os, shutil, struct, subprocess, sys, tempfile, zipfile
from fractions import Fraction
from pathlib import Path
import xml.etree.ElementTree as ET

D = 960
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
FLAT_TUNINGS = {'EB', 'HALF_STEP_DOWN', 'DGCF', 'D_STANDARD'}

CONNECTED_TECH = {'slide_up', 'slide_down', 'hammer', 'pull'}
TECH = CONNECTED_TECH | {
    'normal',
    'ghost',
    'slap',
    'pop',
    'staccato',
    'slide_in_up',
    'slide_in_down',
    'slide_out_down',
    'slide_out_up',
    'accent',
    'tenuto',
    'let_ring',
    'vibrato',
    'palm_mute',
    'harmonic',
}

SHARP_PITCHES = [
    ('C', 0), ('C', 1), ('D', 0), ('D', 1), ('E', 0), ('F', 0),
    ('F', 1), ('G', 0), ('G', 1), ('A', 0), ('A', 1), ('B', 0),
]
FLAT_PITCHES = [
    ('C', 0), ('D', -1), ('D', 0), ('E', -1), ('E', 0), ('F', 0),
    ('G', -1), ('G', 0), ('A', -1), ('A', 0), ('B', -1), ('B', 0),
]
NATURAL_PC = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}
SHARP_ORDER = ['F', 'C', 'G', 'D', 'A', 'E', 'B']
FLAT_ORDER = ['B', 'E', 'A', 'D', 'G', 'C', 'F']

TYPES = [
    ('whole', Fraction(4, 1)),
    ('half', Fraction(2, 1)),
    ('quarter', Fraction(1, 1)),
    ('eighth', Fraction(1, 2)),
    ('16th', Fraction(1, 4)),
    ('32nd', Fraction(1, 8)),
    ('64th', Fraction(1, 16)),
]

BINARY_VALUES: list[tuple[int, str, int, bool]] = []
TRIPLET_VALUES: list[tuple[int, str, int, bool]] = []
for _kind, _beats in TYPES:
    for _dots, _factor in ((0, Fraction(1, 1)), (1, Fraction(3, 2)), (2, Fraction(7, 4))):
        _v = D * _beats * _factor
        if _v.denominator == 1:
            BINARY_VALUES.append((int(_v), _kind, _dots, False))
    _vt = D * _beats * Fraction(2, 3)
    if _vt.denominator == 1:
        TRIPLET_VALUES.append((int(_vt), _kind, 0, True))
BINARY_VALUES.sort(reverse=True)
TRIPLET_VALUES.sort(reverse=True)
SINGLE_BINARY_MAP = {
    dur: (dur, kind, dots, False)
    for dur, kind, dots, _ in BINARY_VALUES
    if dots <= 1
}


def build_key_speller(fifths: int, prefer_flats: bool = False):
    """Build a MIDI pitch-class -> (step, alter) map respecting key_fifths."""
    fifths = max(-7, min(7, int(fifths)))
    table = dict(enumerate(FLAT_PITCHES if (fifths < 0 or (fifths == 0 and prefer_flats)) else SHARP_PITCHES))
    if fifths > 0:
        for step in SHARP_ORDER[:fifths]:
            pc = (NATURAL_PC[step] + 1) % 12
            table[pc] = (step, 1)
    elif fifths < 0:
        for step in FLAT_ORDER[:-fifths]:
            pc = (NATURAL_PC[step] - 1) % 12
            table[pc] = (step, -1)
    return table


def spell_midi(midi_val: int, key_table: dict[int, tuple[str, int]], spell_override: str | None = None) -> tuple[str, int, int]:
    pc = midi_val % 12
    if spell_override == 'flat':
        step, alter = FLAT_PITCHES[pc]
    elif spell_override == 'sharp':
        step, alter = SHARP_PITCHES[pc]
    else:
        step, alter = key_table[pc]
    # Handle enharmonic octave wrap for B# and Cb
    if step == 'C' and alter == -1:
        octave = (midi_val + 1) // 12 - 1
    elif step == 'B' and alter == 1:
        octave = (midi_val - 1) // 12 - 1
    else:
        octave = midi_val // 12 - 1
    return step, alter, octave


def ticks(n) -> int:
    q = Fraction(str(n)).limit_denominator(960) * D
    if q.denominator != 1:
        raise ValueError(f'Unsupported rhythmic precision: {n}; use standard fractions or triplets.')
    return int(q)


def child(parent, tag, value=None, **attrs):
    el = ET.SubElement(parent, tag, {k.replace('_', '-'): str(v) for k, v in attrs.items()})
    if value is not None:
        el.text = str(value)
    return el


def emit_pitch(parent, midi_val: int, key_table: dict[int, tuple[str, int]], prefix: str = '', spell_override: str | None = None):
    step, alter, octave = spell_midi(midi_val, key_table, spell_override)
    child(parent, prefix + 'step', step)
    if alter:
        child(parent, prefix + 'alter', alter)
    child(parent, prefix + 'octave', octave)


def metric(sig) -> int:
    if (
        not isinstance(sig, list)
        or len(sig) != 2
        or any(type(x) is not int or x < 1 for x in sig)
        or sig[1] not in (1, 2, 4, 8, 16, 32)
    ):
        raise ValueError(f'Unsupported time signature {sig}')
    return ticks(Fraction(sig[0] * 4, sig[1]))


def parse_open_midi(raw) -> list[int]:
    if isinstance(raw, str):
        vals = [int(x.strip()) for x in raw.split(',') if x.strip()]
    elif isinstance(raw, list):
        vals = [int(x) for x in raw]
    else:
        raise ValueError('open_midi must be a list of MIDI integers (string 1 highest to string N lowest)')
    if not 4 <= len(vals) <= 7 or any(not 12 <= v <= 72 for v in vals):
        raise ValueError(f'Invalid custom open_midi: {vals}')
    return vals


def load(path: Path, args):
    obj = json.loads(path.read_text())
    if isinstance(obj, list):
        obj = {'events': obj}
    events = obj.get('events')
    if not isinstance(events, list):
        raise ValueError('events must be a list')

    bpm = float(args.bpm or obj.get('bpm', 0))
    if not 20 <= bpm <= 400:
        raise ValueError('Supply a verified BPM (20-400)')

    sig = [int(x) for x in args.meter.split('/')] if args.meter else obj.get('time_signature')
    metric(sig)

    open_override = args.open_midi or obj.get('open_midi')
    tuning = (args.tuning or obj.get('tuning', 'EADG')).upper()
    if open_override:
        opens = parse_open_midi(open_override)
        if tuning not in TUNINGS:
            tuning = f'CUSTOM_{len(opens)}STR'
    else:
        if tuning not in TUNINGS:
            raise ValueError(f'Unknown tuning {tuning}; choose from {sorted(TUNINGS)} or provide "open_midi"')
        opens = TUNINGS[tuning]

    # Auto-fill missing string/fret or apply --auto-finger via Viterbi ergonomic optimizer
    need_auto = getattr(args, 'auto_finger', False) or any('string' not in e or 'fret' not in e for e in events)
    ergo_diffs = []
    if events:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from optimize_fingering import optimize_events
        probe = dict(obj, time_signature=sig, tuning=tuning, open_midi=opens)
        if getattr(args, 'pickup_beats', None) is not None:
            probe['pickup_beats'] = args.pickup_beats
        if need_auto:
            # Validate any explicitly provided string/fret before overwriting only when missing, unless --auto-finger
            if not getattr(args, 'auto_finger', False):
                for e in events:
                    if 'string' in e and 'fret' in e:
                        e.setdefault('lock_fingering', True)
            opt_obj, ergo_diffs = optimize_events(probe)
            events = opt_obj['events']
            obj['events'] = events
        else:
            # First let strict physical validation below catch impossible frets; store probe for post-validation lint
            pass

    pickup_beats_raw = args.pickup_beats if args.pickup_beats is not None else obj.get('pickup_beats', 0)
    pickup_ticks = ticks(pickup_beats_raw) if pickup_beats_raw else 0
    if pickup_ticks < 0 or pickup_ticks >= metric(sig):
        raise ValueError('pickup_beats must be >= 0 and shorter than one full bar')

    meters = {1: sig}
    tempos = {1: bpm}
    for c in obj.get('meter_changes', []):
        m = int(c['measure'])
        v = c['time_signature']
        metric(v)
        if m < 1:
            raise ValueError('meter change measure must be >= 1')
        meters[m] = v
    for c in obj.get('tempo_changes', []):
        m = int(c['measure'])
        v = float(c['bpm'])
        if m < 1 or not 20 <= v <= 400:
            raise ValueError('invalid tempo change')
        tempos[m] = v

    keys = {1: int(obj.get('key_fifths', 0))}
    for c in obj.get('key_changes', []):
        m = int(c['measure'])
        kf = int(c['key_fifths'])
        if m < 1 or not -7 <= kf <= 7:
            raise ValueError(f'invalid key change: {c}')
        keys[m] = kf

    sections = {}
    for s in obj.get('sections', []):
        sections[int(s['measure'])] = str(s['label'])

    max_measure = max(
        [1, int(obj.get('measure_count', 0)), *meters, *tempos, *keys, *sections]
        + [int(e['measure']) for e in events if int(e['measure']) >= 1]
    )
    if max_measure > 10000:
        raise ValueError('too many measures')

    # Build measure timeline: measure_nums[idx] maps to [starts[idx], starts[idx+1]]
    starts = [0]
    sigs = []
    bar_keys = []
    measure_nums = []
    if pickup_ticks > 0:
        measure_nums.append(0)
        sigs.append(sig)
        bar_keys.append(keys[1])
        starts.append(pickup_ticks)
        if 1 in tempos:
            tempos[0] = tempos[1]

    cur_sig = sig
    cur_key = keys[1]
    for m_num in range(1, max_measure + 1):
        cur_sig = meters.get(m_num, cur_sig)
        cur_key = keys.get(m_num, cur_key)
        measure_nums.append(m_num)
        sigs.append(cur_sig)
        bar_keys.append(cur_key)
        starts.append(starts[-1] + metric(cur_sig))

    def ensure_until(target_tick: int):
        nonlocal cur_sig, cur_key
        while starts[-1] < target_tick:
            next_m = (measure_nums[-1] + 1) if measure_nums else 1
            cur_sig = meters.get(next_m, cur_sig)
            cur_key = keys.get(next_m, cur_key)
            measure_nums.append(next_m)
            sigs.append(cur_sig)
            bar_keys.append(cur_key)
            starts.append(starts[-1] + metric(cur_sig))

    m_to_idx = {m_num: idx for idx, m_num in enumerate(measure_nums)}

    parsed = []
    for i, e in enumerate(events, 1):
        m = e['measure']
        midi_val = e['midi']
        st = e['string']
        fr = e['fret']
        tech = e.get('tech', 'normal')
        if (
            any(type(x) is not int for x in (m, midi_val, st, fr))
            or m not in m_to_idx
            or not 1 <= st <= len(opens)
            or not 0 <= fr <= 24
            or midi_val != opens[st - 1] + fr
        ):
            raise ValueError(f'Event {i}: impossible measure/string/fret/MIDI combination: {e}')
        if tech not in TECH:
            raise ValueError(f'Event {i}: unknown tech {tech}')
        idx = m_to_idx[m]
        bar_len = starts[idx + 1] - starts[idx]
        b = ticks(Fraction(str(e['beat'])) - 1)
        length = ticks(e['duration'])
        if b < 0 or b >= bar_len or length <= 0:
            raise ValueError(f'Event {i}: invalid beat/duration in measure {m}: {e}')
        parsed.append(dict(e, start=starts[idx] + b, end=starts[idx] + b + length, tech=tech))

    # Sort by start, then midi ascending (matches MuseScore internal <Chord>/<Note> pitch order)
    parsed.sort(key=lambda x: (x['start'], x['midi'], -x['string']))

    # Group simultaneous chord/double-stop notes vs sequential events
    groups: list[dict] = []
    for e in parsed:
        if groups and e['start'] == groups[-1]['start']:
            g = groups[-1]
            if e['end'] != g['end']:
                raise ValueError(
                    f'Overlapping notes with unequal durations at measure {e["measure"]} beat {e["beat"]}; '
                    'double-stops must share identical start and duration'
                )
            if any(n['string'] == e['string'] for n in g['notes']):
                raise ValueError(f'Two simultaneous notes on the same string {e["string"]} at measure {e["measure"]}')
            g['notes'].append(e)
        else:
            if groups and e['start'] < groups[-1]['end']:
                raise ValueError(
                    f'Overlapping notes in monophonic bass line between measure {groups[-1]["notes"][0]["measure"]} '
                    f'and measure {e["measure"]}'
                )
            groups.append({'start': e['start'], 'end': e['end'], 'notes': [e]})

    # Validate connected string transitions (slide_up, slide_down, hammer, pull)
    prev_g = None
    for g in groups:
        for e in g['notes']:
            if e['tech'] in CONNECTED_TECH:
                if not prev_g or prev_g['end'] != g['start']:
                    raise ValueError(
                        f'{e["tech"]} at measure {e["measure"]} beat {e["beat"]} requires an immediately '
                        'adjacent preceding note (or use slide_in_up / slide_in_down for unattached slides)'
                    )
                prev_same_str = next((p for p in prev_g['notes'] if p['string'] == e['string']), None)
                if not prev_same_str:
                    raise ValueError(f'{e["tech"]} requires adjacent notes on the same string {e["string"]}')
                up = e['midi'] > prev_same_str['midi']
                if e['midi'] == prev_same_str['midi'] or up != (e['tech'] in ('slide_up', 'hammer')):
                    raise ValueError(f'Technique direction {e["tech"]} contradicts MIDI pitch {prev_same_str["midi"]} -> {e["midi"]}')
                prev_same_str['transition_start'] = e['tech']
        prev_g = g

    end_tick = max([0] + [g['end'] for g in groups])
    ensure_until(end_tick)
    return obj, opens, tuning, starts, sigs, bar_keys, measure_nums, tempos, sections, groups


def _decompose_greedy(length: int, table: list[tuple[int, str, int, bool]]):
    rem = length
    out = []
    while rem > 0:
        # Prefer undotted / single-dotted over double-dotted when possible
        found = next((v for v in table if v[0] <= rem and v[2] <= 1), None)
        if found is None:
            found = next((v for v in table if v[0] <= rem), None)
        if not found:
            raise ValueError(f'Cannot notate remainder of {rem} divisions; revise rhythmic grid')
        out.append(found)
        rem -= found[0]
    return out


def _beat_geometry(bar_a: int, bar_b: int, sig: list[int]):
    bar_len = bar_b - bar_a
    if sig[1] == 8 and sig[0] >= 6 and sig[0] % 3 == 0:
        beat_step = 3 * (D // 2)  # dotted quarter = 1440
    else:
        beat_step = max(D // 4, (D * 4) // sig[1])
    mid = None
    if sig == [4, 4] or sig == [2, 2] or (sig[1] == 8 and sig[0] in (6, 12) and bar_len == sig[0] * (D // 2)):
        if bar_a + bar_len // 2 < bar_b:
            mid = bar_a + bar_len // 2
    beats = list(range(bar_a + beat_step, bar_b, beat_step))
    return beat_step, mid, beats


def split_span_in_bar(s: int, e: int, bar_a: int, bar_b: int, sig: list[int], is_rest: bool):
    """Split [s, e] inside [bar_a, bar_b] respecting beat visibility and separating binary vs triplet grids."""
    if s >= e:
        return []
    beat_step, mid, beat_lines = _beat_geometry(bar_a, bar_b, sig)

    def is_binary_pos(pos: int) -> bool:
        return (pos - bar_a) % 3 == 0

    # First separate any triplet-grid beats from binary-grid beats at beat boundaries
    if not (is_binary_pos(s) and is_binary_pos(e)):
        cuts = [s, *[b for b in beat_lines if s < b < e], e]
        pieces = []
        for u, v in zip(cuts, cuts[1:]):
            if is_binary_pos(u) and is_binary_pos(v):
                pieces.extend(split_span_in_bar(u, v, bar_a, bar_b, sig, is_rest))
            else:
                for item in _decompose_greedy(v - u, TRIPLET_VALUES):
                    pieces.append(item)
        return pieces

    dur = e - s
    if is_rest:
        # Whole-bar rest
        if s == bar_a and e == bar_b:
            if dur in SINGLE_BINARY_MAP:
                return [SINGLE_BINARY_MAP[dur]]
            return [(dur, 'measure', 0, False)]
        # Clean half-bar rest in 4/4 or 2/2
        if mid is not None and ((s == bar_a and e == mid) or (s == mid and e == bar_b)) and dur in SINGLE_BINARY_MAP:
            return [SINGLE_BINARY_MAP[dur]]
        # If rest covers an entire half-bar plus part of the other half, split at mid first so the half-bar gets a clean half rest
        if mid is not None and s < mid < e and (s == bar_a or e == bar_b):
            return split_span_in_bar(s, mid, bar_a, bar_b, sig, True) + split_span_in_bar(mid, e, bar_a, bar_b, sig, True)
        # Otherwise split rests at beat boundaries so beats remain visible
        cuts = [s, *[b for b in beat_lines if s < b < e], e]
        out = []
        for u, v in zip(cuts, cuts[1:]):
            out.extend(_decompose_greedy(v - u, BINARY_VALUES))
        return out

    # Note span (pure binary)
    if dur in SINGLE_BINARY_MAP:
        single = SINGLE_BINARY_MAP[dur]
        off_beat = (s - bar_a) % beat_step != 0
        crosses_mid = mid is not None and s < mid < e
        # Off-beat note crossing the middle of 4/4 (e.g. beat 1.5 for 2 beats) must split at mid
        if crosses_mid and off_beat:
            return split_span_in_bar(s, mid, bar_a, bar_b, sig, False) + split_span_in_bar(mid, e, bar_a, bar_b, sig, False)
        # Dotted note starting on a 16th off-subdivision crossing a beat line should split at beat
        sub_eighth = (s - bar_a) % (D // 2) != 0
        crosses_beat = any(s < b < e for b in beat_lines)
        if single[2] == 1 and sub_eighth and crosses_beat:
            b_cut = next(b for b in beat_lines if s < b < e)
            return split_span_in_bar(s, b_cut, bar_a, bar_b, sig, False) + split_span_in_bar(b_cut, e, bar_a, bar_b, sig, False)
        return [single]

    if mid is not None and s < mid < e:
        return split_span_in_bar(s, mid, bar_a, bar_b, sig, False) + split_span_in_bar(mid, e, bar_a, bar_b, sig, False)
    cuts = [s, *[b for b in beat_lines if s < b < e], e]
    if len(cuts) > 2:
        out = []
        for u, v in zip(cuts, cuts[1:]):
            out.extend(split_span_in_bar(u, v, bar_a, bar_b, sig, False))
        return out
    return _decompose_greedy(dur, BINARY_VALUES)


def annotate_tuplet_edges(items: list[dict]) -> None:
    """Assign tuplet_start / tuplet_stop on contiguous triplet runs (grouping by beat multiples of 960 when complete)."""
    i = 0
    n = len(items)
    while i < n:
        if not items[i]['trip']:
            i += 1
            continue
        j = i
        acc = 0
        while j < n and items[j]['trip']:
            acc += items[j]['dur']
            j += 1
            if acc % D == 0:
                break
        items[i]['tuplet_start'] = True
        items[j - 1]['tuplet_stop'] = True
        i = j


def emit_note_xml(bar, item: dict, staff: int, key_table: dict[int, tuple[str, int]], note_obj: dict | None = None, is_chord_member: bool = False):
    dur = item['dur']
    kind = item['kind']
    dots = item['dots']
    trip = item['trip']
    first = item.get('first', True)
    last = item.get('last', True)

    note = child(bar, 'note')
    if is_chord_member:
        child(note, 'chord')
    if note_obj is None:
        if kind == 'measure':
            child(note, 'rest', measure='yes')
        else:
            child(note, 'rest')
    else:
        p = child(note, 'pitch')
        emit_pitch(p, note_obj['midi'] + 12, key_table, spell_override=note_obj.get('spell'))

    child(note, 'duration', dur)
    if note_obj and not first:
        child(note, 'tie', type='stop')
    if note_obj and not last:
        child(note, 'tie', type='start')
    child(note, 'voice', staff)
    if kind != 'measure':
        child(note, 'type', kind)
        for _ in range(dots):
            child(note, 'dot')
    if trip:
        tm = child(note, 'time-modification')
        child(tm, 'actual-notes', 3)
        child(tm, 'normal-notes', 2)
    if note_obj and note_obj['tech'] == 'ghost':
        child(note, 'notehead', 'x')
    elif note_obj and note_obj['tech'] == 'harmonic':
        child(note, 'notehead', 'diamond')
    child(note, 'staff', staff)

    need_tuplet = not is_chord_member and (item.get('tuplet_start') or item.get('tuplet_stop'))
    if note_obj is None:
        if need_tuplet:
            n_el = child(note, 'notations')
            if item.get('tuplet_start'):
                child(n_el, 'tuplet', type='start', bracket='yes', number='1')
            if item.get('tuplet_stop'):
                child(n_el, 'tuplet', type='stop', number='1')
        return

    n = child(note, 'notations')
    if need_tuplet:
        if item.get('tuplet_start'):
            child(n, 'tuplet', type='start', bracket='yes', number='1')
        if item.get('tuplet_stop'):
            child(n, 'tuplet', type='stop', number='1')
    if not first:
        child(n, 'tied', type='stop')
    if not last:
        child(n, 'tied', type='start')

    tech = note_obj['tech']
    arts = None

    def ensure_arts():
        nonlocal arts
        if arts is None:
            arts = child(n, 'articulations')
        return arts

    if first and tech == 'staccato':
        child(ensure_arts(), 'staccato')
    if first and tech == 'accent':
        child(ensure_arts(), 'accent')
    if first and tech == 'tenuto':
        child(ensure_arts(), 'tenuto')
    if first and tech == 'slide_in_up':
        child(ensure_arts(), 'scoop')
    if first and tech == 'slide_in_down':
        child(ensure_arts(), 'plop')
    if last and tech == 'slide_out_down':
        child(ensure_arts(), 'falloff')
    if last and tech == 'slide_out_up':
        child(ensure_arts(), 'doit')

    if first and tech in ('slide_up', 'slide_down'):
        child(n, 'slide', type='stop', number='1')
    if last and str(note_obj.get('transition_start', '')).startswith('slide_'):
        if note_obj['transition_start'] in ('slide_up', 'slide_down'):
            child(n, 'slide', type='start', number='1')
    if tech == 'vibrato':
        child(child(n, 'ornaments'), 'wavy-line', type='start' if first else 'continue', number='1')

    t = child(n, 'technical')
    if staff == 2:
        child(t, 'string', note_obj['string'])
        child(t, 'fret', note_obj['fret'])
    if first and tech in ('slap', 'pop', 'let_ring', 'palm_mute'):
        child(t, 'other-technical', tech.upper().replace('_', ' '))
    if first and tech == 'harmonic':
        child(t, 'harmonic')
    for edge, tk in [('stop', tech if first else ''), ('start', note_obj.get('transition_start', '') if last else '')]:
        if tk in ('hammer', 'pull'):
            child(
                t,
                'hammer-on' if tk == 'hammer' else 'pull-off',
                'H' if tk == 'hammer' else 'P',
                type=edge,
                number='1',
            )


def musicxml(obj, opens, tuning, starts, sigs, bar_keys, measure_nums, tempos, sections, groups, out: Path):
    tuning_table = build_key_speller(bar_keys[0], prefer_flats=(tuning in FLAT_TUNINGS))

    score = ET.Element('score-partwise', version='4.0')
    child(child(score, 'work'), 'work-title', obj.get('title', 'Bass transcription'))
    pl = child(score, 'part-list')
    sp = child(pl, 'score-part', id='P1')
    child(sp, 'part-name', 'Electric Bass')
    si = child(sp, 'score-instrument', id='P1-I1')
    child(si, 'instrument-name', 'Electric Bass (fingered)')
    mi = child(sp, 'midi-instrument', id='P1-I1')
    child(mi, 'midi-channel', 1)
    child(mi, 'midi-program', 34)
    part = child(score, 'part', id='P1')

    for idx, (a, b) in enumerate(zip(starts, starts[1:])):
        m_num = measure_nums[idx]
        bar_key = bar_keys[idx]
        key_table = build_key_speller(bar_key, prefer_flats=(tuning in FLAT_TUNINGS))
        bar_attrs = {'number': m_num}
        if m_num == 0:
            bar_attrs['implicit'] = 'yes'
        bar = child(part, 'measure', **bar_attrs)

        need_sig = idx == 0 or sigs[idx] != sigs[idx - 1]
        need_key = idx == 0 or bar_key != bar_keys[idx - 1]
        if need_sig or need_key:
            atr = child(bar, 'attributes')
            if idx == 0:
                child(atr, 'divisions', D)
            if need_key:
                child(child(atr, 'key'), 'fifths', bar_key)
            if need_sig:
                ts = child(atr, 'time')
                child(ts, 'beats', sigs[idx][0])
                child(ts, 'beat-type', sigs[idx][1])
            if idx == 0:
                child(atr, 'staves', 2)
                clef1 = child(atr, 'clef', number=1)
                child(clef1, 'sign', 'F')
                child(clef1, 'line', 4)
                clef2 = child(atr, 'clef', number=2)
                child(clef2, 'sign', 'TAB')
                child(clef2, 'line', len(opens) // 2 + 1)
                details = child(atr, 'staff-details', number=2)
                child(details, 'staff-lines', len(opens))
                for line, n_midi in enumerate(reversed(opens), 1):
                    emit_pitch(child(details, 'staff-tuning', line=line), n_midi + 12, tuning_table, 'tuning-')
                trans = child(atr, 'transpose')
                child(trans, 'diatonic', 0)
                child(trans, 'chromatic', 0)
                child(trans, 'octave-change', -1)

        if m_num in sections:
            dir_sec = child(bar, 'direction', placement='above')
            child(child(dir_sec, 'direction-type'), 'rehearsal', sections[m_num])
            child(dir_sec, 'staff', 1)

        if m_num in tempos and not (m_num == 1 and 0 in tempos and tempos[0] == tempos[1]):
            direction = child(bar, 'direction', placement='above')
            met = child(child(direction, 'direction-type'), 'metronome')
            child(met, 'beat-unit', 'quarter')
            child(met, 'per-minute', tempos[m_num])
            child(direction, 'staff', 1)
            child(direction, 'sound', tempo=tempos[m_num])

        active = [g for g in groups if g['end'] > a and g['start'] < b]

        # Build timeline items once per measure, then emit for staff 1 and staff 2
        bar_items: list[dict] = []
        cursor = a
        for g in active:
            s = max(a, g['start'])
            e = min(b, g['end'])
            for dur, kind, dots, trip in split_span_in_bar(cursor, s, a, b, sigs[idx], is_rest=True):
                bar_items.append({'dur': dur, 'kind': kind, 'dots': dots, 'trip': trip, 'group': None})
            pos = s
            for dur, kind, dots, trip in split_span_in_bar(s, e, a, b, sigs[idx], is_rest=False):
                bar_items.append(
                    {
                        'dur': dur,
                        'kind': kind,
                        'dots': dots,
                        'trip': trip,
                        'group': g,
                        'first': pos == g['start'],
                        'last': pos + dur == g['end'],
                    }
                )
                pos += dur
            cursor = e
        for dur, kind, dots, trip in split_span_in_bar(cursor, b, a, b, sigs[idx], is_rest=True):
            bar_items.append({'dur': dur, 'kind': kind, 'dots': dots, 'trip': trip, 'group': None})

        annotate_tuplet_edges(bar_items)

        for staff in (1, 2):
            if staff == 2:
                child(child(bar, 'backup'), 'duration', b - a)
            for item in bar_items:
                if item['group'] is None:
                    emit_note_xml(bar, item, staff, key_table, None, False)
                else:
                    for n_idx, note_obj in enumerate(item['group']['notes']):
                        emit_note_xml(bar, item, staff, key_table, note_obj, is_chord_member=(n_idx > 0))

    ET.indent(score)
    out.write_bytes(
        b'<?xml version="1.0" encoding="UTF-8"?>\n'
        b'<!DOCTYPE score-partwise PUBLIC "-//Recordare//DTD MusicXML 4.0 Partwise//EN" '
        b'"http://www.musicxml.org/dtds/partwise.dtd">\n'
        + ET.tostring(score, encoding='utf-8')
    )


def vlq(n: int) -> bytes:
    result = [n & 127]
    n >>= 7
    while n:
        result.insert(0, (n & 127) | 128)
        n >>= 7
    return bytes(result)


def pitch_bend_msg(semitones: float, bend_range: float = 2.0) -> bytes:
    norm = max(-1.0, min(1.0, semitones / bend_range))
    val = max(0, min(16383, int(round(8192 + norm * 8191))))
    return bytes([0xE0, val & 0x7F, (val >> 7) & 0x7F])


def midi(starts, sigs, bar_keys, measure_nums, tempos, groups, out: Path):
    # Program 33 (0-indexed) = GM Electric Bass (finger), set RPN pitch bend sensitivity = +/- 2 semitones
    timeline = [
        (0, 0, b'\xC0\x21'),
        (0, 0, b'\xB0\x65\x00\xB0\x64\x00\xB0\x06\x02\xB0\x26\x00'),
        (0, 0, pitch_bend_msg(0.0)),
    ]
    for i, sig in enumerate(sigs):
        if i == 0 or sig != sigs[i - 1]:
            timeline.append((starts[i], 0, bytes([0xFF, 0x58, 4, sig[0], int(math.log2(sig[1])), 24, 8])))
    for i, kf in enumerate(bar_keys):
        if i == 0 or kf != bar_keys[i - 1]:
            timeline.append((starts[i], 0, bytes([0xFF, 0x59, 2, kf & 0xFF, 0])))
    m_to_idx = {m: idx for idx, m in enumerate(measure_nums)}
    for m, bpm in tempos.items():
        if m in m_to_idx:
            timeline.append((starts[m_to_idx[m]], 0, b'\xFF\x51\x03' + round(60000000 / bpm).to_bytes(3, 'big')))

    for g in groups:
        start = g['start']
        length = g['end'] - start
        # Reset pitch bend cleanly at note start unless sliding in
        lead_tech = g['notes'][0]['tech']
        if lead_tech in ('slide_in_up', 'slide_in_down'):
            offset = -2.0 if lead_tech == 'slide_in_up' else 2.0
            ramp = min(D // 4, max(12, length // 3))
            for step in range(5):
                t_b = start + (ramp * step) // 4
                frac = 1.0 - step / 4.0
                timeline.append((t_b, 1, pitch_bend_msg(offset * frac)))
        else:
            timeline.append((start, 1, pitch_bend_msg(0.0)))

        if lead_tech in ('slide_out_down', 'slide_out_up'):
            target = -2.0 if lead_tech == 'slide_out_down' else 2.0
            ramp_start = start + max(1, (length * 2) // 3)
            ramp_len = max(4, g['end'] - ramp_start - 2)
            for step in range(1, 5):
                t_b = ramp_start + (ramp_len * step) // 4
                timeline.append((t_b, 2, pitch_bend_msg(target * (step / 4.0))))
            timeline.append((g['end'], 0, pitch_bend_msg(0.0)))

        for e in g['notes']:
            k = e['midi']
            tk = e['tech']
            velocity = (
                38 if tk == 'ghost'
                else 112 if tk in ('slap', 'pop', 'accent')
                else 78 if tk in ('hammer', 'pull')
                else 90
            )
            gate = (
                min(length, max(1, length // 4)) if tk == 'ghost'
                else max(1, length // 2) if tk == 'staccato'
                else length
            )
            timeline.append((start, 3, bytes([0x90, k, velocity])))
            timeline.append((start + gate, 1, bytes([0x80, k, 0])))

    track = bytearray()
    last = 0
    for t, _, data in sorted(timeline, key=lambda x: (x[0], x[1])):
        track += vlq(t - last) + data
        last = t
    track += vlq(max(0, starts[-1] - last)) + b'\xFF\x2F\x00'
    out.write_bytes(b'MThd' + struct.pack('>IHHH', 6, 0, 1, D) + b'MTrk' + struct.pack('>I', len(track)) + track)


def native_tab_plan(xml: Path):
    """Get the exact requested sounding notes / string / fret from staff 2."""
    root = ET.parse(xml)
    plan = []
    for note in root.findall('.//note'):
        if note.findtext('staff') != '2' or note.find('pitch') is None:
            continue
        p = note.find('pitch')
        sounding = (
            (int(p.findtext('octave')) + 1) * 12
            + NATURAL_PC[p.findtext('step')]
            + int(p.findtext('alter', '0'))
            - 12
        )
        plan.append(
            (
                sounding,
                int(note.findtext('notations/technical/string')) - 1,
                int(note.findtext('notations/technical/fret')),
            )
        )
    return len(root.findall('.//staff-details[@number="2"]/staff-tuning')), plan


def fix_native_tab(native: Path, xml: Path):
    """MuseScore can recalculate imported TAB fingerings before octave transposition.
    Restore validated fret/string assignments after verifying note count and actual pitches.
    """
    line_count, plan = native_tab_plan(xml)
    tree = ET.parse(native)
    root = tree.getroot()
    score = root.find('Score')
    staffs = score.findall('Staff')
    if len(staffs) != 2:
        raise ValueError('MuseScore import did not produce two staves')
    tab_type = score.find('Part/Staff[2]/StaffType')
    if tab_type is None or tab_type.get('group') != 'tablature':
        raise ValueError('Missing native tablature staff')
    if tab_type.find('lines') is None:
        child(tab_type, 'lines', line_count)
    else:
        tab_type.find('lines').text = str(line_count)
    notes = staffs[1].findall('.//Note')
    if len(notes) != len(plan):
        raise ValueError(f'MuseScore TAB note count ({len(notes)}) differs from MusicXML ({len(plan)})')
    for note, (pitch_midi, string, fret) in zip(notes, plan):
        if int(note.findtext('pitch')) != pitch_midi:
            raise ValueError('MuseScore octave/pitch differs from score')
        for tag, value in (('string', string), ('fret', fret)):
            el = note.find(tag)
            if el is None:
                child(note, tag, value)
            else:
                el.text = str(value)
    tree.write(native, encoding='utf-8', xml_declaration=True)


def verify_native_tab(mscz: Path, xml: Path):
    line_count, plan = native_tab_plan(xml)
    with zipfile.ZipFile(mscz) as z:
        root = ET.fromstring(z.read(next(n for n in z.namelist() if n.endswith('.mscx'))))
    score = root.find('Score')
    typ = score.find('Part/Staff[2]/StaffType')
    lines = int(typ.findtext('lines', '5'))
    actual = [
        (int(n.findtext('pitch')), int(n.findtext('string', '-1')), int(n.findtext('fret', '-1')))
        for n in score.findall('Staff')[1].findall('.//Note')
    ]
    if lines != line_count or actual != plan:
        raise ValueError(f'Native TAB verification failed: expected {line_count} strings / {plan[:5]}, got {lines} / {actual[:5]}')


def render(out: Path):
    tool = next((shutil.which(s) for s in ('mscore', 'musescore4', 'musescore3', 'musescore') if shutil.which(s)), None)
    if not tool:
        print('MuseScore not found: only MusicXML/MIDI generated.', file=sys.stderr)
        return
    env = dict(os.environ, APPIMAGE_EXTRACT_AND_RUN='1')
    if not env.get('DISPLAY') and not env.get('WAYLAND_DISPLAY'):
        env['QT_QPA_PLATFORM'] = 'offscreen'

    def export(src: Path, dest: Path):
        p = subprocess.run([tool, '-o', str(dest), str(src)], env=env, capture_output=True, text=True, timeout=180)
        if p.returncode or not dest.exists() or not dest.stat().st_size:
            raise RuntimeError((p.stderr or p.stdout)[-1000:])

    try:
        xml = out.with_suffix('.musicxml')
        mscz = out.with_suffix('.mscz')
        pdf = out.with_suffix('.pdf')
        with tempfile.TemporaryDirectory(prefix='bass-score-render-') as tmp:
            tmp_p = Path(tmp)
            native = tmp_p / 'score.mscx'
            corrected = tmp_p / 'score.mscz'
            export(xml, native)
            fix_native_tab(native, xml)
            export(native, corrected)
            verify_native_tab(corrected, xml)
            shutil.copy2(corrected, mscz)
            print(mscz)
            preview = tmp_p / 'score.pdf'
            export(mscz, preview)
            shutil.copy2(preview, pdf)
            print(pdf)
    except (OSError, subprocess.TimeoutExpired, RuntimeError, ValueError, ET.ParseError) as e:
        print(f'Could not validate/export MuseScore files: {e}', file=sys.stderr)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('events', type=Path)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--bpm', type=float)
    p.add_argument('--meter')
    p.add_argument('--tuning', help=f'Preset tuning ({", ".join(sorted(TUNINGS))})')
    p.add_argument('--open-midi', help='Custom open-string MIDI pitches (1st/highest string to Nth/lowest), e.g. 43,38,33,26')
    p.add_argument('--pickup-beats', type=float, help='Optional pickup bar duration in quarter-note beats')
    p.add_argument('--auto-finger', action='store_true', help='Recompute optimal ergonomic 4-fret hand-box fingerings')
    p.add_argument('--render', action='store_true')
    args = p.parse_args()
    try:
        obj, opens, tuning, starts, sigs, bar_keys, measure_nums, tempos, sections, groups = load(args.events, args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        xml = args.out.with_suffix('.musicxml')
        mid = args.out.with_suffix('.mid')
        musicxml(obj, opens, tuning, starts, sigs, bar_keys, measure_nums, tempos, sections, groups, xml)
        midi(starts, sigs, bar_keys, measure_nums, tempos, groups, mid)
        note_count = sum(len(g['notes']) for g in groups)
        print(xml)
        print(mid)
        print(f'Validated {note_count} notes ({len(groups)} attacks), {len(sigs)} measures, tuning {tuning} {opens}')
        if obj.get('events') and not args.auto_finger:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            from optimize_fingering import optimize_events
            probe = dict(obj, tuning=tuning, open_midi=opens)
            if args.meter:
                probe['time_signature'] = [int(x) for x in args.meter.split('/')]
            if args.pickup_beats is not None:
                probe['pickup_beats'] = args.pickup_beats
            _, diffs = optimize_events(probe)
            if diffs:
                print(f'Ergonomic fingering lint: {len(diffs)} note(s) differ from optimal hand-box path (use optimize_fingering.py to inspect/apply):')
                for d in diffs[:8]:
                    print(
                        f'  M{d["measure"]} beat {d["beat"]} (MIDI {d["midi"]}): '
                        f'{d["current"]["string"]}弦{d["current"]["fret"]}品 -> '
                        f'{d["recommended"]["string"]}弦{d["recommended"]["fret"]}品 ({d["reason"]})'
                    )
        if args.render:
            render(args.out)
    except (ValueError, KeyError, TypeError, OverflowError) as e:
        p.error(str(e))


if __name__ == '__main__':
    main()
