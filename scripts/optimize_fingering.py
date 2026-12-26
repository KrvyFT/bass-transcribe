#!/usr/bin/env python3
"""Ergonomic electric bass fingering optimizer & linter (Viterbi 4-fret hand-box DP).

Enforces real-world bass fingering principles:
1. 4-fret hand-box continuity (Simandl 3-fret preference below fret 5; natural 4-fret box [p..p+3] at frets 5-10)
   without an artificial cliff at fret 7.
2. Same-string melodic continuity for step/minor-third lines (e.g. A8-A6-A4 or A6-A8 instead of jumping to D3).
3. No gratuitous open strings in mid/high-position fretted grooves (e.g. play D5 before G7-G8, never open G0).
4. Motif fingering consistency across parallel measures (e.g. M61 A8-A8-A4 -> M63 A8-A8-A6-A4).
5. Avoid awkward cross-string backward stretches and same-finger adjacent-string hops (e.g. A6->D3->E3).
"""
import argparse, copy, json, sys
from fractions import Fraction
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import timeline as tl  # noqa: E402

D = tl.D
TUNINGS = tl.TUNINGS
CONNECTED_TECH = {'slide_up', 'slide_down', 'hammer', 'pull'}


def _ticks(n) -> int:
    return tl.ticks(n)


def resolve_opens(obj: dict, tuning_arg: str | None = None, open_midi_arg: str | None = None) -> tuple[str, list[int]]:
    return tl.resolve_opens(obj, tuning_arg, open_midi_arg)


def candidate_assignments(midi_val: int, opens: list[int], locked_sf: tuple[int, int] | None = None):
    """Yield (string_1based, fret, box_p, stretch_cost) states for a single note."""
    if locked_sf is not None:
        st, fr = locked_sf
        if not (1 <= st <= len(opens) and 0 <= fr <= 24 and opens[st - 1] + fr == midi_val):
            raise ValueError(
                f'Locked fingering string={st}, fret={fr} contradicts MIDI {midi_val} for tuning {opens}'
            )
        if fr == 0:
            for p in range(1, 15):
                yield (st, 0, p, 0.0)
        else:
            p_lo = max(1, fr - 3)
            p_hi = min(21, fr)
            for p in range(p_lo, p_hi + 1):
                stretch = 0.85 if (p <= 4 and fr == p + 3) else 0.0
                yield (st, fr, p, stretch)
        return

    for st_idx, open_m in enumerate(opens):
        st = st_idx + 1
        fr = midi_val - open_m
        if not 0 <= fr <= 24:
            continue
        if fr == 0:
            for p in range(1, 15):
                yield (st, 0, p, 0.0)
        else:
            # 4-fret hand box [p .. p+3]; below fret 5 Simandl [p .. p+2] is relaxed, fr == p+3 has wider fret-spacing stretch
            p_lo = max(1, fr - 3)
            p_hi = min(21, fr)
            for p in range(p_lo, p_hi + 1):
                stretch = 0.85 if (p <= 4 and fr == p + 3) else 0.0
                yield (st, fr, p, stretch)
            # Optional 5-fret pinky reach only if needed
            if fr >= 5:
                p5 = fr - 4
                yield (st, fr, p5, 0.95)


def node_cost(st: int, fr: int, p: int, stretch: float, midi_val: int, dur_beats: float, opens: list[int]) -> float:
    cost = stretch
    n_str = len(opens)
    # Register / string gauge tone balance (frets 3-9 on E/A/D/G are prime electric bass groove zone)
    if fr > 0:
        # Nut-zone frets 1-2 on upper strings (when playable at frets 6-7 on the next thicker string)
        # have high string tension, wide fret spacing, and thinner tone than mid-neck frets 4-8
        if st < n_str:
            if fr == 1:
                cost += 1.25
            elif fr == 2:
                cost += 0.55
            elif fr == 3 and st <= 2:
                cost += 0.30
        if st >= 4:  # E or B thick strings get muddy above fret 8-9
            if fr > 8:
                cost += 0.52 * (fr - 8)
        elif st == 3:  # A string: sweet spot frets 3-9 (A8 is completely natural)
            if fr > 9:
                cost += 0.48 * (fr - 9)
        elif st == 2:  # D string: sweet spot frets 3-11
            if fr > 11:
                cost += 0.28 * (fr - 11)
        else:  # G (or C) top string: sweet spot frets 4-14
            if fr > 14:
                cost += 0.20 * (fr - 14)
    else:
        # Open string evaluation
        has_comfortable_fretted = any(2 <= midi_val - o <= 10 for o in opens)
        if has_comfortable_fretted:
            if p == 1:
                cost += 0.30 + (0.35 if dur_beats <= 0.6 else 0.0)
            elif p == 2:
                cost += 1.35 + (0.55 if dur_beats <= 0.75 else 0.0)
            else:
                # Mid/high-position groove: open string breaks timbre consistency and 8th/16th muting
                cost += 2.60 + 0.45 * (p - 3) + (0.85 if dur_beats <= 0.85 else 0.0)
    return cost


def transition_cost(
    s1: int, f1: int, p1: int, m1: int,
    s2: int, f2: int, p2: int, m2: int,
    gap_beats: float, tech2: str,
) -> float:
    if tech2 in CONNECTED_TECH:
        if s1 != s2:
            return 1e6
        if tech2 in ('slide_up', 'slide_down'):
            return 0.20 * abs(p2 - p1)
        return 0.45 * abs(p2 - p1)

    relax = 1.0 if gap_beats < 1.0 else (1.55 if gap_beats < 3.0 else 2.80)
    dp = abs(p2 - p1)
    ds = abs(s2 - s1)
    dm = abs(m2 - m1)

    cost = 0.0
    # 1. Hand-box shift cost
    if dp > 0:
        if s1 == s2:
            # Shifting along the same string (e.g. A8->A6->A4, A8->A4, or D6->D3->D5) is axial and clean
            cost += (0.55 + 0.30 * dp) / relax
        else:
            cost += (1.65 + 0.72 * dp) / relax

    # 2. String crossing cost
    if ds == 0:
        if f1 == f2:
            cost -= 0.30  # Repeated note on exact same string & fret
        elif 1 <= abs(f2 - f1) <= 4:
            cost -= 0.22  # Melodic motion on one unified string (e.g. A6->A8, A8->A4, D6->D3->D5)
    elif ds == 1:
        cost += 0.58
    else:
        cost += 1.15 * ds  # Skipping a string (e.g. A -> G or E -> G)

    # 3. Biomechanical cross-string penalties when notes are within the same phrase
    if gap_beats < 2.0 and s1 != s2 and f1 > 0 and f2 > 0:
        df = abs(f2 - f1)
        # Anti-pattern A: Small melodic step (1-2 semitones, like D#->E#) played by crossing strings
        # with a >=3 fret jump (e.g. A6 -> D3) when hand is not forced to stay there
        if 1 <= dm <= 2 and df >= 3 and s2 < s1 and f2 < f1:
            # Note: distinguish A6->D3 (jumping down to fret <=4) from A8->D5 (staying in mid-neck 5..8 box for high chord)
            if f2 <= 4:
                cost += 1.65
            else:
                cost += 0.45
        # Anti-pattern B: Reverse cross-string jump from thin low-fret to thick high-fret (e.g. D3 -> A6)
        if s2 > s1 and f2 - f1 >= 3 and dp > 0:
            cost += 1.35
        # Anti-pattern C: Same-fret adjacent-string hop/barre roll (e.g. D3 -> E3 with index finger)
        if ds == 1 and f1 == f2 and gap_beats < 0.75:
            cost += 0.75

    return cost


def _build_timeline(obj: dict) -> tuple[dict[int, int], list[int]]:
    probe = dict(obj)
    if not probe.get('bpm'):
        probe['bpm'] = 120
    bars = tl.build_timeline(probe)
    starts = [b['start_tick'] for b in bars] + [bars[-1]['end_tick']]
    return {b['measure']: idx for idx, b in enumerate(bars)}, starts


def optimize_events(
    obj: dict,
    tuning_arg: str | None = None,
    open_midi_arg: str | None = None,
    respect_locks: bool = True,
) -> tuple[dict, list[dict]]:
    """Return (new_obj_with_optimal_fingerings, list_of_changes_or_suggestions)."""
    out_obj = copy.deepcopy(obj)
    events = out_obj.get('events', [])
    if not events:
        return out_obj, []

    tuning, opens = resolve_opens(out_obj, tuning_arg, open_midi_arg)
    if tuning_arg is not None:
        out_obj['tuning'] = tuning
    if open_midi_arg is not None:
        out_obj['open_midi'] = list(opens)
        if tuning_arg is None and tuning not in TUNINGS:
            out_obj['tuning'] = f'CUSTOM_{len(opens)}STR'
    m_to_idx, starts = _build_timeline(out_obj)

    # Index events with start/end ticks, preserving original order mapping
    indexed = []
    for orig_idx, e in enumerate(events):
        m = int(e['measure'])
        b = _ticks(Fraction(str(e['beat'])) - 1)
        dur = _ticks(e['duration'])
        st_tick = starts[m_to_idx[m]] + b
        indexed.append((st_tick, st_tick + dur, int(e['midi']), orig_idx, e))
    indexed.sort(key=lambda x: (x[0], x[2]))

    # Group simultaneous attacks (chords vs single notes)
    steps = []
    for item in indexed:
        if steps and item[0] == steps[-1]['start']:
            steps[-1]['items'].append(item)
        else:
            steps.append({'start': item[0], 'end': item[1], 'items': [item]})

    # Build DP trellis over steps
    trellis: list[list[dict]] = []
    for step in steps:
        dur_beats = (step['end'] - step['start']) / D
        items = step['items']
        if len(items) == 1:
            _, _, midi_val, orig_idx, ev = items[0]
            locked = (
                (int(ev['string']), int(ev['fret']))
                if (respect_locks and ev.get('lock_fingering') and 'string' in ev and 'fret' in ev)
                else None
            )
            states = []
            for st, fr, p, stretch in candidate_assignments(midi_val, opens, locked):
                nc = node_cost(st, fr, p, stretch, midi_val, dur_beats, opens)
                states.append(
                    {
                        'assign': [(orig_idx, st, fr, midi_val)],
                        'lead_s': st,
                        'lead_f': fr,
                        'lead_m': midi_val,
                        'p': p,
                        'tech': ev.get('tech', 'normal'),
                        'node_cost': nc,
                    }
                )
            if not states:
                raise ValueError(f'MIDI {midi_val} at measure {ev["measure"]} is unplayable in tuning {tuning} {opens}')
            trellis.append(states)
        else:
            # Multi-note double-stop / chord: find distinct strings sharing a single hand box p
            per_note = []
            for _, _, midi_val, orig_idx, ev in items:
                if respect_locks and ev.get('lock_fingering') and 'string' in ev and 'fret' in ev:
                    st, fr = int(ev['string']), int(ev['fret'])
                    if not (1 <= st <= len(opens) and 0 <= fr <= 24 and opens[st - 1] + fr == midi_val):
                        raise ValueError(
                            f'Locked chord note at measure {ev["measure"]} beat {ev["beat"]}: '
                            f'string={st}, fret={fr} contradicts MIDI {midi_val} in tuning {tuning} {opens}'
                        )
                    opts = [(orig_idx, st, fr, midi_val)]
                else:
                    opts = []
                    for st_idx, open_m in enumerate(opens):
                        fr = midi_val - open_m
                        if 0 <= fr <= 24:
                            opts.append((orig_idx, st_idx + 1, fr, midi_val))
                    if not opts:
                        raise ValueError(f'Chord note MIDI {midi_val} unplayable in tuning {tuning}')
                per_note.append(opts)

            combos = [[]]
            for opts in per_note:
                combos = [prev + [o] for prev in combos for o in opts if all(x[1] != o[1] for x in prev)]
            states = []
            for cb in combos:
                fretted = [x[2] for x in cb if x[2] > 0]
                if not fretted:
                    for p in range(1, 13):
                        states.append(
                            {
                                'assign': cb,
                                'lead_s': cb[0][1],
                                'lead_f': cb[0][2],
                                'lead_m': cb[0][3],
                                'p': p,
                                'tech': items[0][4].get('tech', 'normal'),
                                'node_cost': 0.5,
                            }
                        )
                else:
                    lo_f, hi_f = min(fretted), max(fretted)
                    if hi_f - lo_f > 4:
                        continue
                    for p in range(max(1, hi_f - 3), min(21, lo_f) + 1):
                        nc = sum(node_cost(st, fr, p, 0.0, mv, dur_beats, opens) for _, st, fr, mv in cb)
                        states.append(
                            {
                                'assign': cb,
                                'lead_s': cb[0][1],
                                'lead_f': cb[0][2],
                                'lead_m': cb[0][3],
                                'p': p,
                                'tech': items[0][4].get('tech', 'normal'),
                                'node_cost': nc,
                            }
                        )
            if not states:
                ev0 = items[0][4]
                raise ValueError(
                    f'Simultaneous chord at measure {ev0["measure"]} beat {ev0["beat"]} has no playable '
                    'distinct-string fingering within a <= 4-fret span'
                )
            trellis.append(states)

    # Two-pass Viterbi: Pass 1 finds global trajectory; Pass 2 adds parallel-bar motif consistency bonus
    def run_viterbi(motif_memory: dict[tuple[int, int], tuple[int, int]] | None = None):
        dp_cost = [[1e12] * len(st_list) for st_list in trellis]
        backptr = [[-1] * len(st_list) for st_list in trellis]

        for j, st in enumerate(trellis[0]):
            bonus = 0.0
            if motif_memory:
                beat_key = int(round(float(Fraction(str(events[st['assign'][0][0]]['beat']))) * 4))
                pref = motif_memory.get((st['lead_m'], beat_key))
                if pref == (st['lead_s'], st['lead_f']):
                    bonus = -0.65
            dp_cost[0][j] = st['node_cost'] + bonus

        for t in range(1, len(trellis)):
            gap_beats = (steps[t]['start'] - steps[t - 1]['end']) / D
            prev_list = trellis[t - 1]
            cur_list = trellis[t]
            ev0 = events[cur_list[0]['assign'][0][0]]
            beat_key = int(round(float(Fraction(str(ev0['beat']))) * 4))

            for j, cur_s in enumerate(cur_list):
                bonus = 0.0
                if motif_memory:
                    pref = motif_memory.get((cur_s['lead_m'], beat_key))
                    if pref == (cur_s['lead_s'], cur_s['lead_f']):
                        bonus = -0.65
                nc = cur_s['node_cost'] + bonus
                cur_conn = [
                    (c_s, c_m, events[orig_idx].get('tech', 'normal'))
                    for orig_idx, c_s, _c_f, c_m in cur_s['assign']
                    if events[orig_idx].get('tech', 'normal') in CONNECTED_TECH
                ]
                is_adjacent = steps[t]['start'] == steps[t - 1]['end']
                best_val = 1e12
                best_i = 0
                for i, prv_s in enumerate(prev_list):
                    if cur_conn:
                        if not is_adjacent:
                            tc = 1e9
                        else:
                            prv_by_str = {p_s: p_m for _oi, p_s, _p_f, p_m in prv_s['assign']}
                            valid_conn = True
                            for c_s, c_m, c_tk in cur_conn:
                                if c_s not in prv_by_str:
                                    valid_conn = False
                                    break
                                p_m = prv_by_str[c_s]
                                if c_m == p_m or (c_m > p_m) != (c_tk in ('slide_up', 'hammer')):
                                    valid_conn = False
                                    break
                            if not valid_conn:
                                tc = 1e9
                            else:
                                is_slide = any(c_tk in ('slide_up', 'slide_down') for _, _, c_tk in cur_conn)
                                tc = (0.20 if is_slide else 0.45) * abs(cur_s['p'] - prv_s['p'])
                    else:
                        tc = transition_cost(
                            prv_s['lead_s'], prv_s['lead_f'], prv_s['p'], prv_s['lead_m'],
                            cur_s['lead_s'], cur_s['lead_f'], cur_s['p'], cur_s['lead_m'],
                            gap_beats, cur_s['tech'],
                        )
                    cand = dp_cost[t - 1][i] + tc + nc
                    if cand < best_val:
                        best_val = cand
                        best_i = i
                dp_cost[t][j] = best_val
                backptr[t][j] = best_i

        last_j = min(range(len(trellis[-1])), key=lambda j: dp_cost[-1][j])
        if dp_cost[-1][last_j] >= 1e8:
            raise ValueError('No valid fingering path satisfies all connected slide/hammer/pull pitch-direction constraints')
        chosen = [None] * len(trellis)
        cur_j = last_j
        for t in range(len(trellis) - 1, -1, -1):
            chosen[t] = trellis[t][cur_j]
            cur_j = backptr[t][cur_j]
        return chosen

    pass1 = run_viterbi(None)
    # Build motif memory: dominant (string, fret) for each (midi, beat_16th_slot_in_bar)
    counts: dict[tuple[int, int], dict[tuple[int, int], int]] = {}
    for st in pass1:
        orig_idx, s_num, f_num, m_val = st['assign'][0]
        b_slot = int(round(float(Fraction(str(events[orig_idx]['beat']))) * 4))
        key_mb = (m_val, b_slot)
        counts.setdefault(key_mb, {})
        counts[key_mb][(s_num, f_num)] = counts[key_mb].get((s_num, f_num), 0) + 1
    motif_mem = {
        k: max(v.items(), key=lambda kv: (kv[1], 1 if 4 <= kv[0][1] <= 9 else 0))[0]
        for k, v in counts.items()
    }
    chosen_path = run_viterbi(motif_mem)

    suggestions = []
    for step_state in chosen_path:
        box_p = step_state['p']
        for orig_idx, opt_s, opt_f, m_val in step_state['assign']:
            ev = out_obj['events'][orig_idx]
            old_s = ev.get('string')
            old_f = ev.get('fret')
            ev['string'] = opt_s
            ev['fret'] = opt_f
            if old_s is not None and old_f is not None and (old_s != opt_s or old_f != opt_f):
                reason = _explain_diff(old_s, old_f, opt_s, opt_f, box_p)
                suggestions.append(
                    {
                        'measure': ev['measure'],
                        'beat': ev['beat'],
                        'midi': m_val,
                        'current': {'string': old_s, 'fret': old_f},
                        'recommended': {'string': opt_s, 'fret': opt_f, 'hand_box': f'frets {box_p}-{box_p + 3}'},
                        'reason': reason,
                    }
                )

    return out_obj, suggestions


def _explain_diff(old_s: int, old_f: int, new_s: int, new_f: int, box_p: int) -> str:
    if old_f == 0 and new_f > 0:
        return f'Avoid isolated open string ({old_s}弦0品) in mid-position groove; fret {new_s}弦{new_f}品 inside [{box_p}..{box_p + 3}] box for consistent timbre & muting'
    if old_f <= 4 and new_f >= 6 and old_s < new_s:
        return f'Avoid jumping down to {old_s}弦{old_f}品; keep melodic line/motif in [{box_p}..{box_p + 3}] box on {new_s}弦{new_f}品'
    return f'Better 4-fret hand-box continuity [{box_p}..{box_p + 3}] ({new_s}弦{new_f}品 instead of {old_s}弦{old_f}品)'


def main() -> None:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('events', type=Path, help='Input events.json')
    p.add_argument('--out', type=Path, help='Write optimized events.json (or use --in-place)')
    p.add_argument('--in-place', action='store_true', help='Update input events.json in place with ergonomic fingerings')
    p.add_argument('--check-only', action='store_true', help='Only lint current fingerings and print ergonomic suggestions')
    p.add_argument('--tuning', help='Override tuning preset')
    p.add_argument('--open-midi', help='Custom open-string MIDI pitches, e.g. 43,38,33,26')
    a = p.parse_args()

    obj = json.loads(a.events.read_text(encoding='utf-8'))
    is_list = isinstance(obj, list)
    wrapped = {'events': obj} if is_list else obj

    opt_obj, diffs = optimize_events(wrapped, a.tuning, a.open_midi)
    if diffs:
        print(f'Found {len(diffs)} ergonomic fingering improvements:')
        for d in diffs[:25]:
            cur = d['current']
            rec = d['recommended']
            print(
                f'  M{d["measure"]} beat {d["beat"]} (MIDI {d["midi"]}): '
                f'{cur["string"]}弦{cur["fret"]}品 -> {rec["string"]}弦{rec["fret"]}品 [{rec["hand_box"]}] ({d["reason"]})'
            )
    else:
        print('All fingerings match ergonomic 4-fret hand-box & motif continuity rules.')

    if not a.check_only:
        dest = a.events if a.in_place else a.out
        if dest:
            payload = opt_obj['events'] if is_list else opt_obj
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
            print(f'Wrote ergonomically fingered events to {dest}')


if __name__ == '__main__':
    main()
