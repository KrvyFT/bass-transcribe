# Event Schema, Notation Rules & Ergonomic Fingering Reference

`analyze_bass.py` outputs a **candidate** `work/grid.json` (never final notes). Always slice audition packets with `slice_audition.py`, verify tempo/meter/downbeat by ear, and write verified events to `work/events.json`:

```json
{
  "title": "Song Title",
  "bpm": 132,
  "time_signature": [4, 4],
  "key_fifths": 5,
  "tuning": "EADG",
  "pickup_beats": 0,
  "measure_count": 64,
  "sections": [
    {"measure": 1, "label": "Intro"},
    {"measure": 9, "label": "Verse"}
  ],
  "events": [
    {"measure": 1, "beat": 1, "duration": 0.5, "midi": 41, "string": 3, "fret": 8, "tech": "normal"},
    {"measure": 1, "beat": 1.5, "duration": 0.5, "midi": 41, "string": 3, "fret": 8, "tech": "staccato"},
    {"measure": 1, "beat": 2.5, "duration": 1, "midi": 37, "string": 3, "fret": 4, "tech": "normal"}
  ]
}
```

## Timeline, Meter & Pitch Conventions

- **Measures & Pickup (`pickup_beats`):** Regular full measures are 1-based (`1..measure_count`). If the song starts with an anacrusis/pickup before the first downbeat, set `"pickup_beats"` (in quarter-note beats, e.g. `0.5`, `1`, `2`) and place pickup events in `"measure": 0` (beats `1 .. 1 + pickup_beats`); the compiler emits `<measure number="0" implicit="yes">`, keeping Measure 1 aligned with published band scores.
- **Beats & Durations:** `beat` is a 1-based **quarter-note offset** (even in `6/8`, where a full bar has `3.0` quarter-note beats: `1`, `1.5`, `2`, `2.5`, `3`, `3.5`). `duration` is in quarter notes (`0.5` = eighth, `0.25` = 16th, `"1/3"` = eighth triplet, `"2/3"` = quarter triplet). Use exact string fractions for triplets. Rests are timeline gaps, not events. Notes crossing barlines automatically compile into tied notes without re-attack.
- **Key Signature & Enharmonic Spelling (`key_fifths` & `key_changes`):** Integer `-7 .. +7` (`0` = C major / A minor, `-1` = F major, `-3` = Eb major / C minor, `5` = B major / G# minor). Mid-song modulations use `"key_changes": [{"measure": 37, "key_fifths": -2}]` — the compiler emits MusicXML `<key><fifths>`, MIDI key-signature meta events (`FF 59 02`), and dynamically switches `#`/`b` enharmonic spelling per measure. Override an individual chromatic note with `"spell": "flat"` or `"spell": "sharp"`.
- **Multi-Tempo, Multi-Meter & Audio Anchors (`tempo_map.json` / `events.json`):**
  - `"meter_changes": [{"measure": 17, "time_signature": [3, 4]}]`
  - `"tempo_changes": [{"measure": 37, "bpm": 190, "at_seconds": 96.42}]` (optional `at_seconds` re-anchors that exact barline to audio time so drift, fermatas, or rit. never accumulate across sections!)
  - `"anchors": [{"measure": 64, "at_seconds": 130.85}]` (pure timestamp re-anchor without changing nominal BPM)
  - `"sections": [{"measure": 17, "label": "Chorus"}]`
  - All scripts share `scripts/timeline.py` and emit `sync_points_44100` (`bar_index_0based`, `original_tempo`, `modified_tempo`, `frame_offset`) in `grid.json` and `work/ab/report.json` for direct Guitar Pro 8 `<SyncPoint>` alignment.

## Tunings & Sounding MIDI

- `midi` is **sounding** pitch (`B0=23, D1=26, E1=28, A1=33, D2=38, G2=43, C3=48`). Standard bass notation & TAB are written one octave higher with `<transpose><octave-change>-1</octave-change>`; exported MIDI uses true sounding pitch.
- Strings are numbered `1` (highest-pitched thin string, e.g. G) to `N` (lowest-pitched thick string, e.g. E=4 or B=5). Frets `0–24`; `midi` **must** equal `open_midi[string - 1] + fret`.
- **Built-in `tuning` presets:**
  - 4-string: `"EADG"` (`[43, 38, 33, 28]`), `"DADG"` / `"DROP_D"` (`[43, 38, 33, 26]`), `"EB"` / `"HALF_STEP_DOWN"` (`[42, 37, 32, 27]`), `"DGCF"` / `"D_STANDARD"` (`[41, 36, 31, 26]`).
  - 5-string (use only when notes `< E1`/Drop-D require it or requested): `"BEADG"` (`[43, 38, 33, 28, 23]`), `"AEADG"` / `"DROP_A"` (`[43, 38, 33, 28, 21]`).
  - 6-string: `"BEADGC"` (`[48, 43, 38, 33, 28, 23]`).
  - **Custom tuning:** pass `"open_midi": [43, 38, 33, 25]` directly in `events.json` (never modify skill scripts for non-standard tunings, and never transpose low notes up an octave to force standard EADG).

## Techniques & Double-Stops

- **Connected same-string transitions** (describe transition **into** this note; previous note must end immediately at this note's start on the **same string** in the matching pitch direction):
  - `slide_up`, `slide_down`, `hammer`, `pull`.
- **Unattached slides** (no adjacent prior/next note required):
  - `slide_in_up` (scoop from lower fret into note), `slide_in_down` (plop from higher fret into note), `slide_out_down` (tail fall-off downward), `slide_out_up` (tail slide upward).
- **Articulations & tone:**
  - `normal`, `staccato`, `ghost` (`x` notehead + muted percussive playback; `midi` stores the fingered string/fret proxy—never turn audio silence into ghost notes), `slap`, `pop`, `accent`, `tenuto`, `let_ring`, `vibrato`, `palm_mute`, `harmonic` (diamond notehead).
- **Double-stops / Chords:** Simultaneous notes (power chords, 10ths) are supported when two or more events share the **exact same `measure`, `beat`, and `duration` on distinct strings** within a playable `<= 4`-fret hand span (compiled as `<chord/>`). Partial monophonic overlaps with different start/end times are rejected as rhythmic overlap bugs.

## Ergonomic Fingering Checklist (`optimize_fingering.py`)

- You may omit `"string"` and `"fret"` while drafting pitches and run `optimize_fingering.py work/events.json --in-place` (or `build_bass_score.py --auto-finger`), then review the resulting TAB; set `"lock_fingering": true` on any event whose specific string/fret is intentionally fixed (e.g. audible open-string pedal, harmonic, or slide target).
- **Verify against anti-patterns before delivery:**
  1. No dropping from `A6` down to `D3` (or `D3 -> A6`) when `A6 -> A8` or `A8 -> A6 -> A4` keeps the melodic phrase in one mid-neck hand box on the A string.
  2. No isolated open string `0` (e.g. `G0`) in a `4th–9th` position groove followed by `G7–G8`; play `D5 -> G7 -> G8` inside the `[5..8]` 4-fret hand box.
  3. No 1-note string bounce (`D6 -> A8 -> D5`) in a single-line phrase when `D6 -> D3 -> D5` stays cleanly on the D string.
  4. Parallel riff measures (e.g. M61 and M63) must use identical fingerings for shared motif openings.
