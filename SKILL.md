---
name: bass-transcribe
description: Use when extracting or transcribing an electric bass guitar part from audio into accurate standard notation, ergonomic 4/5/6-string TAB, MusicXML, MIDI, or Guitar Pro-ready scores, including requests to 扒贝斯谱 or check existing bass stems.
---

# Band Bass Transcription (Multimodal Audio-Visual Closed Loop)

Produce a faithful, ergonomically playable bass score—never a raw machine pitch dump. Keep input audio untouched and store intermediate files in `work/` alongside `output/`. Resolve all `scripts/` and `references/` paths relative to **this skill directory** (`SKILL_DIR="${CODEX_HOME:-$HOME/.codex}/skills/bass-transcribe"` on Linux/macOS, or `$env:USERPROFILE\.codex\skills\bass-transcribe` on Windows). Never depend on UVR, MuseScore, or external project virtualenvs.

## 1. Confirm export formats, check input audio & bootstrap Python env

Before running analysis or transcription:

1. **Ask the user which final export formats they want** (unless already stated in the request): e.g. **MusicXML** (`.musicxml`, imports cleanly into Guitar Pro 8 / TuxGuitar / DAWs), **Guitar Pro 8 synced package** (`.musicxml` + `sync_points_44100`), and/or **MIDI** (`.mid`). Note that all native exports are pure Python with zero MuseScore dependency.
2. **Check the target directory for existing audio tracks:**

```bash
python3 "$SKILL_DIR/scripts/find_stems.py" "/path/to/song-or-folder"
```

- **If a matching isolated bass stem exists (`status: "reuse"`), use it directly.** Lossless stems (`.wav`, `.flac`) are automatically preferred over compressed duplicates. `(No Bass)`, `backing`, `instrumental`, `去贝斯` are backing tracks (useful only for `--mix` beat reference, never as bass input). Link or convert the resolved bass source to `work/bass.wav` without overwriting user stems.
- **If `needs_user_audio: true` (`missing_inputs` includes `bass_stem` and/or `original_mix`), stop and ask the user to provide the missing isolated bass track (and original mix / backing track for tighter beat alignment).** Do **not** depend on or invoke UVR/Demucs to separate stems automatically. Combine the missing-audio request and the export-format question into one concise prompt when both are needed.
3. **Ensure the Python audio environment is ready (once, cached in `~/.cache/bass-transcribe/venv` if active Python lacks deps):**

```bash
python3 "$SKILL_DIR/scripts/bootstrap.py" --ensure
```

Use the `"python"` path returned by `bootstrap.py` (`AUDIO_PY`) to run `analyze_bass.py`, `slice_audition.py`, and `render_ab.py` (it reuses the active Python if `numpy`, `librosa`, `soundfile`, `pillow` are already installed, or automatically creates/reuses `~/.cache/bass-transcribe/venv` without touching system Python).

## 2. Lock and audibly verify the tempo/downbeat grid

```bash
# Optional dedicated tempo / meter (incl. odd math-rock beat_groups) / key detector:
"$AUDIO_PY" "$SKILL_DIR/scripts/analyze_structure.py" /path/to/mix_or_bass.wav --mode auto --out work/structure.json --emit-tempo-map work/tempo_map.json
# Use --mode math_rock for odd/additive meters (5/8, 7/8, 5/4, 9/8, 11/8, 13/8) and frequent section changes.
"$AUDIO_PY" "$SKILL_DIR/scripts/analyze_bass.py" work/bass.wav --out work/grid.json
# Add --mix /path/to/no_bass_or_mix.wav for tighter drum beat tracking when aligned.
"$AUDIO_PY" "$SKILL_DIR/scripts/slice_audition.py" --grid work/grid.json --bars 1-16
```

- **Ask the user when structure analysis is uncertain:** if `work/structure.json` reports `needs_user_confirmation: true` (e.g. low meter/key confidence, close `6/8` vs `12/8` vs `4/4` candidates, or noisy multi-meter switches between `auto` and `math_rock`), **do not silently guess**—present the concise candidate options (BPM, meter/beat_groups, key, steady vs mixed-meter) and ask the user which one to lock in before building `work/grid.json` and transcribing notes.
- `analyze_bass.py` estimates BPM, sliding-window multi-tempo candidate segments (`tempo_segments_candidate` / `multi_tempo_warning`), backtracked onsets, rest-gated note hints, sub-harmonic octave warnings, `tech_hint` candidates (`slap`, `pop`, `hammer`, `pull`), and unpitched percussive ghost-note candidates.
- **Verify the grid by ear before transcribing notes:** listen to `work/chunks/bars_001_008_click.wav` (`Left = bass, Right = bar/beat click`). Confirm true BPM (check half/double tempo and **every** tempo change across sections), time signature changes (`meter_changes`), key signature changes (`key_changes`), pickup beats (`--pickup-beats`), and exact Measure 1 downbeat phase (`--downbeat`).
- **For multi-tempo, multi-meter, or multi-key songs**, write `work/tempo_map.json` (with `bpm`, `time_signature`, `key_fifths`, `first_downbeat`, `tempo_changes` including optional `at_seconds` anchors to eliminate drift, `meter_changes`, `key_changes`, and `anchors`), then rebuild the unified timeline and all audition chunks:

```bash
python3 "$SKILL_DIR/scripts/analyze_bass.py" work/bass.wav --tempo-map work/tempo_map.json --out work/grid.json
python3 "$SKILL_DIR/scripts/slice_audition.py" --grid work/grid.json --chunk-bars 8
```

`slice_audition.py` and `render_ab.py` both consume the shared `scripts/timeline.py` model so click tracks, `cqt.png` amber change-badges, A/B stereo checks, and `sync_points_44100` (for Guitar Pro 8 `<SyncPoint>` alignment) stay sample-accurate across every tempo/meter/key change.

## 3. DSP-first transcription with targeted Ear + `+12st` + CQT checks (Low-Token)

Read [events.md](references/events.md) for JSON schema, tuning presets (`EADG`, `DADG`/Drop D, `EB`, `BEADG`, custom `open_midi`), pickup bars, double-stops, and technique codes. Audio tokens scale with **duration in seconds**, not sample rate—**do not** blindly feed the entire song through `audio()` three times and never crush sample rate below `16kHz` (e.g., avoid `8kHz`).

1. **Draft from zero-token local DSP first:** use `grid.json` (`pitch_hints`, `percussive_ghost_hints`, bar/beat offsets) to build the initial `events.json` structure and identify repeated sections (Verse 1/2, Chorus 1/2/3).
2. **Targeted listening (`bars_XXX_YYY_click.wav`, 16kHz+ stereo):** listen to **one representative clip per unique section**, tempo/meter transition seams, and sections with complex syncopation/fills/ghost notes—do not re-listen to identical repeated grooves.
3. **On-demand `+12st` check (`bars_XXX_YYY_oct12.wav`):** listen **only** to short snippets (3–6s) on measures flagged with `octave_warning` or ambiguous low `B0–A1` pitch—never the whole track.
4. **On-demand CQT image inspection (`bars_XXX_YYY_cqt.png`):** inspect **only** ambiguous rhythms, dense fills, or octave-jump spots rather than opening every chunk PNG.

Work systematically through **every** requested section (preserve subtle fills/variations in repeated sections) and log genuinely ambiguous measures in `work/review.md`.

## 4. Apply ergonomic electric bass fingering rules (4-Fret Hand Box)

Do **not** blindly force notes into frets `1–7` or sprinkle isolated open strings `0` inside mid-neck grooves. Follow electric bass biomechanics:

1. **4-Fret Hand Box Continuity (`[p .. p+3]`):** Frets `3–9` on `E/A/D/G` are the prime electric bass sweet spot (warmer tone and lower fret tension than nut frets `1–2`). Keep phrases inside a 4-fret box (e.g. frets `5–8` or `4–7`) instead of jumping down to frets `1–3` on a thinner string.
2. **Same-String Melodic Lines & Motif Consistency:** Play stepwise / minor-third melodic phrases (`1–4` semitones) on **one unified string** for consistent gauge timbre, and use identical fingerings for parallel motifs across measures—avoid 1-note string bounces (`D -> A -> D`).
   ```text
   Example A (Measures 61–63, B major / G# minor): M61 plays E#->C# as A8-A8-A4-A4; M62 plays A6-A6, E4-E4.
   ❌ WRONG (M63 drops to D-string fret 3, breaking motif & crossing strings D3->A6):
   G|-----------------|-----------------|-----------------|
   D|-----------------|-----------------|-3---3-----------|
   A|-8---8-----4---4-|-6---6-----------|---------6---6-4-|
   E|-----------------|---------4---4---|-----------------|

   ✅ RIGHT (M63 stays on A string 8->6->4, matching M61 motif & unified A-string tone):
   G|-----------------|-----------------|-----------------|
   D|-----------------|-----------------|-----------------|
   A|-8---8-----4---4-|-6---6-----------|-8---8---6---6-4-|
   E|-----------------|---------4---4---|-----------------|
   ```
3. **No Gratuitous Open Strings or Cross-String Reverse Stretches in Mid-Position Grooves:** When playing in frets `4–9`, never play a short/staccato note on an open string (`0`) before jumping back up to frets `7–8` (open strings ring with bright metallic timbre and complicate 8th-rest muting), and avoid backward cross-string jumps like `A6 -> D3` when `A6 -> A8` sits right under the hand.
   ```text
   Example B (Measures 106 & 109–111): D#->E# motif leading into G♮->D♮->D# and G#->E#->G♮.
   ❌ WRONG (A6->D3 backward cross-string jump; isolated open G0 before jumping to G7-G8):
        M106                 M109          M110            M111
   G|-------------------|-------------|-0-----7-----8---|-----------------|
   D|-------3-----------|---------3---|-----------------|-6---6---3---5---|
   A|-6-----------------|-----6-------|-----------------|-----------------|
   E|-----------3---6---|-------------|-----------------|-----------------|

   ✅ RIGHT (A6->A8 same-string dyad; D5->G7->G8 all inside one [5..8] 4-fret hand box; D6-6-3-5 on D string):
        M106                 M109          M110            M111
   G|-------------------|-------------|-------7-----8---|-----------------|
   D|-------------------|-------------|-5---------------|-6---6---3---5---|
   A|-6-----8-----------|-----6---8---|-----------------|-----------------|
   E|-----------3---6---|-------------|-----------------|-----------------|
   ```
4. **Run the Viterbi ergonomic optimizer/linter** on `work/events.json` to auto-assign or verify fingerings (use `"lock_fingering": true` on any intentionally fixed timbre/harmonic):
   ```bash
   python3 "$SKILL_DIR/scripts/optimize_fingering.py" work/events.json --in-place
   ```

## 5. Compile and run targeted incremental Stereo A/B verification

```bash
python3 "$SKILL_DIR/scripts/build_bass_score.py" work/events.json --out output/bass_score
python3 "$SKILL_DIR/scripts/render_ab.py" work/events.json --grid work/grid.json --out-dir work/ab
# On follow-up edits, re-check ONLY the changed bars (uses cached original RMS/pYIN):
python3 "$SKILL_DIR/scripts/render_ab.py" work/events.json --grid work/grid.json --out-dir work/ab --bars 33-48
```

- `build_bass_score.py` validates string/fret/MIDI physics, key-signature enharmonic spelling (`b` vs `#` from `key_fifths` / `key_changes`), beat-visible rest/note splitting, `<tuplet>` brackets, double-stop `<chord/>` tags, and ergonomic fingering lint; atomically writes synchronized bass-clef + TAB `.musicxml` and sounding `.mid` with zero external score-editor dependency (for Guitar Pro 8 workflows, deliver `.musicxml` alongside `sync_points_44100` from `work/ab/report.json`).
- `render_ab.py` requires **no external SoundFont**; it caches original bass RMS/pYIN in `work/ab/.orig_analysis_cache.npz`, defaults to **16-bar stereo chunks @ 16kHz** (`Left = original isolated bass, Right = synthesized score + subtle beat click`), and writes `work/ab/report.json` (plus `sync_points_44100`).
- **Targeted A/B listening (saves ~80% audio tokens):** do **not** listen to every chunk sequentially. Listen only to: (1) highest-severity `flagged_measures` in `report.json`, (2) one short clip per unique section + tempo/meter seams. Keep audio at `16kHz` stereo directly (do not downsample to `8kHz`). After editing `work/events.json`, re-run `render_ab.py --bars <edited_range>` and re-listen only to the edited bars before running the final `optimize_fingering.py` + `build_bass_score.py`.
