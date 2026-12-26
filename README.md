# Bass Transcribe

**A Codex skill for audio-to-bass notation and ergonomic TAB.**
用于电贝斯扒谱的 Codex Skill：音频分析、分段试听、可演奏指法优化、制谱及 A/B 闭环校验。

Bass Transcribe turns an isolated electric bass recording into an editable score with standard notation and tablature. It does not treat automatic pitch detection as a finished transcription: the agent checks the timing, notes, articulations and fingering against the original recording.

## Features

- **Upfront intake & stem verification:** proactively asks which final export formats you want (MusicXML / MIDI / Guitar Pro-ready sync package) before starting, automatically detects lossless bass stems, and asks you to provide the isolated bass track (and original mix) whenever they are missing from the directory—no UVR/Demucs or MuseScore dependency required.
- **Audio, structure & math-rock analysis:** dedicated tempo, time-signature (including odd/additive meters like `5/8`, `7/8`, `5/4`, `9/8`, `11/8`, `13/8` with `beat_groups`), and key/modulation analyzer (`analyze_structure.py`), plus candidate beat grid, pitch hints, octave diagnostics, transient/rest and ghost-note candidates.
- **Multimodal audition:** eight-bar stereo bass/click WAVs, octave-up WAVs and CQT spectrogram images.
- **Ergonomic fingering:** Viterbi optimization, four-fret hand-box continuity, motif consistency and locked fingerings when appropriate.
- **Multiple tunings:** standard four-, five- and six-string bass, Drop D, half-step down, D standard, Drop A and custom open-string MIDI pitches.
- **Music notation:** bass clef, TAB, rests, ties, triplets, pickups, double-stops, section labels and common bass articulations.
- **Closed-loop verification:** stereo original/synthesized A/B audio plus a discrepancy report, without requiring an external SoundFont.
- **Export:** pure-Python MusicXML (synchronized bass clef + TAB, ready for Guitar Pro 8 / TuxGuitar / DAWs) and sounding MIDI, with zero MuseScore or external SoundFont dependency. Works on Linux, macOS, and Windows.

## Installation

Install the skill directly into Codex's skills directory:

Linux / macOS:

```bash
git clone https://github.com/Antaresvy/bass-transcribe.git "${CODEX_HOME:-$HOME/.codex}/skills/bass-transcribe"
```

Windows (PowerShell):

```powershell
git clone https://github.com/Antaresvy/bass-transcribe.git "$env:USERPROFILE\.codex\skills\bass-transcribe"
```

If the destination already contains a skill, review or back it up before replacing it. Start a new Codex session after installation so that Codex can discover the skill.

### Audio dependencies

Python 3.11+ is recommended (works on Linux, macOS, and Windows). On first use, run the built-in environment bootstrapper:

```bash
# Linux / macOS
python3 "$SKILL_DIR/scripts/bootstrap.py" --ensure
# Windows (PowerShell)
python "$env:USERPROFILE\.codex\skills\bass-transcribe\scripts\bootstrap.py" --ensure
```

- If your active Python already has `numpy`, `librosa`, `soundfile`, and `pillow`, it is reused immediately.
- Otherwise, `bootstrap.py` automatically creates and caches an isolated virtual environment (`~/.cache/bass-transcribe/venv` on Linux/macOS, `%LOCALAPPDATA%\bass-transcribe\venv` on Windows) and installs [requirements.txt](requirements.txt) without touching system Python (safe on Arch Linux / PEP 668). Subsequent runs reuse the cached environment without re-installing.

FFmpeg is optional and useful for decoding compressed formats (`.mp3`, `.m4a`); lossless `.wav`/`.flac` work out of the box. No MuseScore, SoundFont, UVR, or Demucs installation is required.

This skill does **not** bundle or depend on UVR / Demucs stem separation. Provide an isolated bass stem (plus the original mix or `No Bass` backing track for tighter beat tracking); if either is missing in the target folder, the agent will ask you to supply it before proceeding.

## Use in Codex

Invoke the skill with a source file or directory, for example:

```text
$bass-transcribe Transcribe the bass part in /path/to/song-folder.
Reuse the existing Bass stem, use standard 5-string tuning (BEADG),
and export MusicXML and MIDI (plus Guitar Pro 8 sync points).
```

中文示例：

```text
$bass-transcribe 帮我扒这个文件夹里的贝斯谱。
已有 Bass 分离轨就直接复用，使用符合原曲音高的四弦或五弦指法，
导出 MusicXML 和 MIDI（用于 Guitar Pro 8 导入）。
```

## Workflow

Run these commands from the song's working directory. They create intermediate analysis files and scores, not a final note transcription by themselves.

```bash
SKILL_DIR="${CODEX_HOME:-$HOME/.codex}/skills/bass-transcribe"
mkdir -p work output

# 1. Identify and reuse an existing bass stem.
python3 "$SKILL_DIR/scripts/find_stems.py" "/path/to/song.mp3"

# 2. Link or losslessly convert the identified bass stem to work/bass.wav.
# 3. Estimate and manually verify the beat grid.
python3 "$SKILL_DIR/scripts/analyze_bass.py" work/bass.wav --out work/grid.json
python3 "$SKILL_DIR/scripts/slice_audition.py" --grid work/grid.json --chunk-bars 8

# 4. Listen to the audition chunks and inspect the CQT visualizations.
# Write independently verified notes to work/events.json (schema below).

# 5. Optimize fingering, compile the score and compare it with the original.
python3 "$SKILL_DIR/scripts/optimize_fingering.py" work/events.json --in-place
python3 "$SKILL_DIR/scripts/build_bass_score.py" work/events.json --out output/bass_score
python3 "$SKILL_DIR/scripts/render_ab.py" work/events.json --grid work/grid.json --out-dir work/ab
```

The audition files use the left channel for the original bass and the right channel for the click. The A/B files use original bass on the left and synthesized score on the right. Revise any mismatched notes, timing, silence, or fingering before recompiling.

### Event schema

The authoritative transcription is a JSON file, with sounding MIDI pitches and durations in quarter notes. For example:

```json
{
  "title": "Example",
  "bpm": 120,
  "time_signature": [4, 4],
  "tuning": "BEADG",
  "measure_count": 1,
  "events": [
    {"measure": 1, "beat": 1, "duration": 0.5, "midi": 23, "string": 5, "fret": 0, "tech": "staccato"},
    {"measure": 1, "beat": 2, "duration": 1, "midi": 28, "string": 4, "fret": 0, "tech": "normal"}
  ]
}
```

See [the full event schema](references/events.md) for pickup measures, custom tunings, key spelling, techniques, and chords. The notation is written an octave above the sounding bass pitches; the MIDI is exported at sounding pitch. MusicXML provides synchronized notation and TAB; native editable staff linkage depends on the importer.

## Repository layout

```text
SKILL.md                     # Codex workflow and accuracy guidelines
agents/openai.yaml           # Skill invocation metadata
references/events.md         # Event schema and fingering reference
requirements.txt              # Python audio/image dependencies
scripts/bootstrap.py          # Self-test & cached venv bootstrapper
scripts/timeline.py           # Shared multi-tempo, meter, key & anchor timeline
scripts/find_stems.py         # Discover existing bass & mix/backing tracks
scripts/analyze_structure.py  # Tempo, meter (incl. odd math-rock beat_groups) & key analyzer
scripts/analyze_bass.py       # Candidate rhythm and pitch analysis
scripts/slice_audition.py     # Click, octave-up and CQT audition packets
scripts/optimize_fingering.py # Ergonomic fingering optimizer/linter
scripts/build_bass_score.py   # Pure-Python MusicXML & MIDI compiler (no MuseScore needed)
scripts/render_ab.py          # Stereo A/B synthesis and discrepancy report
tests/test_workflow.py        # Regression and end-to-end tests
```

## Testing

```bash
python3 -m unittest discover -s tests -v
```

Tests include existing-stem detection, lossless preferences, playable frets, pickup measures, triplets, chords, tuning, ergonomic motifs, and the analysis → audition → A/B loop.

## Accuracy and limitations

A bass transcription is not guaranteed by a model's pitch estimates. Verify the tempo grid, octaves, syncopation, articulations, rests, and TAB against the recording. The quality of a separated stem affects transcription accuracy. Some audio features may be ambiguous; report uncertain notes and measures rather than inventing them. If the agent cannot actually listen to audio, identify that limitation and use time-aligned analysis as evidence. The synthesized verification track is an approximation, not a replica of the original tone.

This repository contains skill instructions, scripts and tests only. No songs, recordings, separated audio, generated scores or separation model checkpoints are distributed.
