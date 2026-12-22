# Bass Transcribe

**A Codex skill for audio-to-bass notation and ergonomic TAB.**
用于电贝斯扒谱的 Codex Skill：音频分析、分段试听、可演奏指法优化、制谱及 A/B 闭环校验。

Bass Transcribe turns an isolated electric bass recording into an editable score with standard notation and tablature. It does not treat automatic pitch detection as a finished transcription: the agent checks the timing, notes, articulations and fingering against the original recording.

## Features

- **Reuse existing stems first:** automatically discover matching bass tracks and prefer lossless duplicates. Never confuse a `No Bass` backing track with the bass stem or repeat separation when the right stem already exists.
- **Audio and rhythm analysis:** candidate tempo/downbeat grid, pitch hints, octave diagnostics, transient/rest and ghost-note candidates.
- **Multimodal audition:** eight-bar stereo bass/click WAVs, octave-up WAVs and CQT spectrogram images.
- **Ergonomic fingering:** Viterbi optimization, four-fret hand-box continuity, motif consistency and locked fingerings when appropriate.
- **Multiple tunings:** standard four-, five- and six-string bass, Drop D, half-step down, D standard, Drop A and custom open-string MIDI pitches.
- **Music notation:** bass clef, TAB, rests, ties, triplets, pickups, double-stops, section labels and common bass articulations.
- **Closed-loop verification:** stereo original/synthesized A/B audio plus a discrepancy report, without requiring an external SoundFont.
- **Export:** MusicXML, MIDI and, when MuseScore is available and export succeeds, PDF and MSCZ.

## Installation

Install the skill directly into Codex's skills directory:

```bash
git clone https://github.com/KrvyFT/bass-transcribe.git "${CODEX_HOME:-$HOME/.codex}/skills/bass-transcribe"
```

If the destination already contains a skill, review or back it up before replacing it. Start a new Codex session after installation so that Codex can discover the skill.

### Audio dependencies

Python 3.11+ is recommended. Install the audio analysis dependencies into a virtual environment:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy librosa soundfile pillow
export BASS_TRANSCRIBE_PYTHON="$PWD/.venv/bin/python"
```

The audio scripts also recognize an existing `~/Projects/UVR6/.venv/bin/python` environment. FFmpeg is useful for decoding additional audio formats. MuseScore (e.g. `mscore`, `musescore4`) is optional for PDF and MSCZ export.

If no isolated bass stem exists, install a suitable separator such as [Ultimate Vocal Remover](https://github.com/Anjok07/ultimatevocalremovergui) or Demucs. The skill can reuse a local UVR6 Bass Dual Ensemble workflow when installed; it does not bundle model weights or automatically require a cloud service.

## Use in Codex

Invoke the skill with a source file or directory, for example:

```text
$bass-transcribe Transcribe the bass part in /path/to/song-folder.
Reuse the existing Bass stem, use standard 5-string tuning (BEADG),
and export MusicXML, MIDI, PDF, and MSCZ.
```

中文示例：

```text
$bass-transcribe 帮我扒这个文件夹里的贝斯谱。
已有 Bass 分离轨就直接复用，不要再次分离。
使用符合原曲音高的四弦或五弦指法，导出 MusicXML、MIDI、PDF 和 MSCZ。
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
python3 "$SKILL_DIR/scripts/build_bass_score.py" work/events.json --out output/bass_score --render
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
scripts/find_stems.py         # Discover existing separated tracks
scripts/analyze_bass.py       # Candidate rhythm and pitch analysis
scripts/slice_audition.py     # Click, octave-up and CQT audition packets
scripts/optimize_fingering.py # Ergonomic fingering optimizer/linter
scripts/build_bass_score.py   # MusicXML/MIDI and optional MuseScore exports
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
