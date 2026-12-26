import importlib.util, json, math, pathlib, struct, subprocess, sys, tempfile, unittest, wave
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]
HAS_AUDIO_DEPS = all(
    importlib.util.find_spec(mod) is not None for mod in ('numpy', 'librosa', 'soundfile', 'PIL')
)


def script(name, *args, timeout=120):
    return subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / name), *map(str, args)],
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def write_test_bass_wav(path: pathlib.Path, sr: int = 22050):
    """Create a 2-bar 120-BPM bass WAV (E1=41.2Hz eighth + rest, A1=55Hz quarter, D2=73.4Hz half)."""
    import numpy as np

    dur = 4.2
    n = int(dur * sr)
    y = np.zeros(n, dtype=np.float32)
    notes = [
        (0.20, 0.42, 41.203),  # Bar 1 beat 1 (eighth note + eighth rest!)
        (0.70, 1.15, 55.000),  # Bar 1 beat 2
        (1.20, 2.10, 73.416),  # Bar 1 beat 3-4
        (2.20, 3.10, 41.203),  # Bar 2 beat 1-2
        (3.20, 4.05, 61.735),  # Bar 2 beat 3-4 (B1)
    ]
    for t0, t1, f0 in notes:
        s0, s1 = int(t0 * sr), int(t1 * sr)
        t = np.arange(s1 - s0, dtype=np.float32) / sr
        env = np.minimum(1.0, t / 0.006) * np.exp(-t * 1.2)
        env[-min(200, len(env) // 3) :] *= np.linspace(1.0, 0.0, min(200, len(env) // 3), dtype=np.float32)
        sig = 0.55 * (np.sin(2 * math.pi * f0 * t) + 0.7 * np.sin(4 * math.pi * f0 * t)) * env
        y[s0:s1] += sig
    pcm = (np.clip(y, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(str(path), 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


class WorkflowTests(unittest.TestCase):
    def test_reuses_existing_bass_never_no_bass(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            mix = d / 'track.mp3'
            mix.touch()
            bass = d / '1_track_(Bass).wav'
            bass.touch()
            (d / '1_track_(No Bass).wav').touch()
            p = script('find_stems.py', mix)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(json.loads(p.stdout)['bass_stem'], str(bass))

    def test_prefers_lossless_over_compressed_duplicate(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            mix = d / 'track.mp3'
            mix.touch()
            wav_stem = d / 'track_(Bass).wav'
            mp3_stem = d / 'track_(Bass).mp3'
            wav_stem.touch()
            mp3_stem.touch()
            p = script('find_stems.py', mix)
            self.assertEqual(p.returncode, 0, p.stderr)
            out = json.loads(p.stdout)
            self.assertEqual(out['status'], 'reuse')
            self.assertEqual(out['bass_stem'], str(wav_stem))

    def test_reuse_named_compressed_bass_if_only_available(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            mix = d / 'track.wav'
            mix.touch()
            stem = d / 'track_(Bass).mp3'
            stem.touch()
            p = script('find_stems.py', mix)
            self.assertEqual(json.loads(p.stdout)['bass_stem'], str(stem))

    def test_ambiguous_not_selected(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            for name in ['a_(Bass).wav', 'b_(Bass).wav', 'a_(No Bass).wav']:
                (d / name).touch()
            p = script('find_stems.py', d)
            self.assertEqual(p.returncode, 0, p.stderr)
            x = json.loads(p.stdout)
            self.assertIsNone(x['bass_stem'])
            self.assertEqual(x['status'], 'ambiguous')

    def test_missing_audio_and_missing_bass_prompt_user(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            # Empty folder -> no_audio, missing both bass_stem and original_mix
            p_empty = script('find_stems.py', d)
            self.assertEqual(p_empty.returncode, 0, p_empty.stderr)
            out_empty = json.loads(p_empty.stdout)
            self.assertEqual(out_empty['status'], 'no_audio')
            self.assertTrue(out_empty['needs_user_audio'])
            self.assertEqual(out_empty['missing_inputs'], ['bass_stem', 'original_mix'])
            self.assertEqual(out_empty['recommended_python'], sys.executable)

            # Mix only, no isolated bass stem -> no_bass_stem, missing bass_stem
            mix = d / 'song.mp3'
            mix.touch()
            p_mix = script('find_stems.py', d)
            self.assertEqual(p_mix.returncode, 0, p_mix.stderr)
            out_mix = json.loads(p_mix.stdout)
            self.assertEqual(out_mix['status'], 'no_bass_stem')
            self.assertTrue(out_mix['needs_user_audio'])
            self.assertEqual(out_mix['missing_inputs'], ['bass_stem'])
            self.assertEqual(out_mix['mix_candidates'], [str(mix)])

    def test_build_score_rests_ties_and_fretting(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            src = d / 'events.json'
            out = d / 'score'
            src.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'measure_count': 2,
                        'events': [
                            {'measure': 1, 'beat': 1, 'duration': 0.5, 'midi': 28, 'string': 4, 'fret': 0, 'tech': 'staccato'},
                            {'measure': 1, 'beat': 2, 'duration': 0.5, 'midi': 33, 'string': 3, 'fret': 0, 'tech': 'ghost'},
                            {'measure': 1, 'beat': 4, 'duration': 2, 'midi': 35, 'string': 3, 'fret': 2, 'tech': 'normal'},
                        ],
                    }
                )
            )
            p = script('build_bass_score.py', src, '--out', out)
            self.assertEqual(p.returncode, 0, p.stderr)
            root = ET.parse(out.with_suffix('.musicxml'))
            self.assertEqual(len(root.findall('.//measure')), 2)
            self.assertTrue(root.findall('.//staccato'))
            self.assertTrue(root.findall('.//notehead'))
            self.assertTrue(root.findall('.//rest'))
            self.assertTrue(root.findall('.//tie[@type="start"]'))
            self.assertTrue(root.findall('.//staff-tuning'))
            self.assertEqual(out.with_suffix('.mid').read_bytes()[:4], b'MThd')

    def test_reject_impossible_fret(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            src = d / 'events.json'
            src.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'events': [
                            {'measure': 1, 'beat': 1, 'duration': 1, 'midi': 28, 'string': 4, 'fret': 5, 'tech': 'normal'}
                        ],
                    }
                )
            )
            p = script('build_bass_score.py', src, '--out', d / 'score')
            self.assertNotEqual(p.returncode, 0)
            self.assertIn('fret', p.stderr.lower())

    def test_five_string_low_b(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            src = d / 'events.json'
            out = d / 'score'
            src.write_text(
                json.dumps(
                    {
                        'bpm': 100,
                        'time_signature': [3, 4],
                        'tuning': 'BEADG',
                        'events': [
                            {'measure': 1, 'beat': 1, 'duration': 1, 'midi': 23, 'string': 5, 'fret': 0, 'tech': 'normal'}
                        ],
                    }
                )
            )
            p = script('build_bass_score.py', src, '--out', out)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(len(ET.parse(out.with_suffix('.musicxml')).findall('.//staff-tuning')), 5)

    def test_ergonomic_fingering_matches_real_score_examples(self):
        """Verify Viterbi fingering solver produces exact user-approved TAB on both real-world test passages."""
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            # Example 1: Measures 61-63 (must keep M63 on A-string 8-8-6-6-4 matching M61 8-8-4-4, never D3)
            ex1 = d / 'ex1.json'
            ex1.write_text(
                json.dumps(
                    {
                        'bpm': 130,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [
                            {'measure': 61, 'beat': 1.0, 'duration': 0.5, 'midi': 41, 'string': 3, 'fret': 8},
                            {'measure': 61, 'beat': 1.5, 'duration': 0.5, 'midi': 41, 'string': 3, 'fret': 8},
                            {'measure': 61, 'beat': 2.5, 'duration': 1.0, 'midi': 37, 'string': 3, 'fret': 4},
                            {'measure': 61, 'beat': 3.5, 'duration': 0.5, 'midi': 37, 'string': 3, 'fret': 4},
                            {'measure': 62, 'beat': 1.0, 'duration': 0.5, 'midi': 39, 'string': 3, 'fret': 6},
                            {'measure': 62, 'beat': 1.5, 'duration': 0.5, 'midi': 39, 'string': 3, 'fret': 6},
                            {'measure': 62, 'beat': 2.5, 'duration': 1.0, 'midi': 32, 'string': 4, 'fret': 4},
                            {'measure': 62, 'beat': 3.5, 'duration': 0.5, 'midi': 32, 'string': 4, 'fret': 4},
                            # Feed bad D3-D3 fingering in M63 and verify optimizer fixes it to A8-A8
                            {'measure': 63, 'beat': 1.0, 'duration': 0.5, 'midi': 41, 'string': 2, 'fret': 3},
                            {'measure': 63, 'beat': 1.5, 'duration': 0.5, 'midi': 41, 'string': 2, 'fret': 3},
                            {'measure': 63, 'beat': 2.5, 'duration': 1.0, 'midi': 39, 'string': 3, 'fret': 6},
                            {'measure': 63, 'beat': 3.5, 'duration': 0.5, 'midi': 39, 'string': 3, 'fret': 6},
                            {'measure': 63, 'beat': 4.5, 'duration': 0.5, 'midi': 37, 'string': 3, 'fret': 4},
                        ],
                    }
                )
            )
            p1 = script('optimize_fingering.py', ex1, '--in-place')
            self.assertEqual(p1.returncode, 0, p1.stderr)
            res1 = [(e['string'], e['fret']) for e in json.loads(ex1.read_text())['events']]
            self.assertEqual(
                res1,
                [
                    (3, 8), (3, 8), (3, 4), (3, 4),
                    (3, 6), (3, 6), (4, 4), (4, 4),
                    (3, 8), (3, 8), (3, 6), (3, 6), (3, 4),
                ],
            )

            # Example 2: Measures 106 & 109-111 (must use A6-A8, D5-G7-G8 without open G0, and D6-D6-D3-D5)
            ex2 = d / 'ex2.json'
            ex2.write_text(
                json.dumps(
                    {
                        'bpm': 130,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [
                            {'measure': 106, 'beat': 1.0, 'duration': 0.5, 'midi': 39, 'string': 3, 'fret': 6},
                            {'measure': 106, 'beat': 2.0, 'duration': 0.5, 'midi': 41, 'string': 2, 'fret': 3},
                            {'measure': 106, 'beat': 3.0, 'duration': 1.0, 'midi': 31, 'string': 4, 'fret': 3},
                            {'measure': 106, 'beat': 4.0, 'duration': 0.5, 'midi': 34, 'string': 4, 'fret': 6},
                            {'measure': 109, 'beat': 3.0, 'duration': 0.5, 'midi': 39, 'string': 3, 'fret': 6},
                            {'measure': 109, 'beat': 4.0, 'duration': 0.5, 'midi': 41, 'string': 2, 'fret': 3},
                            {'measure': 110, 'beat': 1.0, 'duration': 0.5, 'midi': 43, 'string': 1, 'fret': 0},
                            {'measure': 110, 'beat': 2.0, 'duration': 1.0, 'midi': 50, 'string': 1, 'fret': 7},
                            {'measure': 110, 'beat': 3.0, 'duration': 0.5, 'midi': 51, 'string': 1, 'fret': 8},
                            {'measure': 111, 'beat': 1.0, 'duration': 1.0, 'midi': 44, 'string': 2, 'fret': 6},
                            {'measure': 111, 'beat': 2.0, 'duration': 0.5, 'midi': 44, 'string': 2, 'fret': 6},
                            {'measure': 111, 'beat': 3.0, 'duration': 0.5, 'midi': 41, 'string': 2, 'fret': 3},
                            {'measure': 111, 'beat': 4.0, 'duration': 0.5, 'midi': 43, 'string': 2, 'fret': 5},
                        ],
                    }
                )
            )
            p2 = script('optimize_fingering.py', ex2, '--in-place')
            self.assertEqual(p2.returncode, 0, p2.stderr)
            res2 = [(e['string'], e['fret']) for e in json.loads(ex2.read_text())['events']]
            self.assertEqual(
                res2,
                [
                    (3, 6), (3, 8), (4, 3), (4, 6),
                    (3, 6), (3, 8),
                    (2, 5), (1, 7), (1, 8),
                    (2, 6), (2, 6), (2, 3), (2, 5),
                ],
            )

    def test_drop_d_flat_spelling_pickup_triplets_and_chords(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            src = d / 'events.json'
            out = d / 'score'
            src.write_text(
                json.dumps(
                    {
                        'title': 'Advanced Bass Test',
                        'bpm': 116,
                        'time_signature': [4, 4],
                        'key_fifths': -3,  # C minor / Eb major -> Bb, Eb, Ab
                        'tuning': 'DADG',
                        'pickup_beats': 1,
                        'sections': [{'measure': 1, 'label': 'Main Riff'}],
                        'events': [
                            # Pickup bar (measure 0) unattached slide-in to Bb1 (MIDI 34 = A-string fret 1)
                            {'measure': 0, 'beat': 1, 'duration': 1, 'midi': 34, 'string': 3, 'fret': 1, 'tech': 'slide_in_up'},
                            # Measure 1 beat 1: Drop D1 (MIDI 26 = string 4 fret 0)
                            {'measure': 1, 'beat': 1, 'duration': 0.5, 'midi': 26, 'string': 4, 'fret': 0, 'tech': 'normal'},
                            # Off-beat syncopation crossing half-bar (beat 1.5 for 2 beats) -> must split at beat 3!
                            {'measure': 1, 'beat': 1.5, 'duration': 2.0, 'midi': 39, 'string': 3, 'fret': 6, 'tech': 'normal'},
                            # Beat 4 eighth-note triplet (3 notes of 1/3 beat)
                            {'measure': 1, 'beat': '4', 'duration': '1/3', 'midi': 38, 'string': 2, 'fret': 0, 'tech': 'normal'},
                            {'measure': 1, 'beat': '13/3', 'duration': '1/3', 'midi': 39, 'string': 2, 'fret': 1, 'tech': 'hammer'},
                            {'measure': 1, 'beat': '14/3', 'duration': '1/3', 'midi': 41, 'string': 2, 'fret': 3, 'tech': 'hammer'},
                            # Measure 2 beat 1: simultaneous double-stop power chord (A1 + E2) with slide_out_down
                            {'measure': 2, 'beat': 1, 'duration': 2, 'midi': 33, 'string': 3, 'fret': 0, 'tech': 'slide_out_down'},
                            {'measure': 2, 'beat': 1, 'duration': 2, 'midi': 40, 'string': 2, 'fret': 2, 'tech': 'slide_out_down'},
                        ],
                    }
                )
            )
            p = script('build_bass_score.py', src, '--out', out)
            self.assertEqual(p.returncode, 0, p.stderr)
            root = ET.parse(out.with_suffix('.musicxml'))

            # Pickup measure 0 has implicit="yes"
            m0 = root.find('.//measure[@number="0"]')
            self.assertIsNotNone(m0)
            self.assertEqual(m0.get('implicit'), 'yes')

            # Bb (MIDI 34 -> written 46) and Eb (MIDI 39 -> written 51) spelled with flats (alter == -1), not sharps
            alters = [int(a.text) for a in root.findall('.//part/measure/note/pitch/alter')]
            self.assertTrue(all(a == -1 for a in alters), f'Expected flat alters -1 in key_fifths=-3, got {alters}')

            # No orphan triplets outside beat 4, and tuplet start/stop brackets exist
            self.assertTrue(root.findall('.//tuplet[@type="start"]'))
            self.assertTrue(root.findall('.//tuplet[@type="stop"]'))

            # Off-beat 2-beat note at beat 1.5 in measure 1 was split across half-bar with tie (no illegal half note on beat 1.5)
            m1_staff1_types = [
                n.findtext('type')
                for n in root.findall('.//measure[@number="1"]/note')
                if n.findtext('staff') == '1' and n.find('pitch') is not None
            ]
            self.assertNotIn('half', m1_staff1_types)

            # Double-stop <chord/> tag emitted in measure 2
            self.assertTrue(root.findall('.//measure[@number="2"]/note/chord'))

    @unittest.skipUnless(HAS_AUDIO_DEPS, 'Requires numpy, librosa, soundfile, pillow in active Python')
    def test_multimodal_audio_slice_and_ab_closed_loop(self):
        """End-to-end test: analyze_bass.py -> slice_audition.py -> render_ab.py discrepancy detection."""
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            wav_p = d / 'bass.wav'
            write_test_bass_wav(wav_p)
            grid_p = d / 'work' / 'grid.json'

            p_an = script('analyze_bass.py', wav_p, '--bpm', '120', '--meter', '4/4', '--downbeat', '0.20', '--out', grid_p)
            self.assertEqual(p_an.returncode, 0, p_an.stderr)
            grid = json.loads(grid_p.read_text())
            # Verify rest gating: first note (0.20..0.42s) should end well before next onset at 0.70s!
            first_hint = grid['pitch_hints'][0]
            self.assertLess(first_hint['end'], 0.58)
            self.assertEqual(first_hint['midi_hint'], 28)

            # Slice multimodal audition packets
            chunks_dir = d / 'work' / 'chunks'
            p_sl = script('slice_audition.py', wav_p, '--grid', grid_p, '--out-dir', chunks_dir)
            self.assertEqual(p_sl.returncode, 0, p_sl.stderr)
            manifest = json.loads((chunks_dir / 'manifest.json').read_text())
            self.assertGreaterEqual(manifest['chunk_count'], 1)
            c0 = manifest['chunks'][0]
            self.assertTrue(pathlib.Path(c0['click_wav']).is_file())
            self.assertTrue(pathlib.Path(c0['oct12_wav']).is_file())
            self.assertTrue(pathlib.Path(c0['cqt_png']).is_file())

            # Deliberately put a wrong pitch (F1=29 instead of E1=28) in Bar 2 and verify render_ab flags Bar 2!
            ev_p = d / 'work' / 'events.json'
            ev_p.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [
                            {'measure': 1, 'beat': 1, 'duration': 0.5, 'midi': 28, 'string': 4, 'fret': 0},
                            {'measure': 1, 'beat': 2, 'duration': 1.0, 'midi': 33, 'string': 3, 'fret': 0},
                            {'measure': 1, 'beat': 3, 'duration': 2.0, 'midi': 38, 'string': 2, 'fret': 0},
                            {'measure': 2, 'beat': 1, 'duration': 2.0, 'midi': 29, 'string': 4, 'fret': 1},  # Wrong semitone!
                            {'measure': 2, 'beat': 3, 'duration': 2.0, 'midi': 35, 'string': 3, 'fret': 2},
                        ],
                    }
                )
            )
            ab_dir = d / 'work' / 'ab'
            p_ab = script('render_ab.py', ev_p, '--grid', grid_p, '--out-dir', ab_dir)
            self.assertEqual(p_ab.returncode, 0, p_ab.stderr)
            report = json.loads((ab_dir / 'report.json').read_text())
            self.assertTrue(pathlib.Path(report['full_ab_stereo_wav']).is_file())
            flagged_bars = [m['measure'] for m in report['flagged_measures']]
            self.assertIn(2, flagged_bars)

    @unittest.skipUnless(HAS_AUDIO_DEPS, 'Requires numpy, librosa, soundfile, pillow in active Python')
    def test_multi_tempo_meter_key_and_anchors_end_to_end(self):
        """Verify shared timeline.py + analyze_bass + slice_audition + build_bass_score + render_ab
        across tempo_changes (with at_seconds anchor), meter_changes, and key_changes."""
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            sr = 22050
            # Bar 1: 4/4 @ 120 BPM (2.0s) starting at 0.10s -> [0.10, 2.10], E1 (MIDI 28)
            # Bar 2: 3/4 @ 180 BPM (1.0s) anchored at 2.25s (0.15s fermata/pause!) -> [2.25, 3.25], Bb1 (MIDI 34, key_fifths=-2)
            # Bar 3: 4/4 @ 180 BPM (1.333s) -> [3.25, 4.583], F#1 (MIDI 30, key_fifths=+2)
            dur = 4.8
            y = np.zeros(int(dur * sr), dtype=np.float32)
            for t0, t1, f0 in [(0.10, 2.02, 41.203), (2.25, 3.18, 58.270), (3.25, 4.50, 46.249)]:
                s0, s1 = int(t0 * sr), int(t1 * sr)
                t = np.arange(s1 - s0, dtype=np.float32) / sr
                y[s0:s1] += 0.55 * (np.sin(2 * math.pi * f0 * t) + 0.65 * np.sin(4 * math.pi * f0 * t))
            wav_p = d / 'multi.wav'
            with wave.open(str(wav_p), 'wb') as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
                wf.writeframes((np.clip(y, -0.99, 0.99) * 32767).astype(np.int16).tobytes())

            tmap_p = d / 'tempo_map.json'
            tmap_p.write_text(json.dumps({
                'bpm': 120,
                'time_signature': [4, 4],
                'key_fifths': 0,
                'first_downbeat': 0.10,
                'tempo_changes': [{'measure': 2, 'bpm': 180, 'at_seconds': 2.25}],
                'meter_changes': [{'measure': 2, 'time_signature': [3, 4]}, {'measure': 3, 'time_signature': [4, 4]}],
                'key_changes': [{'measure': 2, 'key_fifths': -2}, {'measure': 3, 'key_fifths': 2}],
            }))
            grid_p = d / 'work' / 'grid.json'
            p_an = script('analyze_bass.py', wav_p, '--tempo-map', tmap_p, '--out', grid_p)
            self.assertEqual(p_an.returncode, 0, p_an.stderr)
            grid = json.loads(grid_p.read_text())
            b2 = next(b for b in grid['bars'] if b['measure'] == 2)
            b3 = next(b for b in grid['bars'] if b['measure'] == 3)
            self.assertAlmostEqual(b2['start_sec'], 2.25, places=3)
            self.assertEqual(b2['sig'], [3, 4])
            self.assertEqual(b2['key_fifths'], -2)
            self.assertAlmostEqual(b3['start_sec'], 3.25, places=3)
            self.assertEqual(b3['key_fifths'], 2)
            self.assertGreaterEqual(len(grid['sync_points_44100']), 2)

            p_sl = script('slice_audition.py', wav_p, '--grid', grid_p, '--out-dir', d / 'work' / 'chunks')
            self.assertEqual(p_sl.returncode, 0, p_sl.stderr)
            self.assertTrue((d / 'work' / 'chunks' / 'manifest.json').is_file())

            ev_p = d / 'work' / 'events.json'
            ev_p.write_text(json.dumps({
                'bpm': 120,
                'time_signature': [4, 4],
                'key_fifths': 0,
                'first_downbeat': 0.10,
                'tuning': 'EADG',
                'tempo_changes': [{'measure': 2, 'bpm': 180, 'at_seconds': 2.25}],
                'meter_changes': [{'measure': 2, 'time_signature': [3, 4]}, {'measure': 3, 'time_signature': [4, 4]}],
                'key_changes': [{'measure': 2, 'key_fifths': -2}, {'measure': 3, 'key_fifths': 2}],
                'events': [
                    {'measure': 1, 'beat': 1, 'duration': 4, 'midi': 28, 'string': 4, 'fret': 0},
                    {'measure': 2, 'beat': 1, 'duration': 3, 'midi': 34, 'string': 3, 'fret': 1},  # Bb1 -> alter -1
                    {'measure': 3, 'beat': 1, 'duration': 4, 'midi': 30, 'string': 4, 'fret': 2},  # F#1 -> alter +1
                ],
            }))
            out_score = d / 'score'
            p_sc = script('build_bass_score.py', ev_p, '--out', out_score)
            self.assertEqual(p_sc.returncode, 0, p_sc.stderr)
            root = ET.parse(out_score.with_suffix('.musicxml'))
            self.assertEqual(int(root.find('.//measure[@number="2"]/attributes/key/fifths').text), -2)
            self.assertEqual(int(root.find('.//measure[@number="3"]/attributes/key/fifths').text), 2)
            # Dynamic enharmonic spelling: Bb in Bar 2 (alter -1), F# in Bar 3 (alter +1)
            self.assertEqual(int(root.find('.//measure[@number="2"]/note/pitch/alter').text), -1)
            self.assertEqual(int(root.find('.//measure[@number="3"]/note/pitch/alter').text), 1)
            # MIDI contains key signature meta event FF 59 02
            mid_bytes = out_score.with_suffix('.mid').read_bytes()
            self.assertIn(b'\xff\x59\x02\xfe\x00', mid_bytes)
            self.assertIn(b'\xff\x59\x02\x02\x00', mid_bytes)

            p_ab = script('render_ab.py', ev_p, '--grid', grid_p, '--out-dir', d / 'work' / 'ab')
            self.assertEqual(p_ab.returncode, 0, p_ab.stderr)
            rep = json.loads((d / 'work' / 'ab' / 'report.json').read_text())
            self.assertEqual(rep['flagged_measure_count'], 0, f'Expected 0 flagged measures with anchor, got {rep["flagged_measures"]}')
            self.assertGreaterEqual(len(rep['sync_points_44100']), 2)

    def test_midi_roundtrip_valid_channel_events(self):
        """Parse exported SMF track byte-by-byte to ensure every MIDI event has valid VLQ delta & <=127 data bytes."""
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            src = d / 'events.json'
            out = d / 'score'
            src.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [
                            {'measure': 1, 'beat': 1, 'duration': 1, 'midi': 40, 'string': 2, 'fret': 2, 'tech': 'vibrato'},
                        ],
                    }
                )
            )
            p = script('build_bass_score.py', src, '--out', out)
            self.assertEqual(p.returncode, 0, p.stderr)

            # Verify vibrato wavy-line is properly closed in MusicXML
            xml_root = ET.parse(out.with_suffix('.musicxml'))
            self.assertTrue(xml_root.findall('.//wavy-line[@type="start"]'))
            self.assertTrue(xml_root.findall('.//wavy-line[@type="stop"]'))

            # Parse Standard MIDI File track strictly
            raw = out.with_suffix('.mid').read_bytes()
            self.assertEqual(raw[:4], b'MThd')
            hdr_len, fmt, ntrks, div = struct.unpack('>IHHH', raw[4:14])
            self.assertEqual((hdr_len, fmt, ntrks, div), (6, 0, 1, 960))
            self.assertEqual(raw[14:18], b'MTrk')
            trk_len = struct.unpack('>I', raw[18:22])[0]
            trk = raw[22 : 22 + trk_len]

            pos = 0
            abs_tick = 0
            cc_events = []
            note_ons = []
            note_offs = []
            while pos < len(trk):
                # Read VLQ delta time
                delta = 0
                while True:
                    b = trk[pos]
                    pos += 1
                    delta = (delta << 7) | (b & 0x7F)
                    if not (b & 0x80):
                        break
                abs_tick += delta
                status = trk[pos]
                pos += 1
                self.assertGreaterEqual(status, 0x80, f'Expected status byte, got 0x{status:02x} at pos {pos - 1}')
                if status == 0xFF:
                    _meta_type = trk[pos]
                    pos += 1
                    mlen = trk[pos]
                    pos += 1
                    pos += mlen
                elif status in (0xC0, 0xD0):
                    d1 = trk[pos]
                    pos += 1
                    self.assertLessEqual(d1, 127)
                else:
                    d1, d2 = trk[pos], trk[pos + 1]
                    pos += 2
                    self.assertLessEqual(d1, 127, f'Invalid MIDI data1 byte {d1} for status 0x{status:02x}')
                    self.assertLessEqual(d2, 127, f'Invalid MIDI data2 byte {d2} for status 0x{status:02x}')
                    if status == 0xB0:
                        cc_events.append((abs_tick, d1, d2))
                    elif status == 0x90:
                        note_ons.append((abs_tick, d1, d2))
                    elif status == 0x80:
                        note_offs.append((abs_tick, d1, d2))
            self.assertEqual(pos, len(trk))
            self.assertEqual(cc_events, [(0, 101, 0), (0, 100, 0), (0, 6, 2), (0, 38, 0)])
            self.assertEqual(note_ons, [(0, 40, 90)])
            self.assertEqual(note_offs, [(960, 40, 0)])

    def test_no_bass_source_rejects_unrelated_stem(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            no_bass_a = d / 'A (No Bass).wav'
            bass_b = d / 'B (Bass).wav'
            no_bass_a.touch()
            bass_b.touch()
            p = script('find_stems.py', no_bass_a)
            self.assertEqual(p.returncode, 0, p.stderr)
            out = json.loads(p.stdout)
            self.assertIsNone(out['bass_stem'])
            self.assertEqual(out['status'], 'no_bass_stem')
            self.assertTrue(out['needs_user_audio'])

            # Adding matching A (Bass).wav should now reuse A (Bass).wav
            bass_a = d / 'A (Bass).wav'
            bass_a.touch()
            p2 = script('find_stems.py', no_bass_a)
            out2 = json.loads(p2.stdout)
            self.assertEqual(out2['status'], 'reuse')
            self.assertEqual(out2['bass_stem'], str(bass_a))

    def test_locked_chord_preserves_all_fingerings(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            src = d / 'chord.json'
            src.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [
                            {'measure': 1, 'beat': 1, 'duration': 1, 'midi': 40, 'string': 2, 'fret': 2, 'lock_fingering': True},
                            {'measure': 1, 'beat': 1, 'duration': 1, 'midi': 45, 'string': 1, 'fret': 2, 'lock_fingering': True},
                        ],
                    }
                )
            )
            p = script('optimize_fingering.py', src, '--in-place')
            self.assertEqual(p.returncode, 0, p.stderr)
            evs = json.loads(src.read_text())['events']
            self.assertEqual([(e['string'], e['fret']) for e in evs], [(2, 2), (1, 2)])

    def test_final_note_extends_shared_timeline_and_odd_meter_and_drop_a(self):
        sys.path.insert(0, str(ROOT / 'scripts'))
        import timeline as tl

        # Final note crossing barline extends timeline to Measure 2
        bars = tl.build_timeline(
            {
                'bpm': 120,
                'time_signature': [4, 4],
                'events': [{'measure': 1, 'beat': 4, 'duration': 3, 'midi': 40, 'string': 2, 'fret': 2}],
            }
        )
        self.assertEqual(len(bars), 2)
        self.assertAlmostEqual(bars[-1]['end_sec'], 4.0, places=4)
        self.assertAlmostEqual(tl.tick_to_sec(tl.ticks(6), bars), 3.0, places=4)

        # Odd meter 7/8 with beat_groups [2, 2, 3]
        bars_78 = tl.build_timeline({'bpm': 120, 'time_signature': [7, 8], 'beat_groups': [2, 2, 3]})
        beats_78, subs_78 = tl.bar_beat_schedule(bars_78[0])
        self.assertEqual(len(beats_78), 3)
        self.assertEqual(len(subs_78), 4)
        self.assertAlmostEqual(beats_78[1], 2 * 0.25, places=4)
        self.assertAlmostEqual(beats_78[2], 4 * 0.25, places=4)

        # Drop A tuning lowers pYIN fmin below A0 (27.5 Hz)
        _, opens_a = tl.resolve_opens({'tuning': 'AEADG'})
        self.assertLess(tl.min_pitch_hz_for_opens(opens_a), 27.5)

    def test_chunk_bars_rejects_nonpositive_values(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            ev = d / 'events.json'
            ev.write_text(json.dumps({'bpm': 120, 'time_signature': [4, 4], 'events': []}))
            p1 = script('render_ab.py', ev, '--chunk-bars', '0', '--out-dir', d / 'ab', timeout=15)
            self.assertNotEqual(p1.returncode, 0)
            self.assertIn('chunk-bars', p1.stderr.lower())

            grid = d / 'grid.json'
            grid.write_text(json.dumps({'source': str(d / 'dummy.wav'), 'bpm': 120, 'time_signature': [4, 4]}))
            p2 = script('slice_audition.py', '--grid', grid, '--chunk-bars', '0', timeout=15)
            self.assertNotEqual(p2.returncode, 0)
            self.assertIn('chunk-bars', p2.stderr.lower())

    def test_chord_to_slide_preserves_source_string(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            src = d / 'slide.json'
            src.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [
                            {'measure': 1, 'beat': 1, 'duration': 1, 'midi': 35, 'string': 3, 'fret': 2},
                            {'measure': 1, 'beat': 1, 'duration': 1, 'midi': 40, 'string': 2, 'fret': 2},
                            {'measure': 1, 'beat': 2, 'duration': 1, 'midi': 39, 'string': 2, 'fret': 1, 'tech': 'slide_down'},
                        ],
                    }
                )
            )
            p_opt = script('optimize_fingering.py', src, '--in-place')
            self.assertEqual(p_opt.returncode, 0, p_opt.stderr)
            p_build = script('build_bass_score.py', src, '--out', d / 'score')
            self.assertEqual(p_build.returncode, 0, p_build.stderr)

    def test_failed_compile_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            out = d / 'score'
            good = d / 'good.json'
            good.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [{'measure': 1, 'beat': 1, 'duration': 1, 'midi': 28, 'string': 4, 'fret': 0}],
                    }
                )
            )
            self.assertEqual(script('build_bass_score.py', good, '--out', out).returncode, 0)
            orig_xml = out.with_suffix('.musicxml').read_bytes()
            orig_mid = out.with_suffix('.mid').read_bytes()

            bad = d / 'bad.json'
            bad.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [
                            {'measure': 1, 'beat': 1, 'duration': 1, 'midi': 29, 'string': 4, 'fret': 1},
                            {'measure': 1, 'beat': 1, 'duration': 1, 'midi': 67, 'string': 1, 'fret': 24},
                        ],
                    }
                )
            )
            p_bad = script('build_bass_score.py', bad, '--out', out)
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertEqual(out.with_suffix('.musicxml').read_bytes(), orig_xml)
            self.assertEqual(out.with_suffix('.mid').read_bytes(), orig_mid)

    def test_tuning_override_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            src = d / 'lowb.json'
            src.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'events': [{'measure': 1, 'beat': 1, 'duration': 1, 'midi': 23}],
                    }
                )
            )
            p_opt = script('optimize_fingering.py', src, '--tuning', 'BEADG', '--in-place')
            self.assertEqual(p_opt.returncode, 0, p_opt.stderr)
            saved = json.loads(src.read_text())
            self.assertEqual(saved['tuning'], 'BEADG')
            p_build = script('build_bass_score.py', src, '--out', d / 'score')
            self.assertEqual(p_build.returncode, 0, p_build.stderr)

    def test_bass_only_and_unrelated_backing_report_missing_mix(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            bass_a = d / 'A (Bass).wav'
            bass_a.touch()
            out1 = json.loads(script('find_stems.py', bass_a).stdout)
            self.assertEqual(out1['status'], 'reuse')
            self.assertEqual(out1['missing_inputs'], ['original_mix'])
            self.assertTrue(out1['needs_user_audio'])

            # Unrelated B (No Bass).wav must NOT satisfy A's original_mix
            (d / 'B (No Bass).wav').touch()
            out2 = json.loads(script('find_stems.py', bass_a).stdout)
            self.assertEqual(out2['missing_inputs'], ['original_mix'])
            self.assertTrue(out2['needs_user_audio'])
            self.assertIsNone(out2['preferred_backing'])

    def test_explicit_missing_bass_fails(self):
        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            ev = d / 'events.json'
            ev.write_text(json.dumps({'bpm': 120, 'time_signature': [4, 4], 'events': []}))
            p = script('render_ab.py', ev, '--bass', d / 'missing.wav', '--out-dir', d / 'ab')
            self.assertNotEqual(p.returncode, 0)
            self.assertIn('not found', p.stderr.lower())

    def test_bootstrap_check_reports_structured_json(self):
        with tempfile.TemporaryDirectory() as d:
            p = script('bootstrap.py', '--check', '--cache-dir', d)
            out = json.loads(p.stdout)
            self.assertIn(out['status'], ('ready', 'missing_dependencies'))
            self.assertIn('dependencies', out)
            self.assertIn('optional_tools', out)
            self.assertIn('python', out)

    @unittest.skipUnless(HAS_AUDIO_DEPS, 'Requires numpy, librosa, soundfile, pillow in active Python')
    def test_cache_invalidation_incremental_sustain_and_bidirectional_octave(self):
        import numpy as np

        def write_sine(path: pathlib.Path, hz: float, dur: float = 6.0, sr: int = 16000):
            t = np.arange(int(dur * sr), dtype=np.float32) / sr
            y = 0.55 * (np.sin(2 * math.pi * hz * t) + 0.6 * np.sin(4 * math.pi * hz * t))
            pcm = (np.clip(y, -0.99, 0.99) * 32767).astype(np.int16)
            with wave.open(str(path), 'wb') as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            wav_a = d / 'a1.wav'
            wav_e = d / 'e2.wav'
            wav_a2 = d / 'a2.wav'
            write_sine(wav_a, 55.0, dur=6.0)      # A1 = MIDI 33
            write_sine(wav_e, 82.407, dur=6.0)    # E2 = MIDI 40 (exact same length!)
            write_sine(wav_a2, 110.0, dur=6.0)    # A2 = MIDI 45 (+1 oct above A1)

            ev = d / 'events.json'
            ev.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [
                            # 3-bar sustained A1 starting in M1, extending through M3
                            {'measure': 1, 'beat': 1, 'duration': 12, 'midi': 33, 'string': 3, 'fret': 0},
                        ],
                    }
                )
            )
            ab_dir = d / 'ab'
            # 1. Populate cache with A1 audio -> 0 flagged
            p1 = script('render_ab.py', ev, '--bass', wav_a, '--out-dir', ab_dir, '--no-full')
            self.assertEqual(p1.returncode, 0, p1.stderr)
            self.assertEqual(json.loads((ab_dir / 'report.json').read_text())['flagged_measure_count'], 0)

            # 2. Incremental --bars 3 must keep the 3-bar sustain starting in M1 -> 0 flagged
            p_inc = script('render_ab.py', ev, '--bass', wav_a, '--out-dir', ab_dir, '--bars', '3')
            self.assertEqual(p_inc.returncode, 0, p_inc.stderr)
            self.assertEqual(json.loads((ab_dir / 'report_003_003.json').read_text())['flagged_measure_count'], 0)

            # 3. Replace with same-length E2 audio -> cache MUST invalidate and flag pitch mismatch!
            p2 = script('render_ab.py', ev, '--bass', wav_e, '--out-dir', ab_dir, '--no-full')
            self.assertEqual(p2.returncode, 0, p2.stderr)
            self.assertGreater(json.loads((ab_dir / 'report.json').read_text())['flagged_measure_count'], 0)

            # 4. Bidirectional octave check: A2 audio vs A1 score MUST flag suspected octave mismatch!
            p3 = script('render_ab.py', ev, '--bass', wav_a2, '--out-dir', ab_dir, '--no-full')
            self.assertEqual(p3.returncode, 0, p3.stderr)
            rep3 = json.loads((ab_dir / 'report.json').read_text())
            self.assertGreater(rep3['flagged_measure_count'], 0)
            self.assertTrue(any('octave' in iss.lower() for m in rep3['flagged_measures'] for iss in m['issues']))

            # 5. R02: Incremental --bars 3 on 3-bar sustained A1 vs E2 audio MUST catch the +7st pitch error!
            p_inc_bad = script('render_ab.py', ev, '--bass', wav_e, '--out-dir', ab_dir, '--bars', '3')
            self.assertEqual(p_inc_bad.returncode, 0, p_inc_bad.stderr)
            rep_inc_bad = json.loads((ab_dir / 'report_003_003.json').read_text())
            self.assertGreater(rep_inc_bad['flagged_measure_count'], 0)
            self.assertTrue(any('+7.0 st' in iss for m in rep_inc_bad['flagged_measures'] for iss in m['issues']))

            # 6. R03: 1-bar score vs 3-bar (6s) audio MUST flag missing M2/M3 and report coverage_complete=False!
            ev_short = d / 'short.json'
            ev_short.write_text(
                json.dumps(
                    {
                        'bpm': 120,
                        'time_signature': [4, 4],
                        'tuning': 'EADG',
                        'events': [{'measure': 1, 'beat': 1, 'duration': 4, 'midi': 40, 'string': 2, 'fret': 2}],
                    }
                )
            )
            p_short = script('render_ab.py', ev_short, '--bass', wav_e, '--out-dir', d / 'ab_short', '--no-full')
            self.assertEqual(p_short.returncode, 0, p_short.stderr)
            rep_short = json.loads((d / 'ab_short' / 'report.json').read_text())
            self.assertFalse(rep_short['coverage_complete'])
            self.assertGreater(rep_short['unscored_audio_seconds'], 3.0)
            flagged_short = [m['measure'] for m in rep_short['flagged_measures']]
            self.assertIn(2, flagged_short)
            self.assertIn(3, flagged_short)

    @unittest.skipUnless(HAS_AUDIO_DEPS, 'Requires numpy, librosa, soundfile, pillow in active Python')
    def test_continuous_legato_bass_and_beat_groups_survival(self):
        import numpy as np

        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            sr = 22050
            # 12 continuous quarter notes (A1, B1, C2, D2) x 3 bars = 6.0s at 120 BPM with zero silence gaps
            freqs = [55.0, 61.735, 65.406, 73.416] * 3
            midis = [33, 35, 36, 38] * 3
            y = np.zeros(int(6.0 * sr), dtype=np.float32)
            for idx, f0 in enumerate(freqs):
                s0, s1 = int(idx * 0.5 * sr), int((idx + 1) * 0.5 * sr)
                t = np.arange(s1 - s0, dtype=np.float32) / sr
                y[s0:s1] = 0.55 * (np.sin(2 * math.pi * f0 * t) + 0.65 * np.sin(4 * math.pi * f0 * t))
            wav_p = d / 'legato.wav'
            with wave.open(str(wav_p), 'wb') as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
                wf.writeframes((np.clip(y, -0.99, 0.99) * 32767).astype(np.int16).tobytes())

            # R01: Continuous bass must NOT be gated as complete silence
            grid_p = d / 'grid.json'
            p_an = script('analyze_bass.py', wav_p, '--bpm', '120', '--meter', '4/4', '--downbeat', '0', '--out', grid_p)
            self.assertEqual(p_an.returncode, 0, p_an.stderr)
            grid = json.loads(grid_p.read_text())
            self.assertLess(grid['silence_gate_db'], -10.0)
            self.assertGreaterEqual(len(grid['pitch_hints']), 4)

            ev_p = d / 'events.json'
            evs = [
                {'measure': i // 4 + 1, 'beat': (i % 4) + 1, 'duration': 1, 'midi': m, 'string': 3 if m < 38 else 2, 'fret': (m - 33) if m < 38 else 0}
                for i, m in enumerate(midis)
            ]
            ev_p.write_text(json.dumps({'bpm': 120, 'time_signature': [4, 4], 'tuning': 'EADG', 'events': evs}))
            p_ab = script('render_ab.py', ev_p, '--grid', grid_p, '--out-dir', d / 'ab', '--no-full')
            self.assertEqual(p_ab.returncode, 0, p_ab.stderr)
            rep = json.loads((d / 'ab' / 'report.json').read_text())
            self.assertEqual(rep['flagged_measure_count'], 0, f'Continuous bass falsely flagged: {rep["flagged_measures"]}')

            # R07: beat_groups in tempo_map.json must survive into grid.json
            tmap_p = d / 'tmap_78.json'
            tmap_p.write_text(json.dumps({'bpm': 120, 'time_signature': [7, 8], 'beat_groups': [2, 2, 3], 'first_downbeat': 0.0}))
            grid_78 = d / 'grid_78.json'
            p_78 = script('analyze_bass.py', wav_p, '--tempo-map', tmap_p, '--out', grid_78)
            self.assertEqual(p_78.returncode, 0, p_78.stderr)
            self.assertEqual(json.loads(grid_78.read_text())['beat_groups'], [2, 2, 3])

    @unittest.skipUnless(HAS_AUDIO_DEPS, 'Requires numpy, librosa, soundfile, pillow in active Python')
    def test_analyze_structure_standard_and_math_rock(self):
        """Verify analyze_structure.py on both standard 4/4 G-major and math-rock 7/8 [2,2,3] Eb-major audio."""
        import numpy as np

        def synth_pattern(path: pathlib.Path, bpm: float, bar_eighths: int, accents: list[int], chord_midis: list[list[int]], n_bars: int = 8, sr: int = 22050):
            eighth_sec = 30.0 / bpm
            total_eighths = bar_eighths * n_bars
            dur = total_eighths * eighth_sec + 0.2
            y = np.zeros(int(dur * sr), dtype=np.float32)
            for idx in range(total_eighths):
                pos = idx % bar_eighths
                bar_i = idx // bar_eighths
                t0 = idx * eighth_sec
                s0 = int(t0 * sr)
                s1 = min(len(y), s0 + int(0.92 * eighth_sec * sr))
                n = s1 - s0
                if n < 32:
                    continue
                t = np.arange(n, dtype=np.float32) / sr
                amp = 0.85 if pos == 0 else (0.58 if pos in accents else 0.20)
                env = np.minimum(1.0, t / 0.004) * np.exp(-t * (6.0 if pos in accents or pos == 0 else 14.0))
                # Click transient + harmonic triad/bass for strong onset & chroma cue
                notes = chord_midis[bar_i % len(chord_midis)]
                sig = np.zeros(n, dtype=np.float32)
                for m in notes:
                    f = 440.0 * (2.0 ** ((m - 69.0) / 12.0))
                    sig += (0.5 * np.sin(2 * math.pi * f * t) + 0.3 * np.sin(4 * math.pi * f * t))
                sig /= max(1, len(notes))
                y[s0:s1] += amp * sig * env
            pcm = (np.clip(y / (np.max(np.abs(y)) + 1e-9) * 0.85, -0.99, 0.99) * 32767).astype(np.int16)
            with wave.open(str(path), 'wb') as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            # 1. Standard pop/rock: 4/4 (8 eighths, accents 0,2,4,6) @ 120 BPM in G major (fifths = +1)
            wav_std = d / 'std_44_gmaj.wav'
            synth_pattern(
                wav_std, bpm=120.0, bar_eighths=8, accents=[0, 2, 4, 6],
                chord_midis=[[43, 55, 59, 62], [48, 60, 64, 67], [50, 62, 66, 69], [43, 55, 59, 62]],
                n_bars=8,
            )
            out_std = d / 'std.json'
            p_std = script('analyze_structure.py', wav_std, '--mode', 'auto', '--out', out_std)
            self.assertEqual(p_std.returncode, 0, p_std.stderr)
            r_std = json.loads(out_std.read_text(encoding='utf-8'))
            self.assertEqual(r_std['summary']['time_signature'], [4, 4])
            self.assertAlmostEqual(r_std['summary']['bpm'], 120.0, delta=6.0)
            self.assertEqual(r_std['summary']['key_fifths'], 1)  # G major / E minor

            # 2. Math rock: 7/8 [2, 2, 3] (accents at 0, 2, 4) @ 140 BPM in Eb major (fifths = -3)
            wav_math = d / 'math_78_ebmaj.wav'
            synth_pattern(
                wav_math, bpm=140.0, bar_eighths=7, accents=[0, 2, 4],
                chord_midis=[[39, 51, 55, 58], [44, 56, 60, 63], [46, 58, 62, 65], [39, 51, 55, 58]],
                n_bars=12,
            )
            out_math = d / 'math.json'
            tmap_math = d / 'tempo_map.json'
            p_math = script(
                'analyze_structure.py', wav_math, '--mode', 'math_rock', '--bpm', '140',
                '--out', out_math, '--emit-tempo-map', tmap_math,
            )
            self.assertEqual(p_math.returncode, 0, p_math.stderr)
            r_math = json.loads(out_math.read_text(encoding='utf-8'))
            self.assertEqual(r_math['summary']['time_signature'], [7, 8])
            self.assertEqual(r_math['summary']['beat_groups'], [2, 2, 3])
            self.assertEqual(r_math['summary']['key_fifths'], -3)  # Eb major / C minor
            self.assertTrue(r_math['summary']['has_odd_meter'])
            self.assertTrue(tmap_math.is_file())
            # Emitted tempo_map.json must feed directly into analyze_bass.py
            p_grid = script('analyze_bass.py', wav_math, '--tempo-map', tmap_math, '--out', d / 'grid.json')
            self.assertEqual(p_grid.returncode, 0, p_grid.stderr)
            self.assertEqual(json.loads((d / 'grid.json').read_text(encoding='utf-8'))['beat_groups'], [2, 2, 3])

    @unittest.skipUnless(HAS_AUDIO_DEPS, 'Requires numpy, librosa, soundfile, pillow in active Python')
    def test_slap_pop_and_hammer_pull_dsp_hints(self):
        """Verify analyze_bass.py detects slap, pop, hammer-on, and pull-off candidates."""
        import numpy as np

        sr = 22050
        rng = np.random.default_rng(7)

        def add_fingered(y, t0, t1, midi_val):
            s0, s1 = int(t0 * sr), int(t1 * sr)
            t = np.arange(s1 - s0, dtype=np.float32) / sr
            f = 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))
            env = np.minimum(1.0, t / 0.010) * np.exp(-t * 1.4)
            y[s0:s1] += 0.55 * (np.sin(2 * math.pi * f * t) + 0.5 * np.sin(4 * math.pi * f * t)) * env

        def add_slap_or_pop(y, t0, t1, midi_val, clank_hz=3400.0):
            s0, s1 = int(t0 * sr), int(t1 * sr)
            t = np.arange(s1 - s0, dtype=np.float32) / sr
            f = 440.0 * (2.0 ** ((midi_val - 69.0) / 12.0))
            env = np.minimum(1.0, t / 0.002) * np.exp(-t * 2.2)
            body = 0.50 * (np.sin(2 * math.pi * f * t) + 0.6 * np.sin(4 * math.pi * f * t)) * env
            # Metallic fret-clank burst in 2-6 kHz during initial 30ms
            clank_env = np.exp(-t * 95.0)
            clank = 0.52 * (
                np.sin(2 * math.pi * clank_hz * t)
                + 0.6 * np.sin(2 * math.pi * (clank_hz * 1.45) * t)
                + 0.35 * rng.standard_normal(len(t)).astype(np.float32)
            ) * clank_env
            y[s0:s1] += body + clank

        with tempfile.TemporaryDirectory() as d:
            d = pathlib.Path(d)
            y = np.zeros(int(5.5 * sr), dtype=np.float32)
            # Warm fingerstyle baseline notes (E1, A1)
            add_fingered(y, 0.20, 0.65, 28)
            add_fingered(y, 0.70, 1.15, 33)
            # Slap on low E1 (MIDI 28)
            add_slap_or_pop(y, 1.20, 1.65, 28, clank_hz=2400.0)
            # Pop on high E2 (MIDI 40 -> octave pop on MIDI 47 B2)
            add_slap_or_pop(y, 1.70, 2.15, 47, clank_hz=4200.0)
            # Legato hammer-on + pull-off phrase: A1 (33) -> B1 (35, hammer) -> A1 (33, pull) with continuous phase
            s0, s1 = int(2.40 * sr), int(4.20 * sr)
            n = s1 - s0
            t = np.arange(n, dtype=np.float32) / sr
            freq = np.where(t < 0.60, 55.0, np.where(t < 1.20, 61.735, 55.0)).astype(np.float64)
            phase = np.cumsum(2.0 * math.pi * freq / sr)
            env = np.minimum(1.0, t / 0.010) * np.exp(-t * 0.45)
            y[s0:s1] += (0.55 * (np.sin(phase) + 0.55 * np.sin(2.0 * phase)) * env).astype(np.float32)

            wav_p = d / 'techs.wav'
            with wave.open(str(wav_p), 'wb') as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
                wf.writeframes((np.clip(y / (np.max(np.abs(y)) + 1e-9) * 0.85, -0.99, 0.99) * 32767).astype(np.int16).tobytes())

            grid_p = d / 'grid.json'
            p = script('analyze_bass.py', wav_p, '--bpm', '120', '--meter', '4/4', '--downbeat', '0.20', '--out', grid_p)
            self.assertEqual(p.returncode, 0, p.stderr)
            grid = json.loads(grid_p.read_text(encoding='utf-8'))
            hints = grid['pitch_hints']
            detected_techs = {h.get('tech_hint') for h in hints if h.get('tech_hint')}
            self.assertIn('slap', detected_techs, f'Expected slap hint in {hints}')
            self.assertIn('pop', detected_techs, f'Expected pop hint in {hints}')
            self.assertIn('hammer', detected_techs, f'Expected hammer hint in {hints}')
            self.assertIn('pull', detected_techs, f'Expected pull hint in {hints}')
            # First warm fingered note should NOT be falsely tagged as slap/pop
            self.assertIsNone(hints[0].get('tech_hint'))


if __name__ == '__main__':
    unittest.main()
