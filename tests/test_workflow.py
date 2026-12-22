import json, math, pathlib, struct, subprocess, sys, tempfile, unittest, wave
import xml.etree.ElementTree as ET

ROOT = pathlib.Path(__file__).resolve().parents[1]


def script(name, *args):
    return subprocess.run(
        [sys.executable, str(ROOT / 'scripts' / name), *map(str, args)],
        capture_output=True,
        text=True,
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


if __name__ == '__main__':
    unittest.main()
