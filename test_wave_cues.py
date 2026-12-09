from io import BytesIO
import struct
import unittest
import wave

from sample import FRAMES, recording
from wave_cues import Region, WaveCues, WaveError


class CueTests(unittest.TestCase):
    def test_exact_stereo_region_and_metadata_after_audio(self):
        raw = recording()
        view = WaveCues(BytesIO(raw))
        with wave.open(BytesIO(raw), 'rb') as source:
            self.assertEqual(source.readframes(4), FRAMES)
        self.assertEqual(view.regions, (Region(7, 1, 2, 'calibration'),))
        self.assertEqual(view.read(7), struct.pack('<4h', 18, -18, 27, -27))
        self.assertEqual(view.sample_rate, 8000)

    def test_unknown_and_out_of_range_cues(self):
        with self.assertRaisesRegex(WaveError, 'unknown cue'):
            WaveCues(BytesIO(recording())).read(99)
        with self.assertRaisesRegex(WaveError, 'outside audio'):
            WaveCues(BytesIO(recording(region_count=4)))
        with self.assertRaisesRegex(WaveError, 'unknown cue'):
            WaveCues(BytesIO(recording(cue_id=9)))

    def test_truncation_and_bad_chunk_length(self):
        raw = recording()
        with self.assertRaisesRegex(WaveError, 'envelope'):
            WaveCues(BytesIO(raw[:-1]))
        bad = bytearray(raw)
        offset = bad.index(b'labl')
        struct.pack_into('<I', bad, offset + 4, 0xffff)
        with self.assertRaisesRegex(WaveError, 'beyond its container'):
            WaveCues(BytesIO(bad))

    def test_marker_without_frames(self):
        view = WaveCues(BytesIO(recording(region_count=0)))
        self.assertEqual(view.read(7), b'')
