"""Tests for WaveCues.export_verified and its safety/budget guarantees."""
import hashlib
import os
import struct
import tempfile
import tracemalloc
import unittest
import wave
from io import BytesIO
from pathlib import Path

from sample import FRAMES, recording
from wave_cues import MAX_REQUESTS, Region, WaveCues, WaveError, riff_chunk


def write_wave(path, pcm, *, channels=2, bits=16, rate=8000, annotations=()):
    """Write a PCM WAVE with cue/labl/ltxt annotations after the data chunk.

    annotations: iterable of (cue_id, first_frame, length_frames_or_None, label)
    """
    stride = channels * (bits // 8)
    fmt = struct.pack('<HHIIHH', 1, channels, rate, rate * stride, stride, bits)
    cue_records = b''.join(
        struct.pack('<II4sIII', cid, first, b'data', 0, 0, first)
        for cid, first, _length, _label in annotations)
    chunks = [riff_chunk(b'fmt ', fmt), riff_chunk(b'data', pcm)]
    if annotations:
        list_payload = bytearray(b'adtl')
        for cid, _first, length, label in annotations:
            if label is not None:
                list_payload.extend(riff_chunk(
                    b'labl', struct.pack('<I', cid) + label.encode('utf-8') + b'\0'))
            if length is not None:
                list_payload.extend(riff_chunk(
                    b'ltxt', struct.pack('<II4sHHHH', cid, length, b'rgn ', 0, 0, 0, 0)))
        chunks.append(riff_chunk(b'LIST', bytes(list_payload)))
        chunks.append(riff_chunk(b'cue ', struct.pack('<I', len(annotations)) + cue_records))
    body = b''.join(chunks)
    header = struct.pack('<4sI4s', b'RIFF', 4 + len(body), b'WAVE')
    Path(path).write_bytes(header + body)


def digest_for(pcm, stride, total_frames):
    digests = []
    for k in range((total_frames + 4095) // 4096):
        f0 = k * 4096
        f1 = min(f0 + 4096, total_frames)
        digests.append(hashlib.sha256(pcm[f0 * stride:f1 * stride]).digest())
    return digests


class CountingStream:
    """read/seek/tell-only stream that meters returned PCM bytes."""

    def __init__(self, data_or_path, cap=None):
        if isinstance(data_or_path, (bytes, bytearray)):
            self._file = BytesIO(bytes(data_or_path))
            self._path = None
        else:
            self._file = open(data_or_path, 'rb')
            self._path = data_or_path
        self.cap = cap
        self.read_bytes = 0

    def read(self, size=-1):
        if self.cap is not None and size is not None and size > 0:
            size = min(size, self.cap)
        data = self._file.read(size)
        self.read_bytes += len(data)
        return data

    def seek(self, offset, whence=0):
        return self._file.seek(offset, whence)

    def tell(self):
        return self._file.tell()

    def close(self):
        self._file.close()


class ExportBasicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sample_fixture_export_roundtrip(self):
        src = self.dir / 'rec.wav'
        src.write_bytes(recording())
        dst = self.dir / 'out.wav'
        old = self.dir / 'old.wav'
        old.write_bytes(b'old-bytes')

        stream = CountingStream(src)
        view = WaveCues(stream)
        stream.read_bytes = 0
        status = view.export_verified([7], [hashlib.sha256(FRAMES).digest()], dst)
        self.assertEqual(status, ('ok',))
        # One segment covering the whole 4-frame PCM -> exactly FRAMES bytes read.
        self.assertEqual(stream.read_bytes, len(FRAMES))
        stream.close()

        with wave.open(str(dst), 'rb') as wf:
            self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()),
                             (2, 2, 8000))
            self.assertEqual(wf.readframes(wf.getnframes()),
                             struct.pack('<4h', 18, -18, 27, -27))
        with dst.open('rb') as fh:
            out = WaveCues(fh)
        self.assertEqual(out.regions, (Region(1, 0, 2, 'calibration'),))
        with dst.open('rb') as fh:
            self.assertEqual(WaveCues(fh).read(1), struct.pack('<4h', 18, -18, 27, -27))
        self.assertTrue(old.exists())  # unrelated sentinel still there
        self.assertEqual(set(p.name for p in self.dir.iterdir()),
                         {'out.wav', 'old.wav', 'rec.wav'})

    def test_duplicate_requests_get_independent_copies_and_ids(self):
        src = self.dir / 'rec.wav'
        src.write_bytes(recording())
        dst = self.dir / 'dup.wav'
        fh = src.open('rb')
        self.addCleanup(fh.close)
        view = WaveCues(fh)
        status = view.export_verified([7, 7], [hashlib.sha256(FRAMES).digest()], dst)
        self.assertEqual(status, ('ok', 'ok'))
        with dst.open('rb') as fh:
            out = WaveCues(fh)
        self.assertEqual(out.regions, (
            Region(1, 0, 2, 'calibration'),
            Region(2, 2, 2, 'calibration'),
        ))
        with wave.open(str(dst), 'rb') as wf:
            self.assertEqual(wf.getnframes(), 4)
            self.assertEqual(wf.readframes(4),
                             struct.pack('<4h', 18, -18, 27, -27) * 2)

    def test_thirty_two_requests_boundary_and_thirty_three_rejected(self):
        src = self.dir / 'rec.wav'
        src.write_bytes(recording())
        dst = self.dir / 'many.wav'
        fh = src.open('rb')
        self.addCleanup(fh.close)
        view = WaveCues(fh)
        digests = [hashlib.sha256(FRAMES).digest()]
        status = view.export_verified([7] * MAX_REQUESTS, digests, dst)
        self.assertEqual(status, ('ok',) * MAX_REQUESTS)
        with dst.open('rb') as fh:
            out = WaveCues(fh)
        self.assertEqual(len(out.regions), MAX_REQUESTS)
        self.assertEqual([r.cue for r in out.regions], list(range(1, MAX_REQUESTS + 1)))
        self.assertEqual(out.regions[-1].first_frame, (MAX_REQUESTS - 1) * 2)

        with self.assertRaises(WaveError):
            view.export_verified([7] * (MAX_REQUESTS + 1), digests, dst)
        with self.assertRaises(WaveError):
            view.export_verified([], digests, dst)

    def test_marker_cue_is_not_a_requestable_interval(self):
        src = self.dir / 'marker.wav'
        src.write_bytes(recording(region_count=0))
        dst = self.dir / 'm-out.wav'
        fh = src.open('rb')
        self.addCleanup(fh.close)
        view = WaveCues(fh)
        with self.assertRaisesRegex(WaveError, 'actual region length'):
            view.export_verified([7], [hashlib.sha256(FRAMES).digest()], dst)
        self.assertFalse(dst.exists())

    def test_invalid_cues_and_digests(self):
        src = self.dir / 'rec.wav'
        src.write_bytes(recording())
        dst = self.dir / 'bad.wav'
        fh = src.open('rb')
        self.addCleanup(fh.close)
        view = WaveCues(fh)
        good = [hashlib.sha256(FRAMES).digest()]
        for bad_cues in ([99], [7, 99], '7', [1.5], [True], [None]):
            with self.assertRaises(WaveError):
                view.export_verified(bad_cues, good, dst)
        with self.assertRaises(WaveError):
            view.export_verified([7], [], dst)
        with self.assertRaises(WaveError):
            view.export_verified([7], [b'x' * 31], dst)
        with self.assertRaises(WaveError):
            view.export_verified([7], ['not-bytes'], dst)
        self.assertFalse(dst.exists())

    def test_missing_parent_and_source_destination_alias(self):
        src = self.dir / 'rec.wav'
        src.write_bytes(recording())
        fh = src.open('rb')
        self.addCleanup(fh.close)
        view = WaveCues(fh)
        digest = [hashlib.sha256(FRAMES).digest()]
        with self.assertRaisesRegex(WaveError, 'parent'):
            view.export_verified([7], digest, self.dir / 'no-such-dir' / 'o.wav')
        with self.assertRaisesRegex(WaveError, 'differ from the source'):
            view.export_verified([7], digest, src)

    def test_all_damaged_keeps_existing_target(self):
        # 20000-frame 3ch24 archive with poison in segment 1.
        pcm = bytes((i * 37) & 0xFF for i in range(20000 * 9))
        digests = digest_for(pcm, 9, 20000)
        poisoned = bytearray(pcm)
        poisoned[4100 * 9] ^= 0xFF
        src = self.dir / 'big.wav'
        write_wave(src, bytes(poisoned), channels=3, bits=24, rate=48000,
                   annotations=[(100, 4050, 100, 'bad')])
        dst = self.dir / 'keep.wav'
        sentinel = b'PREVIOUS-COMPLETE-WAVE' * 4
        dst.write_bytes(sentinel)
        fh = src.open('rb')
        self.addCleanup(fh.close)
        view = WaveCues(fh)
        status = view.export_verified([100], digests, dst)
        self.assertEqual(status, ('damaged',))
        self.assertEqual(dst.read_bytes(), sentinel)
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()),
                         ['big.wav', 'keep.wav'])
        # read(cue) contract unaffected.
        self.assertEqual(view.read(100), bytes(poisoned[4050 * 9:4150 * 9]))

    def test_short_reads_are_handled_and_budget_exact(self):
        pcm = bytes((i * 13) & 0xFF for i in range(12000 * 9))
        digests = digest_for(pcm, 9, 12000)
        src = self.dir / 'short.wav'
        write_wave(src, pcm, channels=3, bits=24, rate=48000,
                   annotations=[(1, 100, 200, 'r')])
        dst = self.dir / 'short-out.wav'
        stream = CountingStream(src, cap=37)
        view = WaveCues(stream)
        stream.read_bytes = 0
        status = view.export_verified([1], digests, dst)
        self.assertEqual(status, ('ok',))
        # Request [100,300) covers only segment 0 (frames 0..4096); budget = 4096*9.
        self.assertEqual(stream.read_bytes, 4096 * 9)
        stream.close()
        with wave.open(str(dst), 'rb') as wf:
            self.assertEqual(wf.readframes(200), pcm[100 * 9:300 * 9])

    def test_unexpected_eof_raises_and_target_untouched(self):
        raw = recording()
        dst = self.dir / 'eof.wav'
        sentinel = b'keep-me'
        dst.write_bytes(sentinel)

        class EofStream(CountingStream):
            def __init__(self, data):
                super().__init__(data)
                self.armed = False

            def read(self, size=-1):
                if self.armed:
                    return b''
                return super().read(size)

        stream = EofStream(raw)
        view = WaveCues(stream)
        stream.armed = True
        with self.assertRaises(WaveError):
            view.export_verified([7], [hashlib.sha256(FRAMES).digest()], dst)
        self.assertEqual(dst.read_bytes(), sentinel)
        # Staging directory must be cleaned up.
        self.assertEqual([p.name for p in self.dir.iterdir() if p.is_dir()], [])

    def test_odd_pcm_size_gets_padding_and_both_readers_work(self):
        # 5 frames * 3 channels * 3 bytes = 45 bytes (odd); request 3 frames = 27.
        pcm = bytes(range(45))
        digests = digest_for(pcm, 9, 5)
        src = self.dir / 'odd.wav'
        write_wave(src, pcm, channels=3, bits=24, rate=44100,
                   annotations=[(5, 0, 3, 'odd-cut')])
        dst = self.dir / 'odd-out.wav'
        fh = src.open('rb')
        self.addCleanup(fh.close)
        status = WaveCues(fh).export_verified([5], digests, dst)
        self.assertEqual(status, ('ok',))
        with wave.open(str(dst), 'rb') as wf:
            self.assertEqual((wf.getnchannels(), wf.getsampwidth(), wf.getframerate()),
                             (3, 3, 44100))
            self.assertEqual(wf.readframes(3), pcm[:27])
        with dst.open('rb') as fh:
            out = WaveCues(fh)
        self.assertEqual(out.regions, (Region(1, 0, 3, 'odd-cut'),))

    def test_heap_peak_under_limit_on_multi_segment_export(self):
        # 20000 frames * 3 ch * 3 bytes = 180 KB, five 4096-frame segments.
        total = 20000
        stride = 9
        pcm = bytes((i * 7919 + (i // stride) * 104729) & 0xFF
                    for i in range(total * stride))
        digests = digest_for(pcm, stride, total)
        annotations = [
            (100, 4050, 100, 'bad-span'),
            (200, 4060, 36, 'overlap'),
            (300, 18000, 500, 'far'),
        ]
        src = self.dir / 'heap.wav'
        write_wave(src, pcm, channels=3, bits=24, rate=48000, annotations=annotations)
        dst = self.dir / 'heap-out.wav'
        fh = src.open('rb')
        self.addCleanup(fh.close)
        view = WaveCues(fh)
        tracemalloc.start(25)
        peak_before = tracemalloc.get_traced_memory()[1]
        try:
            status = view.export_verified([200, 300, 300], digests, dst)
            _current, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(status, ('ok', 'ok', 'ok'))
        self.assertLess(peak - peak_before, 12 * 1024 * 1024)
        with wave.open(str(dst), 'rb') as wf:
            self.assertEqual(wf.getnframes(), 36 + 500 + 500)


if __name__ == '__main__':
    unittest.main(verbosity=2)
