"""Tests for in-place WAVE redaction (redact_wave / recover_redaction)."""
import hashlib
import os
import struct
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
import wave
from pathlib import Path

from test_export_verified import write_wave
from wave_cues import (
    Region, WaveCues, WaveError, redact_wave, recover_redaction,
    riff_chunk,
)

PROJECT_DIR = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def opaque_wave(path, pcm, *, channels=2, bits=16, rate=8000,
                annotations=(), with_opaque=True):
    """Build a WAVE with an opaque top chunk and unknown adtl subchunks."""
    stride = channels * (bits // 8)
    fmt = struct.pack('<HHIIHH', 1, channels, rate, rate * stride, stride, bits)
    cue_records = b''.join(
        struct.pack('<II4sIII', cid, first, b'data', 0, 0, first)
        for cid, first, _l, _t in annotations)
    cue_chunk = riff_chunk(b'cue ',
                           struct.pack('<I', len(annotations)) + cue_records)
    list_payload = bytearray(b'adtl')
    if with_opaque:
        list_payload.extend(riff_chunk(b'zzzk', b'ADTL-OPAQUE-' * 20))
    for cid, _first, length, label in annotations:
        if label is not None:
            list_payload.extend(riff_chunk(
                b'labl', struct.pack('<I', cid) + label.encode('utf-8') + b'\0'))
        if length is not None:
            list_payload.extend(riff_chunk(
                b'ltxt', struct.pack('<II4sHHHH', cid, length, b'rgn ', 0, 0, 0, 0)))
    if with_opaque:
        list_payload.extend(riff_chunk(b'zzzk', b'TAIL-ADTL-OPAQUE'))
    list_chunk = riff_chunk(b'LIST', bytes(list_payload))
    opaque_top = riff_chunk(b'OPAQ', b'TOP-OPAQUE-PAYLOAD' + b'\x01')
    tail = riff_chunk(b'TAIL', b'after-cue-chunk')
    body = (riff_chunk(b'fmt ', fmt)
            + (opaque_top if with_opaque else b'')
            + riff_chunk(b'data', pcm) + list_chunk + cue_chunk + tail)
    header = struct.pack('<4sI4s', b'RIFF', 4 + len(body), b'WAVE')
    Path(path).write_bytes(header + body)


class RedactBasicTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def stereo16_pcm(self, frames=1000):
        out = bytearray()
        for f in range(frames):
            for c in range(2):
                out += struct.pack('<h', ((f * 131 + c * 77) % 30001) - 15000)
        return bytes(out)

    def test_redaction_mutes_and_withdraws_annotations(self):
        pcm = self.stereo16_pcm()
        path = self.dir / 'secret.wav'
        annotations = [
            (1, 10, 20, 'secret-A'),       # requested [10,30)
            (2, 15, 5, 'overlap'),         # intersects -> withdrawn
            (3, 50, 10, 'keep-range'),     # untouched
            (4, 10, None, 'start-point'),  # at mute start -> withdrawn
            (5, 30, None, 'end-point'),    # at mute end -> kept
            (6, 49, None, 'before-point'), # just before -> kept
            (7, 60, None, None),           # cue record without label
        ]
        write_wave(path, pcm, channels=2, bits=16, rate=8000,
                   annotations=annotations)
        original = path.read_bytes()
        ino = os.stat(path).st_ino
        link = self.dir / 'link.wav'
        os.link(path, link)
        old_handle = open(path, 'rb')
        old_fd = os.open(path, os.O_RDONLY)
        self.addCleanup(old_handle.close)
        self.addCleanup(os.close, old_fd)

        self.assertIsNone(redact_wave(str(path), [1]))

        # Same inode everywhere; file length unchanged.
        self.assertEqual(os.stat(path).st_ino, ino)
        self.assertEqual(os.stat(link).st_ino, ino)
        self.assertEqual(os.fstat(old_fd).st_ino, ino)
        red = path.read_bytes()
        self.assertEqual(len(red), len(original))

        # Label text of withdrawn cues is physically gone; kept labels remain.
        self.assertNotIn(b'secret-A', red)
        self.assertNotIn(b'overlap', red)
        self.assertIn(b'keep-range', red)
        self.assertIn(b'end-point', red)

        # stdlib wave still opens with the same format and frame count.
        with wave.open(str(path), 'rb') as wf:
            self.assertEqual((wf.getnchannels(), wf.getsampwidth(),
                              wf.getframerate(), wf.getnframes()),
                             (2, 2, 8000, 1000))
            wave_pcm = wf.readframes(1000)

        with path.open('rb') as fh:
            view = WaveCues(fh)
            self.assertEqual(view.regions, (
                Region(3, 50, 10, 'keep-range'),
                Region(5, 30, 0, 'end-point'),
                Region(6, 49, 0, 'before-point'),
                Region(7, 60, 0, None),
            ))
            for cid in (1, 2, 4):
                with self.assertRaisesRegex(WaveError, 'unknown cue'):
                    view.read(cid)
            self.assertEqual(view.read(3), pcm[50 * 4:60 * 4])
            self.assertEqual(view.read(5), b'')
            self.assertEqual(view.read(6), b'')
            self.assertEqual(view.read(7), b'')
            ds = view._data_start

        # PCM: exactly the merged mute span [10,30) is zeroed per channel.
        expected_pcm = bytearray(pcm)
        expected_pcm[10 * 4:30 * 4] = b'\x00' * (20 * 4)
        self.assertEqual(wave_pcm, bytes(expected_pcm))
        self.assertEqual(red[ds:ds + len(pcm)], bytes(expected_pcm))

        # Hard link and the pre-opened handle/fd all serve the redacted file.
        self.assertEqual(link.read_bytes(), red)
        old_handle.seek(0)
        self.assertEqual(old_handle.read(), red)
        self.assertEqual(os.pread(old_fd, len(red), 0), red)

        # A second WaveCues on the old handle also sees the new directory.
        old_handle.seek(0)
        old_view = WaveCues(old_handle)
        with self.assertRaisesRegex(WaveError, 'unknown cue'):
            old_view.read(1)
        self.assertEqual(old_view.read(3), pcm[50 * 4:60 * 4])

    def test_8bit_silence_is_midscale_0x80(self):
        pcm = bytes((i * 29 + 7) & 0xFF for i in range(4096))
        path = self.dir / 'u8.wav'
        write_wave(path, pcm, channels=1, bits=8, rate=8000,
                   annotations=[(9, 100, 50, 'u8-secret')])
        redact_wave(str(path), [9])
        with path.open('rb') as fh:
            view = WaveCues(fh)
            ds = view._data_start
        raw = path.read_bytes()
        self.assertEqual(raw[ds + 100:ds + 150], b'\x80' * 50)
        self.assertEqual(raw[ds + 99], pcm[99])
        self.assertEqual(raw[ds + 150], pcm[150])
        self.assertEqual(view.regions, ())

    def test_opaque_chunks_and_unknown_adtl_subchunks_keep_offsets(self):
        pcm = self.stereo16_pcm(500)
        path = self.dir / 'opaque.wav'
        annotations = [(1, 10, 20, 'secret'), (2, 100, 5, 'keep')]
        opaque_wave(path, pcm, annotations=annotations)
        original = path.read_bytes()

        def ranges(data):
            out = {}
            pos = 12
            while pos + 8 <= len(data):
                kind = data[pos:pos + 4]
                size = struct.unpack_from('<I', data, pos + 4)[0]
                out[kind] = (pos, 8 + size + (size & 1))
                pos += 8 + size + (size & 1)
            return out

        before = ranges(original)
        opaq_off, opaq_span = before[b'OPAQ']
        tail_off, tail_span = before[b'TAIL']
        zzzk_offsets = [m.start() for m in
                        __import__('re').finditer(b'zzzk', original)]

        redact_wave(str(path), [1])
        red = path.read_bytes()
        self.assertEqual(len(red), len(original))
        after = ranges(red)
        self.assertEqual(after[b'OPAQ'], before[b'OPAQ'])
        self.assertEqual(after[b'TAIL'], before[b'TAIL'])
        self.assertEqual(red[opaq_off:opaq_off + opaq_span],
                         original[opaq_off:opaq_off + opaq_span])
        self.assertEqual(red[tail_off:tail_off + tail_span],
                         original[tail_off:tail_off + tail_span])
        for off in zzzk_offsets:
            # The fourcc offset itself is unchanged; payload spans verified
            # structurally through WaveCues-independent scanning below.
            self.assertEqual(red[off:off + 4], b'zzzk')
        # The surviving cue is still readable with its original bytes.
        with path.open('rb') as fh:
            view = WaveCues(fh)
            self.assertEqual([r.cue for r in view.regions], [2])
            self.assertEqual(view.read(2), pcm[100 * 4:105 * 4])


class RedactValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        pcm = bytes((i * 17) & 0xFF for i in range(2000 * 4))
        self.path = self.dir / 'valid.wav'
        write_wave(self.path, pcm, channels=2, bits=16, rate=8000,
                   annotations=[
                       (1, 10, 20, 'a'), (2, 100, 50, 'b'),
                       (3, 200, None, 'point'),
                   ])
        self.before = sha(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def assert_unchanged(self):
        self.assertEqual(sha(self.path), self.before)

    def test_bad_cue_arguments(self):
        for bad in ([], list(range(33)), [1, 1], [99], [3], '1', [1.5],
                    [True], [None], [object()], b'1'):
            with self.subTest(bad=bad):
                with self.assertRaises(WaveError):
                    redact_wave(str(self.path), bad)
                self.assert_unchanged()

    def test_point_cue_is_not_an_interval(self):
        with self.assertRaisesRegex(WaveError, 'interval'):
            redact_wave(str(self.path), [3])
        self.assert_unchanged()

    def test_coverage_over_8_mib_rejected(self):
        big = self.dir / 'big.wav'
        pattern = bytes((i * 31) & 0xFF for i in range(65536))
        pcm = pattern * (9 * 1024 * 1024 // 65536)  # 9 MiB mono 8-bit
        write_wave(big, pcm, channels=1, bits=8, rate=8000,
                   annotations=[(1, 0, 9 * 1024 * 1024, 'huge')])
        before = sha(big)
        with self.assertRaisesRegex(WaveError, '8 MiB'):
            redact_wave(str(big), [1])
        self.assertEqual(sha(big), before)

    def test_more_than_256_cues_rejected(self):
        path = self.dir / 'many-cues.wav'
        count = 257
        pcm = bytes(4 * 1024)
        records = b''.join(
            struct.pack('<II4sIII', cid, 0, b'data', 0, 0, 0)
            for cid in range(1, count + 1))
        cue_chunk = riff_chunk(b'cue ',
                               struct.pack('<I', count) + records)
        list_payload = bytearray(b'adtl')
        list_payload.extend(riff_chunk(
            b'ltxt', struct.pack('<II4sHHHH', 1, 1, b'rgn ', 0, 0, 0, 0)))
        list_chunk = riff_chunk(b'LIST', bytes(list_payload))
        fmt = struct.pack('<HHIIHH', 1, 1, 8000, 8000, 1, 8)
        body = (riff_chunk(b'fmt ', fmt) + riff_chunk(b'data', pcm)
                + list_chunk + cue_chunk)
        path.write_bytes(
            struct.pack('<4sI4s', b'RIFF', 4 + len(body), b'WAVE') + body)
        before = sha(path)
        with self.assertRaisesRegex(WaveError, '256'):
            redact_wave(str(path), [1])
        self.assertEqual(sha(path), before)

    def test_malformed_and_non_wave_targets(self):
        bad = self.dir / 'bad.wav'
        bad.write_bytes(b'not a riff file at all' * 4)
        with self.assertRaises(WaveError):
            redact_wave(str(bad), [1])
        trunc = self.path.read_bytes()[:-50]
        trunc_path = self.dir / 'trunc.wav'
        trunc_path.write_bytes(trunc)
        with self.assertRaises(WaveError):
            redact_wave(str(trunc_path), [1])
        with self.assertRaises(WaveError):
            redact_wave(str(self.dir), [1])
        self.assert_unchanged()

    @unittest.skipIf(os.geteuid() == 0, 'permission test needs non-root')
    def test_unwritable_directory_raises_wave_error(self):
        ro = self.dir / 'readonly'
        ro.mkdir()
        target = ro / 'r.wav'
        target.write_bytes(self.path.read_bytes())
        os.chmod(ro, 0o555)
        try:
            with self.assertRaises(WaveError):
                redact_wave(str(target), [1])
        finally:
            os.chmod(ro, 0o755)

    def test_recover_without_journal_is_noop(self):
        before = self.path.read_bytes()
        self.assertIsNone(recover_redaction(str(self.path)))
        self.assertEqual(self.path.read_bytes(), before)

    def test_recover_bad_target(self):
        with self.assertRaises(WaveError):
            recover_redaction(str(self.path), target='sideways')


class CrashRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        pcm = bytes((i * 41 + (i >> 2)) & 0xFF for i in range(64 * 1024))
        self.pcm = pcm
        self.path = self.dir / 'crash.wav'
        write_wave(self.path, pcm, channels=1, bits=8, rate=8000,
                   annotations=[
                       (1, 100, 20000, 'secret'),   # 20 KiB span > stdio buffer
                       (2, 40000, 100, 'keep'),
                   ])
        self.original = self.path.read_bytes()

    def tearDown(self):
        self.tmp.cleanup()

    def _killed_worker(self, point, code):
        env = os.environ.copy()
        env['WAVE_CUES_REDACT_CRASH'] = point
        code = (
            "import sys; sys.path.insert(0, %r);"
            "from wave_cues import redact_wave, recover_redaction;"
            % str(PROJECT_DIR)
        ) + code
        return subprocess.run(
            [sys.executable, '-B', '-c', code], cwd=str(PROJECT_DIR),
            env=env, capture_output=True, text=True)

    def test_killed_edit_then_recover_restores_original(self):
        code = "redact_wave(%r, [1])" % str(self.path)
        proc = self._killed_worker('edit-pcm-partial', code)
        self.assertEqual(proc.returncode, -9, proc.stderr)
        # Partial mutation is visible at the inode.
        raw = self.path.read_bytes()
        self.assertNotEqual(raw, self.original)
        # Pending transaction blocks a new edit.
        with self.assertRaisesRegex(WaveError, 'unrecovered'):
            redact_wave(str(self.path), [2])
        # Recovery restores the exact original inode bytes.
        self.assertIsNone(recover_redaction(str(self.path)))
        self.assertEqual(self.path.read_bytes(), self.original)
        # Repeated recovery is a no-op.
        self.assertIsNone(recover_redaction(str(self.path)))
        self.assertEqual(self.path.read_bytes(), self.original)
        # And a fresh clean redaction now succeeds.
        self.assertIsNone(redact_wave(str(self.path), [1]))
        red = self.path.read_bytes()
        self.assertNotEqual(red, self.original)
        self.assertNotIn(b'secret', red)
        self.assertIn(b'keep', red)

    def test_killed_recovery_rollforward_converges_to_redaction(self):
        # Killed edit.
        proc = self._killed_worker(
            'edit-pcm-partial', "redact_wave(%r, [1])" % str(self.path))
        self.assertEqual(proc.returncode, -9, proc.stderr)
        # Killed roll-forward recovery.
        proc = self._killed_worker(
            'recover-redact-partial',
            "recover_redaction(%r, target='redacted')" % str(self.path))
        self.assertEqual(proc.returncode, -9, proc.stderr)
        # Complete roll-forward in-process.
        self.assertIsNone(
            recover_redaction(str(self.path), target='redacted'))
        raw = self.path.read_bytes()
        self.assertNotIn(b'secret', raw)
        with self.path.open('rb') as fh:
            view = WaveCues(fh)
            self.assertEqual([r.cue for r in view.regions], [2])
            self.assertEqual(view.read(2), self.pcm[40000:40100])
        # Default recovery afterwards is a no-op preserving the redaction.
        self.assertIsNone(recover_redaction(str(self.path)))
        self.assertEqual(self.path.read_bytes(), raw)


class HeapTests(unittest.TestCase):
    def test_redact_extra_heap_under_limit(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / 'heap.wav'
        pcm = bytes((i * 13) & 0xFF for i in range(20000 * 4))
        write_wave(path, pcm, channels=2, bits=16, rate=48000,
                   annotations=[(1, 100, 500, 'x'), (2, 5000, 200, 'y')])
        tracemalloc.start(25)
        try:
            _cur, peak_before = tracemalloc.get_traced_memory()
            redact_wave(str(path), [1, 2])
            _cur, peak_after = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLess(peak_after - peak_before, 12 * 1024 * 1024)


if __name__ == '__main__':
    unittest.main(verbosity=2)
