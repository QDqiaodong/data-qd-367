"""Unit tests for CaptureArchive.import_pack (CPK1 whole-pack import)."""
import hashlib
import os
import struct
import tempfile
import threading
import tracemalloc
import unittest
import zlib
from pathlib import Path

from wave_cues import (
    CAPTURE_BLOCK_FRAMES as BLOCK,
    CAPTURE_PACK_MAX_COMPRESSED,
    CAPTURE_PACK_MAX_RECORDS,
    CaptureArchive,
    Region,
    WaveError,
)


def mono_pcm(channel, block_index, revision_unused, fill, *,
             total_frames, width):
    first = block_index * BLOCK
    last = min(first + BLOCK, total_frames)
    return bytes([fill & 255]) * ((last - first) * width)


def build_pack(records, *, digest_override=None, prefix_mutator=None):
    """Build a CPK1 pack.

    records: iterable of (channel, first_frame, revision, pcm).
    """
    records = list(records)
    prefix = b'CPK1' + struct.pack('<H', len(records))
    for channel, first_frame, revision, pcm in records:
        compressed = zlib.compress(pcm)
        prefix += struct.pack(
            '<BIIH', channel, first_frame, revision, len(compressed))
        prefix += compressed
    if prefix_mutator is not None:
        prefix = prefix_mutator(prefix)
    digest = hashlib.sha256(prefix).digest()
    if digest_override is not None:
        digest = digest_override
    return prefix + digest


class ByteSource:
    """In-memory source with configurable non-empty short reads."""

    def __init__(self, data, chunk=10**9):
        self.data = data
        self.pos = 0
        self.chunk = chunk
        self.read_calls = 0

    def read(self, n):
        self.read_calls += 1
        if self.pos >= len(self.data):
            return b''
        size = min(n, self.chunk, len(self.data) - self.pos)
        chunk = self.data[self.pos:self.pos + size]
        self.pos += size
        return chunk


class GateSource:
    """Serves the pack prefix with short reads, then blocks before digest."""

    def __init__(self, pack, reached, release, chunk=37):
        assert len(pack) >= 32
        self.prefix = pack[:-32]
        self.digest = pack[-32:]
        self.pos = 0
        self.digest_pos = 0
        self.chunk = chunk
        self.reached = reached
        self.release = release
        self._tail_started = False

    def read(self, n):
        if self.pos < len(self.prefix):
            size = min(n, self.chunk, len(self.prefix) - self.pos)
            chunk = self.prefix[self.pos:self.pos + size]
            self.pos += size
            return chunk
        if not self._tail_started:
            self._tail_started = True
            self.reached.set()
            self.release.wait(15)
        if self.digest_pos < len(self.digest):
            size = min(n, max(1, self.chunk // 3),
                       len(self.digest) - self.digest_pos)
            chunk = self.digest[self.digest_pos:self.digest_pos + size]
            self.digest_pos += size
            return chunk
        return b''


class FailingSource:
    def read(self, n):
        raise OSError('disk gone')


class ImportTestBase(unittest.TestCase):
    channels = 2
    bits = 16
    rate = 8000
    total_frames = 20000

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / 'capture'
        self.dir.mkdir()
        self.width = self.bits // 8
        self.regions = [
            Region(1, 0, 100, 'head'),
            Region(2, 4090, 100, 'cross'),
        ]
        self.archive = CaptureArchive.create(
            self.dir, self.channels, self.bits, self.rate,
            self.total_frames, self.regions)

    def tearDown(self):
        self.tmp.cleanup()

    def pcm(self, channel, block_index, fill):
        return mono_pcm(channel, block_index, 1, fill,
                        total_frames=self.total_frames, width=self.width)

    def rec(self, channel, block_index, revision, fill):
        first = block_index * BLOCK
        return (channel, first, revision,
                self.pcm(channel, block_index, fill))

    def directory_names(self):
        return set(os.listdir(self.dir))

    def assertNoStagingLeft(self):
        leftovers = [n for n in self.directory_names()
                     if n.startswith('.tmp-')
                     or n.startswith('.writer-')]
        self.assertEqual(leftovers, [], leftovers)


class HappyPathTests(ImportTestBase):
    def test_single_record_one_byte_reads(self):
        pack = build_pack([
            self.rec(0, 0, 1, 0xAA),
            self.rec(1, 0, 1, 0xBB),
        ])
        source = ByteSource(pack, chunk=1)
        statuses = self.archive.import_pack(source)
        self.assertEqual(statuses, ('ok', 'ok'))
        self.assertGreater(source.read_calls, len(pack) // 2)
        reopened = CaptureArchive.open(self.dir)
        snap = reopened.snapshot()
        data = snap.read(1)
        self.assertEqual(data[:4], bytes([0xAA, 0xAA, 0xBB, 0xBB]))
        snap.close()
        reopened.close()
        self.assertNoStagingLeft()

    def test_many_records_order_and_reopen(self):
        # total_frames=20000 covers block indices 0..4 (block 4 is short).
        block_count = (self.total_frames + BLOCK - 1) // BLOCK
        records = []
        expected = {}
        for bi in range(block_count):
            for ch in range(self.channels):
                fill = 0x10 + bi * 3 + ch
                records.append(self.rec(ch, bi, 1, fill))
                expected[(ch, bi)] = fill & 255
        pack = build_pack(records)
        statuses = self.archive.import_pack(ByteSource(pack, chunk=123))
        self.assertEqual(statuses, tuple('ok' for _ in records))
        reopened = CaptureArchive.open(self.dir)
        manifest = __import__('json').loads(
            (self.dir / 'manifest.json').read_text())
        self.assertEqual(len(manifest['blocks']), len(records))
        snap = reopened.snapshot()
        region = snap.read(2)  # frames 4090..4189 spans blocks 0 and 1
        # First two frames are in block 0; each constant 16-bit sample is
        # two identical bytes.
        self.assertEqual(region[:4], bytes(
            [expected[(0, 0)]] * 2 + [expected[(1, 0)]] * 2))
        snap.close()
        reopened.close()
        self.assertNoStagingLeft()

    def test_duplicate_and_mixed_results_in_pack_order(self):
        first = self.rec(0, 0, 1, 0x11)
        self.archive.put([first])
        pack = build_pack([
            first,                                  # duplicate
            self.rec(1, 0, 1, 0x22),                # ok
            self.rec(0, 1, 1, 0x33),                # ok
        ])
        statuses = self.archive.import_pack(ByteSource(pack))
        self.assertEqual(statuses, ('duplicate', 'ok', 'ok'))
        # Re-sending the whole pack is all duplicates.
        statuses2 = self.archive.import_pack(ByteSource(pack))
        self.assertEqual(statuses2,
                         ('duplicate', 'duplicate', 'duplicate'))
        self.assertNoStagingLeft()

    def test_pack_correction_follows_revision_rules(self):
        self.archive.put([
            self.rec(0, 0, 1, 0x01),
            self.rec(1, 0, 1, 0x03),
        ])
        pack = build_pack([self.rec(0, 0, 2, 0x02)])
        self.assertEqual(self.archive.import_pack(ByteSource(pack)),
                         ('ok',))
        snap = self.archive.snapshot()
        self.assertEqual(snap.read(1)[:4],
                         bytes([0x02, 0x02, 0x03, 0x03]))
        snap.close()
        # Same revision identical bytes -> duplicate.
        self.assertEqual(
            self.archive.import_pack(ByteSource(pack)), ('duplicate',))

    def test_final_short_block_actual_length(self):
        last_bi = (self.total_frames + BLOCK - 1) // BLOCK - 1
        first = last_bi * BLOCK
        last_frame = min(first + BLOCK, self.total_frames)
        pcm = bytes([0x7E]) * ((last_frame - first) * self.width)
        pack = build_pack([(1, first, 1, pcm)])
        self.assertEqual(self.archive.import_pack(ByteSource(pack)),
                         ('ok',))
        reopened = CaptureArchive.open(self.dir)
        snap = reopened.snapshot()
        # Region 3? only regions 1 and 2 exist; read via a fresh region-less
        # archive view is not possible, so inspect the committed file.
        path = self.dir / (
            f'b01-{last_bi:08x}-r00000001.pcm')
        self.assertEqual(path.read_bytes(), pcm)
        snap.close()
        reopened.close()


class FormatErrorTests(ImportTestBase):
    def _expect_format(self, pack, source_cls=ByteSource, **kw):
        source = source_cls(pack, **kw) if source_cls is ByteSource \
            else source_cls(pack, **kw)
        with self.assertRaises(WaveError) as ctx:
            self.archive.import_pack(source)
        self.assertIn('format', str(ctx.exception))
        self.assertNoStagingLeft()
        # Nothing from the pack is published.
        manifest = __import__('json').loads(
            (self.dir / 'manifest.json').read_text())
        self.assertEqual(manifest['blocks'], [])

    def test_bad_magic(self):
        pack = build_pack([self.rec(0, 0, 1, 1)])
        self._expect_format(b'XXXX' + pack[4:])

    def test_count_bounds(self):
        self._expect_format(b'CPK1' + struct.pack('<H', 0))
        self._expect_format(b'CPK1' + struct.pack('<H',
                                                  CAPTURE_PACK_MAX_RECORDS + 1))

    def test_truncated_header_and_record(self):
        pack = build_pack([self.rec(0, 0, 1, 1)])
        self._expect_format(pack[:3])
        self._expect_format(pack[:8])          # mid record header
        self._expect_format(pack[:-33])       # missing digest/tail

    def test_bad_digest(self):
        pack = bytearray(build_pack([self.rec(0, 0, 1, 1)]))
        pack[-1] ^= 0xFF
        self._expect_format(bytes(pack))

    def test_trailing_bytes_after_digest(self):
        pack = build_pack([self.rec(0, 0, 1, 1)])
        self._expect_format(pack + b'extra')

    def test_trailing_bytes_inside_zlib_payload(self):
        pcm = self.pcm(0, 2, 0x55)
        comp = zlib.compress(pcm) + b'\x00\x00'
        prefix = (b'CPK1' + struct.pack('<H', 1)
                  + struct.pack('<BIIH', 0, 2 * BLOCK, 1, len(comp))
                  + comp)
        self._expect_format(prefix + hashlib.sha256(prefix).digest())

    def test_truncated_zlib_stream(self):
        pcm = self.pcm(0, 0, 1)
        comp = zlib.compress(pcm)[:-5]
        prefix = (b'CPK1' + struct.pack('<H', 1)
                  + struct.pack('<BIIH', 0, 0, 1, len(comp)) + comp)
        self._expect_format(prefix + hashlib.sha256(prefix).digest())

    def test_corrupt_zlib(self):
        comp = b'\x00\x01\x02\x03\x04'
        prefix = (b'CPK1' + struct.pack('<H', 1)
                  + struct.pack('<BIIH', 0, 0, 1, len(comp)) + comp)
        self._expect_format(prefix + hashlib.sha256(prefix).digest())

    def test_decoded_length_mismatch(self):
        self._expect_format(
            build_pack([(0, 0, 1, self.pcm(0, 0, 1)[:-7])]))
        self._expect_format(
            build_pack([(0, 0, 1, self.pcm(0, 0, 1) + b'x')]))

    def test_channel_out_of_range(self):
        self._expect_format(
            build_pack([(9, 0, 1, self.pcm(0, 0, 1))]))

    def test_unaligned_first_frame(self):
        self._expect_format(
            build_pack([(0, 123, 1, self.pcm(0, 0, 1))]))

    def test_coordinate_outside_recording(self):
        bi = (self.total_frames + BLOCK - 1) // BLOCK + 5
        self._expect_format(
            build_pack([(0, bi * BLOCK, 1, self.pcm(0, 0, 1))]))

    def test_revision_range(self):
        pcm = self.pcm(0, 0, 1)
        for rev in (0, 1 << 31, (1 << 32) - 1):
            self._expect_format(build_pack([(0, 0, rev, pcm)]))

    def test_compressed_length_bounds(self):
        hdr = (b'CPK1' + struct.pack('<H', 1)
               + struct.pack('<BIIH', 0, 0, 1, 0))
        # comp length 0 is declared but no payload: truncated anyway; build
        # an explicit over-limit declaration with matching bytes.
        big = b'x' * (CAPTURE_PACK_MAX_COMPRESSED + 1)
        prefix = (b'CPK1' + struct.pack('<H', 1)
                  + struct.pack('<BIIH', 0, 0, 1, len(big)) + big)
        self._expect_format(prefix + hashlib.sha256(prefix).digest())

    def test_duplicate_coordinate_in_pack(self):
        self._expect_format(build_pack([
            self.rec(0, 0, 1, 0x01),
            self.rec(0, 0, 1, 0x02),
        ]))

    def test_source_io_error_is_wave_error(self):
        with self.assertRaises(WaveError):
            self.archive.import_pack(FailingSource())
        self.assertNoStagingLeft()

    def test_short_reads_never_block_on_empty_chunks(self):
        # A source that returns one byte at a time including mid-header.
        pack = build_pack([self.rec(0, 0, 1, 0x09)])
        self.assertEqual(
            self.archive.import_pack(ByteSource(pack, chunk=1)), ('ok',))


class ConflictTests(ImportTestBase):
    def test_same_revision_different_content_conflicts_whole_pack(self):
        self.archive.put([self.rec(0, 0, 1, 0xCC)])
        pack = build_pack([
            self.rec(0, 0, 1, 0xAA),          # same rev, different bytes
            self.rec(0, 1, 1, 0x11),          # unrelated, must not appear
        ])
        with self.assertRaises(WaveError) as ctx:
            self.archive.import_pack(ByteSource(pack))
        self.assertIn('conflict', str(ctx.exception))
        # Direct winner untouched; pack's other record not published.
        winner = self.dir / 'b00-00000000-r00000001.pcm'
        self.assertEqual(winner.read_bytes(), self.pcm(0, 0, 0xCC))
        manifest = __import__('json').loads(
            (self.dir / 'manifest.json').read_text())
        coords = {(e['channel'], e['block']) for e in manifest['blocks']}
        self.assertIn((0, 0), coords)
        self.assertNotIn((0, 1), coords)
        self.assertNoStagingLeft()
        # The pre-opened handle still writes the coordinate normally.
        statuses = self.archive.put([self.rec(0, 0, 2, 0xDD)])
        self.assertEqual(statuses, ('ok',))

    def test_pack_revision_must_follow_committed(self):
        self.archive.put([self.rec(0, 0, 1, 0x01)])
        # Pack asks revision 3 while current is 1.
        pack = build_pack([self.rec(0, 0, 3, 0x03)])
        with self.assertRaises(WaveError) as ctx:
            self.archive.import_pack(ByteSource(pack))
        self.assertIn('conflict', str(ctx.exception))
        # Pack asks revision 2 for a coordinate the direct writer already
        # corrected to revision 2 with different bytes: same-revision clash.
        self.archive.put([self.rec(0, 0, 2, 0x02)])
        pack2 = build_pack([self.rec(0, 0, 2, 0x99)])
        with self.assertRaises(WaveError):
            self.archive.import_pack(ByteSource(pack2))
        self.assertNoStagingLeft()

    def test_threaded_tail_wait_race_with_direct_put(self):
        """Import paused before digest; a direct batch commits first."""
        pack = build_pack([
            self.rec(0, 0, 1, 0xAA),       # conflicts with direct Y
            self.rec(0, 1, 1, 0x11),      # pack-only coordinate
        ])
        reached = threading.Event()
        release = threading.Event()
        outcome = {}

        def importer():
            try:
                outcome['statuses'] = self.archive.import_pack(
                    GateSource(pack, reached, release, chunk=17))
            except BaseException as exc:  # captured for assertions
                outcome['error'] = exc

        thread = threading.Thread(target=importer)
        thread.start()
        self.assertTrue(reached.wait(10), 'importer never reached pack tail')
        self.assertTrue(thread.is_alive())

        # A small legal direct batch must return promptly while the import is
        # stopped at its tail.
        started = __import__('time').monotonic()
        statuses = self.archive.put([
            self.rec(0, 0, 1, 0xCC),       # same coord/rev, wins first
            self.rec(1, 2, 1, 0x55),        # unrelated block
        ])
        elapsed = __import__('time').monotonic() - started
        self.assertEqual(statuses, ('ok', 'ok'))
        self.assertLess(elapsed, 2.0, f'direct put took {elapsed:.2f}s')

        release.set()
        thread.join(timeout=15)
        self.assertFalse(thread.is_alive())
        self.assertIsInstance(outcome.get('error'), WaveError)
        self.assertIn('conflict', str(outcome['error']))

        # Direct state is the confirmed one; the losing pack is absent.
        reopened = CaptureArchive.open(self.dir)
        manifest = __import__('json').loads(
            (self.dir / 'manifest.json').read_text())
        by_coord = {(e['channel'], e['block']): e
                    for e in manifest['blocks']}
        self.assertEqual(by_coord[(0, 0)]['revision'], 1)
        self.assertEqual(
            (self.dir / 'b00-00000000-r00000001.pcm').read_bytes(),
            self.pcm(0, 0, 0xCC))
        self.assertIn((1, 2), by_coord)
        self.assertNotIn((0, 1), by_coord)
        reopened.close()
        self.assertNoStagingLeft()

    def test_abandoned_owner_stages_are_reaped_by_next_put(self):
        # Simulate a hard-killed importer: owner-tagged stages and an
        # unlocked marker left behind.
        owner = 'w999999-deadbeef'
        stale_tmp = self.dir / f'.tmp-{owner}-abc12345'
        stale_tmp.write_bytes(b'x' * 4096)
        marker = self.dir / f'.writer-{owner}.lock'
        marker.write_bytes(b'')
        # No flock is held on the marker (dead process).  A normal put's GC
        # must reclaim both the stale stages and the marker.
        self.archive.put([self.rec(0, 2, 1, 0x42)])
        names = self.directory_names()
        self.assertNotIn(stale_tmp.name, names)
        self.assertNotIn(marker.name, names)


class ProtectedRejectTests(ImportTestBase):
    channels = 2
    bits = 16
    total_frames = 10000

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / 'protected'
        self.dir.mkdir()
        self.archive = CaptureArchive.create(
            self.dir, self.channels, self.bits, self.rate,
            self.total_frames, [], protected=True)

    def test_protected_archive_rejects_import(self):
        pack = build_pack([(0, 0, 1, bytes(4096 * 2))])
        with self.assertRaises(WaveError):
            self.archive.import_pack(ByteSource(pack))
        self.assertEqual(self.directory_names(),
                         {n for n in self.directory_names()
                          if not n.startswith('.writer-')})


class HeapBudgetTests(ImportTestBase):
    channels = 1
    bits = 32
    total_frames = 400 * BLOCK

    def test_import_heap_peak_under_6_mib(self):
        # 384 full 32-bit mono blocks = 6 MiB of decoded PCM; compressed
        # random-ish payloads stay near the 17408-byte record cap.
        records = []
        rng = __import__('random').Random(20240607)
        for bi in range(384):
            pcm = rng.randbytes(BLOCK * (self.bits // 8))
            records.append((0, bi * BLOCK, 1, pcm))
        pack = build_pack(records)
        self.assertLessEqual(
            max(len(zlib.compress(r[3])) for r in records),
            CAPTURE_PACK_MAX_COMPRESSED)

        tracemalloc.start(25)
        baseline = tracemalloc.get_traced_memory()[1]
        statuses = self.archive.import_pack(ByteSource(pack, chunk=4096))
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        self.assertEqual(len(statuses), 384)
        self.assertTrue(all(s == 'ok' for s in statuses))
        extra = peak - baseline
        self.assertLess(extra, 6 * 1024 * 1024,
                        f'import extra heap peak {extra / 1048576:.2f} MiB')
        self.assertNoStagingLeft()


if __name__ == '__main__':
    unittest.main(verbosity=2)
