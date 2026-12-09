"""Unit tests for CaptureArchive: revisioning, snapshots, crash and budgets."""
import json
import os
import struct
import tempfile
import threading
import tracemalloc
import unittest
from pathlib import Path

from wave_cues import (
    CAPTURE_BLOCK_FRAMES,
    MAX_READ,
    CaptureArchive,
    Region,
    WaveError,
)

BLOCK = CAPTURE_BLOCK_FRAMES


def mono_block(block_index, revision, fill, *, total_frames, width):
    first = block_index * BLOCK
    last = min(first + BLOCK, total_frames)
    return first, revision, bytes([fill & 255]) * ((last - first) * width)


class CaptureTestBase(unittest.TestCase):
    channels = 2
    bits = 16
    rate = 8000
    total_frames = 10000

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / 'capture'
        self.dir.mkdir()
        self.width = self.bits // 8
        self.regions = [
            Region(1, 0, 100, 'head'),          # block 0
            Region(2, 4090, 100, 'cross'),      # spans blocks 0 and 1
            Region(3, 9000, 500, 'tail'),       # blocks 2 and final
            Region(4, 123, 0, 'point'),         # point annotation
        ]
        self.archive = CaptureArchive.create(
            self.dir, self.channels, self.bits, self.rate,
            self.total_frames, self.regions)

    def tearDown(self):
        self.tmp.cleanup()

    def block(self, channel, block_index, revision, fill):
        first, _rev, payload = mono_block(
            block_index, revision, fill,
            total_frames=self.total_frames, width=self.width)
        return (channel, first, revision, payload)

    def fill_channel(self, channel, fill, block_count):
        return [self.block(channel, bi, 1, fill + bi)
                for bi in range(block_count)]

    def block_count(self):
        return (self.total_frames + BLOCK - 1) // BLOCK


class CreationTests(CaptureTestBase):
    def test_create_requires_empty_existing_directory(self):
        target = Path(self.tmp.name) / 'fresh'
        with self.assertRaises(WaveError):
            CaptureArchive.create(target, 2, 16, 8000, 10, [])
        target.mkdir()
        (target / 'sentinel').write_bytes(b'x')
        with self.assertRaises(WaveError):
            CaptureArchive.create(target, 2, 16, 8000, 10, [])

    def test_format_and_geometry_limits(self):
        d = Path(self.tmp.name) / 'limits'
        d.mkdir()
        with self.assertRaises(WaveError):
            CaptureArchive.create(d, 0, 16, 8000, 10, [])
        d2 = Path(self.tmp.name) / 'limits2'
        d2.mkdir()
        with self.assertRaises(WaveError):
            CaptureArchive.create(d2, 2, 12, 8000, 10, [])
        d3 = Path(self.tmp.name) / 'limits3'
        d3.mkdir()
        with self.assertRaises(WaveError):
            CaptureArchive.create(d3, 2, 16, 0, 10, [])

    def test_pcm_size_cap(self):
        d = Path(self.tmp.name) / 'cap'
        d.mkdir()
        # 2ch * 2 bytes * frames must stay <= 64 MiB.
        too_many = 64 * 1024 * 1024 // 4 + 1
        with self.assertRaises(WaveError):
            CaptureArchive.create(d, 2, 16, 8000, too_many, [])

    def test_region_caps_and_label_bytes(self):
        d = Path(self.tmp.name) / 'regions'
        d.mkdir()
        good = [Region(i, 0, 1, None) for i in range(64)]
        CaptureArchive.create(d, 1, 8, 8000, 100, good)
        d2 = Path(self.tmp.name) / 'regions2'
        d2.mkdir()
        with self.assertRaises(WaveError):
            CaptureArchive.create(
                d2, 1, 8, 8000, 100,
                [Region(i, 0, 1, None) for i in range(65)])
        d3 = Path(self.tmp.name) / 'regions3'
        d3.mkdir()
        with self.assertRaises(WaveError):
            CaptureArchive.create(d3, 1, 8, 8000, 100,
                                  [Region(1, 0, 1, 'x' * 65)])
        # 64 UTF-8 bytes is allowed (multibyte label).
        d4 = Path(self.tmp.name) / 'regions4'
        d4.mkdir()
        label = '标' * 21  # 63 UTF-8 bytes
        CaptureArchive.create(d4, 1, 8, 8000, 100,
                              [Region(1, 0, 1, label)])

    def test_duplicate_cues_and_out_of_range_regions_rejected(self):
        d = Path(self.tmp.name) / 'dup'
        d.mkdir()
        with self.assertRaises(WaveError):
            CaptureArchive.create(
                d, 1, 8, 8000, 10,
                [Region(1, 5, 10, None), Region(1, 0, 1, None)])
        d2 = Path(self.tmp.name) / 'range'
        d2.mkdir()
        with self.assertRaises(WaveError):
            CaptureArchive.create(d2, 1, 8, 8000, 10,
                                  [Region(1, 8, 5, None)])


class PutValidationTests(CaptureTestBase):
    def test_batch_size_bounds(self):
        with self.assertRaises(WaveError):
            self.archive.put([])
        with self.assertRaises(WaveError):
            self.archive.put(
                [self.block(0, 0, 1, i) for i in range(33)])

    def test_duplicate_coordinate_in_batch(self):
        with self.assertRaises(WaveError):
            self.archive.put([self.block(0, 0, 1, 1),
                              self.block(0, 0, 1, 2)])

    def test_channel_revision_and_byte_count(self):
        with self.assertRaises(WaveError):
            self.archive.put([(2, 0, 1, b'x' * 10)])
        with self.assertRaises(WaveError):
            self.archive.put([(0, 0, 2, b'x' * (BLOCK * self.width))])
        bad_len = (0, 0, 1, b'x' * (BLOCK * self.width - 2))
        with self.assertRaises(WaveError):
            self.archive.put([bad_len])
        with self.assertRaises(WaveError):
            self.archive.put([(0, 0, 0, b'x' * (BLOCK * self.width))])

    def test_final_block_uses_actual_frame_count(self):
        last = self.block_count() - 1
        first = last * BLOCK
        expected = (self.total_frames - first) * self.width
        # Wrong length rejected ...
        with self.assertRaises(WaveError):
            self.archive.put([(1, first, 1, b'x' * (BLOCK * self.width))])
        # ... exact length accepted.
        status = self.archive.put(
            [(1, first, 1, b'x' * expected)])
        self.assertEqual(status, ('ok',))

    def test_failed_iterable_changes_nothing(self):
        def exploding():
            yield self.block(0, 0, 1, 5)
            raise RuntimeError('collector died')

        with self.assertRaises(WaveError):
            self.archive.put(exploding())
        self.assertEqual(os.listdir(self.dir),
                         [n for n in os.listdir(self.dir)
                          if not n.endswith('.pcm')])
        reopened = CaptureArchive.open(self.dir)
        self.assertEqual(reopened.snapshot().regions, tuple(self.regions))

    def test_invalid_batch_is_all_or_nothing(self):
        good = self.block(0, 0, 1, 5)
        bad = (1, 0, 2, good[3])  # revision 2 for a brand new block
        with self.assertRaises(WaveError):
            self.archive.put([good, bad])
        # No block file or manifest entry may survive.
        self.assertFalse(
            any(n.endswith('.pcm') for n in os.listdir(self.dir)))
        reopened = CaptureArchive.open(self.dir)
        snap = reopened.snapshot()
        with self.assertRaises(WaveError):
            snap.read(1)


class RevisionTests(CaptureTestBase):
    def test_ok_duplicate_and_conflict_sequence(self):
        first = self.block(0, 0, 1, 11)
        self.archive.put([first, self.block(1, 0, 1, 12)])
        self.assertEqual(self.archive.put([first]), ('duplicate',))
        payload = first[3]
        conflict = (0, 0, 1, bytes([payload[0] ^ 0xFF]) * len(payload))
        with self.assertRaises(WaveError):
            self.archive.put([conflict])
        # Conflicting batch left the original bytes intact.
        snap = self.archive.snapshot()
        self.assertEqual(snap.read(1)[:2], bytes([11]) * 2)

        correction = self.block(0, 0, 2, 22)
        self.assertEqual(self.archive.put([correction]), ('ok',))
        self.assertEqual(self.archive.put([correction]), ('duplicate',))
        with self.assertRaises(WaveError):
            self.archive.put([self.block(0, 0, 4, 33)])

    def test_mixed_results_follow_input_order(self):
        self.archive.put([self.block(0, 0, 1, 1),
                          self.block(1, 0, 1, 2)])
        statuses = self.archive.put([
            self.block(0, 0, 2, 9),     # ok correction
            self.block(1, 0, 1, 2),     # duplicate
            self.block(0, 1, 1, 3),     # ok new block
        ])
        self.assertEqual(statuses, ('ok', 'duplicate', 'ok'))

    def test_reopen_preserves_revisions_and_bytes(self):
        self.archive.put([self.block(0, 0, 1, 11),
                          self.block(0, 0 + 0, 1, 11)][:1])
        self.archive.put([self.block(0, 0, 2, 22)])
        reopened = CaptureArchive.open(self.dir)
        self.assertEqual(reopened.put([self.block(0, 0, 2, 22)]),
                         ('duplicate',))
        self.assertEqual(reopened.put([self.block(0, 0, 3, 33)]),
                         ('ok',))


class SnapshotTests(CaptureTestBase):
    def _capture_both_block0(self):
        self.archive.put([self.block(0, 0, 1, 10),
                          self.block(1, 0, 1, 20)])

    def test_missing_channel_makes_region_unreadable(self):
        self._capture_both_block0()
        snap = self.archive.snapshot()
        # Region 1 needs block 0 of both channels and has them.
        data = snap.read(1)
        self.assertEqual(len(data), 100 * self.channels * self.width)
        self.assertEqual(data[:4], bytes([10, 10, 20, 20]))
        # Region 2 spans blocks 0 and 1; block 1 is missing on both channels.
        with self.assertRaisesRegex(WaveError, 'missing'):
            snap.read(2)

    def test_point_and_unknown_cues(self):
        self._capture_both_block0()
        snap = self.archive.snapshot()
        self.assertEqual(snap.read(4), b'')
        with self.assertRaisesRegex(WaveError, 'unknown cue'):
            snap.read(999)

    def test_snapshot_is_immutable_after_correction_and_backfill(self):
        self._capture_both_block0()
        old = self.archive.snapshot()
        # Correct left channel and fill the previously missing block 1.
        self.archive.put([
            self.block(0, 0, 2, 99),
            self.block(0, 1, 1, 30),
            self.block(1, 1, 1, 40),
        ])
        # The old snapshot still serves the original revision and still
        # considers block 1 missing.
        self.assertEqual(old.read(1)[:2], bytes([10, 10]))
        with self.assertRaisesRegex(WaveError, 'missing'):
            old.read(2)
        # A fresh snapshot sees the correction and can read the cross region.
        fresh = self.archive.snapshot()
        self.assertEqual(fresh.read(1)[:2], bytes([99, 99]))
        cross = fresh.read(2)
        self.assertEqual(len(cross), 100 * 2 * 2)
        # First 6 frames belong to block 0's corrected left channel.
        self.assertEqual(cross[:4], bytes([99, 99, 20, 20]))

    def test_interleaved_byte_order_and_short_final_block(self):
        # Capture every block of both channels with channel-specific fills.
        blocks = []
        for bi in range(self.block_count()):
            blocks.append(self.block(0, bi, 1, 100 + bi))
            blocks.append(self.block(1, bi, 1, 200 + bi))
        self.archive.put(blocks)
        snap = self.archive.snapshot()
        data = snap.read(3)  # frames 9000..9499
        self.assertEqual(len(data), 500 * 2 * 2)
        for frame in range(500):
            left, right = struct.unpack_from('<hh', data, frame * 4)
            absolute = 9000 + frame
            bi = absolute // BLOCK
            self.assertEqual(left & 255, (100 + bi) & 255)
            self.assertEqual(right & 255, (200 + bi) & 255)

    def test_read_budget_still_applies(self):
        big_total = 1200000
        d = Path(self.tmp.name) / 'big'
        d.mkdir()
        huge_frames = MAX_READ // 4 + 10  # exceeds the 4 MiB interleaved budget
        archive = CaptureArchive.create(
            d, 2, 16, 8000, big_total,
            [Region(7, 0, huge_frames, 'huge')])
        snap = archive.snapshot()
        with self.assertRaisesRegex(WaveError, 'read budget'):
            snap.read(7)

    def test_closed_snapshot_rejects_reads(self):
        self._capture_both_block0()
        snap = self.archive.snapshot()
        snap.close()
        with self.assertRaises(WaveError):
            snap.read(1)
        snap.close()  # idempotent


class GarbageCollectionTests(CaptureTestBase):
    def test_old_revisions_removed_once_snapshots_close(self):
        self.archive.put([self.block(0, 0, 1, 1),
                          self.block(1, 0, 1, 2)])
        keep = self.archive.snapshot()
        for revision in range(2, 6):
            self.archive.put([self.block(0, 0, revision, revision)])
        # The live snapshot pins revision 1; both files must still exist.
        names = {n for n in os.listdir(self.dir) if n.endswith('.pcm')}
        self.assertIn('b00-00000000-r00000001.pcm', names)
        self.assertIn('b00-00000000-r00000005.pcm', names)
        self.assertEqual(keep.read(1)[:2], bytes([1, 1]))
        keep.close()
        # A subsequent commit reconciles and drops the unpinned history.
        self.archive.put([self.block(0, 0, 6, 60)])
        names = {n for n in os.listdir(self.dir) if n.endswith('.pcm')}
        self.assertNotIn('b00-00000000-r00000001.pcm', names)
        self.assertIn('b00-00000000-r00000006.pcm', names)

    def test_space_budget_under_repeated_corrections(self):
        block_count = self.block_count()
        self.archive.put(
            [b for bi in range(block_count)
             for b in (self.block(0, bi, 1, bi),
                       self.block(1, bi, 1, bi + 90))])
        snapshot = self.archive.snapshot()
        full_pcm = self.total_frames * self.channels * self.width
        budget = full_pcm + 8 * 1024 * 1024

        def directory_bytes(path):
            total = 0
            for root, _dirs, files in os.walk(path):
                for name in files:
                    total += os.path.getsize(os.path.join(root, name))
            return total

        coords = [(0, bi) for bi in range(min(32, block_count))]
        revision = 1
        for _round in range(20):
            revision += 1
            batch = [self.block(ch, bi, revision, revision * 7 + bi)
                     for ch, bi in coords]
            self.archive.put(batch)
            self.assertLessEqual(directory_bytes(self.dir), budget)
        # The pinned snapshot still reads revision 1 bytes.
        self.assertEqual(snapshot.read(1)[:2], bytes([0, 0]))
        snapshot.close()

    def test_reader_heap_peak(self):
        block_count = self.block_count()
        self.archive.put(
            [b for bi in range(block_count)
             for b in (self.block(0, bi, 1, bi),
                       self.block(1, bi, 1, bi + 90))])
        tracemalloc.start(25)
        baseline = tracemalloc.get_traced_memory()[1]
        snap = self.archive.snapshot()
        for region in snap.regions:
            if region.frame_count:
                snap.read(region.cue)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        snap.close()
        self.assertLess(peak - baseline, 12 * 1024 * 1024)


class ReconcileTests(CaptureTestBase):
    def test_open_keeps_staging_and_orphans_for_the_writer_to_reap(self):
        self.archive.put([self.block(0, 0, 1, 1),
                          self.block(1, 0, 1, 2)])
        # Simulate leftovers of a process killed mid-batch.
        (self.dir / '.tmp-orphan').write_bytes(b'x' * 4096)
        orphan = self.dir / 'b00-00000001-r00000001.pcm'
        orphan.write_bytes(self.block(0, 1, 1, 9)[3])
        # A reader's open must not delete anything another writer may own.
        reopened = CaptureArchive.open(self.dir)
        names = set(os.listdir(self.dir))
        self.assertIn('.tmp-orphan', names)
        self.assertIn(orphan.name, names)
        snap = reopened.snapshot()
        with self.assertRaisesRegex(WaveError, 'missing'):
            snap.read(2)
        # The next exclusive-locked commit reclaims both kinds of leftovers.
        reopened.put([self.block(0, 2, 1, 4)])
        names = set(os.listdir(self.dir))
        self.assertNotIn('.tmp-orphan', names)
        self.assertNotIn(orphan.name, names)
        # The new block is readable; block 1 still genuinely missing.
        fresh = reopened.snapshot()
        with self.assertRaisesRegex(WaveError, 'missing'):
            fresh.read(2)

    def test_manifest_always_points_at_existing_payloads(self):
        self.archive.put([self.block(0, 0, 1, 1)])
        payload = next(self.dir.glob('b00-*.pcm'))
        os.unlink(payload)  # simulated loss of a payload file
        reopened = CaptureArchive.open(self.dir)
        snap = reopened.snapshot()
        with self.assertRaisesRegex(WaveError, 'missing'):
            snap.read(1)


class ConcurrentReaderTests(CaptureTestBase):
    def test_reader_open_does_not_disturb_an_inflight_batch(self):
        self.archive.put([self.block(0, 0, 1, 1),
                          self.block(1, 0, 1, 2)])
        gate = threading.Event()

        def pausing():
            # A correction for an existing block, then both channel block 1.
            yield self.block(0, 0, 2, 77)
            gate.wait()
            yield self.block(0, 1, 1, 55)
            yield self.block(1, 1, 1, 88)

        errors = []

        def writer():
            try:
                statuses = self.archive.put(pausing())
            except Exception as exc:  # pragma: no cover - surfaced below
                errors.append(exc)
            else:
                assert statuses == ('ok', 'ok', 'ok'), statuses

        thread = threading.Thread(target=writer)
        thread.start()
        # Wait until the first payload is staged and the writer blocks.
        staged = []
        for _ in range(100):
            staged = list(self.dir.glob('.tmp-*'))
            if staged:
                break
            threading.Event().wait(0.02)
        self.assertTrue(staged, 'writer never staged the first payload')

        # A separate process-equivalent reader opens and snapshots while the
        # batch is paused: it must not delete the staged temp file.
        reader = CaptureArchive.open(self.dir)
        view = reader.snapshot()
        self.assertTrue(any(self.dir.glob('.tmp-*')))
        # Committed data is still the revision-1 content.
        self.assertEqual(view.read(1)[:2], bytes([1, 1]))
        with self.assertRaisesRegex(WaveError, 'missing'):
            view.read(2)
        view.close()
        reader.close()
        self.assertTrue(any(self.dir.glob('.tmp-*')))

        gate.set()
        thread.join(timeout=5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

        final = CaptureArchive.open(self.dir).snapshot()
        self.assertEqual(final.read(1)[:2], bytes([77, 77]))
        # The previously missing block 1 is now present on both channels.
        cross = final.read(2)
        self.assertEqual(len(cross), 100 * self.channels * self.width)
        self.assertEqual(cross[:4], bytes([77, 77, 2, 2]))
        # No temp file survives the successful commit.
        self.assertFalse(list(self.dir.glob('.tmp-*')))


if __name__ == '__main__':
    unittest.main(verbosity=2)
