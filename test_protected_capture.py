"""Tests for CaptureArchive protected mode (per-stripe single-block redundancy).

Protected archives add one XOR parity block and per-block SHA-256 digests
for every complete stripe (all channels sharing a block index / first frame).
These tests cover creation limits, authenticated recovery under
equal-length/truncation/deletion faults, two-block unrecoverable rejection,
snapshot-generation pinning, protected-aware put/duplicate/conflict rules,
whole-batch rejection, garbage collection and the logical-size budget.
"""
import json
import os
import random
import struct
import tempfile
import threading
import unittest
from pathlib import Path

from wave_cues import (
    CAPTURE_BLOCK_FRAMES,
    CaptureArchive,
    Region,
    WaveError,
)

BLOCK = CAPTURE_BLOCK_FRAMES


def payload_for(channel, block_index, revision, *, total_frames, width,
                seed=0):
    first = block_index * BLOCK
    last = min(first + BLOCK, total_frames)
    length = (last - first) * width
    return bytes(
        ((seed + (block_index * 131 + channel * 17 + revision * 7
                  + index * 3)) & 0xFF)
        for index in range(length)
    )


def block_tuple(channel, block_index, revision, payload, *, total_frames):
    return channel, block_index * BLOCK, revision, payload


class ProtectedBase(unittest.TestCase):
    channels = 2
    bits = 16
    width = bits // 8
    rate = 8000
    total_frames = 10000  # 3 stripes; last stripe has 1808 actual frames

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / 'capture'
        self.dir.mkdir()
        self.regions = [
            Region(1, 0, 100, 'head'),       # stripe 0
            Region(2, 4090, 100, 'cross'),   # stripes 0 and 1
            Region(3, 9000, 500, 'tail'),    # final short stripe 2
            Region(5, 5000, 200, 'mid'),     # stripe 1
            Region(4, 123, 0, 'point'),
        ]
        self.archive = CaptureArchive.create(
            self.dir, self.channels, self.bits, self.rate,
            self.total_frames, self.regions, protected=True)
        self.block_count = (self.total_frames + BLOCK - 1) // BLOCK

    def tearDown(self):
        self.tmp.cleanup()

    def payload(self, channel, block_index, revision=1, seed=0):
        return payload_for(channel, block_index, revision,
                           total_frames=self.total_frames, width=self.width,
                           seed=seed)

    def provided_payload(self, channel, block_index, revision=1):
        """Payload used by provision_all for the given coordinate/revision."""
        return self.payload(channel, block_index, revision,
                            seed=0x10 * channel + block_index)

    def block(self, channel, block_index, revision=1, seed=0):
        return block_tuple(channel, block_index, revision,
                           self.payload(channel, block_index, revision, seed),
                           total_frames=self.total_frames)

    def provision_all(self, *, revisions=None):
        items = []
        for bi in range(self.block_count):
            for ch in range(self.channels):
                rev = (revisions or {}).get((ch, bi), 1)
                items.append(self.block(ch, bi, rev, seed=0x10 * ch + bi))
        for start in range(0, len(items), 32):
            statuses = self.archive.put(items[start:start + 32])
            self.assertTrue(all(s == 'ok' for s in statuses), statuses)
        return items

    def block_path(self, channel, block_index, revision=1):
        return self.dir / (
            f'b{channel:02d}-{block_index:08x}-r{revision:08x}.pcm')

    def corrupt_equal_length(self, path, seed=0x5A):
        data = bytearray(path.read_bytes())
        rng = random.Random(seed + len(data))
        for _ in range(max(1, len(data) // 64)):
            pos = rng.randrange(len(data))
            data[pos] ^= rng.randrange(1, 256)
        path.write_bytes(bytes(data))

    def logical_size(self, path):
        seen = set()
        total = 0
        for root, _dirs, files in os.walk(path):
            for name in files:
                stat = os.stat(os.path.join(root, name))
                if stat.st_ino in seen:
                    continue
                seen.add(stat.st_ino)
                total += stat.st_size
        return total

    def space_cap(self, manifest=None, extra_mib=10):
        manifest = manifest or json.loads(
            (self.dir / 'manifest.json').read_text())
        confirmed = sum(e['bytes'] for e in manifest['blocks'])
        by_stripe = {}
        for entry in manifest['blocks']:
            by_stripe.setdefault(entry['block'], set()).add(entry['channel'])
        parity = 0
        for stripe, channels in by_stripe.items():
            if len(channels) == self.channels:
                first = stripe * BLOCK
                last = min(first + BLOCK, self.total_frames)
                parity += (last - first) * self.width
        return confirmed + parity + extra_mib * 1024 * 1024

    def render_region(self, region, revisions=None, overrides=None):
        """Render interleaved PCM from generated payloads.

        Defaults to the revision-1 provisioned payloads; ``revisions`` maps
        ``(channel, stripe)`` to a revision and ``overrides`` maps
        ``(channel, stripe, revision)`` to explicit bytes.
        """
        overrides = overrides or {}
        revisions = revisions or {}
        out = bytearray(region.frame_count * self.channels * self.width)
        first_block = region.first_frame // BLOCK
        end_block = (region.first_frame + region.frame_count - 1) // BLOCK
        region_end = region.first_frame + region.frame_count
        stride = self.channels * self.width
        for bi in range(first_block, end_block + 1):
            bf, bl = bi * BLOCK, min((bi + 1) * BLOCK, self.total_frames)
            lo = max(region.first_frame, bf)
            hi = min(region_end, bl)
            for ch in range(self.channels):
                rev = revisions.get((ch, bi), 1)
                data = overrides.get((ch, bi, rev),
                                     self.provided_payload(ch, bi, rev))
                off = (lo - bf) * self.width
                chunk = data[off:off + (hi - lo) * self.width]
                out_frame = lo - region.first_frame
                start = (out_frame * self.channels + ch) * self.width
                for frame in range(hi - lo):
                    pos = start + frame * stride
                    out[pos:pos + self.width] = \
                        chunk[frame * self.width:(frame + 1) * self.width]
        return bytes(out)


class ProtectedCreationTests(ProtectedBase):
    def test_protected_flag_and_records(self):
        manifest = json.loads((self.dir / 'manifest.json').read_text())
        self.assertTrue(manifest['protected'])
        self.assertEqual(manifest['version'], 1)
        self.assertEqual(manifest['protection']['scheme'], 'xor-sha256-1')
        self.assertEqual(manifest['protection']['stripes'], {})
        self.assertTrue(self.archive.protected)

    def test_protected_requires_two_to_eight_channels(self):
        for channels, ok in ((1, False), (2, True), (8, True), (9, False)):
            d = Path(self.tmp.name) / f'p{channels}'
            d.mkdir()
            if ok:
                archive = CaptureArchive.create(
                    d, channels, 16, 8000, 100, [], protected=True)
                self.assertTrue(archive.protected)
            else:
                with self.assertRaises(WaveError):
                    CaptureArchive.create(
                        d, channels, 16, 8000, 100, [], protected=True)

    def test_default_creation_is_unprotected_and_compatible(self):
        d = Path(self.tmp.name) / 'default'
        d.mkdir()
        archive = CaptureArchive.create(d, 2, 16, 8000, 100, [])
        self.assertFalse(archive.protected)
        manifest = json.loads((d / 'manifest.json').read_text())
        self.assertNotIn('protected', manifest)
        self.assertNotIn('protection', manifest)
        archive.put([(0, 0, 1, b'\x01' * (100 * 2))])
        # No protection files are created in default mode.
        self.assertFalse(list(d.glob('prot-*.par')))

    def test_protected_archive_reopens(self):
        self.provision_all()
        reopened = CaptureArchive.open(self.dir)
        self.assertTrue(reopened.protected)
        snap = reopened.snapshot()
        self.assertEqual(len(snap.read(1)), 100 * 2 * 2)
        snap.close()


class ProtectedRecoveryTests(ProtectedBase):
    def test_healthy_interleaved_bytes_and_parity_files(self):
        items = self.provision_all()
        snap = self.archive.snapshot()
        data = snap.read(1)
        self.assertEqual(len(data), 100 * self.channels * self.width)
        # Stripe records exist for all three complete stripes; parity size is
        # exactly one channel's actual payload (short last stripe included).
        manifest = json.loads((self.dir / 'manifest.json').read_text())
        for stripe in range(self.block_count):
            rec = manifest['protection']['stripes'][str(stripe)]
            first = stripe * BLOCK
            last = min(first + BLOCK, self.total_frames)
            self.assertEqual(rec['bytes'], (last - first) * self.width)
            parity_path = self.dir / rec['file']
            self.assertTrue(parity_path.is_file())
            self.assertEqual(parity_path.stat().st_size, rec['bytes'])
            self.assertEqual(len(rec['digests']), self.channels)
        # Exact interleaving check against generated payloads.
        left0 = self.provided_payload(0, 0)
        right0 = self.provided_payload(1, 0)
        for frame in range(100):
            l, r = struct.unpack_from('<hh', data, frame * 4)
            self.assertEqual(l, struct.unpack_from('<h', left0, frame * 2)[0])
            self.assertEqual(r, struct.unpack_from('<h', right0, frame * 2)[0])
        snap.close()

    def test_equal_length_corruption_one_block_recovers_original(self):
        self.provision_all()
        snap = self.archive.snapshot()
        region_cross = next(r for r in self.regions if r.cue == 2)
        region_head = next(r for r in self.regions if r.cue == 1)
        original = snap.read(2)  # cross stripe 0/1
        target = self.block_path(0, 0, 1)
        self.corrupt_equal_length(target, seed=11)
        # Same path size: size alone cannot prove content.
        self.assertEqual(target.stat().st_size,
                         len(self.provided_payload(0, 0)))
        recovered = snap.read(2)
        self.assertEqual(recovered, original)
        # A cue fully inside the damaged stripe also returns original.
        self.assertEqual(snap.read(1), self.render_region(region_head))
        self.assertEqual(snap.read(2), self.render_region(region_cross))
        snap.close()

    def test_truncation_and_deletion_each_recover(self):
        self.provision_all()
        snap = self.archive.snapshot()
        tail_original = snap.read(3)  # final short stripe 2
        cross_original = snap.read(2)

        truncated = self.block_path(1, 2, 1)
        truncated.write_bytes(truncated.read_bytes()[:-37])
        self.assertEqual(snap.read(3), tail_original)

        self.block_path(0, 1, 1).unlink()
        self.assertEqual(snap.read(2), cross_original)
        snap.close()

    def test_two_corrupted_blocks_in_stripe_is_unrecoverable(self):
        self.provision_all()
        snap = self.archive.snapshot()
        healthy_mid = snap.read(5)
        self.corrupt_equal_length(self.block_path(0, 1, 1), seed=1)
        self.corrupt_equal_length(self.block_path(1, 1, 1), seed=2)
        with self.assertRaisesRegex(WaveError, 'unrecoverable'):
            snap.read(5)
        # Adjacent healthy cues still read the original samples.
        self.assertEqual(snap.read(1), self.render_region(
            next(r for r in self.regions if r.cue == 1)))
        self.assertEqual(snap.read(3), self.render_region(
            next(r for r in self.regions if r.cue == 3)))
        # The previously captured healthy bytes are unchanged too.
        self.assertEqual(healthy_mid, self.render_region(
            next(r for r in self.regions if r.cue == 5)))
        snap.close()

    def test_two_blocks_lost_by_deletion_is_unrecoverable(self):
        self.provision_all()
        snap = self.archive.snapshot()
        self.block_path(0, 0, 1).unlink()
        self.block_path(1, 0, 1).unlink()
        with self.assertRaisesRegex(WaveError, 'unrecoverable'):
            snap.read(1)
        snap.close()

    def test_incomplete_stripe_reports_missing(self):
        # Deliver only left channel of stripe 0; stripe 0 is not complete.
        self.archive.put([self.block(0, 0, 1)])
        snap = self.archive.snapshot()
        with self.assertRaisesRegex(WaveError, 'missing'):
            snap.read(1)
        # A cue in a stripe with neither channel arrives also reports missing.
        with self.assertRaisesRegex(WaveError, 'missing'):
            snap.read(3)
        snap.close()

    def test_reads_never_modify_archive(self):
        self.provision_all()
        before = sorted(
            (p.name, p.stat().st_mtime_ns, p.stat().st_size)
            for p in self.dir.rglob('*') if p.is_file())
        snap = self.archive.snapshot()
        self.corrupt_equal_length(self.block_path(0, 0, 1), seed=9)
        for cue in (1, 2, 3, 5):
            snap.read(cue)
        snap.read(4)  # point cue
        after = sorted(
            (p.name, p.stat().st_mtime_ns, p.stat().st_size)
            for p in self.dir.rglob('*') if p.is_file())
        # Only the external corruption changed the left block file.
        before_names = {n for n, _m, _s in before}
        after_map = {n: (m, s) for n, m, s in after}
        for name, mtime, size in before:
            if name == 'b00-00000000-r00000001.pcm':
                self.assertNotEqual((mtime, size), after_map[name])
            else:
                self.assertEqual((mtime, size), after_map[name], name)
        snap.close()

    def test_eight_channels_single_block_redundancy(self):
        d = Path(self.tmp.name) / 'eight'
        d.mkdir()
        channels = 8
        total = 9000
        regions = [Region(1, 100, 200, 'r')]
        archive = CaptureArchive.create(
            d, channels, 8, 8000, total, regions, protected=True)
        bc = (total + BLOCK - 1) // BLOCK
        items = []
        for bi in range(bc):
            for ch in range(channels):
                first = bi * BLOCK
                last = min(first + BLOCK, total)
                pcm = bytes(((ch * 31 + bi * 7 + i) & 0xFF)
                            for i in range((last - first)))
                items.append((ch, first, 1, pcm))
        archive.put(items)
        snap = archive.snapshot()
        original = snap.read(1)
        # Corrupt one of eight blocks in the cue's stripe (stripe 0).
        target = d / 'b05-00000000-r00000001.pcm'
        target.write_bytes(bytes(v ^ 0x7F for v in target.read_bytes()))
        self.assertEqual(snap.read(1), original)
        # Corrupt a second channel -> unrecoverable.
        target2 = d / 'b07-00000000-r00000001.pcm'
        target2.write_bytes(bytes(v ^ 0x01 for v in target2.read_bytes()))
        with self.assertRaisesRegex(WaveError, 'unrecoverable'):
            snap.read(1)
        snap.close()

    def test_randomized_single_fault_recovery_matches_pristine(self):
        self.provision_all()
        rng = random.Random(20240607)
        snapshots = []
        try:
            for trial in range(20):
                archive = CaptureArchive.open(self.dir)
                snap = archive.snapshot()
                snapshots.append(snap)
                cue = rng.choice([1, 2, 3, 5])
                pristine = snap.read(cue)
                # Damage one random referenced block with a random equal-length
                # mutation (or truncate/delete on some trials).
                region = next(r for r in self.regions if r.cue == cue)
                fb = region.first_frame // BLOCK
                eb = (region.first_frame + region.frame_count - 1) // BLOCK
                bi = rng.randrange(fb, eb + 1)
                ch = rng.randrange(self.channels)
                path = self.block_path(ch, bi, 1)
                mode = rng.randrange(3)
                if mode == 0:
                    self.corrupt_equal_length(path, seed=100 + trial)
                elif mode == 1:
                    data = path.read_bytes()
                    path.write_bytes(data[:rng.randrange(1, len(data))])
                else:
                    path.unlink()
                try:
                    self.assertEqual(snap.read(cue), pristine,
                                     f'trial {trial} cue {cue}')
                finally:
                    # Restore the original committed file content so later
                    # trials start from the pristine provisioned state.
                    path.write_bytes(self.provided_payload(ch, bi))
        finally:
            for snap in snapshots:
                snap.close()


class ProtectedVersioningAndPutTests(ProtectedBase):
    def test_old_snapshot_pinned_generation_survives_correction_and_redamage(self):
        self.provision_all()
        old = self.archive.snapshot()
        old_cross = old.read(2)

        # Damage the old left block 0 ...
        old_left0 = self.block_path(0, 0, 1)
        self.corrupt_equal_length(old_left0, seed=3)
        self.assertEqual(old.read(2), old_cross)

        # ... correct the RIGHT channel of the same stripe (legal rev 2):
        # the damaged left sample is recovered and used only as confirmed
        # input for the new protection generation.
        right_new = self.payload(1, 0, 2, seed=0x99)
        statuses = self.archive.put([(1, 0, 2, right_new)])
        self.assertEqual(statuses, ('ok',))

        fresh = self.archive.snapshot()
        new_cross = fresh.read(2)
        expected_new = self.render_region(
            next(r for r in self.regions if r.cue == 2),
            revisions={(1, 0): 2},
            overrides={(1, 0, 2): right_new})
        self.assertEqual(new_cross, expected_new)
        # The old view still serves the original interleaved bytes.
        self.assertEqual(old.read(2), old_cross)
        fresh.close()

        # Correct the left channel too, then damage the OLD rev-1 file again.
        left_new = self.payload(0, 0, 2, seed=0xAB)
        self.assertEqual(self.archive.put([(0, 0, 2, left_new)]), ('ok',))
        self.corrupt_equal_length(old_left0, seed=77)
        self.assertEqual(old.read(2), old_cross)

        new2 = self.archive.snapshot()
        expected_new2 = self.render_region(
            next(r for r in self.regions if r.cue == 2),
            revisions={(0, 0): 2, (1, 0): 2},
            overrides={(0, 0, 2): left_new, (1, 0, 2): right_new})
        self.assertEqual(new2.read(2), expected_new2)
        # The two views genuinely differ in the block-0 portion.
        self.assertNotEqual(old_cross[:400], new2.read(2)[:400])
        new2.close()
        old.close()

    def test_duplicate_uses_confirmed_bytes_even_when_file_corrupt(self):
        self.provision_all()
        original_left0 = self.provided_payload(0, 0)
        self.corrupt_equal_length(self.block_path(0, 0, 1), seed=5)
        # Re-sending the original revision-1 bytes is a duplicate judged by
        # the parity-confirmed original, not the corrupted file contents.
        statuses = self.archive.put([(0, 0, 1, original_left0)])
        self.assertEqual(statuses, ('duplicate',))
        # Same revision with different bytes is a conflict.
        with self.assertRaises(WaveError):
            self.archive.put([(0, 0, 1, b'\x00' * len(original_left0))])
        # The corruption and manifest state are untouched.
        manifest = json.loads((self.dir / 'manifest.json').read_text())
        entry = [e for e in manifest['blocks']
                 if e['channel'] == 0 and e['block'] == 0][0]
        self.assertEqual(entry['revision'], 1)

    def test_put_accepts_correction_when_other_channel_block_recoverable(self):
        self.provision_all()
        snap = self.archive.snapshot()
        original_mid = snap.read(5)  # stripe 1
        # Damage left block 1 recoverably.
        self.corrupt_equal_length(self.block_path(0, 1, 1), seed=21)
        # Collector corrects its OWN (right) channel of stripe 1.
        right1_new = self.payload(1, 1, 2, seed=0x33)
        statuses = self.archive.put([(1, BLOCK, 2, right1_new)])
        self.assertEqual(statuses, ('ok',))
        # New view: left block 1 is still the original confirmed bytes (the
        # corrupted file was not repaired), right block 1 is the correction.
        fresh = CaptureArchive.open(self.dir).snapshot()
        expected = self.render_region(
            next(r for r in self.regions if r.cue == 5),
            revisions={(1, 1): 2},
            overrides={(1, 1, 2): right1_new})
        self.assertEqual(fresh.read(5), expected)
        # The retained snapshot still recovers its pinned original.
        self.assertEqual(snap.read(5), original_mid)
        fresh.close()
        snap.close()

    def test_batch_touching_unrecoverable_stripe_is_rejected_whole(self):
        self.provision_all()
        # Two bad blocks in stripe 1 ...
        self.corrupt_equal_length(self.block_path(0, 1, 1), seed=1)
        self.corrupt_equal_length(self.block_path(1, 1, 1), seed=2)
        healthy_cue_before = self.archive.snapshot().read(3)  # stripe 2
        # ... a batch that also carries a legal healthy-stripe correction.
        healthy_correction = self.payload(0, 2, 2, seed=0x77)
        batch = [
            (0, 1 * BLOCK, 2, self.payload(0, 1, 2, seed=0x01)),
            (0, 2 * BLOCK, 2, healthy_correction),
        ]
        with self.assertRaisesRegex(WaveError, 'unrecoverable'):
            self.archive.put(batch)
        # Neither correction was published.
        self.assertFalse(self.block_path(0, 1, 2).exists())
        self.assertFalse(self.block_path(0, 2, 2).exists())
        manifest = json.loads((self.dir / 'manifest.json').read_text())
        for ch, bi in ((0, 1), (0, 2)):
            entry = [e for e in manifest['blocks']
                     if e['channel'] == ch and e['block'] == bi][0]
            self.assertEqual(entry['revision'], 1)
        # Staged temps were cleaned up.
        self.assertFalse(list(self.dir.glob('.tmp-*')))
        # The healthy cue is still served from confirmed originals.
        snap = self.archive.snapshot()
        self.assertEqual(snap.read(3), healthy_cue_before)
        snap.close()
        # The rejection itself stayed inside the space budget.
        self.assertLessEqual(self.logical_size(self.dir), self.space_cap())

    def test_correction_of_damaged_channel_accepted_with_one_fault(self):
        self.provision_all()
        old = self.archive.snapshot()
        original_cross = old.read(2)
        self.corrupt_equal_length(self.block_path(0, 0, 1), seed=44)
        new_left = self.payload(0, 0, 2, seed=0x55)
        statuses = self.archive.put([(0, 0, 2, new_left)])
        self.assertEqual(statuses, ('ok',))
        fresh = self.archive.snapshot()
        expected = self.render_region(
            next(r for r in self.regions if r.cue == 2),
            revisions={(0, 0): 2},
            overrides={(0, 0, 2): new_left})
        self.assertEqual(fresh.read(2), expected)
        fresh.close()
        # The old view still hands out the confirmed original.
        self.assertEqual(old.read(2), original_cross)
        old.close()

    def test_reopen_keeps_receipted_corrections_and_protection(self):
        self.provision_all()
        new_right = self.payload(1, 0, 2, seed=0x66)
        self.archive.put([(1, 0, 2, new_right)])
        reopened = CaptureArchive.open(self.dir)
        # Duplicate after reopen is recognized from confirmed bytes.
        self.assertEqual(reopened.put([(1, 0, 2, new_right)]), ('duplicate',))
        snap = reopened.snapshot()
        expected = self.render_region(
            next(r for r in self.regions if r.cue == 1),
            revisions={(1, 0): 2},
            overrides={(1, 0, 2): new_right})
        self.assertEqual(snap.read(1), expected)
        snap.close()

    def test_gc_keeps_pinned_generations_then_reclaims(self):
        self.provision_all()
        keep = self.archive.snapshot()
        old_prot = (self.dir / 'prot-s00000000-g00000001.par')
        old_block = self.block_path(0, 0, 1)
        self.assertTrue(old_prot.exists())
        self.assertTrue(old_block.exists())
        for rev in range(2, 6):
            self.archive.put([(0, 0, rev, self.payload(0, 0, rev, seed=rev))])
        # The live snapshot pins generation 1's block and parity.
        self.assertTrue(old_prot.exists())
        self.assertTrue(old_block.exists())
        self.assertEqual(keep.read(1), self.render_region(
            next(r for r in self.regions if r.cue == 1)))
        keep.close()
        # A subsequent commit reclaims the unpinned generation-1 records.
        self.archive.put([(0, 0, 6, self.payload(0, 0, 6, seed=6))])
        self.assertFalse(old_prot.exists())
        self.assertFalse(old_block.exists())
        names = {n for n in os.listdir(self.dir) if n.endswith('.par')}
        self.assertIn('prot-s00000000-g00000006.par', names)


class ProtectedSpaceAndConcurrencyTests(ProtectedBase):
    def test_space_formula_under_repeated_corrections_with_retained_snapshot(self):
        self.provision_all()
        retained = self.archive.snapshot()
        original = retained.read(2)
        coords = [(0, bi) for bi in range(min(32, self.block_count))]
        revisions = {coord: 1 for coord in coords}
        total_written = 0
        for round_index in range(40):
            batch = []
            for coord in coords:
                rev = revisions[coord] + 1
                revisions[coord] = rev
                ch, bi = coord
                pcm = self.payload(ch, bi, rev, seed=(rev * 13 + bi) & 255)
                batch.append((ch, bi * BLOCK, rev, pcm))
                total_written += len(pcm)
            statuses = self.archive.put(batch)
            self.assertTrue(all(s == 'ok' for s in statuses))
            used = self.logical_size(self.dir)
            self.assertLessEqual(
                used, self.space_cap(),
                f'round {round_index}: {used} > {self.space_cap()}')
        # Retained snapshot still reads revision-1 originals.
        self.assertEqual(retained.read(2), original)
        retained.close()
        self.assertGreater(total_written, 0)

    def test_one_writer_two_readers_concurrent(self):
        self.provision_all()
        errors = []
        stop = threading.Event()

        def reader(seed):
            try:
                reader_archive = CaptureArchive.open(self.dir)
                while not stop.is_set():
                    snap = reader_archive.snapshot()
                    for cue in (1, 2, 3, 5):
                        data = snap.read(cue)
                        region = next(r for r in self.regions if r.cue == cue)
                        self.assertEqual(len(data),
                                         region.frame_count * 2 * self.width)
                    snap.close()
            except Exception as exc:  # pragma: no cover
                errors.append((seed, exc))

        readers = [threading.Thread(target=reader, args=(i,)) for i in (1, 2)]
        for thread in readers:
            thread.start()

        revision = 1
        for _ in range(10):
            revision += 1
            batch = [(0, bi * BLOCK, revision,
                      self.payload(0, bi, revision, seed=revision))
                     for bi in range(self.block_count)]
            self.archive.put(batch)
        stop.set()
        for thread in readers:
            thread.join(timeout=10)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_space_after_rejection_and_killed_style_leftover(self):
        self.provision_all()
        # A rejected conflicting batch stages and discards temps.
        with self.assertRaises(WaveError):
            self.archive.put([(0, 0, 1, b'\x00' * (BLOCK * self.width))])
        self.assertLessEqual(self.logical_size(self.dir), self.space_cap())
        # Simulate a killed writer's staged temp left in the directory.
        leftover = self.dir / '.tmp-killed-writer'
        leftover.write_bytes(b'x' * (BLOCK * self.width))
        self.assertLessEqual(self.logical_size(self.dir),
                             self.space_cap())
        # The next commit reaps the stale temp and stays within budget.
        self.archive.put([(0, BLOCK, 2, self.payload(0, 1, 2, seed=1))])
        self.assertFalse(leftover.exists())
        self.assertLessEqual(self.logical_size(self.dir), self.space_cap())


if __name__ == '__main__':
    unittest.main(verbosity=2)
