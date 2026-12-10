"""Unit tests for RollingCapture: rolling window, append state machine,
fixed review views with add(), crash-safe reopen and directory budgets."""
import json
import os
import tempfile
import unittest
from pathlib import Path

from wave_cues import (
    ROLLING_MAX_CAPACITY,
    ROLLING_MIN_CAPACITY,
    ROLLING_STRIPE_FRAMES,
    RollingCapture,
    Region,
    WaveError,
)

SF = ROLLING_STRIPE_FRAMES  # 4096


def tile_stripe(stripe, stride):
    """Deterministic per-stripe interleaved bytes (cheap 256-byte tile)."""
    stripe_bytes = SF * stride
    tile = bytes((i + stripe) & 0xFF for i in range(256))
    return (tile * (stripe_bytes // 256))[:stripe_bytes]


class RollingTestBase(unittest.TestCase):
    channels = 1
    bits = 8
    rate = 8000
    capacity = ROLLING_MIN_CAPACITY  # 128 stripes -> 512 KiB mono 8-bit

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name) / 'rolling'
        self.dir.mkdir()
        self.width = self.bits // 8
        self.stride = self.channels * self.width
        self.stripe_bytes = SF * self.stride
        self.cap = RollingCapture.create(
            self.dir, self.channels, self.bits, self.rate, self.capacity)

    def tearDown(self):
        try:
            self.cap.close()
        except Exception:
            pass
        self.tmp.cleanup()

    def pcm(self, stripe):
        return tile_stripe(stripe, self.stride)

    def append_stripes(self, indices):
        for si in indices:
            status = self.cap.append(si * SF, self.pcm(si))
            self.assertEqual(status, 'ok')

    def directory_files(self):
        return [name for name in os.listdir(self.dir)
                if os.path.isfile(self.dir / name)]

    def directory_logical_bytes(self):
        total = 0
        inodes = set()
        for name in self.directory_files():
            st = os.stat(self.dir / name)
            key = (st.st_dev, st.st_ino)
            if key not in inodes:
                inodes.add(key)
                total += st.st_size
        return total


class CreationTests(RollingTestBase):
    def test_create_requires_existing_empty_directory(self):
        missing = Path(self.tmp.name) / 'missing'
        with self.assertRaises(WaveError):
            RollingCapture.create(missing, 1, 8, 8000, 128)
        target = Path(self.tmp.name) / 'nonempty'
        target.mkdir()
        (target / 'sentinel').write_bytes(b'x')
        with self.assertRaises(WaveError):
            RollingCapture.create(target, 1, 8, 8000, 128)

    def test_format_limits(self):
        d = Path(self.tmp.name) / 'fmt'
        d.mkdir()
        for kwargs in (
                dict(channels=0), dict(channels=9), dict(bits=12),
                dict(bits=0), dict(rate=0), dict(rate=-1)):
            params = dict(directory=d, channels=1, bits=8, rate=8000,
                          capacity=128)
            params.update(kwargs)
            with self.assertRaises(WaveError):
                RollingCapture.create(**params)

    def test_capacity_range(self):
        d = Path(self.tmp.name) / 'cap'
        d.mkdir()
        for bad in (ROLLING_MIN_CAPACITY - 1, ROLLING_MAX_CAPACITY + 1,
                    0, -1, True, '128', 1.5):
            with self.assertRaises(WaveError):
                RollingCapture.create(d, 1, 8, 8000, bad)
        RollingCapture.create(d, 1, 8, 8000, ROLLING_MIN_CAPACITY)

    def test_window_64mib_cap(self):
        d = Path(self.tmp.name) / 'big'
        d.mkdir()
        # Stereo 16-bit: a 4096-stripe window is exactly 64 MiB.
        cap = RollingCapture.create(d, 2, 16, 48000, 4096)
        self.assertEqual(
            4096 * SF * 2 * 2, 64 * 1024 * 1024)
        cap.close()
        # Stereo 24-bit at max capacity exceeds 64 MiB.
        d2 = Path(self.tmp.name) / 'toobig'
        d2.mkdir()
        with self.assertRaises(WaveError):
            RollingCapture.create(d2, 2, 24, 48000, 4096)
        # 12 MiB stereo 16-bit acceptance geometry: 768 stripes.
        d3 = Path(self.tmp.name) / 'twelve'
        d3.mkdir()
        cap3 = RollingCapture.create(d3, 2, 16, 48000, 768)
        self.assertEqual(768 * SF * 2 * 2, 12 * 1024 * 1024)
        cap3.close()

    def test_empty_window_and_files(self):
        self.assertEqual(self.cap.window(), (0, 0))
        names = self.directory_files()
        self.assertIn('manifest.json', names)
        self.assertIn('ring.bin', names)
        self.assertIn('.lock', names)
        manifest = json.loads((self.dir / 'manifest.json').read_text())
        self.assertEqual(manifest['format'], 'wave-cues-rolling')
        self.assertEqual(manifest['next'], 0)
        self.assertEqual(manifest['ring_slots'], 129)
        self.assertEqual((self.dir / 'ring.bin').stat().st_size,
                         129 * self.stripe_bytes)

    def test_open_rejects_other_formats_and_corrupt_manifest(self):
        other = Path(self.tmp.name) / 'other'
        other.mkdir()
        (other / 'manifest.json').write_text(
            json.dumps({'format': 'wave-cues-capture', 'version': 1}))
        with self.assertRaises(WaveError):
            RollingCapture.open(other)
        bad = Path(self.tmp.name) / 'bad'
        bad.mkdir()
        (bad / 'manifest.json').write_text('{not json')
        with self.assertRaises(WaveError):
            RollingCapture.open(bad)
        missing = Path(self.tmp.name) / 'nope'
        with self.assertRaises(WaveError):
            RollingCapture.open(missing)

    def test_open_cleans_killed_staging_temps(self):
        (self.dir / '.roll-tmp-deadbeef').write_bytes(b'partial manifest')
        reopened = RollingCapture.open(self.dir)
        self.assertEqual(reopened.window(), (0, 0))
        self.assertFalse(any(n.startswith('.roll-tmp-')
                             for n in os.listdir(self.dir)))
        reopened.close()


class AppendStateMachineTests(RollingTestBase):
    def test_first_stripe_must_start_at_zero_and_validate_input(self):
        with self.assertRaises(WaveError):
            self.cap.append(SF, self.pcm(1))
        with self.assertRaises(WaveError):
            self.cap.append(1, self.pcm(0))
        with self.assertRaises(WaveError):
            self.cap.append(-SF, self.pcm(0))
        with self.assertRaises(WaveError):
            self.cap.append(True, self.pcm(0))
        with self.assertRaises(WaveError):
            self.cap.append(0, b'short')
        with self.assertRaises(WaveError):
            self.cap.append(0, 'not bytes')
        with self.assertRaises(WaveError):
            self.cap.append(0, b'\x00' * (self.stripe_bytes + 1))
        # Nothing committed by the failures.
        self.assertEqual(self.cap.window(), (0, 0))

    def test_frame_limit_2_to_48(self):
        # first_frame == 2^48 is one frame past the legal last stripe end.
        with self.assertRaises(WaveError):
            self.cap.append(1 << 48, self.pcm(0))
        # The legal last boundary is accepted by geometry validation (the
        # empty-sequence rule then rejects it as a non-zero first stripe).
        with self.assertRaises(WaveError):
            self.cap.append((1 << 48) - SF,
                            b'\x00' * self.stripe_bytes)

    def test_sequential_ok_and_window(self):
        self.assertEqual(self.cap.append(0, self.pcm(0)), 'ok')
        self.assertEqual(self.cap.window(), (0, SF))
        self.assertEqual(self.cap.append(SF, self.pcm(1)), 'ok')
        self.assertEqual(self.cap.window(), (0, 2 * SF))

    def test_duplicate_last_stripe(self):
        self.append_stripes([0, 1, 2])
        before = self.directory_logical_bytes()
        self.assertEqual(self.cap.append(2 * SF, self.pcm(2)), 'duplicate')
        self.assertEqual(self.cap.window(), (0, 3 * SF))
        self.assertEqual(self.directory_logical_bytes(), before)
        # The duplicate does not advance the sequence.
        self.assertEqual(self.cap.append(3 * SF, self.pcm(3)), 'ok')
        self.assertEqual(self.cap.window(), (0, 4 * SF))

    def test_same_start_different_content_conflict(self):
        self.append_stripes([0, 1])
        with self.assertRaises(WaveError):
            self.cap.append(SF, b'\x7f' * self.stripe_bytes)
        # State and bytes unchanged: the legal next stripe still commits.
        self.assertEqual(self.cap.window(), (0, 2 * SF))
        self.assertEqual(self.cap.append(2 * SF, self.pcm(2)), 'ok')
        reopened = RollingCapture.open(self.dir)
        view = reopened.snapshot([Region(1, SF, SF, None)])
        self.assertEqual(view.read(1), self.pcm(1))
        view.close()
        reopened.close()

    def test_stale_and_gap_rejections(self):
        self.append_stripes(range(5))
        # Retrying an older confirmed stripe, even byte-identical, is stale.
        with self.assertRaises(WaveError):
            self.cap.append(0, self.pcm(0))
        with self.assertRaises(WaveError):
            self.cap.append(2 * SF, self.pcm(2))
        # Skipping ahead is a gap.
        with self.assertRaises(WaveError):
            self.cap.append(9 * SF, self.pcm(9))
        self.assertEqual(self.cap.window(), (0, 5 * SF))
        # The expected next stripe still works with the original content.
        self.assertEqual(self.cap.append(5 * SF, self.pcm(5)), 'ok')

    def test_failed_append_leaves_confirmed_bytes(self):
        self.append_stripes(range(3))
        ring_before = (self.dir / 'ring.bin').read_bytes()
        manifest_before = (self.dir / 'manifest.json').read_bytes()
        for bad in (
                lambda: self.cap.append(1 * SF, b'\x00' * self.stripe_bytes),
                lambda: self.cap.append(0, self.pcm(0)),
                lambda: self.cap.append(8 * SF, self.pcm(8)),
                lambda: self.cap.append(SF, b'\x01' * self.stripe_bytes)):
            with self.assertRaises(WaveError):
                bad()
        self.assertEqual((self.dir / 'ring.bin').read_bytes(), ring_before)
        self.assertEqual((self.dir / 'manifest.json').read_bytes(),
                         manifest_before)


class WindowSlidingTests(RollingTestBase):
    def test_first_slide_evicts_oldest_stripe(self):
        # Fill the window exactly: 128 stripes -> [0, 128*SF).
        self.append_stripes(range(self.capacity))
        self.assertEqual(self.cap.window(), (0, self.capacity * SF))
        # The next append slides: stripe 0 leaves, stripe 128 enters.
        self.assertEqual(
            self.cap.append(self.capacity * SF, self.pcm(self.capacity)),
            'ok')
        w0, w1 = self.cap.window()
        self.assertEqual((w0, w1),
                         (SF, (self.capacity + 1) * SF))

        reopened = RollingCapture.open(self.dir)
        self.assertEqual(reopened.window(),
                         (SF, (self.capacity + 1) * SF))
        # Window start is stripe 1: its bytes are intact.
        head = reopened.snapshot(
            [Region(1, SF, 4, None)]).read(1)
        self.assertEqual(head, self.pcm(1)[:4 * self.stride])
        # Window end is stripe 128: its bytes are intact.
        tail_region = Region(2, (self.capacity + 1) * SF - 4, 4, None)
        tail = reopened.snapshot([tail_region]).read(2)
        self.assertEqual(
            tail, self.pcm(self.capacity)[(SF - 4) * self.stride:])
        # Stripe 0 is gone from the window: a view there reports expired.
        with self.assertRaises(WaveError) as ctx:
            reopened.snapshot([Region(3, 0, 4, None)])
        self.assertIn('expired', str(ctx.exception))
        reopened.close()

    def test_many_slides_keep_window_contiguous(self):
        total = self.capacity + 50
        self.append_stripes(range(total))
        w0, w1 = self.cap.window()
        self.assertEqual(w0, (total - self.capacity) * SF)
        self.assertEqual(w1, total * SF)
        reopened = RollingCapture.open(self.dir)
        # Both ends and a middle stripe read their exact generator bytes.
        for si in (total - self.capacity, total - 1,
                   total - self.capacity // 2):
            region = Region(si + 1, si * SF + 10, 7, None)
            data = reopened.snapshot([region]).read(region.cue)
            expected = self.pcm(si)[10 * self.stride:(10 + 7) * self.stride]
            self.assertEqual(data, expected)
        reopened.close()


class SnapshotTests(RollingTestBase):
    def _fill_two_boundary_stripes(self):
        self.append_stripes([0, 1])

    def test_snapshot_validation(self):
        self._fill_two_boundary_stripes()
        with self.assertRaises(WaveError):
            self.cap.snapshot([])
        with self.assertRaises(WaveError):
            self.cap.snapshot([Region(i, 0, 1, None) for i in range(9)])
        with self.assertRaises(WaveError):
            self.cap.snapshot('not-a-sequence')
        with self.assertRaises(WaveError):
            self.cap.snapshot([(1, 0, 1, None)])  # not a Region
        with self.assertRaises(WaveError):
            self.cap.snapshot([Region(1, 0, 0, None)])
        with self.assertRaises(WaveError):
            self.cap.snapshot([Region(1, -1, 1, None)])
        with self.assertRaises(WaveError):
            self.cap.snapshot([Region(1, 0, 1, None),
                               Region(1, 10, 1, None)])

    def test_snapshot_returns_exact_interleaved_bytes_and_order(self):
        self._fill_two_boundary_stripes()
        regions = [
            Region(7, 4090, 10, 'cross'),   # frames 4090..4099, stripes 0/1
            Region(9, 100, 20, 'head'),
        ]
        view = self.cap.snapshot(regions)
        self.assertEqual(view.regions, tuple(regions))
        self.assertEqual(
            view.read(7),
            self.pcm(0)[4090 * self.stride:SF * self.stride]
            + self.pcm(1)[:4 * self.stride])
        self.assertEqual(view.read(9),
                         self.pcm(0)[100 * self.stride:120 * self.stride])
        with self.assertRaises(WaveError):
            view.read(1234)
        view.close()
        # Reads after close raise.
        with self.assertRaises(WaveError):
            view.read(7)

    def test_expired_and_not_recorded_messages(self):
        self.append_stripes(range(self.capacity + 1))  # first slide done
        w0, w1 = self.cap.window()
        self.assertEqual(w0, SF)
        # A range reaching into evicted stripe 0.
        with self.assertRaises(WaveError) as ctx:
            self.cap.snapshot([Region(1, SF - 2, 4, None)])
        self.assertIn('expired', str(ctx.exception))
        # A range entirely beyond the recorded end.
        with self.assertRaises(WaveError) as ctx:
            self.cap.snapshot([Region(2, w1, 16, None)])
        self.assertIn('not recorded', str(ctx.exception))
        # The interval classifier itself reports both categories for a range
        # spanning both sides of the window (the view stripe cap prevents a
        # single request from doing so through the public API).
        with self.assertRaises(WaveError) as ctx:
            from wave_cues import _check_range_against_window
            _check_range_against_window(0, w1 + 100, w0, w1)
        message = str(ctx.exception)
        self.assertIn('expired', message)
        self.assertIn('not recorded', message)

    def test_distinct_stripe_cap(self):
        # One region touching 9 stripes is rejected.
        self.append_stripes(range(12))
        with self.assertRaises(WaveError):
            self.cap.snapshot([Region(1, 100, 9 * SF - 100, None)])
        # Exactly 8 stripes across the view is accepted.
        view = self.cap.snapshot(
            [Region(1, 0, 8 * SF, None)])
        self.assertEqual(len(view.regions), 1)
        self.assertEqual(len(view.read(1)), 8 * self.stripe_bytes)
        view.close()
        # Eight single-stripe regions accepted; a ninth stripe union rejected.
        regions = [Region(i + 1, i * SF, SF, None) for i in range(8)]
        view = self.cap.snapshot(regions)
        self.assertEqual(len(view.regions), 8)
        view.close()
        regions = [Region(i + 1, i * SF, SF, None) for i in range(9)]
        with self.assertRaises(WaveError):
            self.cap.snapshot(regions)


class ViewAddTests(RollingTestBase):
    def _retained_boundary_view(self):
        self.append_stripes([0, 1])
        view = self.cap.snapshot(
            [Region(1, SF - 2, 4, 'first-boundary')])
        original = view.read(1)
        expected = (self.pcm(0)[(SF - 2) * self.stride:SF * self.stride]
                    + self.pcm(1)[:2 * self.stride])
        self.assertEqual(original, expected)
        return view, original

    def test_add_in_window_region(self):
        view, original = self._retained_boundary_view()
        new_region = Region(2, 100, 50, 'later')
        self.assertIsNone(view.add(new_region))
        self.assertEqual(view.regions, (
            Region(1, SF - 2, 4, 'first-boundary'), new_region))
        self.assertEqual(view.read(2),
                         self.pcm(0)[100 * self.stride:150 * self.stride])
        self.assertEqual(view.read(1), original)
        view.close()

    def test_add_overlapping_selected_expired_frames(self):
        # The retained view is created around the first boundary while both
        # stripes 0 and 1 are live.
        view, original = self._retained_boundary_view()
        # Advance exactly one slide so stripe 0 (frames < SF) is expired
        # while stripe 1 still lives at the window start.
        self.append_stripes(range(2, self.capacity + 1))
        self.assertEqual(self.cap.window(), (SF, (self.capacity + 1) * SF))
        # The added range re-covers the originally selected frames
        # [SF-2, SF+2) and reaches six frames into still-window stripe 1.
        wider = Region(2, SF - 2, 8, 'wider')
        view.add(wider)
        expected = (
            self.pcm(0)[(SF - 2) * self.stride:SF * self.stride]
            + self.pcm(1)[:6 * self.stride])
        self.assertEqual(view.read(2), expected)
        self.assertEqual(view.read(1), original)
        # Extending one more frame left to an unselected expired frame fails.
        with self.assertRaises(WaveError) as ctx:
            view.add(Region(3, SF - 3, 10, 'too-left'))
        self.assertIn('expired', str(ctx.exception))
        # Failed add changed nothing.
        self.assertEqual([r.cue for r in view.regions], [1, 2])
        self.assertEqual(view.read(2), expected)
        with self.assertRaises(WaveError):
            view.read(3)
        # A future frame is reported not recorded.
        w1 = self.cap.window()[1]
        with self.assertRaises(WaveError) as ctx:
            view.add(Region(4, w1, 8, 'future'))
        self.assertIn('not recorded', str(ctx.exception))
        self.assertEqual([r.cue for r in view.regions], [1, 2])
        view.close()

    def test_add_cue_and_count_limits(self):
        self.append_stripes(range(8))
        regions = [Region(i + 1, i * SF, 10, None) for i in range(8)]
        view = self.cap.snapshot(regions)
        with self.assertRaises(WaveError):
            view.add(Region(1, 1000, 4, None))  # cue 1 already used
        with self.assertRaises(WaveError):
            view.add(Region(9, 1000, 4, None))  # 9th region
        self.assertEqual(len(view.regions), 8)
        with self.assertRaises(WaveError):
            view.add(Region(10, -1, 4, None))
        with self.assertRaises(WaveError):
            view.add(Region(10, 0, 0, None))
        view.close()
        with self.assertRaises(WaveError):
            view.add(Region(11, 0, 4, None))
        with self.assertRaises(WaveError):
            view.read(1)

    def test_add_stripe_cap_includes_existing(self):
        self.append_stripes(range(10))
        view = self.cap.snapshot([Region(1, 0, 4 * SF, None)])  # stripes 0-3
        with self.assertRaises(WaveError):
            # Adds stripes 4..8 -> 9 distinct stripes total.
            view.add(Region(2, 4 * SF, 5 * SF, None))
        self.assertEqual([r.cue for r in view.regions], [1])
        # Adding stripes 4..7 (four more) reaches exactly 8.
        view.add(Region(2, 4 * SF, 4 * SF, None))
        self.assertEqual(len(view.regions), 2)
        view.close()

    def test_view_bytes_survive_ring_slot_reuse(self):
        view, original = self._retained_boundary_view()
        # Reach the first slide and add the overlapping wider region while
        # stripe 1 is still in the window.
        self.append_stripes(range(2, self.capacity + 1))
        view.add(Region(2, SF - 2, 8, None))
        expected = (
            self.pcm(0)[(SF - 2) * self.stride:SF * self.stride]
            + self.pcm(1)[:6 * self.stride])
        self.assertEqual(view.read(2), expected)
        # Write far enough that slot 0 (stripe 0's slot, modulus 129) is
        # reused by stripe 129 and several windows slide past.
        self.append_stripes(range(self.capacity + 1,
                                  self.capacity + 4))
        self.assertGreaterEqual(self.cap.window()[0], 3 * SF)
        # The retained copies are still byte-exact.
        self.assertEqual(view.read(1), original)
        self.assertEqual(view.read(2), expected)
        # Re-reading after two more full windows stays stable.
        self.append_stripes(range(self.capacity + 4,
                                  self.capacity + 4 + 2 * self.capacity))
        self.assertEqual(view.read(1), original)
        self.assertEqual(view.read(2), expected)
        view.close()

    def test_add_assembles_from_retained_blob_when_stripe_expired(self):
        # Snapshot a wide-ish region early, then slide until it is fully gone;
        # adding a sub-range that is all already selected must work from the
        # retained bytes without touching the ring.
        self.append_stripes([0])
        view = self.cap.snapshot([Region(1, 100, 200, None)])
        original = view.read(1)
        self.append_stripes(range(1, self.capacity + 1))
        self.assertEqual(self.cap.window()[0], SF)
        # Region(2) fully inside cue 1's selected frames, now expired.
        view.add(Region(2, 120, 40, None))
        self.assertEqual(view.read(2), original[20 * self.stride:60 * self.stride])
        view.close()


class ReopenAndDurabilityTests(RollingTestBase):
    def test_reopen_keeps_window_and_reads(self):
        self.append_stripes(range(self.capacity + 3))
        w = self.cap.window()
        self.cap.close()
        reopened = RollingCapture.open(self.dir)
        self.assertEqual(reopened.window(), w)
        region = Region(5, w[1] - 16, 8, None)
        data = reopened.snapshot([region]).read(5)
        last_si = w[1] // SF - 1
        self.assertEqual(
            data,
            self.pcm(last_si)[(SF - 16) * self.stride:(SF - 8) * self.stride])
        # Retrying the last confirmed stripe through the reopened handle is
        # the recognized duplicate.
        last_first = last_si * SF
        self.assertEqual(
            reopened.append(last_first, self.pcm(last_si)), 'duplicate')
        # The next stripe continues recording.
        next_si = last_si + 1
        self.assertEqual(
            reopened.append(next_si * SF, self.pcm(next_si)), 'ok')
        self.assertEqual(reopened.window(),
                         (w[0] + SF, w[1] + SF))
        reopened.close()

    def test_commit_survives_close_and_reopen(self):
        self.append_stripes(range(20))
        self.cap.close()
        reopened = RollingCapture.open(self.dir)
        for si in range(20, 40):
            self.assertEqual(reopened.append(si * SF, self.pcm(si)), 'ok')
        reopened.close()
        again = RollingCapture.open(self.dir)
        self.assertEqual(again.window(), (0, 40 * SF))
        again.close()


class BudgetTests(RollingTestBase):
    def test_file_count_and_logical_size_bounds(self):
        # A full window plus one slide and a long tail: only the three
        # persistent files exist and the logical total stays at W + 8 MiB.
        self.append_stripes(range(self.capacity + 30))
        names = self.directory_files()
        self.assertLessEqual(len(names), 24)
        total = self.directory_logical_bytes()
        window_pcm = self.capacity * self.stripe_bytes
        self.assertLessEqual(total, window_pcm + 8 * 1024 * 1024)
        # The ring is the only large file and holds capacity+1 slots.
        ring_size = (self.capacity + 1) * self.stripe_bytes
        self.assertEqual((self.dir / 'ring.bin').stat().st_size, ring_size)


class MultiChannelInterleaveTests(unittest.TestCase):
    def test_three_channel_24bit_interleaving(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        directory = Path(tmp.name) / 'r'
        directory.mkdir()
        channels, bits = 3, 24
        width = bits // 8
        stride = channels * width
        cap = RollingCapture.create(directory, channels, bits, 44100, 128)

        def stripe_with_samples(si):
            buf = bytearray(SF * stride)
            for frame in range(SF):
                absolute = si * SF + frame
                for ch in range(channels):
                    value = ((absolute * 2654435761 + ch * 40503 + si * 97)
                             & 0xFFFFFF)
                    buf[frame * stride + ch * width:
                        frame * stride + ch * width + 3] = \
                        value.to_bytes(3, 'little')
            return bytes(buf)

        pcm0 = stripe_with_samples(0)
        pcm1 = stripe_with_samples(1)
        self.assertEqual(cap.append(0, pcm0), 'ok')
        self.assertEqual(cap.append(SF, pcm1), 'ok')
        view = cap.snapshot([Region(1, SF - 3, 6, 'multi')])
        data = view.read(1)
        self.assertEqual(len(data), 6 * stride)
        expected = pcm0[(SF - 3) * stride:SF * stride] + pcm1[:3 * stride]
        self.assertEqual(data, expected)
        # Decode the three channels of the first returned frame explicitly.
        for ch in range(channels):
            raw = data[ch * width:(ch + 1) * width]
            value = int.from_bytes(raw, 'little')
            absolute = SF - 3
            expected_value = ((absolute * 2654435761 + ch * 40503)
                              & 0xFFFFFF)
            self.assertEqual(value, expected_value)
        view.close()
        cap.close()


if __name__ == '__main__':
    unittest.main(verbosity=2)
