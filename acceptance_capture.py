"""Acceptance run for CaptureArchive (multiprocess crash/concurrent readers).

Scenario from the task brief, on a ~16 MiB stereo 16-bit recording:
  * a normal region and a region missing right-channel samples both cross
    4096-frame block boundaries;
  * a snapshot is kept while a correction+backfill batch pauses between two
    block inputs: a freshly opened view must still read the old samples in
    good time and must still reject the incomplete region;
  * the collector is hard-killed; reopening confirms old samples survive and
    the backfill never partially applied;
  * a clean full run then publishes corrections and the missing block, which
    a reopened archive reads as correctly interleaved PCM;
  * the same 32 coordinates are corrected repeatedly (~20 MiB of payload):
    space stays within full-PCM + 8 MiB at every settled point, the retained
    snapshot keeps the original bytes and its missing-block rejection, while a
    fresh view returns the latest bytes;
  * duplicate batches report 'duplicate' and conflicting batches change
    nothing; the reader process's extra heap peak stays under 12 MiB.
"""
import multiprocessing as mp
import os
import struct
import tempfile
import time
import tracemalloc
from pathlib import Path

from wave_cues import CaptureArchive, Region, WaveError

CHANNELS = 2
BITS = 16
WIDTH = BITS // 8
RATE = 48000
BLOCK = 4096
TOTAL_FRAMES = 1 << 20                       # 1,048,576 frames
FULL_PCM = TOTAL_FRAMES * CHANNELS * WIDTH  # 16 MiB
SPACE_BUDGET = FULL_PCM + 8 * 1024 * 1024

# Region A: complete region crossing a block boundary.
REGION_A = Region(10, 4000, 300, 'normal')
# Region B: frames 14000..14999, spans blocks 3 and 4; right block 3 is
# never delivered in the first phase, so the region is unreadable.
REGION_B = Region(20, 14000, 1000, 'missing-right')
REGIONS = [REGION_A, REGION_B]
MISSING_BLOCK = 3


def payload(fill, frame_count):
    return bytes([fill & 255]) * (frame_count * WIDTH)


def block_tuple(channel, block_index, revision, fill):
    first = block_index * BLOCK
    last = min(first + BLOCK, TOTAL_FRAMES)
    return channel, first, revision, payload(fill, last - first)


def pausing_iter(items, gate, pause_after_index):
    """Yield items, blocking on ``gate`` once after the indexed item."""
    for index, item in enumerate(items):
        yield item
        if index == pause_after_index:
            gate.wait()


def writer_main(directory, mode, gate, ready):
    """Collector process entry point."""
    archive = CaptureArchive.open(directory)

    if mode == 'paused':
        # Correct left block 0 (rev 2) and backfill the missing right block
        # MISSING_BLOCK.  The process is killed while paused between the two
        # staged inputs, before the manifest commit.
        batch = [
            block_tuple(0, 0, 2, 0xA0),
            block_tuple(1, MISSING_BLOCK, 1, 0x77),
        ]
        archive.put(pausing_iter(batch, gate, 0))
        ready.put('paused-batch-committed')
        return

    if mode == 'complete':
        statuses = archive.put([
            block_tuple(0, 0, 2, 0xA0),
            block_tuple(1, MISSING_BLOCK, 1, 0x77),
        ])
        assert statuses == ('ok', 'ok'), statuses
        ready.put('complete-done')
        return

    raise ValueError(mode)


def directory_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def expect_missing(snapshot, cue):
    try:
        snapshot.read(cue)
    except WaveError as exc:
        assert 'missing' in str(exc), str(exc)
        return
    raise AssertionError('expected a missing-block WaveError')


def main():
    ctx = mp.get_context('spawn')
    work = Path(tempfile.mkdtemp(prefix='capture-accept-'))
    directory = work / 'recording'
    directory.mkdir()
    try:
        # ---------------------------------------------------------- provision
        archive = CaptureArchive.create(
            directory, CHANNELS, BITS, RATE, TOTAL_FRAMES, REGIONS)
        block_count = (TOTAL_FRAMES + BLOCK - 1) // BLOCK
        initial = [block_tuple(0, bi, 1, 0x10 + bi)
                   for bi in range(block_count)]
        initial += [block_tuple(1, bi, 1, 0x40 + bi)
                    for bi in range(block_count) if bi != MISSING_BLOCK]
        for start in range(0, len(initial), 32):
            statuses = archive.put(initial[start:start + 32])
            assert set(statuses) == {'ok'}
        print(f'provisioned {len(initial)} of {2 * block_count} mono blocks, '
              f'dir={directory_bytes(directory) / 1048576:.2f} MiB')

        # The retained snapshot pins revision 1 for everything delivered.
        retained = archive.snapshot()
        data_a = retained.read(REGION_A.cue)
        assert len(data_a) == REGION_A.frame_count * CHANNELS * WIDTH
        expect_missing(retained, REGION_B.cue)
        archive.close()

        # ------------------------------------- kill a batch paused mid-flight
        gate = ctx.Event()
        ready = ctx.Queue()
        writer = ctx.Process(
            target=writer_main,
            args=(str(directory), 'paused', gate, ready))
        writer.start()
        gate.clear()
        # Give the writer time to stage the first item and block on the gate.
        time.sleep(2.0)
        assert writer.is_alive(), 'writer should be blocked on the gate'

        # A fresh view while the batch is still in flight: old samples, and
        # the incomplete region still rejected, all within the latency window.
        viewer = CaptureArchive.open(directory)
        started = time.monotonic()
        fresh = viewer.snapshot()
        small = fresh.read(REGION_A.cue)
        elapsed = time.monotonic() - started
        assert small == data_a, 'in-flight batch leaked into a new snapshot'
        expect_missing(fresh, REGION_B.cue)
        assert elapsed < 2.0, f'snapshot/read took {elapsed:.2f}s'
        print(f'concurrent view while writer paused: {elapsed * 1000:.0f} ms')
        viewer.close()

        writer.terminate()
        writer.join(timeout=5)
        assert not writer.is_alive()

        # Reopen: the backfill must not have partially applied, and revision 1
        # of the corrected block must be the only committed state.
        reopened = CaptureArchive.open(directory)
        after_kill = reopened.snapshot()
        assert after_kill.read(REGION_A.cue) == data_a
        expect_missing(after_kill, REGION_B.cue)
        manifest = Path(directory) / 'manifest.json'
        entries = __import__('json').loads(manifest.read_text())['blocks']
        rev_zero = [e for e in entries
                    if e['channel'] == 0 and e['block'] == 0][0]
        assert rev_zero['revision'] == 1, rev_zero
        assert not any(e['channel'] == 1 and e['block'] == MISSING_BLOCK
                       for e in entries)
        after_kill.close()
        print('hard kill: no partial correction or partial new block')

        # ------------------------------------------- clean commit of the batch
        ready2 = ctx.Queue()
        finisher = ctx.Process(
            target=writer_main,
            args=(str(directory), 'complete', gate, ready2))
        finisher.start()
        assert ready2.get(timeout=10) == 'complete-done'
        finisher.join(timeout=10)
        assert finisher.exitcode == 0

        final_view = CaptureArchive.open(directory)
        final_snap = final_view.snapshot()
        b_data = final_snap.read(REGION_B.cue)
        assert len(b_data) == REGION_B.frame_count * CHANNELS * WIDTH
        # Left channel of the region carries its original revision-1 fill;
        # right channel now carries the backfilled 0x77 pattern.
        first_abs = REGION_B.first_frame
        for frame in range(REGION_B.frame_count):
            absolute = first_abs + frame
            bi = absolute // BLOCK
            left, right = struct.unpack_from('<hh', b_data, frame * 4)
            assert left & 255 == (0x10 + bi) & 255
            if bi == MISSING_BLOCK:
                assert right & 255 == 0x77
            else:
                assert right & 255 == (0x40 + bi) & 255
        # Corrected left block 0 now reads 0xA0 in the fresh view.
        a_fresh = final_snap.read(REGION_A.cue)
        assert a_fresh[:2] == bytes([0xA0, 0xA0])
        # The retained snapshot is unaffected and still rejects region B.
        assert retained.read(REGION_A.cue) == data_a
        expect_missing(retained, REGION_B.cue)
        print('clean commit: corrected + backfilled interleaved bytes verified')

        # ---------------- repeated corrections of the same 32 coordinates ---
        coordinates = [(0, bi) for bi in range(32)]
        current_rev = {coord: (2 if coord[1] == 0 else 1)
                       for coord in coordinates}
        total_payload = 0
        for _round in range(80):
            batch = []
            for coord in coordinates:
                next_rev = current_rev[coord] + 1
                current_rev[coord] = next_rev
                ch, bi = coord
                batch.append(block_tuple(
                    ch, bi, next_rev, (next_rev * 13 + bi) & 255))
            statuses = final_view.put(batch)
            assert set(statuses) == {'ok'}
            total_payload += sum(len(item[3]) for item in batch)
            used = directory_bytes(directory)
            assert used <= SPACE_BUDGET, (used, SPACE_BUDGET)
        final_rev = max(current_rev.values())
        print(f'repeated corrections: {total_payload / 1048576:.1f} MiB '
              f'sent, peak dir={directory_bytes(directory) / 1048576:.2f} MiB '
              f'(budget {(SPACE_BUDGET) / 1048576:.0f} MiB)')

        # Duplicate of the last batch is recognized and changes nothing.
        last_batch = [block_tuple(ch, bi, current_rev[(ch, bi)],
                                  (current_rev[(ch, bi)] * 13 + bi) & 255)
                      for ch, bi in coordinates]
        assert set(final_view.put(last_batch)) == {'duplicate'}
        used_before = directory_bytes(directory)

        # A conflicting batch (same revision, different bytes) is rejected and
        # leaves every committed block untouched.
        conflict_rev = current_rev[(0, 0)]
        conflict = [block_tuple(0, 0, conflict_rev, 0x01)]
        try:
            final_view.put(conflict)
        except WaveError:
            pass
        else:
            raise AssertionError('conflicting batch should have failed')
        assert directory_bytes(directory) == used_before
        newest = final_view.snapshot()
        assert newest.read(REGION_A.cue)[:2] == bytes(
            [(current_rev[(0, 0)] * 13) & 255] * 2)
        newest.close()

        # Retained snapshot still serves revision 1 and rejects region B.
        assert retained.read(REGION_A.cue) == data_a
        expect_missing(retained, REGION_B.cue)
        retained.close()
        final_snap.close()
        final_view.close()

        # Reopen once more: latest bytes persist, garbage remains bounded.
        check = CaptureArchive.open(directory)
        snap = check.snapshot()
        assert snap.read(REGION_A.cue)[:2] == bytes(
            [(current_rev[(0, 0)] * 13) & 255] * 2)
        latest_b = snap.read(REGION_B.cue)
        # Region B covers blocks 3 and 4; left block 3 was corrected 37
        # times, everything else kept its revision-1/backfilled content.
        for frame in range(REGION_B.frame_count):
            absolute = REGION_B.first_frame + frame
            bi = absolute // BLOCK
            left, right = struct.unpack_from('<hh', latest_b, frame * 4)
            if bi == MISSING_BLOCK:
                expected_left = (current_rev[(0, bi)] * 13 + bi) & 255
            else:
                expected_left = (0x10 + bi) & 255
            expected_right = 0x77 if bi == MISSING_BLOCK \
                else (0x40 + bi) & 255
            assert left & 255 == expected_left
            assert right & 255 == expected_right
        assert directory_bytes(directory) <= SPACE_BUDGET
        snap.close()
        check.close()
        print('reopen persistence and space budget: OK')

        # --------------------------------------------- reader heap peak check
        reader = CaptureArchive.open(directory)
        tracemalloc.start(25)
        baseline = tracemalloc.get_traced_memory()[1]
        snap = reader.snapshot()
        for region in snap.regions:
            if region.frame_count:
                snap.read(region.cue)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        extra = peak - baseline
        snap.close()
        reader.close()
        assert extra < 12 * 1024 * 1024, extra
        print(f'reader extra heap peak: {extra / 1048576:.2f} MiB (< 12 MiB)')

        print('\nCAPTURE ACCEPTANCE PASSED')
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
