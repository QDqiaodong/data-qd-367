"""Acceptance run for CaptureArchive protected mode (single-block redundancy).

Drives the scenario from the task brief on a stereo 16-bit 48 kHz recording
(~4 MiB of interleaved PCM, 256 stripes of 4096 frames):

  * the archive is created with ``protected=True`` (2 channels) and fully
    provisioned; a long-lived old snapshot pins revision 1 + generation-1
    stripe protection for every stripe;
  * an equal-length value corruption of one LEFT original block inside a
    cross-block cue is recovered byte-exact by the old snapshot, while the
    RIGHT channel's legal correction is committed (duplicate retransmits are
    judged against the confirmed bytes, conflicts rejected);
  * a collector subprocess is SIGKILLed after a correction has reached disk
    staging but before receipt; reopening verifies revisions and the
    recoverable bytes; a second kill lands inside the commit window after new
    block + protection files are published but before the manifest replace
    (library crash hook), and reopen still converges to the old batch;
  * the left channel is corrected, the old block pinned by the old snapshot
    is corrupted again, and old/new snapshot interleaved bytes are compared;
  * the same 32 left coordinates are corrected 81 rounds (> 20 MiB of sample
    payload) while the old snapshot stays alive; the logical directory size
    (inode-deduplicated) is checked against
    ``confirmed PCM + one-channel PCM per complete stripe + 10 MiB`` after
    every batch and after an additional mid-loop force-stop;
  * two current blocks of one complete stripe are corrupted: reads reject
    with ``unrecoverable``, a batch smuggling a healthy-stripe correction is
    rejected whole (nothing applied, temps removed), and healthy/adjacent
    cues keep returning the original bytes;
  * a one-writer/two-reader-process concurrency phase runs on a second
    protected fixture, plus a reader heap check.
"""
import json
import multiprocessing as mp
import os
import random
import struct
import tempfile
import time
import tracemalloc
from pathlib import Path

from wave_cues import CAPTURE_BLOCK_FRAMES, CaptureArchive, Region, WaveError

CHANNELS = 2
BITS = 16
WIDTH = BITS // 8
RATE = 48000
BLOCK = CAPTURE_BLOCK_FRAMES
TOTAL_FRAMES = 1 << 20                       # 1,048,576 frames -> 256 stripes
BLOCK_BYTES = BLOCK * WIDTH                  # 8192 per channel block
MIB = 1024 * 1024
SPACE_HEADROOM = 10 * MIB

CROSS_CUE = 10
HEALTHY_CUE = 20
S200_CUE = 21
BAD_CUE = 30
NEAR_CUE = 40
REGIONS = [
    Region(CROSS_CUE, 4000, 300, 'cross'),        # stripes 0 and 1
    Region(HEALTHY_CUE, 170 * BLOCK + 200, 400, 'healthy'),  # stripe 170
    Region(S200_CUE, 200 * BLOCK + 100, 200, 'stripe-200'),
    Region(BAD_CUE, 150 * BLOCK + 100, 200, 'double-bad'),   # stripe 150
    Region(NEAR_CUE, 151 * BLOCK + 100, 200, 'adjacent'),    # stripe 151
]

RIGHT0_V2_SALT = 102
LEFT0_V2_SALT = 404
CRASH_STRIPE = 200
CRASH_SALT = 303
MIDKILL_STRIPE = 60
MIDKILL_SALT = 505
BAD_STRIPE = 150
NEAR_STRIPE = 151
HEALTHY_STRIPE = 170


# --------------------------------------------------------------------------- helpers

def block_payload(channel, block_index, revision, total_frames=TOTAL_FRAMES,
                  width=WIDTH, salt=0):
    first = block_index * BLOCK
    last = min(first + BLOCK, total_frames)
    length = (last - first) * width
    return bytes(
        (salt + channel * 131 + block_index * 17 + revision * 7
         + index * 5) & 0xFF
        for index in range(length)
    )


def block_tuple(channel, block_index, revision, payload):
    return channel, block_index * BLOCK, revision, payload


def damage_equal_length(path, seed):
    """Mutate bytes in place without changing the file length."""
    data = bytearray(Path(path).read_bytes())
    rng = random.Random(seed)
    for _ in range(len(data) // 32 + 1):
        pos = rng.randrange(len(data))
        data[pos] ^= rng.randrange(1, 256)
    Path(path).write_bytes(bytes(data))


def directory_logical_size(path):
    """Sum regular-file logical lengths, counting each inode once."""
    seen_inodes = set()
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            stat_result = os.stat(os.path.join(root, name))
            if stat_result.st_ino in seen_inodes:
                continue
            seen_inodes.add(stat_result.st_ino)
            total += stat_result.st_size
    return total


def space_cap(directory, channels=CHANNELS, total_frames=TOTAL_FRAMES,
              width=WIDTH):
    manifest = json.loads((Path(directory) / 'manifest.json').read_text())
    confirmed_pcm = sum(entry['bytes'] for entry in manifest['blocks'])
    stripes = {}
    for entry in manifest['blocks']:
        stripes.setdefault(entry['block'], set()).add(entry['channel'])
    parity_bytes = 0
    for stripe, channel_set in stripes.items():
        if len(channel_set) == channels:
            first = stripe * BLOCK
            last = min(first + BLOCK, total_frames)
            parity_bytes += (last - first) * width
    return confirmed_pcm + parity_bytes + SPACE_HEADROOM


def check_space(directory, label, **kwargs):
    used = directory_logical_size(directory)
    cap = space_cap(directory, **kwargs)
    assert used <= cap, (
        f'space violation at {label}: {used / MIB:.2f} MiB > '
        f'cap {cap / MIB:.2f} MiB')
    print(f'  space[{label}] {used / MIB:6.2f} MiB <= cap '
          f'{cap / MIB:6.2f} MiB')
    return used, cap


def render_region(region, revisions=None, overrides=None,
                  total_frames=TOTAL_FRAMES, channels=CHANNELS, width=WIDTH):
    """Render expected interleaved bytes from deterministic payloads."""
    revisions = revisions or {}
    overrides = overrides or {}
    out = bytearray(region.frame_count * channels * width)
    first_block = region.first_frame // BLOCK
    end_block = (region.first_frame + region.frame_count - 1) // BLOCK
    region_end = region.first_frame + region.frame_count
    stride = channels * width
    for bi in range(first_block, end_block + 1):
        bf = bi * BLOCK
        bl = min(bf + BLOCK, total_frames)
        lo = max(region.first_frame, bf)
        hi = min(region_end, bl)
        for ch in range(channels):
            rev = revisions.get((ch, bi), 1)
            data = overrides.get((ch, bi, rev),
                                 block_payload(ch, bi, rev, total_frames,
                                               width, salt=0))
            offset = (lo - bf) * width
            chunk = data[offset:offset + (hi - lo) * width]
            out_frame = lo - region.first_frame
            start = (out_frame * channels + ch) * width
            for frame in range(hi - lo):
                position = start + frame * stride
                out[position:position + width] = \
                    chunk[frame * width:(frame + 1) * width]
    return bytes(out)


def pausing_iter(items, gate, pause_after_index=0):
    for index, item in enumerate(items):
        yield item
        if index == pause_after_index:
            gate.wait()


# ----------------------------------------------------------------- subprocess workers

def gate_writer_main(directory, gate, specs):
    """Collector worker: run a batch that blocks after the first input."""
    archive = CaptureArchive.open(directory)
    items = [
        block_tuple(ch, bi, rev,
                    block_payload(ch, bi, rev, salt=salt))
        for ch, bi, rev, salt in specs
    ]
    archive.put(pausing_iter(items, gate, 0))


def crash_commit_worker(directory, channel, stripe, revision, salt, point):
    """Commit one correction with a deterministic SIGKILL at a crash window."""
    os.environ['WAVE_CUES_CAPTURE_CRASH'] = point
    archive = CaptureArchive.open(directory)
    pcm = block_payload(channel, stripe, revision, salt=salt)
    archive.put([block_tuple(channel, stripe, revision, pcm)])


CONC_TOTAL = 200_000
CONC_REGION = Region(5, 100, 200, 'conc')


def conc_writer_main(directory, stop, ready):
    archive = CaptureArchive.open(directory)
    block_count = (CONC_TOTAL + BLOCK - 1) // BLOCK
    ready.put('go')
    revision = 1
    while not stop.is_set():
        revision += 1
        batch = [
            block_tuple(0, bi, revision,
                        block_payload(0, bi, revision,
                                      total_frames=CONC_TOTAL, salt=revision))
            for bi in range(min(32, block_count))
        ]
        try:
            archive.put(batch)
        except WaveError:
            continue
    archive.close()
    ready.put('writer-stopped')


def conc_reader_main(directory, stop, results, seed):
    archive = CaptureArchive.open(directory)
    rounds = 0
    try:
        while not stop.is_set() and rounds < 30:
            started = time.monotonic()
            snap = archive.snapshot()
            try:
                data = snap.read(CONC_REGION.cue)
            finally:
                snap.close()
            elapsed = time.monotonic() - started
            assert elapsed < 2.0, f'reader {seed} took {elapsed:.2f}s'
            assert len(data) == CONC_REGION.frame_count * CHANNELS * WIDTH
            rounds += 1
    finally:
        archive.close()
    results.put((seed, rounds))


# ----------------------------------------------------------------------- main

def main():
    ctx = mp.get_context('spawn')
    work = Path(tempfile.mkdtemp(prefix='capture-protected-'))
    directory = work / 'recording'
    directory.mkdir()
    keep = bool(os.environ.get('ACCEPTANCE_KEEP_DIR'))
    try:
        # ------------------------------------------------------------ provision
        archive = CaptureArchive.create(
            directory, CHANNELS, BITS, RATE, TOTAL_FRAMES, REGIONS,
            protected=True)
        block_count = (TOTAL_FRAMES + BLOCK - 1) // BLOCK
        assert block_count == 256
        initial = [
            block_tuple(ch, bi, 1, block_payload(ch, bi, 1))
            for bi in range(block_count) for ch in range(CHANNELS)
        ]
        for start in range(0, len(initial), 32):
            statuses = archive.put(initial[start:start + 32])
            assert set(statuses) == {'ok'}, statuses
        used, cap = check_space(directory, 'provisioned')
        prot_files = list(directory.glob('prot-*.par'))
        assert len(prot_files) == block_count
        print(f'provisioned {len(initial)} protected blocks + '
              f'{len(prot_files)} stripe parities')

        # The retained old snapshot pins revision 1 + generation 1 everywhere.
        old = archive.snapshot()
        cross_orig = old.read(CROSS_CUE)
        healthy_orig = old.read(HEALTHY_CUE)
        s200_orig = old.read(S200_CUE)
        bad_orig = old.read(BAD_CUE)
        near_orig = old.read(NEAR_CUE)
        assert len(cross_orig) == 300 * CHANNELS * WIDTH
        check_space(directory, 'old-snapshot-open')

        # ---------------- Phase 1: one left block equal-length corruption ---
        left0_name = f'b00-{0:08x}-r{1:08x}.pcm'
        left0_path = directory / left0_name
        assert left0_path.read_bytes() == block_payload(0, 0, 1)
        damage_equal_length(left0_path, seed=0x1111)
        assert left0_path.stat().st_size == BLOCK_BYTES  # same length
        assert old.read(CROSS_CUE) == cross_orig, \
            'old snapshot must recover the equal-length damaged left block'
        assert old.read(HEALTHY_CUE) == healthy_orig
        print('Phase 1a: old snapshot recovered equal-length corrupted '
              'left block 0')

        # The right channel of the same stripe may still be corrected.
        right0_v2 = block_payload(1, 0, 2, salt=RIGHT0_V2_SALT)
        statuses = archive.put([block_tuple(1, 0, 2, right0_v2)])
        assert statuses == ('ok',), statuses
        check_space(directory, 'right-correction-commit')

        # Same-version retransmit of the new right bytes -> duplicate.
        assert archive.put(
            [block_tuple(1, 0, 2, right0_v2)]) == ('duplicate',)
        # Retransmitting the ORIGINAL left revision-1 bytes while its file is
        # still corrupted is a duplicate judged on confirmed (recovered) bytes.
        left0_orig = block_payload(0, 0, 1)
        assert archive.put(
            [block_tuple(0, 0, 1, left0_orig)]) == ('duplicate',)
        # Same revision with different bytes is a conflict and changes nothing.
        before_conflict = directory_logical_size(directory)
        try:
            archive.put([block_tuple(0, 0, 1, b'\x2B' * BLOCK_BYTES)])
        except WaveError as exc:
            assert 'conflicting' in str(exc)
        else:
            raise AssertionError('same-revision conflict must be rejected')
        assert directory_logical_size(directory) == before_conflict
        print('Phase 1b: right correction committed; duplicate-by-confirmed '
              'and conflict rules hold under damage')

        fresh1 = archive.snapshot()
        cross_after_right = fresh1.read(CROSS_CUE)
        expected_after_right = render_region(
            next(r for r in REGIONS if r.cue == CROSS_CUE),
            revisions={(1, 0): 2},
            overrides={(1, 0, 2): right0_v2})
        assert cross_after_right == expected_after_right
        fresh1.close()

        # ---------------- Phase 2: SIGKILL a batch paused after disk write --
        gate = ctx.Event()
        gate.clear()
        specs = [(0, 1, 2, 101), (1, 1, 2, 102)]
        worker = ctx.Process(
            target=gate_writer_main,
            args=(str(directory), gate, specs))
        worker.start()
        time.sleep(2.0)
        assert worker.is_alive(), 'gate worker should be blocked on the gate'
        assert any(directory.glob('.tmp-*')), 'first payload should be staged'
        worker.kill()
        worker.join(timeout=5)
        assert not worker.is_alive() and worker.exitcode is not None and \
            worker.exitcode < 0
        check_space(directory, 'after-gate-kill')

        # Reopen: the killed batch never committed; versions and recoverable
        # bytes must match the pre-kill state.
        reopened = CaptureArchive.open(directory)
        manifest = json.loads((directory / 'manifest.json').read_text())
        for ch, bi in ((0, 1), (1, 1)):
            entry = [e for e in manifest['blocks']
                     if e['channel'] == ch and e['block'] == bi][0]
            assert entry['revision'] == 1, (ch, bi, entry)
        reopen_snap = reopened.snapshot()
        assert reopen_snap.read(CROSS_CUE) == cross_after_right
        assert old.read(CROSS_CUE) == cross_orig
        reopen_snap.close()
        print('Phase 2: hard-killed staged batch left old state; reopen '
              'versions and recoverable bytes consistent')

        # ---------------- Phase 3: kill inside the commit window -------------
        crash_pcm = block_payload(0, CRASH_STRIPE, 2, salt=CRASH_SALT)
        crash_worker = ctx.Process(
            target=crash_commit_worker,
            args=(str(directory), 0, CRASH_STRIPE, 2, CRASH_SALT,
                  'before-manifest'))
        crash_worker.start()
        crash_worker.join(timeout=30)
        assert crash_worker.exitcode == -9, crash_worker.exitcode
        check_space(directory, 'after-commit-window-kill')
        # New block + protection files may be orphaned on disk, but the
        # manifest still names revision 1 / generation 1 for stripe 200.
        manifest = json.loads((directory / 'manifest.json').read_text())
        entry200 = [e for e in manifest['blocks']
                    if e['channel'] == 0 and e['block'] == CRASH_STRIPE][0]
        assert entry200['revision'] == 1
        rec200 = manifest['protection']['stripes'][str(CRASH_STRIPE)]
        assert rec200['gen'] == 1
        # Reopen reads the old batch by the same recovery rules.
        chk2 = CaptureArchive.open(directory)
        chk2_snap = chk2.snapshot()
        assert chk2_snap.read(CROSS_CUE) == cross_after_right
        assert chk2_snap.read(S200_CUE) == s200_orig
        chk2_snap.close()
        # Complete the intended correction through the reopened writer:
        # orphaned files are reclaimed/replaced and protection stays coherent.
        statuses = chk2.put(
            [block_tuple(0, CRASH_STRIPE, 2, crash_pcm)])
        assert statuses == ('ok',), statuses
        s200_view = chk2.snapshot()
        expected_s200 = render_region(
            next(r for r in REGIONS if r.cue == S200_CUE),
            revisions={(0, CRASH_STRIPE): 2},
            overrides={(0, CRASH_STRIPE, 2): crash_pcm})
        assert s200_view.read(S200_CUE) == expected_s200
        s200_view.close()
        check_space(directory, 'crash-batch-completed')
        print('Phase 3: commit-window kill converges to old batch; '
              're-submitted batch commits with valid protection')
        writer = chk2  # main writer for all remaining mutations

        # ---------------- Phase 4: correct left 0, re-damage old block -------
        left0_v2 = block_payload(0, 0, 2, salt=LEFT0_V2_SALT)
        assert writer.put([block_tuple(0, 0, 2, left0_v2)]) == ('ok',)
        # The old snapshot still references the corrupted revision-1 file.
        damage_equal_length(left0_path, seed=0x7777)
        assert old.read(CROSS_CUE) == cross_orig, \
            'old snapshot must keep serving the original after re-damage'
        new_view = writer.snapshot()
        cross_new = new_view.read(CROSS_CUE)
        expected_cross_new = render_region(
            next(r for r in REGIONS if r.cue == CROSS_CUE),
            revisions={(0, 0): 2, (1, 0): 2},
            overrides={(0, 0, 2): left0_v2, (1, 0, 2): right0_v2})
        assert cross_new == expected_cross_new
        # Compare the interleaved bytes of the old and new views directly.
        old_bytes = old.read(CROSS_CUE)
        new_bytes = new_view.read(CROSS_CUE)
        assert old_bytes == cross_orig
        assert new_bytes == expected_cross_new
        diff_frames = sum(
            1 for frame in range(300)
            if old_bytes[frame * 4:frame * 4 + 4]
            != new_bytes[frame * 4:frame * 4 + 4])
        assert diff_frames > 0
        # Frames from block 1 (output frames 96..299) are unchanged.
        assert old_bytes[96 * 4:] == new_bytes[96 * 4:]
        print(f'Phase 4: old/new snapshots differ in {diff_frames} '
              f'interleaved frames (block-0 portion only); old stays original')
        new_view.close()
        check_space(directory, 'left0-corrected-redamaged')

        # ------------- Phase 5: 81 rounds over the same 32 coordinates -------
        manifest = json.loads((directory / 'manifest.json').read_text())
        revisions = {
            (entry['channel'], entry['block']): entry['revision']
            for entry in manifest['blocks']
        }
        coords = [(0, bi) for bi in range(32)]
        total_written = 0
        peak_used = 0
        midkill_done = False
        # 81 rounds * 32 blocks * 8192 bytes = 20.25 MiB (> 20 MiB).
        rounds_total = 81
        phase_started = time.monotonic()
        for round_index in range(1, rounds_total + 1):
            batch = []
            for ch, bi in coords:
                rev = revisions[(ch, bi)] + 1
                revisions[(ch, bi)] = rev
                pcm = block_payload(ch, bi, rev, salt=(rev * 13 + bi) & 255)
                batch.append(block_tuple(ch, bi, rev, pcm))
                total_written += len(pcm)
            statuses = writer.put(batch)
            assert set(statuses) == {'ok'}, statuses
            used, _cap = check_space(directory, f'correction-round-{round_index}')
            peak_used = max(peak_used, used)
            if round_index % 10 == 0:
                print(f'  correction round {round_index}/{rounds_total} '
                      f'elapsed {time.monotonic() - phase_started:.1f}s')

            # One extra force-stop mid-loop on a coordinate outside the group.
            if round_index == 40 and not midkill_done:
                midkill_done = True
                gate2 = ctx.Event()
                gate2.clear()
                specs2 = [(1, MIDKILL_STRIPE, 2, MIDKILL_SALT)]
                mw = ctx.Process(
                    target=gate_writer_main,
                    args=(str(directory), gate2, specs2))
                mw.start()
                time.sleep(1.5)
                assert mw.is_alive()
                mw.kill()
                mw.join(timeout=5)
                assert not mw.is_alive()
                check_space(directory, 'mid-loop-kill')
                # The staged temp is still on disk for the next commit's GC.
                assert any(directory.glob('.tmp-*'))

        assert total_written > 20 * MIB, total_written
        print(f'Phase 5: {rounds_total} rounds, {total_written / MIB:.2f} MiB '
              f'sample payload written in {time.monotonic() - phase_started:.1f}s; '
              f'peak logical dir {peak_used / MIB:.2f} MiB')
        assert old.read(CROSS_CUE) == cross_orig, \
            'retained snapshot must survive the correction storm'

        # Last batch is recognized as duplicate ...
        last_batch = []
        for ch, bi in coords:
            rev = revisions[(ch, bi)]
            last_batch.append(block_tuple(
                ch, bi, rev,
                block_payload(ch, bi, rev, salt=(rev * 13 + bi) & 255)))
        assert set(writer.put(last_batch)) == {'duplicate'}
        # ... and a conflicting batch is rejected with cleanup + budget.
        conflict_rev = revisions[(0, 0)]
        try:
            writer.put([block_tuple(0, 0, conflict_rev,
                                    b'\x5A' * BLOCK_BYTES)])
        except WaveError as exc:
            assert 'conflicting' in str(exc)
        else:
            raise AssertionError('conflict after correction storm must fail')
        assert not list(directory.glob('.tmp-*'))
        check_space(directory, 'post-storm-duplicate-conflict')

        # ---------------- Phase 6: two current blocks of one stripe damaged --
        bad_left = directory / f'b00-{BAD_STRIPE:08x}-r00000001.pcm'
        bad_right = directory / f'b01-{BAD_STRIPE:08x}-r00000001.pcm'
        assert bad_left.read_bytes() == block_payload(0, BAD_STRIPE, 1)
        assert bad_right.read_bytes() == block_payload(1, BAD_STRIPE, 1)
        damage_equal_length(bad_left, seed=0x6001)
        damage_equal_length(bad_right, seed=0x6002)

        # The retained old view and a fresh view both reject the bad cue with
        # unrecoverable; the whole read call fails.
        try:
            old.read(BAD_CUE)
        except WaveError as exc:
            assert 'unrecoverable' in str(exc), str(exc)
        else:
            raise AssertionError('double-damaged stripe must be unrecoverable')
        current_view = writer.snapshot()
        try:
            current_view.read(BAD_CUE)
        except WaveError as exc:
            assert 'unrecoverable' in str(exc), str(exc)
        else:
            raise AssertionError('fresh view must reject double damage')

        # A batch touching the bad stripe AND a healthy stripe is rejected
        # whole: the healthy correction must not take effect.
        smuggled = [
            block_tuple(0, BAD_STRIPE, 2,
                        block_payload(0, BAD_STRIPE, 2, salt=606)),
            block_tuple(0, HEALTHY_STRIPE, 2,
                        block_payload(0, HEALTHY_STRIPE, 2, salt=607)),
        ]
        try:
            writer.put(smuggled)
        except WaveError as exc:
            assert 'unrecoverable' in str(exc), str(exc)
        else:
            raise AssertionError('batch touching an unrecoverable stripe '
                                 'must be rejected')
        manifest = json.loads((directory / 'manifest.json').read_text())
        for ch, bi in ((0, BAD_STRIPE), (0, HEALTHY_STRIPE)):
            entry = [e for e in manifest['blocks']
                     if e['channel'] == ch and e['block'] == bi][0]
            assert entry['revision'] == 1, (ch, bi, entry)
        assert not (directory /
                    f'b00-{BAD_STRIPE:08x}-r00000002.pcm').exists()
        assert not (directory /
                    f'b00-{HEALTHY_STRIPE:08x}-r00000002.pcm').exists()
        assert not list(directory.glob('.tmp-*'))
        check_space(directory, 'double-damage-batch-rejection')

        # Healthy and adjacent cues still return the confirmed originals in
        # both the retained and the fresh view.
        assert old.read(HEALTHY_CUE) == healthy_orig
        assert current_view.read(HEALTHY_CUE) == healthy_orig
        assert old.read(NEAR_CUE) == near_orig
        assert current_view.read(NEAR_CUE) == near_orig
        assert old.read(CROSS_CUE) == cross_orig
        expected_near = render_region(
            next(r for r in REGIONS if r.cue == NEAR_CUE))
        assert current_view.read(NEAR_CUE) == expected_near
        print('Phase 6: double-block damage -> unrecoverable read/reject; '
              'healthy and adjacent cues unchanged')
        current_view.close()
        old.close()

        # ---------------- reader heap peak on the protected archive ----------
        reader = CaptureArchive.open(directory)
        tracemalloc.start(25)
        baseline = tracemalloc.get_traced_memory()[1]
        heap_snap = reader.snapshot()
        for cue in (CROSS_CUE, HEALTHY_CUE, S200_CUE, NEAR_CUE):
            heap_snap.read(cue)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        extra_heap = peak - baseline
        heap_snap.close()
        reader.close()
        assert extra_heap < 12 * MIB, extra_heap
        print(f'protected reader extra heap peak: '
              f'{extra_heap / MIB:.2f} MiB (< 12 MiB)')

        # ---------------- one writer + two reader processes, protected ------
        conc_dir = work / 'conc'
        conc_dir.mkdir()
        conc_archive = CaptureArchive.create(
            conc_dir, CHANNELS, BITS, RATE, CONC_TOTAL, [CONC_REGION],
            protected=True)
        conc_bc = (CONC_TOTAL + BLOCK - 1) // BLOCK
        conc_initial = [
            block_tuple(ch, bi, 1,
                        block_payload(ch, bi, 1, total_frames=CONC_TOTAL))
            for bi in range(conc_bc) for ch in range(CHANNELS)
        ]
        for start in range(0, len(conc_initial), 32):
            conc_archive.put(conc_initial[start:start + 32])
        conc_archive.close()

        stop = ctx.Event()
        results = ctx.Queue()
        ready = ctx.Queue()
        wproc = ctx.Process(target=conc_writer_main,
                            args=(str(conc_dir), stop, ready))
        r1 = ctx.Process(target=conc_reader_main,
                          args=(str(conc_dir), stop, results, 1))
        r2 = ctx.Process(target=conc_reader_main,
                          args=(str(conc_dir), stop, results, 2))
        processes = [wproc, r1, r2]
        try:
            wproc.start()
            assert ready.get(timeout=10) == 'go'
            r1.start()
            r2.start()
            r1.join(timeout=120)
            r2.join(timeout=120)
            assert not r1.is_alive() and not r2.is_alive(), 'reader timed out'
            assert r1.exitcode == 0 and r2.exitcode == 0, \
                (r1.exitcode, r2.exitcode)
            got = sorted(results.get(timeout=10) for _ in range(2))
            stop.set()
            wproc.join(timeout=30)
            assert wproc.exitcode == 0, wproc.exitcode
            check_space(conc_dir, 'concurrency-settled',
                        total_frames=CONC_TOTAL)
            conc_check = CaptureArchive.open(conc_dir)
            conc_snap = conc_check.snapshot()
            conc_data = conc_snap.read(CONC_REGION.cue)
            assert len(conc_data) == CONC_REGION.frame_count * CHANNELS * WIDTH
            conc_snap.close()
            conc_check.close()
            print(f'Concurrency phase: reader rounds {got}; '
                  f'one writer + two readers OK')
        finally:
            stop.set()
            for proc in processes:
                if proc.is_alive():
                    proc.terminate()
            for proc in processes:
                proc.join(timeout=10)
                if proc.is_alive():
                    proc.kill()
                    proc.join(timeout=5)

        print('\nCAPTURE PROTECTED ACCEPTANCE PASSED')
        if keep:
            print(f'kept work directory: {work}')
    finally:
        if not keep:
            import shutil
            shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
