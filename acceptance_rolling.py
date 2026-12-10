"""Acceptance run for RollingCapture: the 12 MiB stereo window scenario.

Drives the scenario from the task brief end to end:
  * 12 MiB dual-channel (stereo 16-bit) rolling window -> capacity 768
    4096-frame interleaved stripes (16 KiB each);
  * select two frames on each side of the first 4096-frame boundary and keep
    the view; after the window first slides, a fresh view of the same interval
    fails with ``expired``;
  * the retained view adds the originally selected frames plus still-window
    adjacent frames; extending one more unselected expired frame left fails
    and leaves the view unchanged;
  * the writer is SIGKILLed after the next stripe's ring write but before the
    manifest receipt; disk limits are checked before reopen; reopen verifies
    both window ends and the original-content retry continues; a second kill
    lands after the commit and converges to the advanced window + duplicate;
  * the retained view stays alive while at least two full windows are written;
    every post-full append is timed (< 2 s) and both disk caps are checked;
    original and added annotations stay byte-exact; a fresh view reads only
    the current window;
  * one writer process works alongside two independent reader processes,
    including a reader-held view that survives window slides.

Run:  python3 -B acceptance_rolling.py
Set KEEP_ROLLING_DIR=1 to retain the temporary directory for inspection.
"""
import multiprocessing as mp
import os
import stat
import tempfile
import time
from pathlib import Path

from wave_cues import RollingCapture, Region, WaveError

CHANNELS = 2
BITS = 16
RATE = 48000
STRIPE_FRAMES = 4096
WIDTH = BITS // 8
STRIDE = CHANNELS * WIDTH                 # 4 bytes per interleaved frame
STRIPE_BYTES = STRIPE_FRAMES * STRIDE     # 16 KiB
WINDOW_BYTES = 12 * 1024 * 1024           # the acceptance window is 12 MiB
CAPACITY = WINDOW_BYTES // STRIPE_BYTES  # 768 stripes
assert CAPACITY == 768
DISK_FILE_LIMIT = 24
DISK_BYTES_LIMIT = WINDOW_BYTES + 8 * 1024 * 1024

BOUNDARY_CUE = 1
BOUNDARY_FIRST = STRIPE_FRAMES - 2        # frames 4094..4097: two each side
BOUNDARY_COUNT = 4


# ----------------------------------------------------------------- utilities

def stripe_pcm(stripe):
    """Deterministic 16 KiB interleaved stripe; the salt marks its index."""
    tile = bytes((i + stripe) & 0xFF for i in range(256))
    return (tile * (STRIPE_BYTES // 256))[:STRIPE_BYTES]


def boundary_expected():
    return (stripe_pcm(0)[(STRIPE_FRAMES - 2) * STRIDE:
                          STRIPE_FRAMES * STRIDE]
            + stripe_pcm(1)[:2 * STRIDE])


def disk_accounting(directory, scan_fds=True):
    """Return ``(regular_file_count_inode_deduped, logical_bytes)``.

    Walks the dedicated directory and, optionally, every /proc/*/fd handle so
    that deleted-but-still-referenced files count with inode deduplication.
    """
    directory = os.path.abspath(str(directory))
    seen = {}

    def account_stat(st):
        if not stat.S_ISREG(st.st_mode):
            return
        key = (st.st_dev, st.st_ino)
        if key not in seen:
            seen[key] = st.st_size

    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                account_stat(os.stat(os.path.join(root, name)))
            except FileNotFoundError:
                pass

    if scan_fds:
        prefix = directory.rstrip('/') + '/'
        for pid in os.listdir('/proc'):
            if not pid.isdigit():
                continue
            fd_dir = f'/proc/{pid}/fd'
            try:
                fds = os.listdir(fd_dir)
            except OSError:
                continue
            for fd in fds:
                link_path = os.path.join(fd_dir, fd)
                try:
                    target = os.readlink(link_path)
                except OSError:
                    continue
                if target.endswith(' (deleted)'):
                    target = target[:-len(' (deleted)')]
                if target != directory and not target.startswith(prefix):
                    continue
                try:
                    account_stat(os.stat(link_path))
                except OSError:
                    continue
    return len(seen), sum(seen.values())


def assert_disk_limits(directory, label, scan_fds=False):
    count, used = disk_accounting(directory, scan_fds=scan_fds)
    print(f'  disk[{label}] files={count} (limit {DISK_FILE_LIMIT}) '
          f'logical={used / 1048576:.3f} MiB '
          f'(limit {DISK_BYTES_LIMIT / 1048576:.0f} MiB)')
    assert count <= DISK_FILE_LIMIT, (label, count)
    assert used <= DISK_BYTES_LIMIT, (label, used)
    return count, used


def assert_budget_quiet(directory, label):
    """Per-receipt checkpoint: directory walk with inode deduplication."""
    count, used = disk_accounting(directory, scan_fds=False)
    assert count <= DISK_FILE_LIMIT, (label, count)
    assert used <= DISK_BYTES_LIMIT, (label, used)


def timed_append(cap, stripe_index, label, max_seen):
    first = stripe_index * STRIPE_FRAMES
    pcm = stripe_pcm(stripe_index)
    started = time.monotonic()
    status = cap.append(first, pcm)
    elapsed = time.monotonic() - started
    max_seen[0] = max(max_seen[0], elapsed)
    assert status == 'ok', (label, stripe_index, status)
    assert elapsed < 2.0, (label, stripe_index, elapsed)
    return elapsed


# ----------------------------------------------------------------- workers

def crash_writer_main(directory, stripe_index, point, queue):
    """Append one stripe with a deterministic SIGKILL at a crash window."""
    os.environ['WAVE_CUES_ROLLING_CRASH'] = point
    cap = RollingCapture.open(directory)
    cap.append(stripe_index * STRIPE_FRAMES, stripe_pcm(stripe_index))
    queue.put('crash-worker-returned')  # pragma: no cover - killed first


def conc_writer_main(directory, stop, ready, stats):
    cap = RollingCapture.open(directory)
    next_stripe = cap.window()[1] // STRIPE_FRAMES
    ready.put('go')
    worst = 0.0
    count = 0
    while not stop.is_set():
        started = time.monotonic()
        cap.append(next_stripe * STRIPE_FRAMES, stripe_pcm(next_stripe))
        worst = max(worst, time.monotonic() - started)
        next_stripe += 1
        count += 1
    cap.close()
    stats.put((count, worst))
    ready.put('writer-stopped')


def conc_reader_main(directory, stop, results, seed):
    cap = RollingCapture.open(directory)
    rounds = 0
    pinned = None
    try:
        # One long-lived view in this reader process, pinned near the window
        # tail at open time; its bytes must stay exact across slides.
        _w0, w1 = cap.window()
        pin_cue = 100 + seed
        pin_first = w1 - 128
        pinned = cap.snapshot([Region(pin_cue, pin_first, 64, f'pin-{seed}')])
        pinned_bytes = pinned.read(pin_cue)

        while not stop.is_set() and rounds < 40:
            _w0, w1 = cap.window()
            first = w1 - 256
            cue = 200 + seed
            started = time.monotonic()
            view = cap.snapshot([Region(cue, first, 64, None)])
            data = view.read(cue)
            elapsed = time.monotonic() - started
            assert elapsed < 2.0, f'reader {seed} snapshot took {elapsed:.2f}s'
            assert len(data) == 64 * STRIDE
            view.close()
            assert pinned.read(pin_cue) == pinned_bytes
            rounds += 1
            time.sleep(0.01)
    finally:
        if pinned is not None:
            pinned.close()
        cap.close()
    results.put((seed, rounds))


# ----------------------------------------------------------------------- main

def main():
    ctx = mp.get_context('spawn')
    work = Path(tempfile.mkdtemp(prefix='rolling-accept-'))
    directory = work / 'recording'
    directory.mkdir()
    keep = bool(os.environ.get('KEEP_ROLLING_DIR'))
    max_append = [0.0]
    try:
        # ------------------------------------------------------------ provision
        cap = RollingCapture.create(
            directory, CHANNELS, BITS, RATE, CAPACITY)
        assert cap.window() == (0, 0)
        cap.append(0, stripe_pcm(0))
        cap.append(STRIPE_FRAMES * 1, stripe_pcm(1))
        print(f'created 12 MiB stereo window capacity={CAPACITY} '
              f'({STRIPE_BYTES} B/stripe), dir={directory}')

        # --------------------------- select two frames each side of boundary 0
        boundary = Region(
            BOUNDARY_CUE, BOUNDARY_FIRST, BOUNDARY_COUNT,
            'first-boundary')
        old_view = cap.snapshot([boundary])
        original_bytes = old_view.read(BOUNDARY_CUE)
        assert original_bytes == boundary_expected()
        assert old_view.regions == (boundary,)
        print('retained view: frames 4094..4097 around the first boundary '
              f'({len(original_bytes)} interleaved bytes)')

        # ----------------- advance to the first window slide (stripe 768) ---
        for si in range(2, CAPACITY + 1):
            elapsed = timed_append(cap, si, 'first-slide', max_append)
            assert_budget_quiet(directory, f'first-slide-si={si}')
            if si >= CAPACITY - 2:
                assert_disk_limits(directory, f'append-si={si}')
        window_after_first_slide = (STRIPE_FRAMES,
                                    (CAPACITY + 1) * STRIPE_FRAMES)
        assert cap.window() == window_after_first_slide
        assert_disk_limits(directory, 'after-first-slide', scan_fds=True)
        print(f'first slide: window={cap.window()} '
              f'(max append {max_append[0] * 1000:.1f} ms so far)')

        # -------------- a fresh view of the same interval now must fail ----
        fresh_handle = RollingCapture.open(directory)
        try:
            fresh_handle.snapshot(
                [Region(BOUNDARY_CUE, BOUNDARY_FIRST, BOUNDARY_COUNT, None)])
        except WaveError as exc:
            assert 'expired' in str(exc), str(exc)
            print('new view of the boundary interval rejected:', exc)
        else:
            raise AssertionError('expected expired rejection for new view')

        # ------------- old view adds original frames + live neighbours ------
        wider = Region(2, BOUNDARY_FIRST, 8, 'wider-boundary')
        old_view.add(wider)
        wider_expected = (
            stripe_pcm(0)[(STRIPE_FRAMES - 2) * STRIDE:
                          STRIPE_FRAMES * STRIDE]
            + stripe_pcm(1)[:6 * STRIDE])
        assert old_view.read(2) == wider_expected
        # One more frame to the left, never selected and now expired.
        try:
            old_view.add(Region(3, BOUNDARY_FIRST - 1, 10, 'too-left'))
        except WaveError as exc:
            assert 'expired' in str(exc), str(exc)
            print('left extension with unselected expired frame rejected:',
                  exc)
        else:
            raise AssertionError('expected expired add failure')
        # A frame beyond the recorded end is "not recorded".
        w1 = cap.window()[1]
        try:
            old_view.add(Region(4, w1, 8, 'future'))
        except WaveError as exc:
            assert 'not recorded' in str(exc), str(exc)
            print('future add rejected:', exc)
        else:
            raise AssertionError('expected not-recorded add failure')
        # Failed adds left the view exactly as it was.
        assert tuple(r.cue for r in old_view.regions) == (1, 2)
        assert old_view.read(1) == original_bytes
        assert old_view.read(2) == wider_expected
        print('old view add + failed-add atomicity verified; regions order:',
              [r.cue for r in old_view.regions])

        # ---- kill while the next stripe is written but not yet receipt ----
        crash_si = CAPACITY + 1  # stripe 769; its ring slot is the free one
        queue = ctx.Queue()
        worker = ctx.Process(
            target=crash_writer_main,
            args=(str(directory), crash_si, 'after-ring-fsync', queue))
        worker.start()
        worker.join(timeout=20)
        assert not worker.is_alive(), 'crash worker did not die'
        assert worker.exitcode == -9, f'expected SIGKILL, got {worker.exitcode}'
        assert queue.empty()
        print('crash worker SIGKILLed after ring write / before manifest')

        # Disk caps at the kill checkpoint, before any reopen.
        assert_disk_limits(directory, 'after-kill-before-reopen',
                           scan_fds=True)

        # Reopen: the committed state is the complete pre-kill window.
        reopened = RollingCapture.open(directory)
        assert reopened.window() == window_after_first_slide, \
            reopened.window()
        head = reopened.snapshot(
            [Region(20, STRIPE_FRAMES, 2, 'window-head')]).read(20)
        assert head == stripe_pcm(1)[:2 * STRIDE]
        tail_first = (CAPACITY + 1) * STRIPE_FRAMES - 2
        tail = reopened.snapshot(
            [Region(21, tail_first, 2, 'window-tail')]).read(21)
        assert tail == stripe_pcm(CAPACITY)[(STRIPE_FRAMES - 2) * STRIDE:]
        print('reopen verified both window ends (stripe 1 head / stripe 768 tail)')

        # Retry the identical original content: the stripe never committed,
        # so it is a normal ok and recording continues.
        retry_started = time.monotonic()
        retry_status = reopened.append(
            crash_si * STRIPE_FRAMES, stripe_pcm(crash_si))
        retry_elapsed = time.monotonic() - retry_started
        max_append[0] = max(max_append[0], retry_elapsed)
        assert retry_status == 'ok', retry_status
        assert retry_elapsed < 2.0
        assert_budget_quiet(directory, 'crash-retry')
        assert reopened.window() == (
            2 * STRIPE_FRAMES, (CAPACITY + 2) * STRIPE_FRAMES)
        print(f'original-content retry -> {retry_status} '
              f'in {retry_elapsed * 1000:.1f} ms; window advanced one stripe')

        # ---- second kill: after the commit but before the receipt ----------
        commit_crash_si = CAPACITY + 2  # stripe 770
        queue2 = ctx.Queue()
        worker2 = ctx.Process(
            target=crash_writer_main,
            args=(str(directory), commit_crash_si, 'after-commit', queue2))
        worker2.start()
        worker2.join(timeout=20)
        assert not worker2.is_alive()
        assert worker2.exitcode == -9, worker2.exitcode
        assert_disk_limits(directory, 'after-commit-kill', scan_fds=True)
        reopened_b = RollingCapture.open(directory)
        advanced_window = (3 * STRIPE_FRAMES,
                           (CAPACITY + 3) * STRIPE_FRAMES)
        assert reopened_b.window() == advanced_window, reopened_b.window()
        head_b = reopened_b.snapshot(
            [Region(22, 3 * STRIPE_FRAMES, 2, None)]).read(22)
        assert head_b == stripe_pcm(3)[:2 * STRIDE]
        tail_b_first = (CAPACITY + 3) * STRIPE_FRAMES - 2
        tail_b = reopened_b.snapshot(
            [Region(23, tail_b_first, 2, None)]).read(23)
        assert tail_b == stripe_pcm(CAPACITY + 2)[
            (STRIPE_FRAMES - 2) * STRIDE:]
        # The killed-but-committed stripe is now the last confirmed stripe:
        # an identical retry is the protocol duplicate.
        dup_status = reopened_b.append(
            commit_crash_si * STRIPE_FRAMES,
            stripe_pcm(commit_crash_si))
        assert dup_status == 'duplicate', dup_status
        assert_budget_quiet(directory, 'post-commit-duplicate')
        print('post-commit kill reopen: advanced complete window; '
              'same retry -> duplicate')

        # ---- retain the old view while writing >= two full windows --------
        next_si = reopened_b.window()[1] // STRIPE_FRAMES
        assert next_si == CAPACITY + 3
        long_count = 2 * CAPACITY
        for k in range(long_count):
            si = next_si + k
            elapsed = timed_append(reopened_b, si, 'two-windows', max_append)
            assert_budget_quiet(directory, f'long-k={k}')
            if k % 64 == 63:
                assert_disk_limits(directory, f'long-k={k}', scan_fds=False)
            if k % 256 == 255:
                assert_disk_limits(directory, f'long-k={k}', scan_fds=True)
        final_window = reopened_b.window()
        assert final_window == (
            (next_si + long_count - CAPACITY) * STRIPE_FRAMES,
            (next_si + long_count) * STRIPE_FRAMES)
        assert max_append[0] < 2.0, max_append[0]
        assert_disk_limits(directory, 'after-two-windows', scan_fds=True)
        print(f'wrote {long_count} stripes (two full windows); '
              f'worst append {max_append[0] * 1000:.1f} ms (< 2000 ms)')

        # ---- old annotations remain byte-exact after all the sliding -------
        assert old_view.regions == (boundary, wider)
        assert old_view.read(1) == original_bytes
        assert old_view.read(2) == wider_expected
        print('retained cue 1 and added cue 2 still byte-identical')
        old_view.close()

        # ---- a brand-new view sees only the current window ---------------
        final_handle = RollingCapture.open(directory)
        w0, w1 = final_handle.window()
        for label, frame, count, source_si, offset_frames in (
                ('head', w0 + 10, 3, w0 // STRIPE_FRAMES, 10),
                ('middle', (w0 + w1) // 2, 5,
                 ((w0 + w1) // 2) // STRIPE_FRAMES,
                 (((w0 + w1) // 2) % STRIPE_FRAMES)),
                ('tail', w1 - 12, 4, w1 // STRIPE_FRAMES - 1,
                 STRIPE_FRAMES - 12)):
            region = Region(30 + len(label), frame, count, label)
            data = final_handle.snapshot([region]).read(region.cue)
            expected = stripe_pcm(source_si)[
                offset_frames * STRIDE:(offset_frames + count) * STRIDE]
            assert data == expected, label
        try:
            final_handle.snapshot(
                [Region(40, BOUNDARY_FIRST, BOUNDARY_COUNT, None)])
        except WaveError as exc:
            assert 'expired' in str(exc)
            print('final new view rejects the long-expired boundary interval')
        else:
            raise AssertionError('ancient interval must be expired')
        try:
            final_handle.snapshot([Region(41, w1, 8, None)])
        except WaveError as exc:
            assert 'not recorded' in str(exc)
            print('final new view rejects frames beyond the window end')
        else:
            raise AssertionError('future interval must be not recorded')
        final_handle.close()
        cap.close()
        fresh_handle.close()
        reopened.close()
        reopened_b.close()

        # ---- one writer + two independent reader processes ----------------
        stop = ctx.Event()
        ready = ctx.Queue()
        stats = ctx.Queue()
        results = ctx.Queue()
        writer = ctx.Process(
            target=conc_writer_main,
            args=(str(directory), stop, ready, stats))
        r1 = ctx.Process(target=conc_reader_main,
                         args=(str(directory), stop, results, 1))
        r2 = ctx.Process(target=conc_reader_main,
                         args=(str(directory), stop, results, 2))
        writer.start()
        assert ready.get(timeout=10) == 'go'
        r1.start()
        r2.start()
        r1.join(timeout=90)
        r2.join(timeout=90)
        assert not r1.is_alive() and not r2.is_alive(), 'reader timed out'
        assert r1.exitcode == 0 and r2.exitcode == 0, \
            (r1.exitcode, r2.exitcode)
        reader_rounds = sorted(results.get(timeout=10) for _ in range(2))
        stop.set()
        assert ready.get(timeout=20) == 'writer-stopped'
        writer.join(timeout=30)
        assert writer.exitcode == 0, writer.exitcode
        written, worst_writer_append = stats.get(timeout=10)
        assert worst_writer_append < 2.0, worst_writer_append
        assert reader_rounds == [(1, 40), (2, 40)], reader_rounds
        assert_disk_limits(directory, 'after-concurrency', scan_fds=True)
        print(f'concurrency: writer appended {written} stripes with worst '
              f'append {worst_writer_append * 1000:.1f} ms; '
              f'two readers completed {reader_rounds}')

        print('\nROLLING ACCEPTANCE PASSED')
    finally:
        if keep:
            print(f'KEEP_ROLLING_DIR={directory}')
        else:
            import shutil
            shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
