"""Cross-process stress for RollingCapture: one writer, two reader processes.

The writer advances a small 128-stripe mono 8-bit window (512 KiB) through
thousands of slides; each reader repeatedly opens fresh current-window views
with a latency budget and keeps one pinned view whose bytes must survive every
slide.  The parent checks the 2 s append/read budgets and the 24-file /
window+8 MiB accounting (inode-deduplicated, including open handles).

Run:  python3 -B stress_rolling.py
"""
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

from acceptance_rolling import disk_accounting
from wave_cues import RollingCapture, Region, WaveError

CHANNELS, BITS, RATE = 1, 8, 8000
STRIDE = CHANNELS * (BITS // 8)
SF = 4096
STRIPE_BYTES = SF * STRIDE
CAPACITY = 128
WINDOW_PCM = CAPACITY * STRIPE_BYTES
FILE_LIMIT = 24
BYTES_LIMIT = WINDOW_PCM + 8 * 1024 * 1024


def stripe_pcm(stripe, stride=STRIDE):
    stripe_bytes = SF * stride
    tile = bytes((i + stripe) & 0xFF for i in range(256))
    return (tile * (stripe_bytes // 256))[:stripe_bytes]


def writer_main(directory, stop, ready, stats):
    cap = RollingCapture.open(directory)
    next_stripe = cap.window()[1] // SF
    ready.put('go')
    worst = 0.0
    count = 0
    while not stop.is_set():
        started = time.monotonic()
        cap.append(next_stripe * SF, stripe_pcm(next_stripe, STRIDE))
        worst = max(worst, time.monotonic() - started)
        next_stripe += 1
        count += 1
    cap.close()
    stats.put((count, worst))
    ready.put('writer-stopped')


def reader_main(directory, stop, results, seed):
    cap = RollingCapture.open(directory)
    rounds = 0
    pinned = None
    try:
        _w0, w1 = cap.window()
        pin_cue = 50 + seed
        pinned = cap.snapshot([Region(pin_cue, w1 - 64, 32, f'pin-{seed}')])
        pinned_bytes = pinned.read(pin_cue)
        worst = 0.0
        while not stop.is_set() and rounds < 60:
            _w0, w1 = cap.window()
            first = w1 - 200
            cue = 90 + seed
            started = time.monotonic()
            view = cap.snapshot([Region(cue, first, 32, None)])
            data = view.read(cue)
            elapsed = time.monotonic() - started
            worst = max(worst, elapsed)
            assert elapsed < 2.0, f'reader {seed} round {rounds}: {elapsed:.2f}s'
            assert len(data) == 32 * STRIDE
            view.close()
            assert pinned.read(pin_cue) == pinned_bytes
            rounds += 1
            time.sleep(0.02)
        results.put((seed, rounds, worst))
    except WaveError as exc:
        results.put((seed, rounds, -1.0, str(exc)))
        raise
    finally:
        if pinned is not None:
            pinned.close()
        cap.close()


def main():
    ctx = mp.get_context('spawn')
    work = Path(tempfile.mkdtemp(prefix='rolling-stress-'))
    directory = work / 'recording'
    directory.mkdir()
    try:
        cap = RollingCapture.create(
            directory, CHANNELS, BITS, RATE, CAPACITY)
        # Prime the window with its first stripes.
        for si in range(4):
            cap.append(si * SF, stripe_pcm(si, STRIDE))
        cap.close()

        stop = ctx.Event()
        ready = ctx.Queue()
        stats = ctx.Queue()
        results = ctx.Queue()
        writer = ctx.Process(target=writer_main,
                              args=(str(directory), stop, ready, stats))
        r1 = ctx.Process(target=reader_main,
                         args=(str(directory), stop, results, 1))
        r2 = ctx.Process(target=reader_main,
                         args=(str(directory), stop, results, 2))
        writer.start()
        assert ready.get(timeout=10) == 'go'
        r1.start()
        r2.start()

        # Mid-run accounting while all processes hold ring handles.
        time.sleep(1.5)
        count, used = disk_accounting(directory, scan_fds=True)
        print(f'mid-run disk: files={count} bytes={used} '
              f'limits=({FILE_LIMIT}, {BYTES_LIMIT})')
        assert count <= FILE_LIMIT and used <= BYTES_LIMIT

        r1.join(timeout=120)
        r2.join(timeout=120)
        assert not r1.is_alive() and not r2.is_alive(), 'reader timed out'
        assert r1.exitcode == 0 and r2.exitcode == 0, \
            (r1.exitcode, r2.exitcode)
        reader_results = sorted(results.get(timeout=10) for _ in range(2))
        print('reader results (seed, rounds, worst_s):', reader_results)
        assert all(item[1] == 60 and item[2] < 2.0 for item in reader_results)

        stop.set()
        assert ready.get(timeout=20) == 'writer-stopped'
        writer.join(timeout=30)
        assert writer.exitcode == 0, writer.exitcode
        written, worst_append = stats.get(timeout=10)
        print(f'writer: {written} stripes, worst append {worst_append * 1000:.1f} ms')
        assert worst_append < 2.0

        count, used = disk_accounting(directory, scan_fds=True)
        print(f'final disk: files={count} logical={used / 1024:.1f} KiB '
              f'limits=({FILE_LIMIT}, {BYTES_LIMIT / 1024 / 1024:.1f} MiB)')
        assert count <= FILE_LIMIT
        assert used <= BYTES_LIMIT

        # Reopen coherence after the stress.
        check = RollingCapture.open(directory)
        w0, w1 = check.window()
        assert w1 > w0 and (w1 - w0) == CAPACITY * SF
        view = check.snapshot([Region(7, w1 - 64, 32, 'end')])
        assert len(view.read(7)) == 32 * STRIDE
        view.close()
        check.close()
        print('\nROLLING STRESS PASSED')
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
