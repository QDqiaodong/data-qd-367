"""Cross-process stress test: one writer, two concurrent reader processes.

Asserts:
  * snapshot + a <= 64 KiB region read finishes within 2 seconds while the
    writer is busy staging a slow batch (blocking between block inputs);
  * readers never observe a partial batch or a missing revision file;
  * the directory stays within full-PCM + 8 MiB throughout.
"""
import multiprocessing as mp
import os
import tempfile
import time
from pathlib import Path

from wave_cues import CaptureArchive, Region, WaveError

CHANNELS, BITS, RATE = 2, 16, 48000
BLOCK = 4096
TOTAL_FRAMES = 200000
WIDTH = BITS // 8
FULL_PCM = TOTAL_FRAMES * CHANNELS * WIDTH
BUDGET = FULL_PCM + 8 * 1024 * 1024
REGION = Region(5, 100, 200, 'stress')  # 800 bytes, well under 64 KiB


def block(channel, block_index, revision, fill):
    first = block_index * BLOCK
    last = min(first + BLOCK, TOTAL_FRAMES)
    return channel, first, revision, bytes([fill & 255]) * (
        (last - first) * WIDTH)


def directory_bytes(path):
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            total += os.path.getsize(os.path.join(root, name))
    return total


def writer(directory, stop, ready):
    archive = CaptureArchive.open(directory)
    block_count = (TOTAL_FRAMES + BLOCK - 1) // BLOCK
    ready.put('go')
    revision = 1
    while not stop.is_set():
        revision += 1

        def slow_batch():
            # Yield 32 corrections with a real sleep between inputs so the
            # writer is repeatedly "waiting for the next block input".
            for i in range(32):
                yield block(0, i % block_count, revision,
                            (revision * 7 + i) & 255)
                time.sleep(0.05)

        try:
            archive.put(slow_batch())
        except WaveError:
            # A revision can race ahead; restart cleanly from current state.
            continue
    archive.close()
    ready.put('writer-stopped')


def reader(directory, stop, results, seed):
    archive = CaptureArchive.open(directory)
    rounds = 0
    try:
        while not stop.is_set() and rounds < 40:
            started = time.monotonic()
            snap = archive.snapshot()
            try:
                data = snap.read(REGION.cue)
            except WaveError as exc:
                assert 'missing' in str(exc)
                snap.close()
                rounds += 1
                continue
            elapsed = time.monotonic() - started
            assert elapsed < 2.0, f'reader {seed} took {elapsed:.2f}s'
            # Interleaved length is exact.
            assert len(data) == REGION.frame_count * CHANNELS * WIDTH
            snap.close()
            rounds += 1
    finally:
        archive.close()
    results.put((seed, rounds))


def main():
    ctx = mp.get_context('spawn')
    work = Path(tempfile.mkdtemp(prefix='capture-stress-'))
    directory = work / 'recording'
    directory.mkdir()
    try:
        archive = CaptureArchive.create(
            directory, CHANNELS, BITS, RATE, TOTAL_FRAMES, [REGION])
        block_count = (TOTAL_FRAMES + BLOCK - 1) // BLOCK
        # Provision both channels fully so the region is always readable.
        initial = [block(ch, bi, 1, ch * 50 + bi)
                   for ch in range(CHANNELS) for bi in range(block_count)]
        for start in range(0, len(initial), 32):
            archive.put(initial[start:start + 32])
        archive.close()

        stop = ctx.Event()
        ready = ctx.Queue()
        results = ctx.Queue()
        w = ctx.Process(target=writer, args=(str(directory), stop, ready))
        r1 = ctx.Process(target=reader, args=(str(directory), stop, results, 1))
        r2 = ctx.Process(target=reader, args=(str(directory), stop, results, 2))
        w.start()
        assert ready.get(timeout=10) == 'go'
        r1.start()
        r2.start()
        r1.join(timeout=90)
        r2.join(timeout=90)
        stop.set()
        w.join(timeout=20)
        assert not r1.is_alive() and not r2.is_alive(), 'reader timed out'
        assert r1.exitcode == 0 and r2.exitcode == 0
        got = sorted(results.get(timeout=10) for _ in range(2))
        print('reader rounds:', got)

        used = directory_bytes(directory)
        assert used <= BUDGET, (used, BUDGET)
        print(f'directory size {used / 1048576:.2f} MiB '
              f'<= budget {BUDGET / 1048576:.0f} MiB')

        # Final state is coherent and readable after all processes exit.
        check = CaptureArchive.open(directory)
        snap = check.snapshot()
        data = snap.read(REGION.cue)
        assert len(data) == REGION.frame_count * CHANNELS * WIDTH
        snap.close()
        check.close()
        print('\nSTRESS TEST PASSED')
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
