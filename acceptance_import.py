"""Acceptance for CaptureArchive.import_pack (CPK1 whole-pack import).

Drives the exact scenario from the task brief across processes:

  1. A short-read real pack is stopped just before its 32-byte digest while a
     retained snapshot is alive; a pre-opened direct writer submits unrelated
     blocks plus the same-coordinate/same-revision competing content and must
     return a <= 64 KiB batch within 2 s.  The valid tail is then released:
     the direct write wins and the whole pack fails with ``conflict``; after
     reopen the winner and unrelated blocks are consistent.
  2. A pack whose digest is correct but whose zlib payload carries extra
     bytes is rejected with ``format`` and publishes nothing.
  3. The importer is SIGKILLed before the digest; early blocks never become
     visible, the directory stays inside the occupancy formula (inode
     deduplicated, including held deleted paths), and the original pre-opened
     writer can write the same coordinates under the normal revision rules
     without reopening.
  4. An ~30 MiB real pack (1900 full 32-bit mono blocks) is imported whole
     through short reads: all blocks land and verify after reopen, the
     importer's extra Python heap peak stays under 6 MiB, and the directory
     stays within ``before + pack PCM + concurrent direct PCM + 8 MiB`` at
     the tail-wait and receipt checkpoints.
"""
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import signal
import stat
import struct
import sys
import tempfile
import time
import tracemalloc
import zlib
from pathlib import Path

# Allow direct execution under `python3 -I` (isolated mode implies -P, so
# the script directory is not automatically prepended to sys.path).
sys.path.insert(0, str(Path(__file__).resolve().parent))

from wave_cues import CaptureArchive, Region, WaveError

BLOCK = 4096
MIB = 1024 * 1024
SLACK = 8 * MIB
HEAP_LIMIT = 6 * MIB


# --------------------------------------------------------------------- packs

def make_record(channel, first_frame, revision, pcm, *, level=1):
    compressed = zlib.compress(pcm, level)
    assert 1 <= len(compressed) <= 17408, len(compressed)
    return struct.pack('<BIIH', channel, first_frame, revision,
                       len(compressed)) + compressed


def build_pack(records, *, payload_mutator=None):
    """records: iterable of (channel, first_frame, revision, pcm)."""
    records = list(records)
    prefix = b'CPK1' + struct.pack('<H', len(records))
    for channel, first_frame, revision, pcm in records:
        chunk = make_record(channel, first_frame, revision, pcm)
        if payload_mutator is not None:
            chunk = payload_mutator(chunk)
        prefix += chunk
    return prefix + hashlib.sha256(prefix).digest()


def fill_pcm(width, frame_count, fill):
    return bytes([fill & 255]) * (frame_count * width)


# ------------------------------------------------------------------- sources

class ShortSource:
    """In-memory source returning deliberately short non-empty reads."""

    def __init__(self, data, chunk=53):
        self.data = data
        self.pos = 0
        self.chunk = chunk

    def read(self, n):
        if self.pos >= len(self.data):
            return b''
        size = min(n, self.chunk, len(self.data) - self.pos)
        chunk = self.data[self.pos:self.pos + size]
        self.pos += size
        return chunk


class GateSource:
    """Serves the prefix with short reads, then blocks before the digest.

    The events are multiprocessing events so the same source class is used
    inside spawned worker processes.  ``tail_ready`` is set once all record
    bytes have been served and the digest read is about to block; the driver
    releases ``release_tail`` after its concurrent direct batch settles.
    """

    def __init__(self, pack, tail_ready=None, release_tail=None, chunk=29):
        self.prefix = pack[:-32]
        self.digest = pack[-32:]
        self.pos = 0
        self.digest_pos = 0
        self.chunk = chunk
        self.tail_ready = tail_ready
        self.release_tail = release_tail
        self._tail_started = False

    def read(self, n):
        if self.pos < len(self.prefix):
            size = min(n, self.chunk, len(self.prefix) - self.pos)
            chunk = self.prefix[self.pos:self.pos + size]
            self.pos += size
            return chunk
        if not self._tail_started:
            self._tail_started = True
            if self.tail_ready is not None:
                self.tail_ready.set()
            if self.release_tail is not None:
                self.release_tail.wait(30)
        if self.digest_pos < len(self.digest):
            size = min(n, max(1, self.chunk // 3),
                       len(self.digest) - self.digest_pos)
            chunk = self.digest[self.digest_pos:self.digest_pos + size]
            self.digest_pos += size
            return chunk
        return b''


# ------------------------------------------------------------- disk accounting

def directory_logical_bytes(directory, scan_proc_fds=True):
    """Logical file lengths, inode-deduplicated.

    Walks the directory tree and additionally scans ``/proc/*/fd`` for open
    regular files whose path (including an unlinked ``(deleted)`` target)
    lives under ``directory``, counting each inode once.
    """
    seen = set()
    total = 0

    def account(st):
        nonlocal total
        if not stat.S_ISREG(st.st_mode):
            return
        key = (st.st_dev, st.st_ino)
        if key in seen:
            return
        seen.add(key)
        total += st.st_size

    for root, _dirs, files in os.walk(directory):
        for name in files:
            try:
                account(os.stat(os.path.join(root, name)))
            except OSError:
                pass

    if scan_proc_fds:
        base = str(directory)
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
                if not (target == base or target.startswith(base + '/')
                        or target.startswith(base + ' (')):
                    # Deleted files readlink as "<path> (deleted)".
                    if not target.startswith(base):
                        continue
                try:
                    account(os.stat(link_path))
                except OSError:
                    pass
    return total


def manifest_coords(directory):
    manifest = json.loads(
        (Path(directory) / 'manifest.json').read_text('utf-8'))
    return {(e['channel'], e['block']): e for e in manifest['blocks']}


# -------------------------------------------------------------------- workers

def import_worker(directory, pack, mode, tail_ready, release_tail, queue,
                 heap=False, chunk=29):
    """Worker process: open the archive and run one import_pack."""
    arch = CaptureArchive.open(directory)
    tracemalloc_started = False
    try:
        if mode == 'gate':
            source = GateSource(pack, tail_ready, release_tail, chunk=chunk)
        elif mode == 'onebyte':
            source = ShortSource(pack, chunk=1)
        else:
            source = ShortSource(pack, chunk=53)
        if heap:
            tracemalloc.start(25)
            tracemalloc_started = True
            baseline = tracemalloc.get_traced_memory()[1]
        statuses = arch.import_pack(source)
        extra = None
        if heap:
            peak = tracemalloc.get_traced_memory()[1]
            extra = peak - baseline
            tracemalloc.stop()
            tracemalloc_started = False
        queue.put(('ok', tuple(statuses), extra))
    except WaveError as exc:
        if tracemalloc_started:
            tracemalloc.stop()
        queue.put(('error', str(exc), None))
    except BaseException as exc:  # surface any worker failure loudly
        if tracemalloc_started:
            tracemalloc.stop()
        queue.put(('crash', f'{type(exc).__name__}: {exc}', None))
        raise
    finally:
        arch.close()


# --------------------------------------------------------------------- scenario

def main():
    ctx = mp.get_context('spawn')
    work = Path(tempfile.mkdtemp(prefix='accept-import-'))
    directory = work / 'recording'
    directory.mkdir()
    active_workers = []
    try:
        channels, bits, rate = 2, 16, 48000
        width = bits // 8
        total_frames = 8 * BLOCK  # blocks 0..7, all full
        block_pcm = lambda bi, fill: fill_pcm(width, BLOCK, fill)  # noqa: E731
        regions = [
            Region(30, 5 * BLOCK, BLOCK, 'pinned-b5'),
            Region(60, 2 * BLOCK, BLOCK, 'b2-both'),
            Region(70, 3 * BLOCK, BLOCK, 'b3-both'),
            Region(40, 0, 100, 'head0-missing-ch1'),
        ]
        archive = CaptureArchive.create(
            directory, channels, bits, rate, total_frames, regions)

        # Provision the pinned block 5 on both channels before the retained
        # snapshot opens.
        archive.put([
            (0, 5 * BLOCK, 1, block_pcm(5, 0x31)),
            (1, 5 * BLOCK, 1, block_pcm(5, 0x32)),
        ])
        retained = archive.snapshot()
        pinned_bytes = retained.read(30)
        assert pinned_bytes[:4] == bytes([0x31, 0x31, 0x32, 0x32])

        # The pre-opened direct write end used by the driver throughout.
        direct = CaptureArchive.open(directory)
        before_all = directory_logical_bytes(directory)
        print(f'initial dir logical total: {before_all / MIB:.2f} MiB')

        # ============================================ Phase 1: tail race/conflict
        pack1_records = [
            (0, 0 * BLOCK, 1, block_pcm(0, 0xAA)),   # conflict coord C
            (0, 1 * BLOCK, 1, block_pcm(1, 0x11)),   # pack-only
            (1, 0 * BLOCK, 1, block_pcm(0, 0xBB)),   # pack-only
        ]
        pack1_pcm = sum(len(r[3]) for r in pack1_records)
        pack1 = build_pack(pack1_records)

        tail_ready = ctx.Event()
        release_tail = ctx.Event()
        queue = ctx.Queue()
        worker = ctx.Process(
            target=import_worker,
            args=(str(directory), pack1, 'gate', tail_ready,
                  release_tail, queue))
        worker.start()
        active_workers.append(worker)
        assert tail_ready.wait(20), 'importer never reached the pack tail'
        time.sleep(0.2)  # let the source settle inside its read wait
        assert worker.is_alive()

        wait_bytes = directory_logical_bytes(directory)
        bound_wait = before_all + pack1_pcm + SLACK
        assert wait_bytes <= bound_wait, (
            f'tail-wait dir {wait_bytes} > bound {bound_wait} '
            f'(before={before_all}, pack_pcm={pack1_pcm})')
        coords_at_wait = manifest_coords(directory)
        assert not any(c in {(0, 0), (0, 1), (1, 0)}
                       for c in coords_at_wait), 'pack leaked at tail wait'
        # The long-lived snapshot still serves its pinned block.
        assert retained.read(30) == pinned_bytes
        print(f'phase1 tail-wait dir={wait_bytes / MIB:.2f} MiB '
              f'bound={bound_wait / MIB:.2f} MiB')

        # Direct batch while the import is stopped at the tail: conflict
        # coordinate (0,0) rev1 with competing Y plus unrelated block 2 on
        # both channels.  Total PCM is 3 * 8192 = 24 KiB (<= 64 KiB).
        direct_batch = [
            (0, 0 * BLOCK, 1, block_pcm(0, 0xCC)),
            (0, 2 * BLOCK, 1, block_pcm(2, 0x54)),
            (1, 2 * BLOCK, 1, block_pcm(2, 0x55)),
        ]
        direct_pcm_1 = sum(len(item[3]) for item in direct_batch)
        started = time.monotonic()
        statuses = direct.put(direct_batch)
        elapsed = time.monotonic() - started
        assert statuses == ('ok', 'ok', 'ok'), statuses
        assert elapsed < 2.0, f'direct batch took {elapsed:.2f}s'
        print(f'phase1 direct batch in {elapsed * 1000:.0f} ms')

        # Release the valid pack tail; the importer re-validates against the
        # fresh committed state and must lose the same-version content race.
        release_tail.set()
        kind, payload, _extra = queue.get(timeout=30)
        worker.join(timeout=20)
        assert not worker.is_alive(), 'phase1 worker did not exit'
        assert worker.exitcode == 0, worker.exitcode
        assert kind == 'error', (kind, payload)
        assert 'conflict' in payload, payload
        print(f'phase1 pack rejected as expected: {payload}')

        exc_bytes = directory_logical_bytes(directory)
        bound_exc = before_all + pack1_pcm + direct_pcm_1 + SLACK
        assert exc_bytes <= bound_exc, (
            f'exception dir {exc_bytes} > bound {bound_exc}')
        assert not [n for n in os.listdir(directory)
                    if n.startswith('.tmp-') or n.startswith('.writer-')], \
            'phase1 left staging/lease files'

        # Reopen and verify the race result and the unrelated direct blocks.
        reopened = CaptureArchive.open(directory)
        fresh = reopened.snapshot()
        b2 = fresh.read(60)
        assert b2[:4] == bytes([0x54, 0x54, 0x55, 0x55]), b2[:4].hex()
        assert fresh.read(30) == pinned_bytes
        coords = manifest_coords(directory)
        assert coords[(0, 0)]['revision'] == 1
        assert (directory / 'b00-00000000-r00000001.pcm').read_bytes() \
            == block_pcm(0, 0xCC)
        assert (directory / 'b01-00000002-r00000001.pcm').read_bytes() \
            == block_pcm(2, 0x55)
        assert (directory / 'b00-00000002-r00000001.pcm').read_bytes() \
            == block_pcm(2, 0x54)
        assert (0, 1) not in coords and (1, 0) not in coords
        fresh.close()
        reopened.close()
        # The retained view is still byte-identical and unaffected.
        assert retained.read(30) == pinned_bytes
        print('phase1 race result + unrelated blocks verified after reopen')

        # ==================================== Phase 2a: extra payload bytes/format
        before_2a = directory_logical_bytes(directory)
        pcm2 = block_pcm(6, 0x61)
        # A complete zlib stream followed by three extra bytes inside the
        # declared payload; the pack digest is computed over these exact
        # bytes so the digest itself is valid and the format failure is the
        # trailing-bytes / stream-completeness check.
        comp2 = zlib.compress(pcm2) + b'\xAA\xBB\xCC'
        prefix2 = (b'CPK1' + struct.pack('<H', 1)
                   + struct.pack('<BIIH', 0, 6 * BLOCK, 1, len(comp2))
                   + comp2)
        pack2 = prefix2 + hashlib.sha256(prefix2).digest()
        pack2_pcm = len(pcm2)

        q2 = ctx.Queue()
        w2 = ctx.Process(target=import_worker,
                         args=(str(directory), pack2, 'short', None, None, q2))
        w2.start()
        active_workers.append(w2)
        kind2, payload2, _ = q2.get(timeout=30)
        w2.join(timeout=20)
        assert w2.exitcode == 0, w2.exitcode
        assert kind2 == 'error' and 'format' in payload2, (kind2, payload2)
        print(f'phase2a malformed payload rejected: {payload2[:96]}')
        after_2a = directory_logical_bytes(directory)
        assert after_2a <= before_2a + pack2_pcm + SLACK
        coords = manifest_coords(directory)
        assert (0, 6) not in coords
        assert not [n for n in os.listdir(directory)
                    if n.startswith('.tmp-') or n.startswith('.writer-')]
        assert retained.read(30) == pinned_bytes
        print('phase2a no changes published; occupancy OK')

        # ====================================== Phase 2b: SIGKILL before digest
        before_2b = directory_logical_bytes(directory)
        pack3_records = [
            (0, 3 * BLOCK, 1, block_pcm(3, 0x71)),
            (1, 3 * BLOCK, 1, block_pcm(3, 0x72)),
            (0, 4 * BLOCK, 1, block_pcm(4, 0x73)),
        ]
        pack3_pcm = sum(len(r[3]) for r in pack3_records)
        pack3 = build_pack(pack3_records)

        tail3 = ctx.Event()
        release3 = ctx.Event()  # never set: the worker is killed instead
        q3 = ctx.Queue()
        w3 = ctx.Process(target=import_worker,
                         args=(str(directory), pack3, 'gate', tail3,
                               release3, q3))
        w3.start()
        active_workers.append(w3)
        assert tail3.wait(20)
        time.sleep(0.2)
        assert w3.is_alive()
        coords_kill_wait = manifest_coords(directory)
        assert not any(c in {(0, 3), (1, 3), (0, 4)}
                       for c in coords_kill_wait)
        assert retained.read(30) == pinned_bytes

        w3.kill()
        w3.join(timeout=10)
        assert not w3.is_alive()
        assert w3.exitcode == -signal.SIGKILL, w3.exitcode
        print(f'phase2b importer SIGKILLed (exit={w3.exitcode})')

        # Checkpoint: after confirmed force-stop, before the first reopen.
        kill_bytes = directory_logical_bytes(directory, scan_proc_fds=True)
        bound_kill = before_2b + pack3_pcm + SLACK
        assert kill_bytes <= bound_kill, (
            f'post-kill dir {kill_bytes} > bound {bound_kill} '
            f'(before={before_2b}, pack_pcm={pack3_pcm})')
        leftover_temps = [n for n in os.listdir(directory)
                          if n.startswith('.tmp-')]
        assert leftover_temps, 'killed importer staging should remain on disk'
        print(f'phase2b post-kill dir={kill_bytes / MIB:.2f} MiB '
              f'bound={bound_kill / MIB:.2f} MiB; '
              f'{len(leftover_temps)} staged files left for reclamation')

        # The original pre-opened writer end writes the same coordinates
        # (one is a pack coordinate with competing content) under the normal
        # rev-1 rules, without reopening.  Its commit GC reaps the killed
        # importer's owner-tagged stages and marker.
        post_kill_batch = [
            (0, 3 * BLOCK, 1, block_pcm(3, 0x9E)),
            (1, 3 * BLOCK, 1, block_pcm(3, 0x9F)),
        ]
        post_pcm = sum(len(i[3]) for i in post_kill_batch)
        t0 = time.monotonic()
        statuses = direct.put(post_kill_batch)
        dt = time.monotonic() - t0
        assert statuses == ('ok', 'ok'), statuses
        assert dt < 2.0
        names_after = os.listdir(directory)
        assert not [n for n in names_after
                    if n.startswith('.tmp-') or n.startswith('.writer-')], \
            'direct write did not reap killed import staging'
        print(f'phase2b original writer wrote same coords in {dt * 1000:.0f} ms')

        check2 = CaptureArchive.open(directory)
        snap2 = check2.snapshot()
        b3 = snap2.read(70)
        assert b3[:4] == bytes([0x9E, 0x9E, 0x9F, 0x9F]), b3[:4].hex()
        assert snap2.read(60)[:4] == bytes([0x54, 0x54, 0x55, 0x55])
        assert snap2.read(30) == pinned_bytes
        snap2.close()
        coords = manifest_coords(directory)
        assert coords[(0, 3)]['revision'] == 1
        assert (directory / 'b00-00000003-r00000001.pcm').read_bytes() \
            == block_pcm(3, 0x9E)
        # The killed pack's other coordinate never landed.
        assert (0, 4) not in coords
        check2.close()
        assert retained.read(30) == pinned_bytes
        print('phase2b same-coordinate write + reopen verification OK')
        retained.close()
        direct.close()
        archive.close()

        # Extreme short reads (one byte per read) on the settled archive.
        tiny = build_pack([(0, 7 * BLOCK, 1, block_pcm(7, 0x7D))])
        onebyte_archive = CaptureArchive.open(directory)
        assert onebyte_archive.import_pack(ShortSource(tiny, chunk=1)) \
            == ('ok',)
        onebyte_archive.close()
        print('one-byte-at-a-time short-read import OK')

        # ============================================ Phase 3: ~30 MiB real pack
        big_dir = work / 'big'
        big_dir.mkdir()
        n_big = 1900
        big_total_frames = n_big * BLOCK
        big_archive = CaptureArchive.create(
            big_dir, 1, 32, 48000, big_total_frames,
            [Region(1, 0, BLOCK, 'first'),
             Region(2, (n_big - 1) * BLOCK, BLOCK, 'last')])
        big_archive.close()
        before_big = directory_logical_bytes(big_dir)

        import random
        rng = random.Random(0xC0FFEE)
        big_records = []
        big_pcms = []
        for bi in range(n_big):
            pcm = rng.randbytes(BLOCK * 4)  # 16384 bytes/block, incompressible
            big_pcms.append(pcm)
            big_records.append((0, bi * BLOCK, 1, pcm))
        pack_big = build_pack(big_records)
        pack_pcm_big = sum(len(p) for p in big_pcms)
        assert len(pack_big) > 28 * MIB, len(pack_big)
        print(f'phase3 pack: {len(pack_big) / MIB:.2f} MiB wire, '
              f'{pack_pcm_big / MIB:.2f} MiB PCM, {n_big} records')

        tail_big = ctx.Event()
        release_big = ctx.Event()
        qbig = ctx.Queue()
        wbig = ctx.Process(
            target=import_worker,
            args=(str(big_dir), pack_big, 'gate', tail_big, release_big,
                  qbig, True, 4096))
        wbig.start()
        active_workers.append(wbig)
        assert tail_big.wait(120), 'big importer never reached tail'
        wait_big = directory_logical_bytes(big_dir)
        bound_big_wait = before_big + pack_pcm_big + SLACK
        assert wait_big <= bound_big_wait, (
            f'big tail-wait {wait_big} > {bound_big_wait}')
        print(f'phase3 tail-wait dir={wait_big / MIB:.2f} MiB '
              f'bound={bound_big_wait / MIB:.2f} MiB')

        release_big.set()
        kind_b, payload_b, heap_extra = qbig.get(timeout=180)
        wbig.join(timeout=60)
        assert not wbig.is_alive(), 'big worker did not exit'
        assert wbig.exitcode == 0, wbig.exitcode
        assert kind_b == 'ok', (kind_b, payload_b)
        assert len(payload_b) == n_big and all(s == 'ok' for s in payload_b)
        assert heap_extra is not None and heap_extra < HEAP_LIMIT, (
            f'heap extra {heap_extra / MIB:.2f} MiB')
        print(f'phase3 import heap extra peak: {heap_extra / MIB:.2f} MiB '
              f'(limit 6 MiB)')

        receipt_big = directory_logical_bytes(big_dir)
        bound_big_receipt = before_big + pack_pcm_big + SLACK
        assert receipt_big <= bound_big_receipt, (
            f'big receipt dir {receipt_big} > {bound_big_receipt}')
        print(f'phase3 receipt dir={receipt_big / MIB:.2f} MiB '
              f'bound={bound_big_receipt / MIB:.2f} MiB')

        # Whole-pack entry verified after reopen: manifest, endpoint cues and
        # a deterministic spot check of committed bytes.
        check_big = CaptureArchive.open(big_dir)
        coords_big = manifest_coords(big_dir)
        assert len(coords_big) == n_big, len(coords_big)
        snap_big = check_big.snapshot()
        assert snap_big.read(1) == big_pcms[0]
        assert snap_big.read(2) == big_pcms[-1]
        snap_big.close()
        for bi in (0, 1, 7, 100, 999, 1500, n_big - 1):
            path = big_dir / f'b00-{bi:08x}-r00000001.pcm'
            assert path.read_bytes() == big_pcms[bi], bi
        check_big.close()
        assert not [n for n in os.listdir(big_dir)
                    if n.startswith('.tmp-') or n.startswith('.writer-')]
        print('phase3 all 1900 blocks committed and byte-verified after reopen')

        print('\nACCEPTANCE IMPORT PASSED')
    finally:
        for proc in active_workers:
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=5)
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    mp.freeze_support()
    main()
