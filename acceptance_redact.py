"""Acceptance run for in-place WAVE redaction.

Scenario from the task brief, on a ~24 MiB synthetic 8-bit stereo PCM
recording (12 Mi frames * 2 channels = exactly 24 MiB of PCM):

  * four requested interval cues define two overlapping mute spans and two
    far-apart spans; the union covers 7,600,000 distinct PCM bytes (~7.25
    MiB, under the 8 MiB limit);
  * extra cross-boundary ranges, point cues exactly at mute start/end
    frames, an opaque top-level chunk (odd size) and unknown LIST/adtl
    subchunks are all part of the fixture;
  * a same-machine hard link and an unbuffered read handle + raw fd are
    opened before any edit;
  * the first edit is SIGKILLed (via the library's crash hook) after only
    part of the first inode's bytes changed; a recovery is SIGKILLed again
    mid-rollback; a final recovery restores the byte-exact pre-edit archive,
    verified from the path, the hard link and the old handle;
  * a clean redaction then succeeds under a tracemalloc 12 MiB extra-heap
    check; every PCM byte, every surviving/withdrawn annotation and every
    opaque chunk is verified from the original path, the hard link and the
    old handle/fd;
  * a second 24 MiB fixture drives the roll-forward recovery path with a
    kill during recovery and proves it converges to byte-identical redacted
    output;
  * sidecar logical length in the dedicated archive directory stays within
    12 MiB at every required checkpoint and the archive inode is never
    replaced.

Run:  python3 -B acceptance_redact.py
Worker mode (used by the crash-injection subprocesses):
      python3 -B acceptance_redact.py worker-edit <wav> <id,id,...>
      python3 -B acceptance_redact.py worker-recover <wav> [default|original|redacted]
"""
import os
import struct
import subprocess
import sys
import tempfile
import tracemalloc
import wave
from io import BytesIO
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

from wave_cues import (  # noqa: E402
    Region, WaveCues, WaveError, redact_wave, recover_redaction,
)

CHANNELS = 2
BITS = 8
STRIDE = CHANNELS * (BITS // 8)          # 2 bytes/frame
RATE = 44100
TOTAL_FRAMES = 12 * 1024 * 1024          # 12,582,912 frames
PCM_BYTES = TOTAL_FRAMES * STRIDE        # exactly 24 MiB
assert PCM_BYTES == 24 * 1024 * 1024

REQUEST_CUES = [10, 20, 30, 40]

# (cue id, first frame, length frames or None for a point, label)
ANNOTATIONS = [
    (10, 100_000, 1_000_000, '隐私段-重叠甲'),       # M1 [100k, 1.1M)
    (20, 1_050_000, 550_000, '隐私段-重叠乙'),       # M2 [1.05M, 1.6M), overlaps 10
    (30, 8_000_000, 1_500_000, '隐私段-远处甲'),     # M3 [8M, 9.5M)
    (40, 11_000_000, 800_000, '隐私段-远处乙'),      # M4 [11M, 11.8M)
    (50, 90_000, 30_000, '跨边界-压M1起点'),         # [90k,120k) crosses M1 start
    (60, 9_400_000, 200_000, '跨边界-压M3终点'),     # [9.4M,9.6M) crosses M3 end
    (70, 2_000_000, 100_000, '保留-远段A'),          # untouched range
    (80, 12_000_000, 50_000, '保留-尾段B'),          # untouched range
    (90, 100_000, None, '点-M1起点-应撤'),           # exactly at muted start -> withdraw
    (91, 1_600_000, None, '点-集群终点外-应留'),     # at merged cluster end -> keep
    (92, 8_000_000, None, '点-M3起点-应撤'),
    (93, 9_500_000, None, '点-M3终点外-应留'),
    (94, 11_400_000, None, '点-M4内部-应撤'),
    (95, 7_999_999, None, '点-M3前一帧-应留'),
    (96, 11_800_000, None, '点-M4终点外-应留'),
    (97, 99_999, None, '点-M1前一帧-应留'),
]

# Union of the requested intervals after merging overlaps/adjacency.
MUTE_SPANS = [
    [100_000, 1_600_000],
    [8_000_000, 9_500_000],
    [11_000_000, 11_800_000],
]
REMOVED_IDS = [10, 20, 30, 40, 50, 60, 90, 92, 94]
RETAINED_IDS = [70, 80, 91, 93, 95, 96, 97]
SILENCE_BYTE = 0x80  # unsigned 8-bit PCM silence

SPACE_BUDGET = 12 * 1024 * 1024
HEAP_BUDGET = 12 * 1024 * 1024


def riff_chunk(kind, payload):
    return (struct.pack('<4sI', kind, len(payload)) + payload
            + (b'\0' if len(payload) & 1 else b''))


def build_pcm():
    """Deterministic non-silent 8-bit pattern repeated to exactly 24 MiB."""
    pattern = bytes(
        (i * 37 + ((i >> 3) * 11) + ((i * 7) & 0x1F)) & 0xFF
        for i in range(65536))
    assert PCM_BYTES % len(pattern) == 0
    return pattern * (PCM_BYTES // len(pattern))


def build_wave_bytes(pcm):
    fmt = struct.pack('<HHIIHH', 1, CHANNELS, RATE,
                      RATE * STRIDE, STRIDE, BITS)
    cue_records = b''.join(
        struct.pack('<II4sIII', cid, first, b'data', 0, 0, first)
        for cid, first, _length, _label in ANNOTATIONS)
    cue_chunk = riff_chunk(b'cue ',
                           struct.pack('<I', len(ANNOTATIONS)) + cue_records)

    list_payload = bytearray(b'adtl')
    list_payload.extend(riff_chunk(b'zzzk', b'ADTL-ZZZK-HEAD-' * 100))
    for cid, _first, length, label in ANNOTATIONS:
        list_payload.extend(riff_chunk(
            b'labl', struct.pack('<I', cid) + label.encode('utf-8') + b'\0'))
        if length is not None:
            list_payload.extend(riff_chunk(
                b'ltxt',
                struct.pack('<II4sHHHH', cid, length, b'rgn ', 0, 0, 0, 0)))
    list_payload.extend(riff_chunk(b'zzzk', b'ADTL-ZZZK-TAIL-' * 80))
    list_chunk = riff_chunk(b'LIST', bytes(list_payload))

    opaque_top = riff_chunk(
        b'OPAQ', b'TOP-OPAQ-' + bytes((i * 13 + 5) & 0xFF for i in range(4991)))
    tail_chunk = riff_chunk(b'TAIL', b'TAIL-CHUNK-MARKER-' * 60)

    body = (riff_chunk(b'fmt ', fmt) + opaque_top
            + riff_chunk(b'data', pcm)
            + list_chunk + cue_chunk + tail_chunk)
    return struct.pack('<4sI4s', b'RIFF', 4 + len(body), b'WAVE') + body


def walk_top(data):
    """Yield (kind, header_off, payload_off, declared_size, on_disk_span)."""
    if data[:4] != b'RIFF' or data[8:12] != b'WAVE':
        raise AssertionError('not a RIFF/WAVE file')
    pos = 12
    while pos + 8 <= len(data):
        kind = data[pos:pos + 4]
        size = struct.unpack_from('<I', data, pos + 4)[0]
        payload_off = pos + 8
        span = 8 + size + (size & 1)
        if payload_off + size > len(data):
            raise AssertionError('chunk overruns file')
        yield kind, pos, payload_off, size, span
        pos += span


def walk_subchunks(data, list_payload_off, list_size):
    end = list_payload_off + list_size
    pos = list_payload_off + 4  # skip 'adtl'
    while pos + 8 <= end:
        kind = data[pos:pos + 4]
        size = struct.unpack_from('<I', data, pos + 4)[0]
        payload_off = pos + 8
        span = 8 + size + (size & 1)
        if payload_off + size > end:
            raise AssertionError('subchunk overruns LIST')
        yield kind, pos, payload_off, size, span
        pos += span


def data_payload_range(raw):
    for kind, _h, payload_off, size, _span in walk_top(raw):
        if kind == b'data':
            return payload_off, size
    raise AssertionError('no data chunk')


def reference_red_pcm(pcm):
    out = bytearray(pcm)
    for first, end in MUTE_SPANS:
        a = first * STRIDE
        b = end * STRIDE
        out[a:b] = bytes([SILENCE_BYTE]) * (b - a)
    return bytes(out)


def reference_regions():
    """Independent implementation of the withdrawal/retention rule."""
    result = []
    for cid, first, length, label in ANNOTATIONS:
        if length is not None:
            hit = any(first < me and ms < first + length
                      for ms, me in MUTE_SPANS)
            region = Region(cid, first, length, label)
        else:
            hit = any(ms <= first < me for ms, me in MUTE_SPANS)
            region = Region(cid, first, 0, label)
        if not hit:
            result.append(region)
    return tuple(result)


EXPECTED_REGIONS = reference_regions()
assert [r.cue for r in EXPECTED_REGIONS] == RETAINED_IDS


def sidecar_bytes(arch_dir, wav_name):
    prefix = '.' + wav_name + '.redact'
    total = 0
    entries = []
    for root, _dirs, files in os.walk(arch_dir):
        for name in files:
            if name.startswith(prefix):
                path = os.path.join(root, name)
                size = os.stat(path).st_size
                total += size
                entries.append((name, size))
    return total, sorted(entries)


def check_space(arch_dir, wav_name, checkpoint, log):
    total, entries = sidecar_bytes(arch_dir, wav_name)
    log.append(f'  space[{checkpoint}]: sidecars={total / 1048576:.3f} MiB '
               f'({entries}) budget=12 MiB')
    assert total <= SPACE_BUDGET, (checkpoint, total)
    return total


def run_worker(mode, wav, crash_point, target='default'):
    env = os.environ.copy()
    env['WAVE_CUES_REDACT_CRASH'] = crash_point
    args = [sys.executable, '-B', str(PROJECT_DIR / 'acceptance_redact.py'),
            f'worker-{mode}', str(wav)]
    if mode == 'edit':
        args.append(','.join(map(str, REQUEST_CUES)))
    else:
        args.append(target)
    return subprocess.run(args, cwd=str(PROJECT_DIR), env=env,
                          capture_output=True, text=True)


def assert_opaque_preserved(original, redacted):
    """Every non-directory top chunk and every unknown/retained LIST subchunk
    must keep its exact offset and bytes."""
    orig_top = {kind: (hoff, poff, size, span)
                for kind, hoff, poff, size, span in walk_top(original)}
    red_top = {kind: (hoff, poff, size, span)
               for kind, hoff, poff, size, span in walk_top(redacted)}
    for kind in (b'OPAQ', b'TAIL', b'fmt '):
        assert orig_top[kind] == red_top[kind], (kind, orig_top[kind], red_top[kind])
        _h, _p, size, span = orig_top[kind]
        assert original[_h:_h + span] == redacted[_h:_h + span], \
            f'top chunk {kind!r} bytes changed'
    # The data chunk keeps its header/offset/size; its PCM payload is checked
    # separately against the reference muted bytes.
    assert orig_top[b'data'] == red_top[b'data']
    _dh = orig_top[b'data'][0]
    assert original[_dh:_dh + 8] == redacted[_dh:_dh + 8]

    # LIST-level: unknown subchunks and retained labl/ltxt survive untouched.
    for kind, hoff, poff, size, span in walk_top(original):
        if kind != b'LIST':
            continue
        orig_subs = list(walk_subchunks(original, poff, size))
        red_subs = list(walk_subchunks(redacted, poff, size))
        # Same outer LIST geometry at the same offset.
        assert (hoff, poff, size, span) == \
            next(t for t in walk_top(redacted) if t[0] == b'LIST')[1:]
        orig_by_pos = {(h, k): (h, p, s, sp) for k, h, p, s, sp in orig_subs}
        for sub_kind, h, p, s, sp in orig_subs:
            cue = None
            if sub_kind in (b'labl', b'ltxt') and s >= 4:
                cue = struct.unpack_from('<I', original, p)[0]
            protected = (
                sub_kind not in (b'labl', b'ltxt')
                or cue in RETAINED_IDS
            )
            if protected:
                assert redacted[h:h + sp] == original[h:h + sp], (
                    f'protected LIST subchunk {sub_kind!r} cue={cue} moved/changed')
        # The two opaque zzzk subchunks are present with identical bytes.
        zzzk_orig = [s for s in orig_subs if s[0] == b'zzzk']
        zzzk_red = [s for s in red_subs if s[0] == b'zzzk']
        assert len(zzzk_orig) == len(zzzk_red) == 2
        for o, r in zip(zzzk_orig, zzzk_red):
            assert o[1:] == r[1:], 'opaque LIST subchunk offset changed'
            assert original[o[1]:o[1] + o[4]] == redacted[r[1]:r[1] + r[4]]


def assert_no_out_of_patch_diffs(original, redacted, expected_patch_ranges):
    """Every differing byte must lie inside a planned patch range."""
    assert len(original) == len(redacted)
    covered = bytearray(len(original))
    for start, end in expected_patch_ranges:
        covered[start:end] = b'\x01' * (end - start)
    block = 1 << 20
    for off in range(0, len(original), block):
        a = original[off:off + block]
        b = redacted[off:off + block]
        for i, (x, y) in enumerate(zip(a, b)):
            if x != y and not covered[off + i]:
                raise AssertionError(
                    f'unplanned byte change at file offset {off + i}')


def expected_patch_ranges(original):
    """Independent computation of every byte range the redactor may touch."""
    ranges = []
    data_off, data_size = data_payload_range(original)
    for first, end in MUTE_SPANS:
        ranges.append((data_off + first * STRIDE,
                       data_off + end * STRIDE))
    for kind, hoff, poff, size, span in walk_top(original):
        if kind == b'cue ':
            count = struct.unpack_from('<I', original, poff)[0]
            for i in range(count):
                rec_off = poff + 4 + 24 * i
                cue_id = struct.unpack_from('<I', original, rec_off)[0]
                if cue_id in REMOVED_IDS:
                    ranges.append((rec_off, rec_off + 24))
        elif kind == b'LIST':
            for sub_kind, h, p, s, sp in walk_subchunks(original, poff, size):
                if sub_kind in (b'labl', b'ltxt') and s >= 4:
                    cue_id = struct.unpack_from('<I', original, p)[0]
                    if cue_id in REMOVED_IDS:
                        ranges.append((h, h + sp))
    return sorted(ranges)


def check_annotation_view(view, expect_redacted):
    if expect_redacted:
        assert view.regions == EXPECTED_REGIONS, (
            '\n'.join(map(str, view.regions)))
        for cid in REMOVED_IDS:
            try:
                view.read(cid)
            except WaveError as exc:
                assert 'unknown cue' in str(exc), str(exc)
            else:
                raise AssertionError(f'withdrawn cue {cid} still readable')
    else:
        assert len(view.regions) == len(ANNOTATIONS)
        ids = [r.cue for r in view.regions]
        assert ids == [a[0] for a in ANNOTATIONS], ids
    for region in view.regions:
        data = view.read(region.cue)
        if region.frame_count > 0:
            start = region.first_frame * STRIDE
            assert data == PRISTINE_PCM[start:start + region.frame_count * STRIDE], (
                f'cue {region.cue} PCM mismatch')
        else:
            assert data == b'', f'point cue {region.cue} returned bytes'


PRISTINE_PCM = None
FIXTURE_BYTES = None
EXPECTED_PATCH_RANGES = None


def verify_access(label, raw, *, view, expect_redacted, red_pcm):
    """Run the full content contract against one access path."""
    assert len(raw) == len(FIXTURE_BYTES), (label, len(raw))
    pcm_off, pcm_size = data_payload_range(raw)
    assert pcm_size == PCM_BYTES
    assert raw[pcm_off:pcm_off + PCM_BYTES] == red_pcm, f'{label}: PCM mismatch'

    if expect_redacted:
        for _cid, _f, _l, text in ANNOTATIONS:
            if _cid in REMOVED_IDS:
                assert text.encode('utf-8') not in raw, (
                    f'{label}: removed label {text!r} still in file bytes')
        assert_opaque_preserved(FIXTURE_BYTES, raw)
        assert_no_out_of_patch_diffs(
            FIXTURE_BYTES, raw, EXPECTED_PATCH_RANGES)

    check_annotation_view(view, expect_redacted)
    print(f'  [{label}] PCM / annotations / opaque blocks OK '
          f'({len(raw) / 1048576:.1f} MiB)')


def worker_main(argv):
    mode = argv[1]
    path = argv[2]
    if mode == 'worker-edit':
        cues = [int(x) for x in argv[3].split(',')]
        redact_wave(path, cues)
    else:
        target = argv[3] if len(argv) > 3 else 'default'
        if target == 'default':
            recover_redaction(path)
        else:
            recover_redaction(path, target=target)
    return 0


def main():
    global PRISTINE_PCM, FIXTURE_BYTES, EXPECTED_PATCH_RANGES
    work = Path(tempfile.mkdtemp(prefix='wave-redact-accept-'))
    arch = work / 'archive'
    links = work / 'links'
    arch.mkdir()
    links.mkdir()
    wav = arch / 'archive-8bit.wav'
    link = links / 'archive-link.wav'
    wav2 = arch / 'archive2-8bit.wav'

    logs = []
    try:
        PRISTINE_PCM = build_pcm()
        FIXTURE_BYTES = build_wave_bytes(PRISTINE_PCM)
        EXPECTED_PATCH_RANGES = expected_patch_ranges(FIXTURE_BYTES)
        print(f'fixture: PCM={PCM_BYTES / 1048576:.0f} MiB, '
              f'file={len(FIXTURE_BYTES) / 1048576:.2f} MiB, '
              f'patch ranges={len(EXPECTED_PATCH_RANGES)}, work={work}')

        wav.write_bytes(FIXTURE_BYTES)
        os.link(wav, link)  # same-machine hard link before any edit
        ino0 = os.stat(wav).st_ino
        assert os.stat(link).st_ino == ino0
        old_fh = open(wav, 'rb')              # long-lived buffered read handle
        old_fd = os.open(wav, os.O_RDONLY)    # raw fd for pread/fstat
        assert os.fstat(old_fd).st_ino == ino0
        print('hard link + unbuffered handle + raw fd opened; inode=%d' % ino0)

        # --------------------------------------------- crash cycle -> old version
        print('phase 1: edit killed after partial inode write')
        p = run_worker('edit', wav, 'edit-pcm-partial')
        assert p.returncode == -9, (p.returncode, p.stdout, p.stderr)
        assert os.stat(wav).st_ino == ino0
        first_mute_off = data_payload_range(FIXTURE_BYTES)[0] + 100_000 * STRIDE
        partial = os.pread(old_fd, 64 * 1024, first_mute_off)
        assert partial == bytes([SILENCE_BYTE]) * len(partial), \
            'kill did not leave the first mute span partially silenced'
        far_off = data_payload_range(FIXTURE_BYTES)[0] + 8_000_000 * STRIDE
        assert os.pread(old_fd, 64, far_off) == PRISTINE_PCM[
            8_000_000 * STRIDE:8_000_000 * STRIDE + 64], \
            'distant span changed before its patch'
        assert ANNOTATIONS[0][3].encode() in wav.read_bytes(), \
            'metadata patches must not precede the PCM crash point'
        check_space(arch, wav.name, 'edit-killed-pending', logs)
        print('  partial inode state confirmed; pending journal present')

        # A new edit while the transaction is unrecovered must be rejected.
        before_conflict = wav.read_bytes()
        try:
            redact_wave(str(wav), [70])
        except WaveError as exc:
            assert 'recover_redaction' in str(exc), str(exc)
            print('  conflicting new edit rejected:', exc)
        else:
            raise AssertionError('redact while pending must raise WaveError')
        assert wav.read_bytes() == before_conflict

        print('phase 2: recovery killed mid-rollback')
        p = run_worker('recover', wav, 'recover-original-partial')
        assert p.returncode == -9, (p.returncode, p.stdout, p.stderr)
        assert os.stat(wav).st_ino == ino0
        check_space(arch, wav.name, 'recovery-killed-pending', logs)

        print('phase 3: final recovery restores the byte-exact old archive')
        assert recover_redaction(str(wav)) is None
        restored = wav.read_bytes()
        assert restored == FIXTURE_BYTES, 'rollback did not restore the original'
        assert os.stat(wav).st_ino == ino0
        # Hard link and the old handle/fd all see the restored original.
        assert link.read_bytes() == FIXTURE_BYTES
        old_fh.seek(0)
        assert old_fh.read() == FIXTURE_BYTES
        assert os.pread(old_fd, len(FIXTURE_BYTES), 0) == FIXTURE_BYTES
        old_check_fh = wav.open('rb')
        try:
            old_view = WaveCues(old_check_fh)
            check_annotation_view(old_view, expect_redacted=False)
        finally:
            old_check_fh.close()
        print('  old version verified via path/hardlink/old handle/fd: '
              'all 16 cues and every PCM byte exact')
        # Repeated recovery with no pending todo is a no-op.
        assert recover_redaction(str(wav)) is None
        assert wav.read_bytes() == FIXTURE_BYTES
        check_space(arch, wav.name, 'after-rollback', logs)
        print('  repeated recover_redaction: no-op, archive unchanged')

        # --------------------------------------------- clean redaction + checks
        print('phase 4: clean redaction with heap measurement')
        red_pcm = reference_red_pcm(PRISTINE_PCM)
        tracemalloc.start(25)
        _cur0, peak0 = tracemalloc.get_traced_memory()
        try:
            result = redact_wave(str(wav), REQUEST_CUES)
            _cur1, peak1 = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert result is None
        extra_peak = peak1 - peak0
        print(f'  redact_wave extra heap peak: {extra_peak / 1048576:.2f} MiB '
              f'(limit 12 MiB)')
        assert extra_peak <= HEAP_BUDGET, extra_peak
        check_space(arch, wav.name, 'redact-success-receipt', logs)
        assert os.stat(wav).st_ino == ino0
        assert os.stat(link).st_ino == ino0
        assert os.fstat(old_fd).st_ino == ino0

        redacted_raw = wav.read_bytes()
        assert len(redacted_raw) == len(FIXTURE_BYTES)
        with wave.open(str(wav), 'rb') as wf:
            params = wf.getparams()
            std_pcm = wf.readframes(wf.getnframes())
        assert (params.nchannels, params.sampwidth, params.framerate,
                wf.getnframes()) == (CHANNELS, BITS // 8, RATE, TOTAL_FRAMES)
        assert std_pcm == red_pcm
        print('  stdlib wave opens redacted file; PCM matches reference silence')

        path_fh = wav.open('rb')
        link_fh = link.open('rb')
        try:
            path_view = WaveCues(path_fh)
            verify_access('original-path', redacted_raw,
                          view=path_view, expect_redacted=True, red_pcm=red_pcm)

            link_raw = link.read_bytes()
            link_view = WaveCues(link_fh)
            verify_access('hard-link', link_raw,
                          view=link_view, expect_redacted=True, red_pcm=red_pcm)

            old_fh.seek(0)
            handle_raw = old_fh.read()
            old_fh.seek(0)
            handle_view = WaveCues(old_fh)
            verify_access('old-open-handle', handle_raw,
                          view=handle_view, expect_redacted=True, red_pcm=red_pcm)
        finally:
            path_fh.close()
            link_fh.close()
        fd_raw = os.pread(old_fd, len(redacted_raw), 0)
        assert fd_raw == redacted_raw
        print('  raw old fd pread matches redacted result')

        # The committed transaction makes further recovery a no-op.
        assert recover_redaction(str(wav)) is None
        assert wav.read_bytes() == redacted_raw
        print('  post-commit recover_redaction preserves the redaction')

        # Explicit read contract on the final directory.
        with wav.open('rb') as fh:
            final_view = WaveCues(fh)
            for cid in REMOVED_IDS:
                try:
                    final_view.read(cid)
                except WaveError as exc:
                    assert 'unknown cue' in str(exc)
                else:
                    raise AssertionError
            for region in EXPECTED_REGIONS:
                got = final_view.read(region.cue)
                if region.frame_count:
                    s = region.first_frame * STRIDE
                    assert got == PRISTINE_PCM[s:s + region.frame_count * STRIDE]
        print('  read contract: withdrawn cues unknown; retained cues serve '
              'original bytes')

        # ----------------------------- roll-forward recovery path (2nd fixture)
        print('phase 5: roll-forward recovery with a second mid-recovery kill')
        wav2.write_bytes(FIXTURE_BYTES)
        ino2 = os.stat(wav2).st_ino
        p = run_worker('edit', wav2, 'edit-pcm-partial')
        assert p.returncode == -9, (p.returncode, p.stdout, p.stderr)
        p = run_worker('recover', wav2, 'recover-redact-partial',
                       target='redacted')
        assert p.returncode == -9, (p.returncode, p.stdout, p.stderr)
        tracemalloc.start(25)
        _c0, pk0 = tracemalloc.get_traced_memory()
        try:
            assert recover_redaction(str(wav2), target='redacted') is None
            _c1, pk1 = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert pk1 - pk0 <= HEAP_BUDGET
        assert os.stat(wav2).st_ino == ino2
        rollforward_raw = wav2.read_bytes()
        assert rollforward_raw == redacted_raw, (
            'roll-forward recovery must converge to the same complete '
            'redacted bytes as the clean edit')
        assert recover_redaction(str(wav2), target='redacted') is None
        assert wav2.read_bytes() == rollforward_raw
        check_space(arch, wav2.name, 'rollforward-recovery', logs)
        print('  killed edit + killed roll-forward recovery -> byte-identical '
              'redacted archive; repeat recovery no-op')

        print('\nspace checkpoints:')
        for line in logs:
            print(line)
        print('\nACCEPTANCE PASSED')
        return 0
    finally:
        import shutil
        shutil.rmtree(work, ignore_errors=True)


if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1].startswith('worker-'):
        raise SystemExit(worker_main(sys.argv))
    raise SystemExit(main())
