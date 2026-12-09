"""Acceptance run: three-channel 24-bit archive with one poisoned digest segment.

Scenario (from the task brief):
  request 1 covers the mismatching segment            -> damaged
  request 2 overlaps request 1 but stays in a healthy segment -> ok
  request 3 is a distant healthy fragment              -> ok
  request 4 duplicates request 3                       -> ok

Checks: only healthy fragments land in the product; clipped ranges and
boundary points land at the right product frames; PCM is byte-identical;
source PCM read bytes equal the union budget of covered segments; extra
Python heap peak stays under 12 MiB; the all-damaged follow-up leaves the
target untouched while WaveCues.read still serves the healthy intervals.
"""
import hashlib
import os
import struct
import tempfile
import tracemalloc
import wave
from pathlib import Path

from wave_cues import Region, WaveCues

SEG = 4096
CHANNELS = 3
BITS = 24
RATE = 48000
STRIDE = CHANNELS * (BITS // 8)  # 9
TOTAL_FRAMES = 20000


def chunk(kind, payload):
    return (struct.pack('<4sI', kind, len(payload)) + payload
            + (b'\0' if len(payload) & 1 else b''))


def pack24(value):
    return struct.pack('<i', value)[:3]


def build_pcm(total_frames):
    out = bytearray()
    for frame in range(total_frames):
        for channel in range(CHANNELS):
            value = ((frame * 7919 + channel * 104729) % 199999) - 99999
            out.extend(pack24(value))
    return bytes(out)


# Original cue order == WaveCues.regions order.  (id, first_frame, length|None, label)
ANNOTATIONS = [
    (100, 4050, 100, '故障片段'),     # requested #1: [4050,4150) spans seg0/seg1
    (200, 4060, 36, '重叠健康段'),    # requested #2: [4060,4096) inside healthy seg0
    (300, 18000, 500, '远处片段'),    # requested #3/#4: [18000,18500) in seg4
    (400, 4000, 200, '跨切点范围'),    # [4000,4200) crosses the 4096 segment cut
    (500, 17900, 800, '远处长范围'),   # [17900,18700) around the distant cue
    (600, 18000, None, '起点边界点'),  # exactly at far fragment start  -> included at 0
    (700, 18500, None, '终点边界点'),  # exactly at far fragment end   -> excluded
    (800, 18250, None, '内部点'),     # inside far                     -> 250
    (900, 17999, None, '片段前点'),    # just before far                -> excluded
    (901, 18501, None, '片段后点'),    # just after far                 -> excluded
    (902, 4060, None, '重叠起点'),     # at overlap fragment start      -> included at 0
    (903, 4096, None, '重叠终点'),     # at overlap fragment end        -> excluded
    (904, 4050, None, '故障起点'),     # at bad fragment start only     -> dropped with it
]

REQUESTS = [100, 200, 300, 300]
EXPECTED_STATUSES = ('damaged', 'ok', 'ok', 'ok')

# Expected output regions after renumbering (product-frame zero base).
EXPECTED_REGIONS = [
    Region(1, 0, 36, '故障片段'),
    Region(2, 0, 36, '重叠健康段'),
    Region(3, 0, 36, '跨切点范围'),
    Region(4, 0, 0, '重叠起点'),
    Region(5, 36, 500, '远处片段'),
    Region(6, 36, 500, '远处长范围'),
    Region(7, 36, 0, '起点边界点'),
    Region(8, 286, 0, '内部点'),
    Region(9, 536, 500, '远处片段'),
    Region(10, 536, 500, '远处长范围'),
    Region(11, 536, 0, '起点边界点'),
    Region(12, 786, 0, '内部点'),
]

OVERLAP_SLICE = slice(4060 * STRIDE, 4096 * STRIDE)
FAR_SLICE = slice(18000 * STRIDE, 18500 * STRIDE)


def segment_ranges(total_frames):
    count = (total_frames + SEG - 1) // SEG
    for k in range(count):
        f0 = k * SEG
        f1 = min(f0 + SEG, total_frames)
        yield k, f0, f1, f0 * STRIDE, f1 * STRIDE


def build_wave_bytes(pcm):
    fmt = struct.pack('<HHIIHH', 1, CHANNELS, RATE,
                      RATE * STRIDE, STRIDE, BITS)
    cue_records = b''.join(
        struct.pack('<II4sIII', cid, first, b'data', 0, 0, first)
        for cid, first, _length, _label in ANNOTATIONS)
    cue_chunk = chunk(b'cue ', struct.pack('<I', len(ANNOTATIONS)) + cue_records)
    list_payload = bytearray(b'adtl')
    for cid, _first, length, label in ANNOTATIONS:
        list_payload.extend(chunk(b'labl', struct.pack('<I', cid) + label.encode('utf-8') + b'\0'))
        if length is not None:
            list_payload.extend(chunk(
                b'ltxt', struct.pack('<II4sHHHH', cid, length, b'rgn ', 0, 0, 0, 0)))
    body = (chunk(b'fmt ', fmt) + chunk(b'data', pcm)
            + chunk(b'LIST', bytes(list_payload)) + cue_chunk)
    return struct.pack('<4sI4s', b'RIFF', 4 + len(body), b'WAVE') + body


class CountingStream:
    """File wrapper exposing only read/seek/tell and counting PCM bytes."""

    def __init__(self, path):
        self._file = open(path, 'rb')
        self.read_bytes = 0

    def read(self, size=-1):
        data = self._file.read(size)
        self.read_bytes += len(data)
        return data

    def seek(self, offset, whence=0):
        return self._file.seek(offset, whence)

    def tell(self):
        return self._file.tell()

    def close(self):
        self._file.close()


def main():
    tmp = Path(tempfile.mkdtemp(prefix='wave-accept-'))
    try:
        pristine_pcm = build_pcm(TOTAL_FRAMES)
        digests = [
            hashlib.sha256(pristine_pcm[b0:b1]).digest()
            for _k, _f0, _f1, b0, b1 in segment_ranges(TOTAL_FRAMES)
        ]
        assert len(digests) == 5 and all(len(d) == 32 for d in digests)

        # Simulate already-altered samples inside digest segment 1 (frame 4100/5000).
        source_pcm = bytearray(pristine_pcm)
        source_pcm[4100 * STRIDE + 1] ^= 0xFF
        source_pcm[5000 * STRIDE + 5] ^= 0x5A
        source_path = tmp / 'source-3ch24.wav'
        source_path.write_bytes(build_wave_bytes(bytes(source_pcm)))

        destination = tmp / 'exported.wav'
        old_bytes = b'OLD-COMPLETE-FILE-CONTENT-' * 8
        destination.write_bytes(old_bytes)  # pre-existing old file to replace

        stream = CountingStream(source_path)
        view = WaveCues(stream)
        assert len(view.regions) == len(ANNOTATIONS)
        stream.read_bytes = 0

        # Independent read budget: distinct segments covered by the requests.
        covered = set()
        region_by_cue = {r.cue: r for r in view.regions}
        for cid in REQUESTS:
            r = region_by_cue[cid]
            for k in range(r.first_frame // SEG, (r.first_frame + r.frame_count - 1) // SEG + 1):
                covered.add(k)
        budget = sum((min((k + 1) * SEG, TOTAL_FRAMES) - k * SEG) * STRIDE
                     for k in sorted(covered))
        assert covered == {0, 1, 4}, covered
        assert budget == 106272, budget

        tracemalloc.start(25)
        statuses = view.export_verified(REQUESTS, digests, destination)
        _current, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        bytes_read = stream.read_bytes
        stream.close()

        print('statuses       :', statuses)
        print('source PCM read:', bytes_read, 'bytes; union budget:', budget)
        print('heap peak      : %.2f MiB (limit 12 MiB)' % (peak / 1024 / 1024))

        assert statuses == EXPECTED_STATUSES, statuses
        assert bytes_read == budget, (bytes_read, budget)
        assert peak <= 12 * 1024 * 1024, peak

        # Destination was replaced exactly once with the new product.
        product = destination.read_bytes()
        assert product != old_bytes and product.startswith(b'RIFF')
        leftovers = sorted(p.name for p in tmp.iterdir())
        assert leftovers == ['exported.wav', 'source-3ch24.wav'], leftovers

        # stdlib wave can open it and reports the original format.
        with wave.open(str(destination), 'rb') as wf:
            params = wf.getparams()
            assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (3, 3, RATE)
            assert wf.getnframes() == 1036
            pcm = wf.readframes(wf.getnframes())
        expected_pcm = (pristine_pcm[OVERLAP_SLICE]
                        + pristine_pcm[FAR_SLICE]
                        + pristine_pcm[FAR_SLICE])
        assert len(pcm) == 1036 * STRIDE == len(expected_pcm)
        assert pcm == expected_pcm, 'output PCM bytes differ from expected concatenation'
        print('PCM byte compare: OK (1036 frames, %d bytes)' % len(pcm))

        # WaveCues reads the product and reconstructs the renumbered annotations.
        out_fh = destination.open('rb')
        try:
            out_view = WaveCues(out_fh)
            actual_regions = out_view.regions
            assert actual_regions == tuple(EXPECTED_REGIONS), (
                '\n'.join(map(str, actual_regions)) + '\n!=\n' + '\n'.join(map(str, EXPECTED_REGIONS)))
            print('output regions  : %d cues, ordering/geometry/labels OK' % len(actual_regions))

            expected_reads = {
                1: pristine_pcm[OVERLAP_SLICE],
                2: pristine_pcm[OVERLAP_SLICE],
                3: pristine_pcm[OVERLAP_SLICE],
                4: b'',
                5: pristine_pcm[FAR_SLICE],
                6: pristine_pcm[FAR_SLICE],
                7: b'',
                8: b'',
                9: pristine_pcm[FAR_SLICE],
                10: pristine_pcm[FAR_SLICE],
                11: b'',
                12: b'',
            }
            for cue_id, expected in expected_reads.items():
                got = out_view.read(cue_id)
                assert got == expected, f'output cue {cue_id} PCM mismatch'
            print('output read()   : all 12 renumbered cues byte-exact')
        finally:
            out_fh.close()

        # Follow-up: only the faulty request -> all damaged -> target unchanged.
        good_product = destination.read_bytes()
        stream2 = CountingStream(source_path)
        try:
            view2 = WaveCues(stream2)
            statuses2 = view2.export_verified([100], digests, destination)
        finally:
            stream2.close()
        assert statuses2 == ('damaged',), statuses2
        assert destination.read_bytes() == good_product
        print('all-damaged retry: target preserved (%d bytes), status=%s'
              % (len(good_product), statuses2))

        # The original read(cue) contract still serves healthy (and faulty) intervals.
        with source_path.open('rb') as fh:
            live = WaveCues(fh)
            assert live.read(200) == bytes(source_pcm[OVERLAP_SLICE]) == pristine_pcm[OVERLAP_SLICE]
            assert live.read(300) == bytes(source_pcm[FAR_SLICE]) == pristine_pcm[FAR_SLICE]
            bad_bytes = live.read(100)
            assert bad_bytes == bytes(source_pcm[4050 * STRIDE:4150 * STRIDE])
            assert bad_bytes != pristine_pcm[4050 * STRIDE:4150 * STRIDE]
        print('read(cue)       : healthy intervals exact; faulty interval still returned as-is')

        print('\nACCEPTANCE PASSED')
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    main()
