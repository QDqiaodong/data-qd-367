"""Randomized corruption fuzz: damaged selection, output contents, preservation."""
import hashlib
import random
import tempfile
import wave
from pathlib import Path

import acceptance as acc
from test_export_verified import CountingStream, digest_for, write_wave
from wave_cues import Region, WaveCues

REQUESTABLE = [cid for cid, _f, length, _l in acc.ANNOTATIONS if length is not None]


def main():
    rng = random.Random(424242)
    tmp = Path(tempfile.mkdtemp(prefix='wave-fuzz-damage-'))
    pristine = acc.build_pcm(acc.TOTAL_FRAMES)
    stride = acc.STRIDE
    T = acc.TOTAL_FRAMES
    digests = digest_for(pristine, stride, T)
    seg_bounds = [(k * acc.SEG, min((k + 1) * acc.SEG, T)) for k in range(len(digests))]

    for trial in range(60):
        current = bytearray(pristine)
        poisoned_segments = set()
        for _ in range(rng.randint(0, 3)):
            k = rng.randrange(len(digests))
            f0, f1 = seg_bounds[k]
            for _b in range(rng.randint(1, 4)):
                off = rng.randrange(f0 * stride, f1 * stride)
                current[off] ^= rng.randint(1, 255)
            poisoned_segments.add(k)

        requests = [rng.choice(REQUESTABLE) for _ in range(rng.randint(1, 12))]
        src = tmp / f'src-{trial}.wav'
        write_wave(src, bytes(current), channels=3, bits=24, rate=acc.RATE,
                   annotations=acc.ANNOTATIONS)
        dst = tmp / f'out-{trial}.wav'
        sentinel = b'SENTINEL-' + str(trial).encode()
        if rng.random() < 0.5:
            dst.write_bytes(sentinel)

        stream = CountingStream(src)
        view = WaveCues(stream)
        stream.read_bytes = 0
        status = view.export_verified(requests, digests, dst)
        read_bytes = stream.read_bytes
        stream.close()

        # Independent expectation.
        regions_by_cue = {r.cue: r for r in view.regions}
        exp_status, exp_pcm, exp_regions = [], b'', []
        next_id, out_offset, covered = 1, 0, set()
        for cid in requests:
            r = regions_by_cue[cid]
            f0, f1 = r.first_frame, r.first_frame + r.frame_count
            ks = list(range(f0 // acc.SEG, (f1 - 1) // acc.SEG + 1))
            covered.update(ks)
            damaged = any(
                hashlib.sha256(bytes(current[sf0 * stride:sf1 * stride])).digest() != digests[k]
                for k in ks for sf0, sf1 in [seg_bounds[k]])
            exp_status.append('damaged' if damaged else 'ok')
            if damaged:
                continue
            exp_pcm += bytes(current[f0 * stride:f1 * stride])
            for ann in view.regions:
                emitted = None
                if ann.frame_count > 0:
                    a0, a1 = ann.first_frame, ann.first_frame + ann.frame_count
                    lo, hi = max(a0, f0), min(a1, f1)
                    if hi > lo:
                        emitted = Region(next_id, out_offset + lo - f0, hi - lo, ann.label)
                elif f0 <= ann.first_frame < f1:
                    emitted = Region(next_id, out_offset + ann.first_frame - f0, 0, ann.label)
                if emitted:
                    exp_regions.append(emitted)
                    next_id += 1
            out_offset += r.frame_count

        budget = sum((sf1 - sf0) * stride for k, (sf0, sf1) in enumerate(seg_bounds)
                     if k in covered)
        assert status == tuple(exp_status), (trial, requests, status, exp_status, poisoned_segments)
        assert read_bytes == budget, (trial, read_bytes, budget)

        if not any(s == 'ok' for s in exp_status):
            if dst.exists():
                assert dst.read_bytes() == sentinel, (trial, 'all-damaged target changed')
            continue

        assert dst.exists()
        with wave.open(str(dst), 'rb') as wf:
            got_pcm = wf.readframes(wf.getnframes())
        assert got_pcm == exp_pcm, (trial, 'pcm')
        with dst.open('rb') as fh:
            out = WaveCues(fh)
        assert out.regions == tuple(exp_regions), (trial, requests)
        # Pre-existing sentinel must have been replaced by the product.
        assert dst.read_bytes() != sentinel

    print('damage fuzz OK: 60 randomized corruption/request trials')


if __name__ == '__main__':
    main()
