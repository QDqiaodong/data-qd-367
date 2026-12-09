"""Randomized differential check for export_verified mapping and read budget."""
import hashlib
import random
import tempfile
import wave
from pathlib import Path

import acceptance as acc
from test_export_verified import CountingStream, digest_for
from wave_cues import Region, WaveCues

REQUESTABLE = [cid for cid, _f, length, _l in acc.ANNOTATIONS if length is not None]


def reference_export(view, request_ids, digests, pcm, stride, total_frames):
    """Independent implementation of the spec's output mapping."""
    regions_by_cue = {r.cue: r for r in view.regions}
    expected_status = []
    expected_pcm = b''
    expected_regions = []
    next_id = 1
    out_offset = 0
    covered = set()
    for cid in request_ids:
        r = regions_by_cue[cid]
        f0, f1 = r.first_frame, r.first_frame + r.frame_count
        for k in range(f0 // acc.SEG, (f1 - 1) // acc.SEG + 1):
            covered.add(k)
        seg_ok = True
        for k in range((total_frames + acc.SEG - 1) // acc.SEG):
            sf0 = k * acc.SEG
            sf1 = min(sf0 + acc.SEG, total_frames)
            if f0 < sf1 and sf0 < f1:  # overlap
                got = hashlib.sha256(pcm[sf0 * stride:sf1 * stride]).digest()
                if got != digests[k]:
                    seg_ok = False
        expected_status.append('ok' if seg_ok else 'damaged')
        if not seg_ok:
            continue
        expected_pcm += pcm[f0 * stride:f1 * stride]
        for ann in view.regions:
            emitted = None
            if ann.frame_count > 0:
                a0, a1 = ann.first_frame, ann.first_frame + ann.frame_count
                lo, hi = max(a0, f0), min(a1, f1)
                if hi > lo:
                    emitted = Region(
                        next_id, out_offset + lo - f0, hi - lo, ann.label)
            else:
                p = ann.first_frame
                if f0 <= p < f1:
                    emitted = Region(
                        next_id, out_offset + p - f0, 0, ann.label)
            if emitted is not None:
                expected_regions.append(emitted)
                next_id += 1
        out_offset += r.frame_count
    budget = sum(
        (min((k + 1) * acc.SEG, total_frames) - k * acc.SEG) * stride
        for k in covered)
    return tuple(expected_status), expected_pcm, tuple(expected_regions), budget


def main():
    rng = random.Random(20261209)
    tmp = Path(tempfile.mkdtemp(prefix='wave-fuzz-'))
    pristine = acc.build_pcm(acc.TOTAL_FRAMES)
    digests = digest_for(pristine, acc.STRIDE, acc.TOTAL_FRAMES)
    source = tmp / 'source.wav'
    source.write_bytes(acc.build_wave_bytes(pristine))

    stream = CountingStream(source)
    view = WaveCues(stream)

    for trial in range(80):
        n = rng.randint(1, 32)
        requests = [rng.choice(REQUESTABLE) for _ in range(n)]
        dst = tmp / f'out-{trial}.wav'
        stream.read_bytes = 0
        status = view.export_verified(requests, digests, dst)
        read_bytes = stream.read_bytes

        exp_status, exp_pcm, exp_regions, budget = reference_export(
            view, requests, digests, pristine, acc.STRIDE, acc.TOTAL_FRAMES)

        assert status == exp_status, (trial, requests, status, exp_status)
        assert read_bytes == budget, (trial, read_bytes, budget, requests)

        with wave.open(str(dst), 'rb') as wf:
            assert (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) == (
                acc.CHANNELS, acc.BITS // 8, acc.RATE)
            got_pcm = wf.readframes(wf.getnframes())
        assert got_pcm == exp_pcm, (trial, 'pcm mismatch', requests)

        with dst.open('rb') as fh:
            out = WaveCues(fh)
        assert out.regions == exp_regions, (
            trial, requests,
            '\nGOT ' + repr(out.regions) + '\nEXP ' + repr(exp_regions))

        # Every emitted cue must read back exactly its mapped PCM (ranges only).
        with dst.open('rb') as fh:
            out = WaveCues(fh)
            for reg in out.regions:
                data = out.read(reg.cue)
                if reg.frame_count:
                    start = reg.first_frame * acc.STRIDE
                    assert data == exp_pcm[start:start + reg.frame_count * acc.STRIDE], \
                        (trial, reg)
                else:
                    assert data == b'', (trial, reg)

    stream.close()
    print(f'fuzz OK: 80 random request lists, all mappings/PCM/budgets match')


if __name__ == '__main__':
    main()
