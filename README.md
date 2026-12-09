# Marked WAVE region reader

An audio archive reads named regions from a seekable RIFF/WAVE PCM recording. `WaveCues` reads `cue ` plus `LIST/adtl` `labl` and `ltxt` annotations. `regions` lists frame offsets and lengths. `read(cue)` seeks directly to the requested region and returns the original interleaved PCM bytes. A cue without a length is a zero-length marker. This profile accepts one PCM data chunk, 1–8 channels and 8/16/24/32-bit integer samples. Labels use UTF-8. Unknown chunks are skipped; invalid geometry raises `WaveError`. Annotation bytes are capped at 1 MiB and each requested region at 4 MiB.

Python 3.11 standard library. The fixture is synthetic PCM generated with `wave` and hand-authored standard RIFF annotations.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo extracts `(18, -18)` and `(27, -27)` from the `calibration` cue and rejects a region that extends past the last frame.

## Verified export

`WaveCues.export_verified(cues, digests, destination)` exports a WAVE that concatenates only the requested fragments whose every covered 4096-frame SHA-256 segment matches the archivist-supplied `digests` (one 32-byte digest per segment from the first PCM frame; the last segment uses the actual frame count).

- `cues`: 1–32 existing cue ids with positive region length; repeats allowed; each interval's PCM stays within 4 MiB.
- Returns a tuple of `'ok'` / `'damaged'` statuses in request order. A fragment is `damaged` if any covered digest mismatches; all-damaged calls leave `destination` untouched.
- Healthy fragments are concatenated in request order (overlapping/duplicated frames are kept per fragment) with original channel count, bit depth, sample rate and interleaved PCM bytes.
- Each kept fragment carries the original annotations it overlaps: ranges are clipped to the intersection; point cues are included at a fragment's start and excluded at its end. Output cue ids are renumbered from 1 (kept-fragment order, then original `regions` order), positions are relative to the output's first frame, and label text is unchanged. The result is readable by both stdlib `wave` and `WaveCues`.
- The WAVE is built in a temporary directory next to `destination` and published with a single atomic `os.replace`; invalid arguments, unexpected EOF or I/O failures raise `WaveError` without touching the target.
- Source PCM reads during the call are limited to the distinct covered digest segments (each read once); temporary PCM is spooled to disk so extra Python heap stays well below 12 MiB.

`acceptance.py` runs the three-channel 24-bit archive scenario from the task (one poisoned segment, an overlapping healthy fragment, a distant fragment and a duplicate), checks byte-identical PCM, the exact source-read byte count and tracemalloc heap peak, then re-runs the faulty request alone to confirm the target is preserved and `read(cue)` still works. `test_export_verified.py` covers validation, short reads, EOF, padding, the 32-request boundary and atomic preservation; `fuzz_check.py` / `fuzz_damaged.py` are randomized differential checks.

```sh
python3 -B acceptance.py
python3 -B fuzz_check.py
python3 -B fuzz_damaged.py
```
