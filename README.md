# Marked WAVE region reader

An audio archive reads named regions from a seekable RIFF/WAVE PCM recording. `WaveCues` reads `cue ` plus `LIST/adtl` `labl` and `ltxt` annotations. `regions` lists frame offsets and lengths. `read(cue)` seeks directly to the requested region and returns the original interleaved PCM bytes. A cue without a length is a zero-length marker. This profile accepts one PCM data chunk, 1–8 channels and 8/16/24/32-bit integer samples. Labels use UTF-8. Unknown chunks are skipped; invalid geometry raises `WaveError`. Annotation bytes are capped at 1 MiB and each requested region at 4 MiB.

Python 3.11 standard library. The fixture is synthetic PCM generated with `wave` and hand-authored standard RIFF annotations.

```sh
python3 -B -m unittest -v
python3 -B demo.py
```

The demo extracts `(18, -18)` and `(27, -27)` from the `calibration` cue and rejects a region that extends past the last frame.
