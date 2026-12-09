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

## In-progress capture archive

`CaptureArchive` stores a multi-channel field recording while collection is still running, so a declared full-length PCM WAVE can be reviewed before every sample has arrived. Channels are captured independently as 4096-frame mono blocks (the final block is shorter); a block's payload is the raw little-endian PCM bytes for that channel's actual frame count.

- `CaptureArchive.create(directory, channels, bits, rate, total_frames, regions)` initializes an empty directory; `CaptureArchive.open(directory)` reopens one. Channels, bit depth (8/16/24/32), sample rate and `Region` semantics match the PCM profile above. The full interleaved PCM is at most 64 MiB, with at most 64 regions whose labels are at most 64 UTF-8 bytes. Frames and channels are numbered from 0.
- `put(blocks)` accepts 1–32 `(channel, first_frame, revision, pcm)` items from an iterable; block coordinates may not repeat in a batch. A block's first revision is 1 and each correction must be exactly the current revision plus one (up to 2³¹−1). Re-sending the current revision with identical bytes returns `'duplicate'`; new blocks and legal corrections return `'ok'`, in input order. Bad revisions, coordinates, byte counts, same-revision content conflicts or a failing iterable raise `WaveError` and leave every committed sample and revision untouched.
- Payloads are staged to uniquely named temp files as each input arrives (without holding the write lock), then renamed and published with a single atomic manifest replace under an exclusive lock. A returned batch is fully durable after reopen; a process killed before the return either never applied or applied the whole batch — never a partial correction or partial new block. Retrying an identical current-revision batch is safe.
- `snapshot()` returns an independent fixed read view: its `.regions` and `.read(cue)` keep the coverage and sample bytes present when it opened, so later backfills or corrections never change it. `read` honors the 4 MiB read budget and returns interleaved PCM in the original channel order; point cues return `b''`, unknown cues raise, and a region whose any channel block is absent raises a `WaveError` containing `missing` while other complete regions stay readable. Snapshot liveness is tracked with an flock, so a hard-killed reader is reaped automatically and old revisions are garbage-collected only when no snapshot pins them.
- One writer may run alongside up to two reader processes (which only ever take shared locks and never delete another process's files). Opening a snapshot and reading a ≤ 64 KiB region completes within 2 seconds even while the writer waits mid-iterable. Settled directory usage stays within the full PCM size plus 8 MiB (temp files, logs and unlinked-but-open files included), and a reader's extra Python heap peak stays under 12 MiB.

`acceptance_capture.py` drives the ~16 MiB stereo scenario across processes: a retained snapshot across a hard-killed paused batch, reopen verification, a clean correction/backfill commit, then 20 MiB of repeated corrections with space and heap checks plus duplicate/conflict handling. `stress_capture.py` runs one writer against two concurrent reader processes. `test_capture_archive.py` covers validation, revisioning, snapshot immutability, garbage collection, reconciliation and the concurrent-reader invariant.

```sh
python3 -B acceptance_capture.py
python3 -B stress_capture.py
python3 -B -m unittest test_capture_archive -v
```
