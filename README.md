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

## In-place WAVE redaction

`redact_wave(path, cues)` directly sanitizes a sealed `WaveCues` WAVE in its own inode, so already-distributed same-machine hard links and open read handles observe the redacted bytes after the success receipt — no export path or `os.replace` that would split the inode. `recover_redaction(path)` resolves an interrupted edit on the same inode. Both are importable from `wave_cues` and return `None`; failures raise `WaveError`.

- `path` is a caller-owned, writable, regular WAVE in a dedicated directory; the same path is used for edit and recovery. A per-archive flock (`.`<name>`.redact-lock`) serializes edit/recovery calls; a hard-killed caller releases it by kernel cleanup.
- Profile limits: one PCM data chunk, 1–8 channels, 8/16/24/32-bit PCM, at most 64 MiB PCM and 256 cue records; annotation bytes follow the existing 1 MiB `WaveCues` budget. `cues` is 1–32 distinct existing cue ids, each a positive-length interval; the union of distinct PCM bytes covered by the selected intervals is at most 8 MiB. Invalid requests or malformed geometry raise `WaveError` before any archive byte changes.
- Every frame of the merged selected intervals is overwritten with that bit depth's silence (`0x80` for unsigned 8-bit PCM, `0x00` for 16/24/32-bit); all other PCM frames are untouched. Every range annotation intersecting a muted span and every point cue at a muted frame (`m0 <= p < m1`, so a marker exactly at the end boundary is kept) is withdrawn: its cue record slot is tombstoned in place (the updated `WaveCues` skips the `RDC1` marker) and its `labl`/`ltxt` span is converted to a same-length unknown `pad ` subchunk with its payload zeroed, erasing the cue id and label text from the logical file bytes.
- Retained cues keep their ids, directory order, frame positions, lengths and labels exactly. File length, RIFF size, PCM byte start and `fmt` are unchanged; every other top-level chunk (including `OPAQ`/`TAIL`-style blocks) and every unrecognized `LIST/adtl` subchunk keeps its original offset and content. The result opens with both `WaveCues` and stdlib `wave`; withdrawn ids make `WaveCues.read` raise `unknown cue`, and retained intervals still return their original bytes.
- Crash safety: before the first WAVE byte changes, a framed journal `.`<name>`.redact-journal` is written and fsynced next to the archive containing the ordered patch list (absolute offsets/lengths), the concatenated original bytes of every patched range (streamed in 64 KiB blocks), and the replacement metadata bytes. A state frame records `prepared` → `committed` (redaction verified) or `rolled-back` (default recovery). `recover_redaction(path)` with no pending transaction (no journal, or terminal `committed`/`rolled-back` state) is a no-op. With a pending transaction the default `target='original'` replays the backed-up bytes to restore the byte-exact pre-edit archive; `recover_redaction(path, target='redacted')` replays the planned silence/tombstone patches to finish the redaction. Replaying is idempotent and safe to kill and re-run; a torn journal from a kill during journal creation (which precedes any WAVE write) is discarded with the untouched archive left in place. A new `redact_wave` while `prepared` raises `WaveError` and asks the caller to recover first; a successful receipt is never rolled back by a later no-op recovery.
- Space/heap: at the first byte change, while a killed call awaits recovery, and at the success receipt, the redaction sidecars in the archive directory total at most ~10.2 MiB in the worst case (≤ 8 MiB backed-up PCM union plus ≤ 1 MiB metadata both directions plus the small manifest/frames; the lock is 0 bytes), inside the 12 MiB budget. All journal/PCM copying uses bounded blocks and no whole-file buffers; the 24 MiB acceptance measures an extra tracemalloc peak of ~0.4 MiB per call (limit 12 MiB).

`acceptance_redact.py` builds a ~24 MiB stereo 8-bit archive (12 Mi frames; overlapping and distant mute spans covering 7.25 MiB, cross-boundary ranges, start/end-boundary points, opaque top-level and `LIST/adtl` subchunks), pre-creates a hard link and a long-lived read handle/fd, SIGKILLs the edit mid-inode-write and the rollback recovery mid-replay (via the library's inert `WAVE_CUES_REDACT_CRASH` injection points), then recovers to the byte-exact old archive and re-verifies all 16 cues from path/link/handle. A clean redaction is then checked from the original path, hard link and old handle/fd (all PCM bytes, region directory, label purging, exact patch-diff containment, opaque offsets), with heap and sidecar-space checkpoints; a second 24 MiB fixture exercises the killed roll-forward path and proves it converges to byte-identical redacted output. `test_redact_wave.py` covers encoding boundaries, validation limits, inode/link/handle propagation, opaque preservation, the subprocess kill/recover state machine and heap.

```sh
python3 -B acceptance_redact.py
python3 -B -m unittest test_redact_wave -v
```
