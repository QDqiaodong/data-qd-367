"""Seek to labeled sample regions in a RIFF/WAVE PCM recording."""
from dataclasses import dataclass
import fcntl
import hashlib
import hmac
import json
import os
import shutil
import signal
import stat
import struct
import tempfile
import zlib

MAX_METADATA = 1024 * 1024
MAX_READ = 4 * 1024 * 1024
MAX_REQUESTS = 32
SEGMENT_FRAMES = 4096
DIGEST_SIZE = 32
STATUS_OK = 'ok'
STATUS_DAMAGED = 'damaged'

# In-place redaction (redact_wave / recover_redaction).
REDACT_MAX_PCM = 64 * 1024 * 1024
REDACT_MAX_CUES = 256
REDACT_MAX_REQUESTS = 32
REDACT_MAX_COVERED = 8 * 1024 * 1024
REDACT_WRITE_BLOCK = 256 * 1024
REDACT_COPY_BLOCK = 64 * 1024
REDACT_JOURNAL_MAGIC = b'WCRJ1\n'
REDACT_CUE_MAGIC = b'RDC1'          # tombstone kind inside a cue record
REDACT_STATE_PREPARED = 'prepared'
REDACT_STATE_COMMITTED = 'committed'
REDACT_STATE_ROLLED_BACK = 'rolled-back'
REDACT_TARGET_ORIGINAL = 'original'
REDACT_TARGET_REDACTED = 'redacted'

# CaptureArchive limits.
CAPTURE_MAX_PCM = 64 * 1024 * 1024
CAPTURE_MAX_REGIONS = 64
CAPTURE_MAX_LABEL_BYTES = 64
CAPTURE_MAX_BLOCKS_PER_BATCH = 32
CAPTURE_MAX_REVISION = (1 << 31) - 1
CAPTURE_BLOCK_FRAMES = 4096
CAPTURE_MANIFEST = 'manifest.json'
CAPTURE_LOCK = '.lock'
CAPTURE_TMP_PREFIX = '.tmp-'
CAPTURE_SNAP_PREFIX = 'snap-'
# Protected mode: one XOR parity block plus per-block SHA-256 digests per
# complete stripe (blocks of every channel sharing one first frame).
CAPTURE_PROTECTED_SCHEME = 'xor-sha256-1'
CAPTURE_PROT_PREFIX = 'prot-'
CAPTURE_PROT_SUFFIX = '.par'
CAPTURE_PROTECTED_MIN_CHANNELS = 2
CAPTURE_PROTECTED_MAX_CHANNELS = 8

# Whole-pack import (CaptureArchive.import_pack).  A pack is:
#   b'CPK1' + <u16 record count>
#   repeated records: <BIIH> (channel, first_frame, revision, comp_len)
#                     + exactly comp_len bytes of one complete zlib stream
#   + 32-byte SHA-256 over every preceding pack byte
#   + EOF (no trailing bytes).
CAPTURE_PACK_MAGIC = b'CPK1'
CAPTURE_PACK_HEADER_STRUCT = struct.Struct('<4sH')
CAPTURE_PACK_RECORD_STRUCT = struct.Struct('<BIIH')
CAPTURE_PACK_HEADER_SIZE = CAPTURE_PACK_HEADER_STRUCT.size       # 6
CAPTURE_PACK_RECORD_SIZE = CAPTURE_PACK_RECORD_STRUCT.size       # 11
CAPTURE_PACK_MAX_RECORDS = 2048
CAPTURE_PACK_MAX_COMPRESSED = 17408
CAPTURE_PACK_DIGEST_SIZE = DIGEST_SIZE
# Owner lease markers let garbage collection distinguish a live writer's
# staged temp files (a pack importer can be blocked at the pack tail for a
# long time while another writer commits) from leftovers of a killed process.
CAPTURE_WRITER_MARKER_PREFIX = '.writer-'
CAPTURE_WRITER_MARKER_SUFFIX = '.lock'


class WaveError(ValueError):
    pass


@dataclass(frozen=True)
class Region:
    cue: int
    first_frame: int
    frame_count: int
    label: str | None


def exact(source, count):
    data = source.read(count)
    if len(data) != count:
        raise WaveError('truncated chunk')
    return data


def chunks(source, end):
    while source.tell() < end:
        if end - source.tell() < 8:
            raise WaveError('truncated chunk header')
        kind, size = struct.unpack('<4sI', exact(source, 8))
        start = source.tell()
        following = start + size + (size & 1)
        if following > end:
            raise WaveError('chunk extends beyond its container')
        yield kind, start, size
        source.seek(following)


def cue_offsets(source, size):
    if size < 4 or size > MAX_METADATA:
        raise WaveError('invalid cue size')
    count, = struct.unpack('<I', exact(source, 4))
    if size != 4 + 24 * count:
        raise WaveError('cue count does not match chunk size')
    offsets = {}
    for cue, _, kind, chunk, block, offset in struct.iter_unpack('<II4sIII', exact(source, size - 4)):
        if kind == REDACT_CUE_MAGIC:
            # Slot tombstoned in place by redact_wave; the cue is withdrawn.
            continue
        if cue in offsets or kind != b'data' or chunk or block:
            raise WaveError('duplicate cue or unsupported cue addressing')
        offsets[cue] = offset
    return offsets


def annotations(source, end, labels, lengths):
    for kind, _, size in chunks(source, end):
        if kind == b'labl':
            if size < 5 or size > MAX_METADATA:
                raise WaveError('invalid label size')
            cue, = struct.unpack('<I', exact(source, 4))
            text = exact(source, size - 4)
            if cue in labels or not text.endswith(b'\0') or b'\0' in text[:-1]:
                raise WaveError('duplicate or malformed label')
            try:
                labels[cue] = text[:-1].decode('utf-8')
            except UnicodeDecodeError as exc:
                raise WaveError('label must be UTF-8') from exc
        elif kind == b'ltxt':
            if size < 20:
                raise WaveError('invalid region annotation')
            cue, count = struct.unpack('<II', exact(source, 8))
            if cue in lengths:
                raise WaveError('duplicate region annotation')
            lengths[cue] = count


def riff_chunk(kind, payload):
    """Serialize one RIFF chunk, including its word-alignment pad byte."""
    return (struct.pack('<4sI', kind, len(payload)) + payload
            + (b'\0' if len(payload) & 1 else b''))


@dataclass(frozen=True)
class ExportRequest:
    index: int
    cue_id: int
    region: Region
    first_frame: int
    end_frame: int
    pcm_bytes: int
    segment_first: int
    segment_last: int


class WaveCues:
    def __init__(self, source):
        self.source = source
        source.seek(0, 2)
        length = source.tell()
        source.seek(0)
        riff, size, profile = struct.unpack('<4sI4s', exact(source, 12))
        if riff != b'RIFF' or profile != b'WAVE' or size + 8 != length:
            raise WaveError('invalid RIFF/WAVE envelope')
        fmt = data = offsets = None
        labels, lengths = {}, {}
        metadata_size = 0
        for kind, start, count in chunks(source, length):
            if kind in (b'cue ', b'LIST'):
                metadata_size += count
                if metadata_size > MAX_METADATA:
                    raise WaveError('annotation budget exceeded')
            if kind == b'fmt ':
                if fmt is not None or count < 16:
                    raise WaveError('invalid fmt chunk')
                fmt = struct.unpack('<HHIIHH', exact(source, 16))
            elif kind == b'data':
                if data is not None:
                    raise WaveError('multiple data chunks')
                data = start, count
            elif kind == b'cue ':
                if offsets is not None:
                    raise WaveError('multiple cue chunks')
                offsets = cue_offsets(source, count)
            elif kind == b'LIST':
                if count < 4:
                    raise WaveError('invalid LIST chunk')
                if exact(source, 4) == b'adtl':
                    annotations(source, start + count, labels, lengths)
        if fmt is None or data is None:
            raise WaveError('missing fmt or data')
        codec, channels, rate, byte_rate, stride, bits = fmt
        if (codec != 1 or not 1 <= channels <= 8 or rate < 1 or bits not in (8, 16, 24, 32)
                or stride != channels * (bits // 8) or byte_rate != rate * stride or data[1] % stride):
            raise WaveError('unsupported PCM format or incomplete frame')
        offsets = offsets or {}
        total = data[1] // stride
        if (set(labels) | set(lengths)) - offsets.keys():
            raise WaveError('annotation references an unknown cue')
        self._regions = {}
        for cue, offset in offsets.items():
            frames = lengths.get(cue, 0)
            if offset + frames > total:
                raise WaveError('cue region outside audio')
            self._regions[cue] = Region(cue, offset, frames, labels.get(cue))
        self._data_start, self._stride = data[0], stride
        self.sample_rate = rate
        self._channels = channels
        self._bits = bits
        self._byte_rate = byte_rate
        self._total_frames = total

    @property
    def regions(self):
        return tuple(self._regions.values())

    def read(self, cue):
        try:
            region = self._regions[cue]
        except KeyError as exc:
            raise WaveError('unknown cue') from exc
        count = region.frame_count * self._stride
        if count > MAX_READ:
            raise WaveError('region exceeds read budget')
        self.source.seek(self._data_start + region.first_frame * self._stride)
        return exact(self.source, count)

    # ------------------------------------------------------------------ export

    def export_verified(self, cues, digests, destination):
        """Verify digest segments of requested regions and export a WAVE.

        Returns a tuple of ``'ok'``/``'damaged'`` statuses in request order.
        Only the healthy fragments are concatenated into ``destination``;
        the target is replaced atomically and is never touched when every
        requested fragment is damaged (or validation fails).
        """
        requests = self._plan_export_requests(cues)
        digest_values = self._validate_export_digests(digests)
        dest_path = self._validate_export_destination(destination)
        self._ensure_destination_distinct(dest_path)

        parent = os.path.dirname(dest_path)
        staging = None
        spool_handles = []
        try:
            staging = tempfile.mkdtemp(prefix='.wave-cues-', dir=parent)
            spool_paths = []
            for request in requests:
                spool_path = os.path.join(staging, f'slot-{request.index:02d}.pcm')
                spool_paths.append(spool_path)
                spool_handles.append(open(spool_path, 'wb'))

            covered = sorted({
                segment
                for request in requests
                for segment in range(request.segment_first, request.segment_last + 1)
            })
            segment_matches = {}
            for segment in covered:
                segment_bytes = self._read_pcm_segment(segment)
                actual = hashlib.sha256(segment_bytes).digest()
                segment_matches[segment] = hmac.compare_digest(
                    actual, digest_values[segment])

                seg_start = segment * SEGMENT_FRAMES
                seg_end = min(seg_start + SEGMENT_FRAMES, self._total_frames)
                for request in requests:
                    if not (request.segment_first <= segment <= request.segment_last):
                        continue
                    overlap_start = max(request.first_frame, seg_start)
                    overlap_end = min(request.end_frame, seg_end)
                    byte_start = (overlap_start - seg_start) * self._stride
                    byte_end = (overlap_end - seg_start) * self._stride
                    spool_handles[request.index].write(
                        segment_bytes[byte_start:byte_end])

            for handle in spool_handles:
                handle.flush()
                handle.close()
            spool_handles.clear()

            statuses = []
            kept = []
            for request in requests:
                healthy = all(
                    segment_matches[segment]
                    for segment in range(request.segment_first, request.segment_last + 1))
                statuses.append(STATUS_OK if healthy else STATUS_DAMAGED)
                if healthy:
                    kept.append(request)

            if not kept:
                return tuple(statuses)

            final_path = os.path.join(staging, 'export.wav')
            self._write_export_wave(final_path, kept, spool_paths)
            os.replace(final_path, dest_path)
            return tuple(statuses)
        except WaveError:
            raise
        except OSError as exc:
            raise WaveError(f'export failed: {exc}') from exc
        finally:
            for handle in spool_handles:
                try:
                    handle.close()
                except OSError:
                    pass
            if staging is not None:
                shutil.rmtree(staging, ignore_errors=True)

    def _plan_export_requests(self, cues):
        if isinstance(cues, (str, bytes)):
            raise WaveError('cues must be a sequence of cue ids')
        try:
            cue_ids = list(cues)
        except TypeError as exc:
            raise WaveError('cues must be a sequence of cue ids') from exc
        if not 1 <= len(cue_ids) <= MAX_REQUESTS:
            raise WaveError('cues must contain between 1 and 32 cue ids')
        requests = []
        for index, cue_id in enumerate(cue_ids):
            if isinstance(cue_id, bool) or not isinstance(cue_id, int):
                raise WaveError('cue id must be an integer')
            region = self._regions.get(cue_id)
            if region is None:
                raise WaveError('unknown cue')
            if region.frame_count <= 0:
                raise WaveError('cue has no actual region length')
            pcm_bytes = region.frame_count * self._stride
            if pcm_bytes > MAX_READ:
                raise WaveError('region exceeds read budget')
            first_frame = region.first_frame
            end_frame = first_frame + region.frame_count
            requests.append(ExportRequest(
                index=index,
                cue_id=cue_id,
                region=region,
                first_frame=first_frame,
                end_frame=end_frame,
                pcm_bytes=pcm_bytes,
                segment_first=first_frame // SEGMENT_FRAMES,
                segment_last=(end_frame - 1) // SEGMENT_FRAMES,
            ))
        return requests

    def _validate_export_digests(self, digests):
        expected_count = (
            self._total_frames + SEGMENT_FRAMES - 1) // SEGMENT_FRAMES
        # A lone 32-byte digest is convenient shorthand for the one-segment case.
        if expected_count == 1 and isinstance(digests, (bytes, bytearray, memoryview)) \
                and len(digests) == DIGEST_SIZE:
            return [bytes(digests)]
        if isinstance(digests, (str, bytes)):
            raise WaveError('digests must be a sequence of 32-byte digests')
        try:
            count = len(digests)
        except TypeError:
            try:
                digests = list(digests)
            except TypeError as exc:
                raise WaveError('digests must be a sequence of 32-byte digests') from exc
            count = len(digests)
        if count != expected_count:
            raise WaveError('digest count does not match PCM segment count')
        # Fast path: the usual list/tuple already holds plain 32-byte bytes.
        if isinstance(digests, (list, tuple)) and all(
                isinstance(item, bytes) and len(item) == DIGEST_SIZE
                for item in digests):
            return digests
        values = []
        for item in digests:
            if isinstance(item, memoryview):
                item = item.tobytes()
            elif isinstance(item, bytearray):
                item = bytes(item)
            elif not isinstance(item, bytes):
                raise WaveError('each digest must be 32 bytes')
            if len(item) != DIGEST_SIZE:
                raise WaveError('each digest must be exactly 32 bytes')
            values.append(item)
        return values

    def _validate_export_destination(self, destination):
        if isinstance(destination, os.PathLike):
            path = os.fspath(destination)
        elif isinstance(destination, (str, bytes)):
            path = destination
        else:
            raise WaveError('destination must be a file path')
        if isinstance(path, bytes):
            path = os.fsdecode(path)
        if not path:
            raise WaveError('invalid destination path')
        path = os.path.abspath(path)
        parent = os.path.dirname(path)
        if not os.path.isdir(parent):
            raise WaveError('destination parent directory does not exist')
        return path

    def _ensure_destination_distinct(self, dest_path):
        source_name = getattr(self.source, 'name', None)
        if source_name is None:
            return
        try:
            source_path = os.fsdecode(os.fspath(source_name))
        except (TypeError, ValueError):
            return
        if source_path == os.path.abspath(dest_path):
            raise WaveError('destination must differ from the source recording')
        try:
            if os.path.samefile(source_path, dest_path):
                raise WaveError('destination must differ from the source recording')
        except OSError:
            pass

    def _read_pcm_segment(self, segment):
        """Read exactly one digest segment's interleaved PCM bytes once."""
        seg_start_frame = segment * SEGMENT_FRAMES
        seg_end_frame = min(seg_start_frame + SEGMENT_FRAMES, self._total_frames)
        length = (seg_end_frame - seg_start_frame) * self._stride
        self.source.seek(self._data_start + seg_start_frame * self._stride)
        buffer = bytearray(length)
        done = 0
        while done < length:
            chunk = self.source.read(length - done)
            if not chunk:
                raise WaveError('unexpected end of PCM data')
            if len(chunk) > length - done:
                raise WaveError('source read returned more bytes than requested')
            buffer[done:done + len(chunk)] = chunk
            done += len(chunk)
        return buffer

    def _write_export_wave(self, final_path, kept, spool_paths):
        """Stream the concatenated healthy fragments plus renumbered annotations."""
        output_pcm_bytes = sum(request.pcm_bytes for request in kept)

        cue_records = bytearray()
        list_payload = bytearray(b'adtl')
        next_cue_id = 1
        output_frame_offset = 0

        for request in kept:
            fragment_start = request.first_frame
            fragment_end = request.end_frame
            for annotation in self.regions:
                if annotation.frame_count > 0:
                    ann_start = annotation.first_frame
                    ann_end = ann_start + annotation.frame_count
                    overlap_start = max(ann_start, fragment_start)
                    overlap_end = min(ann_end, fragment_end)
                    if overlap_end <= overlap_start:
                        continue
                    out_position = output_frame_offset + (overlap_start - fragment_start)
                    out_length = overlap_end - overlap_start
                    label = annotation.label
                else:
                    point = annotation.first_frame
                    if not (fragment_start <= point < fragment_end):
                        continue
                    out_position = output_frame_offset + (point - fragment_start)
                    out_length = 0
                    label = annotation.label

                cue_id = next_cue_id
                next_cue_id += 1
                cue_records.extend(struct.pack(
                    '<II4sIII', cue_id, out_position, b'data', 0, 0, out_position))
                if label is not None:
                    label_bytes = label.encode('utf-8')
                    labl_payload = struct.pack('<I', cue_id) + label_bytes + b'\0'
                    list_payload.extend(riff_chunk(b'labl', labl_payload))
                if out_length > 0:
                    ltxt_payload = struct.pack(
                        '<II4sHHHH', cue_id, out_length, b'rgn ', 0, 0, 0, 0)
                    list_payload.extend(riff_chunk(b'ltxt', ltxt_payload))

            output_frame_offset += request.region.frame_count

        cue_count = next_cue_id - 1
        cue_chunk = riff_chunk(b'cue ', struct.pack('<I', cue_count) + bytes(cue_records))
        list_chunk = riff_chunk(b'LIST', bytes(list_payload))
        fmt_chunk = riff_chunk(b'fmt ', struct.pack(
            '<HHIIHH', 1, self._channels, self.sample_rate,
            self._byte_rate, self._stride, self._bits))
        data_header = struct.pack('<4sI', b'data', output_pcm_bytes)
        data_pad = b'\0' if output_pcm_bytes & 1 else b''
        riff_size = (4 + len(fmt_chunk) + len(data_header)
                     + output_pcm_bytes + len(data_pad)
                     + len(list_chunk) + len(cue_chunk))

        with open(final_path, 'wb') as output:
            output.write(struct.pack('<4sI4s', b'RIFF', riff_size, b'WAVE'))
            output.write(fmt_chunk)
            output.write(data_header)
            for request in kept:
                with open(spool_paths[request.index], 'rb') as spool:
                    while True:
                        block = spool.read(65536)
                        if not block:
                            break
                        output.write(block)
            output.write(data_pad)
            output.write(list_chunk)
            output.write(cue_chunk)
            output.flush()
            os.fsync(output.fileno())




# ====================================================================== Capture

class _DirectoryLock:
    """An flock held for the lifetime of this object.

    Writers take an exclusive lock; snapshot registration/release take a
    shared lock.  flock locks are tied to the open file description, so a
    hard process exit releases them automatically.
    """

    def __init__(self, directory, shared):
        self._fd = os.open(os.path.join(directory, CAPTURE_LOCK),
                           os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        except OSError:
            os.close(self._fd)
            raise

    def release(self):
        if self._fd >= 0:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = -1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()


class _WriterLease:
    """Per-call ownership marker for a batch/pack writer.

    The marker file carries an exclusive flock for the whole ``put`` /
    ``import_pack`` call (including the long, lock-free input/staging phase).
    Garbage collection probes markers with a non-blocking lock: a held marker
    means another live writer owns its ``.tmp-<token>-*`` staging files; a
    releasable marker belongs to a process that was killed and whose stages
    are safe to reclaim.  The flock is released automatically by the kernel
    on SIGKILL.
    """

    def __init__(self, directory):
        self.directory = directory
        self.token = 'w' + str(os.getpid()) + '-' + os.urandom(6).hex()
        self.path = _writer_marker_path(directory, self.token)
        self._fd = os.open(self.path, os.O_RDWR | os.O_CREAT | os.O_EXCL,
                           0o600)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BaseException:
            os.close(self._fd)
            self._fd = -1
            try:
                os.unlink(self.path)
            except FileNotFoundError:
                pass
            raise

    def release(self):
        if self._fd >= 0:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = -1
        try:
            os.unlink(self.path)
        except FileNotFoundError:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()


def _writer_marker_path(directory, owner):
    return os.path.join(
        directory,
        CAPTURE_WRITER_MARKER_PREFIX + owner + CAPTURE_WRITER_MARKER_SUFFIX)


def _tmp_owner_token(name):
    """Return the lease token embedded in an owner-tagged temp name.

    Owner-tagged staging files look like ``.tmp-<token>-<random>``; legacy
    ``mkstemp`` names (``.tmp-<random>``) have no owner segment and are
    always reclaimable.
    """
    if not name.startswith(CAPTURE_TMP_PREFIX):
        return None
    rest = name[len(CAPTURE_TMP_PREFIX):]
    if '-' not in rest:
        return None
    owner, _random = rest.rsplit('-', 1)
    return owner or None


def _writer_lease_is_live(directory, owner):
    """True iff the owner's marker flock is currently held by a live caller."""
    path = _writer_marker_path(directory, owner)
    try:
        probe = os.open(path, os.O_RDONLY)
    except FileNotFoundError:
        return False
    except OSError:
        # Unreadable marker: conservatively treat its stages as live.
        return True
    try:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(probe, fcntl.LOCK_UN)
        return False
    finally:
        os.close(probe)


def _coerce_int(value, what):
    if isinstance(value, bool) or not isinstance(value, int):
        raise WaveError(f'{what} must be an integer')
    return value


def _block_filename(channel, block_index, revision):
    return f'b{channel:02d}-{block_index:08x}-r{revision:08x}.pcm'


def _block_path(directory, channel, block_index, revision):
    return os.path.join(directory,
                        _block_filename(channel, block_index, revision))


def _parse_block_filename(name):
    parts = name.split('-')
    if len(parts) != 3 or not parts[0].startswith('b') \
            or not parts[2].startswith('r') or not name.endswith('.pcm'):
        return None
    try:
        channel = int(parts[0][1:], 10)
        block_index = int(parts[1], 16)
        revision = int(parts[2][1:-4], 16)
    except ValueError:
        return None
    return channel, block_index, revision


def _block_span(block_index, total_frames):
    first = block_index * CAPTURE_BLOCK_FRAMES
    last = min(first + CAPTURE_BLOCK_FRAMES, total_frames)
    return first, last


def _stripe_payload_bytes(block_index, total_frames, width):
    """Payload length of one channel's block in a stripe (actual frames)."""
    _first, last = _block_span(block_index, total_frames)
    first = block_index * CAPTURE_BLOCK_FRAMES
    return (last - first) * width


def _prot_filename(block_index, generation):
    return (f'{CAPTURE_PROT_PREFIX}s{block_index:08x}'
            f'-g{generation:08x}{CAPTURE_PROT_SUFFIX}')


def _capture_crash_hook(point):
    """Test-only deterministic crash injection (inert unless env is set).

    The protected acceptance worker arms ``WAVE_CUES_CAPTURE_CRASH`` and is
    then SIGKILLed at a named commit window, exercising the same crash
    semantics as an external ``kill -9``.
    """
    if os.environ.get('WAVE_CUES_CAPTURE_CRASH') == point:
        os.kill(os.getpid(), signal.SIGKILL)


def _xor_into(destination, source, length):
    for index in range(length):
        destination[index] ^= source[index]


def _load_protected_stripe(directory, stripe, channels, width, total_frames,
                           revisions, prot_rec):
    """Verify one stripe's referenced blocks and recover at most one bad one.

    ``revisions`` maps every channel to the block revision the view pins.
    ``prot_rec`` is the protection record (``digests`` list and parity file
    name) belonging to that exact pinned stripe generation.

    Returns ``{channel: confirmed_payload_bytes}`` covering every channel.
    A missing/truncated/equal-length-modified block is detected through its
    SHA-256 digest; a single bad block is reconstructed with the XOR parity
    and the result is checked against the expected digest.  Two or more bad
    blocks, an unavailable parity, or a failed recovery raise
    :class:`WaveError` whose message contains ``unrecoverable``.
    """
    length = _stripe_payload_bytes(stripe, total_frames, width)
    blocks = {}
    bad_channels = []
    for channel in range(channels):
        path = _block_path(directory, channel, stripe, revisions[channel])
        try:
            with open(path, 'rb') as handle:
                data = handle.read(length)
            if len(data) != length:
                raise OSError('short block read')
        except OSError:
            bad_channels.append(channel)
            continue
        blocks[channel] = data

    if prot_rec is None:
        # A complete pinned stripe always carries its generation's record;
        # without it the samples cannot be authenticated.
        raise WaveError(
            f'unrecoverable protected stripe block={stripe}: '
            'protection record is missing')

    digests = prot_rec['digests']
    for channel, data in list(blocks.items()):
        actual = hashlib.sha256(data).hexdigest()
        if not hmac.compare_digest(actual, digests[channel]):
            del blocks[channel]
            bad_channels.append(channel)

    if not bad_channels:
        return blocks
    if len(bad_channels) >= 2:
        raise WaveError(
            f'unrecoverable protected stripe block={stripe}: '
            f'{len(bad_channels)} corrupted blocks channels={bad_channels}')

    bad_channel = bad_channels[0]
    parity_path = os.path.join(directory, prot_rec['file'])
    try:
        with open(parity_path, 'rb') as handle:
            parity = handle.read(length)
        if len(parity) != length:
            raise OSError('short parity read')
    except OSError as exc:
        raise WaveError(
            f'unrecoverable protected stripe block={stripe}: '
            'parity block unavailable') from exc

    recovered = bytearray(parity)
    for channel, data in blocks.items():
        _xor_into(recovered, data, length)
    recovered_bytes = bytes(recovered)
    if not hmac.compare_digest(
            hashlib.sha256(recovered_bytes).hexdigest(),
            digests[bad_channel]):
        raise WaveError(
            f'unrecoverable protected stripe block={stripe}: '
            'recovered bytes fail the confirmed digest')
    blocks[bad_channel] = recovered_bytes
    return blocks


def _atomic_write_bytes(path, data):
    """Write ``data`` to ``path`` via a same-directory temp file + fsync."""
    directory = os.path.dirname(path)
    fd, tmp = tempfile.mkstemp(prefix=CAPTURE_TMP_PREFIX, dir=directory)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    dir_fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _stage_bytes(directory, data, owner=None):
    """Stage ``data`` in a uniquely named temp file; return its path.

    The file carries no committed block name, so readers ignore it and
    garbage collection can reclaim it safely once the exclusive lock shows
    no writer is actively staging.  When ``owner`` is a lease token the name
    embeds it so owner-aware garbage collection can skip a live writer's
    files (used by both ``put`` and ``import_pack``).
    """
    prefix = CAPTURE_TMP_PREFIX
    if owner:
        prefix = CAPTURE_TMP_PREFIX + owner + '-'
    fd, tmp = tempfile.mkstemp(prefix=prefix, dir=directory)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return tmp


class _PackSourceReader:
    """Exact-framing reader for a pack source exposing only ``read(n)``.

    Non-empty short reads are tolerated (looped until the requested count is
    gathered); an empty read means EOF and surfaces as a format error when
    more bytes were expected.  Every byte consumed as part of the pack
    prefix is fed to the SHA-256 hasher exactly once; the 32-byte digest is
    read without hashing.  Any bytes a misbehaving source returns past the
    requested count are buffered and later reported as trailing bytes.
    """

    def __init__(self, source):
        self._source = source
        self._pending = b''
        self.hasher = hashlib.sha256()

    def _raw_read(self, count):
        try:
            chunk = self._source.read(count)
        except OSError as exc:
            raise WaveError(f'pack input I/O error: {exc}') from exc
        if chunk is None:
            return b''
        if isinstance(chunk, (bytearray, memoryview)):
            chunk = bytes(chunk)
        if not isinstance(chunk, bytes):
            raise WaveError(
                'invalid pack format: source read() must return bytes')
        return chunk

    def read_exact(self, count, *, hash_bytes=True):
        out = bytearray()
        while len(out) < count:
            if self._pending:
                take = self._pending[:count - len(out)]
                out.extend(take)
                self._pending = self._pending[len(take):]
                continue
            chunk = self._raw_read(count - len(out))
            if not chunk:
                raise WaveError(
                    'invalid pack format: unexpected end of pack before '
                    'the declared record/digest boundary')
            needed = count - len(out)
            if len(chunk) > needed:
                self._pending = chunk[needed:]
                chunk = chunk[:needed]
            out.extend(chunk)
        data = bytes(out)
        if hash_bytes:
            self.hasher.update(data)
        return data

    def ensure_eof(self):
        if self._pending:
            raise WaveError(
                'invalid pack format: extra bytes after the pack digest')
        trailing = self._raw_read(1)
        if trailing:
            raise WaveError(
                'invalid pack format: extra bytes after the pack digest')


def _decode_pack_payload(compressed, expected_length):
    """Decode one record payload and enforce exactly one complete zlib stream.

    The decompressed length must equal the block geometry's exact PCM byte
    count.  A truncated stream, a zlib error, output longer than the block
    (a decompression bomb or wrong geometry) or any bytes after the zlib
    stream are all format errors.  The output cap keeps the per-record heap
    footprint bounded regardless of the compressed input.
    """
    decoder = zlib.decompressobj()
    try:
        decoded = decoder.decompress(compressed, expected_length + 1)
        tail = decoder.flush()
    except zlib.error as exc:
        raise WaveError(
            f'invalid pack format: record payload is not a zlib stream: '
            f'{exc}') from exc
    if tail:
        decoded += tail
    if not decoder.eof or decoder.unused_data:
        raise WaveError(
            'invalid pack format: record payload must be exactly one '
            'complete zlib stream with no trailing bytes')
    if len(decoded) != expected_length:
        raise WaveError(
            'invalid pack format: decoded PCM length does not match the '
            "block's actual frame count")
    return decoded


class CaptureSnapshot:
    """Fixed read view of a :class:`CaptureArchive`.

    The snapshot pins the revisions present when it opened and keeps an
    flock on its pin file for liveness; garbage collection never removes
    a pinned block file.  Reads need no lock because published block files
    are immutable (a correction always gets a new filename).
    """

    def __init__(self, archive, snap_dir, pinned, regions, pin_fd,
                 pinned_protection=None):
        self._archive = archive
        self._dir = snap_dir
        self._pinned = pinned          # (channel, block) -> revision
        # block index (int) -> protection record pinned for this view
        self._pinned_protection = pinned_protection or {}
        self._regions = regions
        self._pin_fd = pin_fd
        self._closed = False

    @property
    def regions(self):
        return self._regions

    def read(self, cue):
        if self._closed:
            raise WaveError('snapshot is closed')
        region = next((r for r in self._regions if r.cue == cue), None)
        if region is None:
            raise WaveError('unknown cue')
        if region.frame_count == 0:
            return b''
        archive = self._archive
        channels = archive.channels
        width = archive.bits // 8
        read_bytes = region.frame_count * channels * width
        if read_bytes > MAX_READ:
            raise WaveError('region exceeds read budget')

        first_block = region.first_frame // CAPTURE_BLOCK_FRAMES
        end_block = (region.first_frame + region.frame_count - 1) \
            // CAPTURE_BLOCK_FRAMES
        needed = {
            (channel, block_index)
            for channel in range(channels)
            for block_index in range(first_block, end_block + 1)
        }
        absent = sorted(needed - self._pinned.keys())
        if absent:
            channel, block_index = absent[0]
            raise WaveError(
                f'missing captured block channel={channel} block={block_index}')

        if archive.protected:
            return self._read_protected(
                region, read_bytes, first_block, end_block)

        output = bytearray(read_bytes)
        out = memoryview(output)
        region_end = region.first_frame + region.frame_count
        stride = channels * width
        handles = {}
        try:
            # One contiguous read per (channel, block) the region overlaps.
            for block_index in range(first_block, end_block + 1):
                block_first, block_last = _block_span(
                    block_index, archive.total_frames)
                lo = max(region.first_frame, block_first)
                hi = min(region_end, block_last)
                frame_span = hi - lo
                first_out_frame = lo - region.first_frame
                for channel in range(channels):
                    revision = self._pinned[(channel, block_index)]
                    handle = handles.get((channel, block_index))
                    if handle is None:
                        handle = open(_block_path(
                            archive.directory, channel,
                            block_index, revision), 'rb')
                        handles[(channel, block_index)] = handle
                    length = frame_span * width
                    handle.seek((lo - block_first) * width)
                    chunk = handle.read(length)
                    if len(chunk) != length:
                        raise WaveError(
                            f'missing captured block channel={channel} '
                            f'block={block_index}')
                    start = (first_out_frame * channels + channel) * width
                    if channels == 1:
                        out[start:start + length] = chunk
                    else:
                        src = memoryview(chunk)
                        for frame in range(frame_span):
                            position = start + frame * stride
                            out[position:position + width] = \
                                src[frame * width:(frame + 1) * width]
        finally:
            for handle in handles.values():
                handle.close()
        return bytes(output)

    def _read_protected(self, region, read_bytes, first_block, end_block):
        """Assemble the region from authenticated/recovered stripes.

        Every needed stripe is verified against the protection generation
        pinned when this snapshot opened; a single damaged referenced block
        is reconstructed from the stripe parity.  This path is read-only.
        """
        archive = self._archive
        channels = archive.channels
        width = archive._width
        output = bytearray(read_bytes)
        out = memoryview(output)
        region_end = region.first_frame + region.frame_count
        stride = channels * width

        for block_index in range(first_block, end_block + 1):
            revisions = {
                channel: self._pinned[(channel, block_index)]
                for channel in range(channels)
            }
            prot_rec = self._pinned_protection.get(block_index)
            stripe_bytes = _load_protected_stripe(
                archive.directory, block_index, channels, width,
                archive.total_frames, revisions, prot_rec)

            block_first, block_last = _block_span(
                block_index, archive.total_frames)
            lo = max(region.first_frame, block_first)
            hi = min(region_end, block_last)
            frame_span = hi - lo
            first_out_frame = lo - region.first_frame
            block_offset = (lo - block_first) * width
            for channel in range(channels):
                source = stripe_bytes[channel]
                length = frame_span * width
                chunk = source[block_offset:block_offset + length]
                start = (first_out_frame * channels + channel) * width
                if channels == 1:
                    out[start:start + length] = chunk
                else:
                    src = memoryview(chunk)
                    for frame in range(frame_span):
                        position = start + frame * stride
                        out[position:position + width] = \
                            src[frame * width:(frame + 1) * width]
        return bytes(output)

    def close(self):
        if self._closed:
            return
        self._closed = True
        # Coordinate with a concurrent garbage collector: it waits for the
        # directory lock, and we hold the shared lock until the pin is gone.
        lock = _DirectoryLock(self._archive.directory, shared=True)
        try:
            os.close(self._pin_fd)
            self._pin_fd = -1
            shutil.rmtree(self._dir, ignore_errors=True)
        finally:
            lock.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class CaptureArchive:
    """Crash-safe per-channel capture store with fixed revisioned snapshots."""

    def __init__(self, directory, manifest):
        self.directory = os.path.abspath(directory)
        self._manifest = manifest
        self.channels = manifest['channels']
        self.bits = manifest['bits']
        self.sample_rate = manifest['rate']
        self.total_frames = manifest['total_frames']
        self._width = self.bits // 8
        self.protected = bool(manifest.get('protected'))
        self._protection = manifest.get('protection') or {
            'scheme': CAPTURE_PROTECTED_SCHEME, 'stripes': {}}
        self._blocks = {
            (entry['channel'], entry['block']): entry
            for entry in manifest['blocks']
        }
        self._regions = tuple(
            Region(entry['cue'], entry['first_frame'],
                   entry['frame_count'], entry['label'])
            for entry in manifest['regions']
        )

    # ------------------------------------------------------------- lifecycle

    @classmethod
    def create(cls, directory, channels, bits, rate, total_frames, regions,
               protected=False):
        directory = os.path.abspath(directory)
        if not os.path.isdir(directory):
            raise WaveError('capture directory does not exist')
        if os.listdir(directory):
            raise WaveError('capture directory must be empty')

        channels = _coerce_int(channels, 'channels')
        bits = _coerce_int(bits, 'bits')
        rate = _coerce_int(rate, 'rate')
        total_frames = _coerce_int(total_frames, 'total_frames')
        protected = bool(protected)
        if not 1 <= channels <= 8:
            raise WaveError('channels must be between 1 and 8')
        if protected and not (CAPTURE_PROTECTED_MIN_CHANNELS <= channels
                              <= CAPTURE_PROTECTED_MAX_CHANNELS):
            raise WaveError(
                'protected capture mode requires 2 to 8 channels')
        if bits not in (8, 16, 24, 32):
            raise WaveError('bits must be 8, 16, 24 or 32')
        if rate < 1:
            raise WaveError('rate must be positive')
        if total_frames < 0:
            raise WaveError('total_frames must be non-negative')
        if total_frames * channels * (bits // 8) > CAPTURE_MAX_PCM:
            raise WaveError('interleaved PCM exceeds 64 MiB')

        manifest = {
            'format': 'wave-cues-capture',
            'version': 1,
            'channels': channels,
            'bits': bits,
            'rate': rate,
            'total_frames': total_frames,
            'block_frames': CAPTURE_BLOCK_FRAMES,
            'blocks': [],
            'regions': cls._validate_regions(regions, total_frames),
        }
        if protected:
            manifest['protected'] = True
            manifest['protection'] = {
                'scheme': CAPTURE_PROTECTED_SCHEME,
                'stripes': {},
            }
        lock = _DirectoryLock(directory, shared=False)
        try:
            cls._write_manifest(directory, manifest)
        finally:
            lock.release()
        return cls(directory, manifest)

    @classmethod
    def open(cls, directory):
        directory = os.path.abspath(directory)
        manifest_path = os.path.join(directory, CAPTURE_MANIFEST)
        if not os.path.isfile(manifest_path):
            raise WaveError('not a capture archive')
        manifest = cls._read_manifest_file(directory)
        cls._check_manifest(manifest)

        archive = cls(directory, manifest)
        lock = _DirectoryLock(directory, shared=False)
        try:
            archive._reconcile_after_open()
        finally:
            lock.release()
        return archive

    @staticmethod
    def _read_manifest_file(directory):
        manifest_path = os.path.join(directory, CAPTURE_MANIFEST)
        try:
            with open(manifest_path, 'rb') as handle:
                manifest = json.loads(handle.read().decode('utf-8'))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise WaveError('invalid capture manifest') from exc
        if not isinstance(manifest, dict):
            raise WaveError('invalid capture manifest')
        return manifest

    @staticmethod
    def _check_manifest(manifest):
        if not isinstance(manifest, dict):
            raise WaveError('invalid capture manifest')
        try:
            if manifest.get('format') != 'wave-cues-capture' \
                    or manifest.get('version') != 1:
                raise WaveError('invalid capture manifest')
            channels = manifest['channels']
            bits = manifest['bits']
            rate = manifest['rate']
            total_frames = manifest['total_frames']
            block_frames = manifest['block_frames']
            blocks = manifest['blocks']
            regions = manifest['regions']
        except (KeyError, TypeError) as exc:
            raise WaveError('invalid capture manifest') from exc
        if isinstance(channels, bool) or not isinstance(channels, int) \
                or not 1 <= channels <= 8:
            raise WaveError('invalid capture manifest')
        if bits not in (8, 16, 24, 32):
            raise WaveError('invalid capture manifest')
        if isinstance(rate, bool) or not isinstance(rate, int) or rate < 1:
            raise WaveError('invalid capture manifest')
        if isinstance(total_frames, bool) or not isinstance(total_frames, int) \
                or total_frames < 0:
            raise WaveError('invalid capture manifest')
        if block_frames != CAPTURE_BLOCK_FRAMES \
                or not isinstance(blocks, list) \
                or not isinstance(regions, list):
            raise WaveError('invalid capture manifest')
        seen = set()
        for entry in blocks:
            if not isinstance(entry, dict):
                raise WaveError('invalid capture manifest')
            try:
                key = (entry['channel'], entry['block'])
                revision = entry['revision']
                size = entry['bytes']
            except KeyError as exc:
                raise WaveError('invalid capture manifest') from exc
            if key in seen or not (0 <= key[0] < channels) \
                    or isinstance(key[1], bool) or key[1] < 0:
                raise WaveError('invalid capture manifest')
            if isinstance(revision, bool) or not isinstance(revision, int) \
                    or not 1 <= revision <= CAPTURE_MAX_REVISION:
                raise WaveError('invalid capture manifest')
            if isinstance(size, bool) or not isinstance(size, int) or size < 0:
                raise WaveError('invalid capture manifest')
            seen.add(key)
        CaptureArchive._validate_regions(regions, total_frames)
        protected = manifest.get('protected', False)
        if not isinstance(protected, bool):
            raise WaveError('invalid capture manifest')
        if protected:
            if not (CAPTURE_PROTECTED_MIN_CHANNELS <= channels
                    <= CAPTURE_PROTECTED_MAX_CHANNELS):
                raise WaveError('invalid protected capture manifest')
            protection = manifest.get('protection')
            if not isinstance(protection, dict) \
                    or protection.get('scheme') != CAPTURE_PROTECTED_SCHEME \
                    or not isinstance(protection.get('stripes'), dict):
                raise WaveError('invalid protection manifest')
            for key, record in protection['stripes'].items():
                try:
                    stripe = int(key)
                except (TypeError, ValueError) as exc:
                    raise WaveError('invalid protection stripe key') from exc
                if isinstance(stripe, bool) or stripe < 0 \
                        or not isinstance(record, dict):
                    raise WaveError('invalid protection record')
                filename = record.get('file')
                digests = record.get('digests')
                generation = record.get('gen')
                parity_bytes = record.get('bytes')
                if not isinstance(filename, str) or '/' in filename \
                        or os.path.basename(filename) != filename \
                        or not filename.startswith(CAPTURE_PROT_PREFIX) \
                        or not filename.endswith(CAPTURE_PROT_SUFFIX):
                    raise WaveError('invalid protection file name')
                if isinstance(generation, bool) or not isinstance(generation, int) \
                        or generation < 1:
                    raise WaveError('invalid protection generation')
                if isinstance(parity_bytes, bool) or not isinstance(parity_bytes, int) \
                        or parity_bytes < 0:
                    raise WaveError('invalid protection byte count')
                if not isinstance(digests, list) \
                        or len(digests) != channels \
                        or any(not isinstance(digest, str)
                               or len(digest) != 64
                               or any(ch not in '0123456789abcdef'
                                      for ch in digest)
                               for digest in digests):
                    raise WaveError('invalid protection digests')

    @staticmethod
    def _validate_regions(regions, total_frames):
        if isinstance(regions, (str, bytes)):
            raise WaveError('regions must be a sequence of Region values')
        try:
            region_list = list(regions)
        except TypeError as exc:
            raise WaveError('regions must be a sequence of Region values') from exc
        if len(region_list) > CAPTURE_MAX_REGIONS:
            raise WaveError('at most 64 regions are supported')
        records = []
        seen_cues = set()
        for item in region_list:
            if isinstance(item, Region):
                cue, first_frame, frame_count, label = (
                    item.cue, item.first_frame, item.frame_count, item.label)
            elif isinstance(item, dict):
                try:
                    cue = item['cue']
                    first_frame = item['first_frame']
                    frame_count = item['frame_count']
                    label = item['label']
                except KeyError as exc:
                    raise WaveError(
                        'each region must contain cue, first_frame, '
                        'frame_count and label') from exc
            else:
                try:
                    cue, first_frame, frame_count, label = item
                except (TypeError, ValueError) as exc:
                    raise WaveError(
                        'each region must contain cue, first_frame, '
                        'frame_count and label') from exc
            cue = _coerce_int(cue, 'cue')
            first_frame = _coerce_int(first_frame, 'first_frame')
            frame_count = _coerce_int(frame_count, 'frame_count')
            if cue in seen_cues:
                raise WaveError('duplicate cue id')
            if first_frame < 0 or frame_count < 0:
                raise WaveError('region geometry must be non-negative')
            if first_frame + frame_count > total_frames:
                raise WaveError('cue region outside audio')
            if label is not None:
                if not isinstance(label, str):
                    raise WaveError('label must be a string or None')
                if len(label.encode('utf-8')) > CAPTURE_MAX_LABEL_BYTES:
                    raise WaveError('label must use at most 64 UTF-8 bytes')
            seen_cues.add(cue)
            records.append({
                'cue': cue,
                'first_frame': first_frame,
                'frame_count': frame_count,
                'label': label,
            })
        return records

    def _reconcile_after_open(self):
        """Reconcile without touching another writer's staged data.

        A reader may open while a writer is mid-batch, so this never unlinks
        payload or temp files: only dead snapshot directories (whose flock is
        provably released) are reclaimed.  In default mode manifest entries
        whose payload vanished are trimmed.  In protected mode a missing,
        truncated or equal-length-modified payload is a stripe fault handled
        by verification/recovery, so committed coordinates are never dropped
        here.  The exclusive-locked commit path owns all data file garbage
        collection.
        """
        self._reap_dead_snapshots_locked()
        if self.protected:
            return
        survivors = []
        for entry in self._manifest['blocks']:
            path = _block_path(self.directory, entry['channel'],
                               entry['block'], entry['revision'])
            if os.path.isfile(path) and os.path.getsize(path) == entry['bytes']:
                survivors.append(entry)
            else:
                self._blocks.pop((entry['channel'], entry['block']), None)
        if len(survivors) != len(self._manifest['blocks']):
            self._manifest['blocks'] = survivors
            self._write_manifest(self.directory, self._manifest)

    # ------------------------------------------------------------------ put

    def put(self, blocks):
        """Commit one 1–32 block batch with the revision/duplicate protocol.

        A per-call writer lease tags this call's staging files so a concurrent
        pack import (or its garbage collection) never reaps them, and vice
        versa.  The commit re-reads the manifest under the exclusive lock so
        two pre-opened write ends (a direct ``put`` and an ``import_pack``
        process) cannot overwrite each other's commits.
        """
        with _WriterLease(self.directory) as lease:
            return self._put_blocks(blocks, lease.token)

    def _put_blocks(self, blocks, owner):
        # Phase 1 (no directory lock): consume the (possibly slow or blocking)
        # iterable one item at a time, validating each input and staging its
        # payload to a uniquely named temp file.  Readers ignore temp files,
        # so they keep working while a batch is still arriving, and nothing
        # here can make a half-applied batch visible.
        prepared = []
        coords = set()
        staged = []
        count = 0
        try:
            iterator = iter(blocks)
        except TypeError as exc:
            raise WaveError('blocks must be an iterable') from exc
        try:
            for item in iterator:
                count += 1
                if count > CAPTURE_MAX_BLOCKS_PER_BATCH:
                    raise WaveError('a batch must contain 1-32 blocks')
                try:
                    channel, first_frame, revision, pcm = item
                except (TypeError, ValueError) as exc:
                    raise WaveError(
                        'each block must be (channel, first_frame, '
                        'revision, pcm)') from exc
                channel = _coerce_int(channel, 'channel')
                first_frame = _coerce_int(first_frame, 'first_frame')
                revision = _coerce_int(revision, 'revision')
                if not 0 <= channel < self.channels:
                    raise WaveError('channel out of range')
                if first_frame % CAPTURE_BLOCK_FRAMES:
                    raise WaveError(
                        'first_frame must start on a block boundary')
                block_index = first_frame // CAPTURE_BLOCK_FRAMES
                block_first, block_last = _block_span(
                    block_index, self.total_frames)
                if block_first != first_frame or block_last <= block_first:
                    raise WaveError(
                        'block coordinate outside the recording')
                expected_bytes = (block_last - block_first) * self._width
                if not 1 <= revision <= CAPTURE_MAX_REVISION:
                    raise WaveError('revision out of range')
                if isinstance(pcm, str) or not isinstance(
                        pcm, (bytes, bytearray, memoryview)):
                    raise WaveError('pcm must be raw bytes')
                pcm = bytes(pcm)
                if len(pcm) != expected_bytes:
                    raise WaveError(
                        'pcm byte count does not match block frames')
                coord = (channel, block_index)
                if coord in coords:
                    raise WaveError('duplicate block coordinate in batch')
                coords.add(coord)
                current = self._blocks.get(coord)
                if current is None:
                    if revision != 1:
                        raise WaveError(
                            'first revision of a block must be 1')
                elif revision == current['revision']:
                    # In protected mode the committed file may itself be the
                    # damaged copy; phase 2 compares against the verified or
                    # parity-recovered confirmed bytes.
                    if not self.protected and pcm != \
                            self._read_committed_bytes(coord, current):
                        raise WaveError(
                            'conflicting content for the current revision')
                elif revision != current['revision'] + 1:
                    raise WaveError(
                        'correction revision must be current + 1')

                tmp_path = None
                if current is None or revision != current['revision']:
                    tmp_path = _stage_bytes(self.directory, pcm, owner=owner)
                    staged.append(tmp_path)
                prepared.append((coord, revision, pcm, tmp_path))
        except WaveError:
            self._discard_staged(staged)
            raise
        except Exception as exc:
            self._discard_staged(staged)
            raise WaveError(f'block iteration failed: {exc}') from exc
        if count == 0:
            raise WaveError('a batch must contain 1-32 blocks')

        # Phase 2: the exclusive lock guards only the short rename + commit.
        lock = _DirectoryLock(self.directory, shared=False)
        try:
            if self.protected:
                return self._commit_protected_locked(prepared, staged)
            return self._commit_default_locked(prepared, staged)
        except BaseException:
            # Un-renamed temp payloads are discarded; any already renamed file
            # is unreferenced by the unchanged manifest and is reclaimed by the
            # next successful commit's garbage collection.
            self._discard_staged(staged)
            raise
        finally:
            lock.release()

    def _commit_default_locked(self, prepared, staged):
        results = []
        new_entries = []
        # The exclusive lock serializes commits across processes; re-read the
        # manifest here so a long-lived handle cannot build its commit on a
        # stale cache and overwrite another writer's commit (a pack import
        # may have committed while this batch was still arriving).
        fresh_manifest = self._read_manifest_file(self.directory)
        self._check_manifest(fresh_manifest)
        fresh_blocks = {
            (entry['channel'], entry['block']): entry
            for entry in fresh_manifest['blocks']
        }
        for coord, revision, pcm, tmp_path in prepared:
            current = fresh_blocks.get(coord)
            if current is None:
                if revision != 1:
                    raise WaveError(
                        'first revision of a block must be 1')
            elif revision == current['revision']:
                if pcm != self._read_committed_bytes(coord, current):
                    raise WaveError(
                        'conflicting content for the current revision')
            elif revision != current['revision'] + 1:
                raise WaveError(
                    'correction revision must be current + 1')
            if current is not None and revision == current['revision']:
                results.append('duplicate')
                # Phase 1 may have staged a payload when its cached state was
                # stale; under the fresh lock state this is an identical
                # retransmission, so the staged copy is discarded.
                if tmp_path is not None:
                    try:
                        os.unlink(tmp_path)
                    except FileNotFoundError:
                        pass
                    try:
                        staged.remove(tmp_path)
                    except ValueError:
                        pass
            else:
                results.append(STATUS_OK)
                final_path = _block_path(
                    self.directory, coord[0], coord[1], revision)
                os.replace(tmp_path, final_path)
                staged.remove(tmp_path)
                new_entries.append({
                    'channel': coord[0],
                    'block': coord[1],
                    'revision': revision,
                    'bytes': len(pcm),
                })

        # Publish renamed payloads durably before the manifest points at
        # them; _atomic_write_bytes fsyncs the directory on commit too.
        if new_entries:
            _fsync_directory(self.directory)
        # ``fresh_manifest`` is a private parse from disk under the lock, so
        # merge into it directly (no whole-manifest JSON copy on the heap).
        new_manifest = fresh_manifest
        positions = {
            (entry['channel'], entry['block']): index
            for index, entry in enumerate(new_manifest['blocks'])
        }
        for entry in new_entries:
            key = (entry['channel'], entry['block'])
            position = positions.get(key)
            if position is None:
                positions[key] = len(new_manifest['blocks'])
                new_manifest['blocks'].append(entry)
            else:
                new_manifest['blocks'][position] = entry
        # Single publication point: the manifest replace is the commit.
        self._write_manifest(self.directory, new_manifest)
        self._manifest = new_manifest
        self._blocks = {
            (entry['channel'], entry['block']): entry
            for entry in new_manifest['blocks']
        }
        self._garbage_collect_locked()
        return tuple(results)

    # ---------------------------------------------------------- import_pack

    def import_pack(self, source):
        """Atomically import one complete ``CPK1`` pack from ``source``.

        ``source`` only needs ``read(n)``; non-empty short reads are legal
        and ``b''`` is EOF.  The pack carries 1–2048 mono block records
        (``<BIIH>`` coordinate/revision/compressed-length plus one complete
        zlib payload of the block's original PCM) followed by the SHA-256 of
        every preceding pack byte and then EOF.  Every structural, field,
        decoding, digest and EOF problem raises :class:`WaveError` whose
        message contains ``format``; a syntactically valid pack that cannot
        satisfy the revision/duplicate/conflict rules against the committed
        state at commit time raises one containing ``conflict`` and publishes
        nothing.  Returns the same ``'ok'``/``'duplicate'`` tuple as
        :meth:`put`, in pack order.  Protected archives reject the import.
        """
        if self.protected:
            raise WaveError(
                'import_pack is not supported in protected capture mode')
        lease = _WriterLease(self.directory)
        staged = []
        try:
            return self._import_pack_stream(source, lease.token, staged)
        except WaveError:
            self._discard_staged(staged)
            raise
        except OSError as exc:
            self._discard_staged(staged)
            raise WaveError(f'import pack I/O failure: {exc}') from exc
        finally:
            lease.release()

    def _import_pack_stream(self, source, owner, staged):
        reader = _PackSourceReader(source)

        header = reader.read_exact(CAPTURE_PACK_HEADER_SIZE)
        magic, record_count = CAPTURE_PACK_HEADER_STRUCT.unpack(header)
        if magic != CAPTURE_PACK_MAGIC:
            raise WaveError(
                f'invalid pack format: bad magic {magic!r}, expected '
                f'{CAPTURE_PACK_MAGIC!r}')
        if not isinstance(record_count, int) or \
                not 1 <= record_count <= CAPTURE_PACK_MAX_RECORDS:
            raise WaveError(
                f'invalid pack format: record count {record_count} is outside '
                f'1..{CAPTURE_PACK_MAX_RECORDS}')

        prepared = []
        seen_coords = set()
        for record_index in range(record_count):
            record_header = reader.read_exact(CAPTURE_PACK_RECORD_SIZE)
            channel, first_frame, revision, comp_length = \
                CAPTURE_PACK_RECORD_STRUCT.unpack(record_header)

            # Deterministic field/geometry validation: these are pack-format
            # rules (the state-dependent revision rules are re-checked under
            # the lock against the fresh committed manifest).
            if not 0 <= channel < self.channels:
                raise WaveError(
                    f'invalid pack format: record {record_index} channel '
                    f'{channel} out of range for {self.channels} channels')
            if first_frame % CAPTURE_BLOCK_FRAMES != 0:
                raise WaveError(
                    f'invalid pack format: record {record_index} first_frame '
                    f'{first_frame} is not on a {CAPTURE_BLOCK_FRAMES}-frame '
                    f'boundary')
            block_index = first_frame // CAPTURE_BLOCK_FRAMES
            block_first, block_last = _block_span(
                block_index, self.total_frames)
            if block_first != first_frame or block_last <= block_first:
                raise WaveError(
                    f'invalid pack format: record {record_index} coordinate '
                    f'(channel={channel}, block={block_index}) is outside '
                    f'the recording of {self.total_frames} frames')
            expected_length = (block_last - block_first) * self._width
            if not 1 <= revision <= CAPTURE_MAX_REVISION:
                raise WaveError(
                    f'invalid pack format: record {record_index} revision '
                    f'{revision} out of range')
            if not 1 <= comp_length <= CAPTURE_PACK_MAX_COMPRESSED:
                raise WaveError(
                    f'invalid pack format: record {record_index} compressed '
                    f'length {comp_length} is outside '
                    f'1..{CAPTURE_PACK_MAX_COMPRESSED}')
            coord = (channel, block_index)
            if coord in seen_coords:
                raise WaveError(
                    f'invalid pack format: duplicate coordinate {coord} '
                    f'within the pack')
            seen_coords.add(coord)

            compressed = reader.read_exact(comp_length)
            pcm = _decode_pack_payload(compressed, expected_length)
            tmp_path = _stage_bytes(self.directory, pcm, owner=owner)
            staged.append(tmp_path)
            prepared.append((coord, revision, tmp_path, expected_length))

        # The digest covers the header and every record header/payload just
        # consumed (the hasher saw exactly those bytes).  The digest itself
        # and the following EOF are not part of the hashed prefix.
        expected_digest = reader.read_exact(
            CAPTURE_PACK_DIGEST_SIZE, hash_bytes=False)
        reader.ensure_eof()
        actual_digest = reader.hasher.digest()
        if not hmac.compare_digest(expected_digest, actual_digest):
            raise WaveError(
                'invalid pack format: SHA-256 digest mismatch over the pack '
                'prefix')

        # Phase 2: the exclusive lock guards the short all-or-nothing commit.
        # The input has been fully consumed (including the tail), so holding
        # the lock here never blocks a direct writer that is still waiting at
        # an unconsumed pack tail in another process.
        lock = _DirectoryLock(self.directory, shared=False)
        try:
            return self._commit_pack_locked(prepared, staged)
        finally:
            lock.release()

    def _commit_pack_locked(self, prepared, staged):
        """Validate the whole pack against fresh state, then publish it.

        Every revision/duplicate/conflict decision runs before any payload
        rename, so a rejected pack leaves the manifest and every committed
        block untouched and all staging files are discarded by the caller.
        The manifest is re-read from disk under the lock so a direct ``put``
        that committed while this pack was streaming at its tail is the
        state the pack is judged against.
        """
        fresh_manifest = self._read_manifest_file(self.directory)
        self._check_manifest(fresh_manifest)
        fresh_blocks = {
            (entry['channel'], entry['block']): entry
            for entry in fresh_manifest['blocks']
        }

        decisions = []
        outcomes = []
        for coord, revision, tmp_path, expected_length in prepared:
            current = fresh_blocks.get(coord)
            if current is None:
                if revision != 1:
                    raise WaveError(
                        f'pack conflict at coordinate {coord}: first '
                        f'revision of a block must be 1')
                outcome = STATUS_OK
            elif revision == current['revision']:
                committed = self._read_committed_bytes(coord, current)
                with open(tmp_path, 'rb') as handle:
                    pack_pcm = handle.read(expected_length)
                if len(pack_pcm) != expected_length \
                        or pack_pcm != committed:
                    raise WaveError(
                        f'pack conflict at coordinate {coord}: revision '
                        f'{revision} is already confirmed with different '
                        f'bytes')
                outcome = 'duplicate'
            elif revision != current['revision'] + 1:
                raise WaveError(
                    f'pack conflict at coordinate {coord}: pack revision '
                    f'{revision} does not follow the committed revision '
                    f"{current['revision']}")
            else:
                outcome = STATUS_OK
            decisions.append(
                (coord, revision, tmp_path, expected_length, outcome))
            outcomes.append(outcome)

        # All records satisfy the commit rules: publish payloads under their
        # immutable revisioned names.  Duplicate staging copies are removed.
        new_entries = []
        for coord, revision, tmp_path, expected_length, outcome in decisions:
            if outcome == 'duplicate':
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass
                try:
                    staged.remove(tmp_path)
                except ValueError:
                    pass
                continue
            final_path = _block_path(
                self.directory, coord[0], coord[1], revision)
            os.replace(tmp_path, final_path)
            staged.remove(tmp_path)
            new_entries.append({
                'channel': coord[0],
                'block': coord[1],
                'revision': revision,
                'bytes': expected_length,
            })

        if new_entries:
            _fsync_directory(self.directory)

        # Merge into the private fresh manifest; the atomic replace below is
        # the single publication point and then this becomes the live cache.
        new_manifest = fresh_manifest
        positions = {
            (entry['channel'], entry['block']): index
            for index, entry in enumerate(new_manifest['blocks'])
        }
        for entry in new_entries:
            key = (entry['channel'], entry['block'])
            position = positions.get(key)
            if position is None:
                positions[key] = len(new_manifest['blocks'])
                new_manifest['blocks'].append(entry)
            else:
                new_manifest['blocks'][position] = entry
        # Single publication point: the manifest replace commits the whole
        # pack atomically; new snapshots see either the old or the new state.
        self._write_manifest(self.directory, new_manifest)
        self._manifest = new_manifest
        self._blocks = {
            (entry['channel'], entry['block']): entry
            for entry in new_manifest['blocks']
        }
        self._garbage_collect_locked()
        return tuple(outcomes)

    # ------------------------------------------------------- protected stripes

    def _resolve_current_stripe(self, stripe):
        """Verify/recover the current committed state of one stripe.

        Returns the confirmed ``{channel: bytes}`` for a complete protected
        stripe (a single damaged block is reconstructed), or ``None`` when
        the stripe is still incomplete and has no protection record yet.
        Raises :class:`WaveError` containing ``unrecoverable`` when committed
        samples cannot be authenticated or recovered.
        """
        revisions = {}
        for channel in range(self.channels):
            entry = self._blocks.get((channel, stripe))
            if entry is None:
                return None
            revisions[channel] = entry['revision']
        record = self._protection.get('stripes', {}).get(str(stripe))
        if record is None:
            raise WaveError(
                f'unrecoverable protected stripe block={stripe}: '
                'protection record is missing')
        return _load_protected_stripe(
            self.directory, stripe, self.channels, self._width,
            self.total_frames, revisions, record)

    def _commit_protected_locked(self, prepared, staged):
        """Atomic batch commit with per-stripe redundancy maintenance.

        All revision/duplicate/conflict checks and every stripe verification
        run before any payload rename, so a rejected batch changes nothing.
        New parity records are fully published before the manifest replace
        that is the single commit point; a kill at any earlier window leaves
        the previous committed batch fully readable by the same rules.
        """
        results = []
        touched_stripes = sorted({coord[1]
                                  for coord, _r, _p, _t in prepared})

        # Preflight the current state of every touched stripe.  A stripe
        # with two unverifiable blocks rejects the whole batch here.
        resolved = {
            stripe: self._resolve_current_stripe(stripe)
            for stripe in touched_stripes
        }

        decisions = []
        for coord, revision, pcm, tmp_path in prepared:
            current = self._blocks.get(coord)
            if current is None:
                if revision != 1:
                    raise WaveError(
                        'first revision of a block must be 1')
                outcome = STATUS_OK
            elif revision == current['revision']:
                stripe_payloads = resolved[coord[1]]
                if stripe_payloads is not None:
                    confirmed = stripe_payloads[coord[0]]
                else:
                    # Stripe not yet protected (still incomplete): judge the
                    # retransmission against the committed file as usual.
                    confirmed = self._read_committed_bytes(coord, current)
                if pcm != confirmed:
                    raise WaveError(
                        'conflicting content for the current revision')
                outcome = 'duplicate'
            elif revision != current['revision'] + 1:
                raise WaveError(
                    'correction revision must be current + 1')
            else:
                outcome = STATUS_OK
            decisions.append((coord, revision, pcm, tmp_path, outcome))
            results.append(outcome)

        # Publish the new/corrected block payloads under their final names.
        new_entries = []
        batch_payloads = {}
        for coord, revision, pcm, tmp_path, outcome in decisions:
            if outcome == 'duplicate':
                continue
            final_path = _block_path(
                self.directory, coord[0], coord[1], revision)
            os.replace(tmp_path, final_path)
            staged.remove(tmp_path)
            new_entries.append({
                'channel': coord[0],
                'block': coord[1],
                'revision': revision,
                'bytes': len(pcm),
            })
            batch_payloads.setdefault(coord[1], {})[coord[0]] = pcm
        if new_entries:
            dir_fd = os.open(self.directory, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)

        new_manifest = json.loads(json.dumps(self._manifest))
        positions = {
            (entry['channel'], entry['block']): index
            for index, entry in enumerate(new_manifest['blocks'])
        }
        for entry in new_entries:
            key = (entry['channel'], entry['block'])
            position = positions.get(key)
            if position is None:
                positions[key] = len(new_manifest['blocks'])
                new_manifest['blocks'].append(entry)
            else:
                new_manifest['blocks'][position] = entry

        protection = new_manifest.setdefault(
            'protection',
            {'scheme': CAPTURE_PROTECTED_SCHEME, 'stripes': {}})
        stripes_map = protection.setdefault('stripes', {})

        # Rebuild redundancy for every touched stripe that is complete in
        # the post-commit state.  Protection is generated only from confirmed
        # bytes: batch payloads are the legal new samples, untouched channels
        # come from verified/recovered current stripe state.  Parity payloads
        # are staged like block payloads and all renamed with a single
        # directory fsync, so a commit costs one directory sync per batch
        # rather than one per protection file.
        prot_publishes = []
        prot_temps = []
        try:
            for stripe in touched_stripes:
                post_revisions = {
                    entry['channel']: entry['revision']
                    for entry in new_manifest['blocks']
                    if entry['block'] == stripe
                }
                if len(post_revisions) != self.channels:
                    continue  # stripe still incomplete: no parity yet
                length = _stripe_payload_bytes(
                    stripe, self.total_frames, self._width)
                payloads = {}
                updates = batch_payloads.get(stripe, {})
                current_payloads = resolved[stripe]
                for channel in range(self.channels):
                    if channel in updates:
                        payloads[channel] = updates[channel]
                    elif current_payloads is not None:
                        payloads[channel] = current_payloads[channel]
                    else:
                        entry = self._blocks[(channel, stripe)]
                        payloads[channel] = self._read_committed_bytes(
                            (channel, stripe), entry)
                    if len(payloads[channel]) != length:
                        raise WaveError(
                            f'protected stripe block={stripe} payload geometry')

                digests = [
                    hashlib.sha256(payloads[channel]).hexdigest()
                    for channel in range(self.channels)
                ]
                parity = bytearray(length)
                for channel in range(self.channels):
                    _xor_into(parity, payloads[channel], length)

                old_record = stripes_map.get(str(stripe))
                generation = (old_record['gen'] + 1) if old_record else 1
                prot_name = _prot_filename(stripe, generation)
                prot_tmp = _stage_bytes(self.directory, bytes(parity))
                prot_temps.append(prot_tmp)
                prot_publishes.append((
                    prot_tmp,
                    os.path.join(self.directory, prot_name),
                    str(stripe),
                    {
                        'file': prot_name,
                        'gen': generation,
                        'bytes': length,
                        'digests': digests,
                    },
                ))

            for prot_tmp, prot_final, _key, _record in prot_publishes:
                os.replace(prot_tmp, prot_final)
                prot_temps.remove(prot_tmp)
            if prot_publishes:
                _fsync_directory(self.directory)
            # Test-only crash window: all new block and protection files are
            # on disk and durable, but the manifest replace has not happened.
            _capture_crash_hook('before-manifest')
            for _tmp, _final, key, record in prot_publishes:
                stripes_map[key] = record
        except BaseException:
            for prot_tmp in prot_temps:
                try:
                    os.unlink(prot_tmp)
                except FileNotFoundError:
                    pass
            raise

        # Single publication point: the manifest replace commits the batch
        # together with all new protection records it references.
        self._write_manifest(self.directory, new_manifest)
        self._manifest = new_manifest
        self._protection = new_manifest['protection']
        self._blocks = {
            (entry['channel'], entry['block']): entry
            for entry in new_manifest['blocks']
        }
        self._garbage_collect_locked()
        return tuple(results)

    @staticmethod
    def _discard_staged(staged):
        for path in staged:
            try:
                os.unlink(path)
            except FileNotFoundError:
                pass

    def _read_committed_bytes(self, coord, entry):
        path = _block_path(self.directory, coord[0], coord[1],
                           entry['revision'])
        with open(path, 'rb') as handle:
            data = handle.read(entry['bytes'])
        if len(data) != entry['bytes']:
            raise WaveError('committed block is truncated')
        return data

    # -------------------------------------------------------------- snapshot

    def snapshot(self):
        lock = _DirectoryLock(self.directory, shared=True)
        try:
            # Pin the latest committed state at THIS view's open instant.
            # The shared directory lock excludes a writer's exclusive commit
            # (and its garbage collection) for the whole registration, so
            # every block/protection record the pin names is still present
            # when the pin flock below is taken.  Reading the manifest afresh
            # (instead of the archive object's open-time cache) also lets a
            # long-lived reader process open views after the writer advanced.
            manifest = self._read_manifest_file(self.directory)
            manifest_blocks = manifest['blocks']
            manifest_protection = manifest.get('protection') or {
                'stripes': {}}
            manifest_protected = bool(manifest.get('protected'))

            serial = 1
            while True:
                snap_dir = os.path.join(
                    self.directory, f'{CAPTURE_SNAP_PREFIX}{serial:08d}')
                try:
                    os.mkdir(snap_dir)
                    break
                except FileExistsError:
                    serial += 1
            pinned = {
                (entry['channel'], entry['block']): entry['revision']
                for entry in manifest_blocks
            }
            pin_path = os.path.join(snap_dir, 'pin.json')
            payload = {
                f'{channel}/{block_index}': revision
                for (channel, block_index), revision in sorted(pinned.items())
            }
            pinned_protection = {}
            if manifest_protected:
                # Freeze the protection generation of every complete stripe
                # as of this view, so later corrections cannot change what the
                # snapshot can authenticate or recover.
                stripe_records = manifest_protection.get('stripes', {})
                payload['protection'] = {
                    str(stripe): dict(record)
                    for stripe, record in sorted(stripe_records.items(),
                                                 key=lambda item: int(item[0]))
                }
                pinned_protection = {
                    int(stripe): record
                    for stripe, record in payload['protection'].items()
                }
            _atomic_write_bytes(
                pin_path,
                (json.dumps(payload, separators=(',', ':')) + '\n')
                .encode('utf-8'))
            # Hold this flock for the snapshot's lifetime: the garbage
            # collector treats a locked pin file as a live snapshot.
            pin_fd = os.open(pin_path, os.O_RDONLY)
            try:
                fcntl.flock(pin_fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BaseException:
                os.close(pin_fd)
                shutil.rmtree(snap_dir, ignore_errors=True)
                raise
            try:
                return CaptureSnapshot(self, snap_dir, pinned,
                                       self._regions, pin_fd,
                                       pinned_protection=pinned_protection)
            except BaseException:
                os.close(pin_fd)
                shutil.rmtree(snap_dir, ignore_errors=True)
                raise
        finally:
            lock.release()

    @property
    def regions(self):
        return self._regions

    def close(self):
        return None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    # ------------------------------------------------------------- internals

    @staticmethod
    def _write_manifest(directory, manifest):
        _atomic_write_bytes(
            os.path.join(directory, CAPTURE_MANIFEST),
            (json.dumps(manifest, separators=(',', ':')) + '\n')
            .encode('utf-8'))

    def _reap_dead_snapshots_locked(self):
        """Remove snapshot directories whose pin flock has been released."""
        self._live_pins_locked()  # the helper reaps dead snapshots as it goes

    def _live_pins_locked(self):
        """Return pinned block triples and protection file names of live snaps.

        Returns ``(pinned_revisions, pinned_protection_files)`` where the
        first set holds ``(channel, block, revision)`` triples and the second
        holds the basenames of protection records pinned by live snapshots.
        """
        pinned_revisions = set()
        pinned_protection_files = set()
        for name in sorted(os.listdir(self.directory)):
            snap_dir = os.path.join(self.directory, name)
            if not (name.startswith(CAPTURE_SNAP_PREFIX)
                    and os.path.isdir(snap_dir)):
                continue
            pin_path = os.path.join(snap_dir, 'pin.json')
            try:
                with open(pin_path, 'rb') as handle:
                    raw = json.loads(handle.read().decode('utf-8'))
                if not isinstance(raw, dict):
                    raise ValueError('pin must be an object')
            except (OSError, ValueError, json.JSONDecodeError):
                # A pin we cannot parse might still belong to a live reader;
                # leave the directory and its block files alone rather than
                # risk reclaiming data a snapshot needs.
                continue
            probe = os.open(pin_path, os.O_RDONLY)
            try:
                try:
                    fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    for key, value in raw.items():
                        if key == 'protection' and isinstance(value, dict):
                            for record in value.values():
                                if isinstance(record, dict) \
                                        and isinstance(record.get('file'), str):
                                    pinned_protection_files.add(
                                        record['file'])
                            continue
                        try:
                            channel_text, block_text = key.split('/')
                            pinned_revisions.add(
                                (int(channel_text), int(block_text),
                                 int(value)))
                        except (ValueError, AttributeError, TypeError):
                            continue
                else:
                    fcntl.flock(probe, fcntl.LOCK_UN)
                    shutil.rmtree(snap_dir, ignore_errors=True)
            finally:
                os.close(probe)
        return pinned_revisions, pinned_protection_files

    def _garbage_collect_locked(self):
        """Reclaim staging temp files and block files nobody can still read.

        Only a writer holding the exclusive directory lock reaches here.
        Owner-tagged ``.tmp-<token>-*`` files whose lease marker is still
        locked belong to a live writer (a direct ``put`` or a pack import
        paused at its tail) and are skipped; every other temp file is either
        this call's already-renamed staging or a leftover of a killed
        process and is safe to remove.
        """
        for name in os.listdir(self.directory):
            if not name.startswith(CAPTURE_TMP_PREFIX):
                continue
            owner = _tmp_owner_token(name)
            if owner is not None and _writer_lease_is_live(
                    self.directory, owner):
                continue
            if owner is not None:
                try:
                    os.unlink(_writer_marker_path(self.directory, owner))
                except FileNotFoundError:
                    pass
            path = os.path.join(self.directory, name)
            try:
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path, ignore_errors=True)
                else:
                    os.unlink(path)
            except FileNotFoundError:
                pass
        # Reap lease markers abandoned by hard-killed writer processes.
        for name in os.listdir(self.directory):
            if not (name.startswith(CAPTURE_WRITER_MARKER_PREFIX)
                    and name.endswith(CAPTURE_WRITER_MARKER_SUFFIX)):
                continue
            owner = name[len(CAPTURE_WRITER_MARKER_PREFIX):
                         -len(CAPTURE_WRITER_MARKER_SUFFIX)]
            if not _writer_lease_is_live(self.directory, owner):
                try:
                    os.unlink(os.path.join(self.directory, name))
                except FileNotFoundError:
                    pass
        pinned_revisions, pinned_protection_files = self._live_pins_locked()
        current = {
            (entry['channel'], entry['block']): entry['revision']
            for entry in self._manifest['blocks']
        }
        for name in os.listdir(self.directory):
            parsed = _parse_block_filename(name)
            if parsed is None:
                continue
            channel, block_index, revision = parsed
            coord = (channel, block_index)
            keep = (current.get(coord) == revision
                    or (channel, block_index, revision) in pinned_revisions)
            if not keep:
                try:
                    os.unlink(os.path.join(self.directory, name))
                except FileNotFoundError:
                    pass

        # Protection parity records: keep the generation referenced by the
        # current manifest or by any live snapshot pin; reclaim older
        # generations and orphaned records from killed commits.
        current_protection_files = {
            record.get('file')
            for record in self._protection.get('stripes', {}).values()
            if isinstance(record, dict) and isinstance(record.get('file'), str)
        }
        for name in os.listdir(self.directory):
            if not (name.startswith(CAPTURE_PROT_PREFIX)
                    and name.endswith(CAPTURE_PROT_SUFFIX)):
                continue
            if name in current_protection_files \
                    or name in pinned_protection_files:
                continue
            try:
                os.unlink(os.path.join(self.directory, name))
            except FileNotFoundError:
                pass


# ====================================================================== Rolling
#
# Fixed-capacity rolling capture for an all-night recorder: one writer keeps
# the newest ``capacity`` stripes (each a full 4096-frame interleaved PCM
# block) in a single fixed ring file; the oldest stripe leaves the window at
# every sliding append.  Review views copy the exact selected bytes into
# process memory, so regions pinned by a reviewer keep their original bytes
# after the stripes slide out of the window and the ring slots are reused.
#
# Crash protocol (arbitrary SIGKILL, including inside an append): stripe ``i``
# is stored at ring slot ``i % (capacity + 1)``.  The extra slot means the
# slot the next append writes is never part of the currently committed
# window (a committed window is the last ``capacity`` contiguous stripes and
# occupies exactly ``capacity`` of the ``capacity + 1`` slots).  The ring
# write + fsync happens before the atomic manifest replace that is the single
# commit point.  A kill before the manifest commit leaves the complete old
# window; a kill after it leaves the complete window advanced by one stripe.

ROLLING_FORMAT = 'wave-cues-rolling'
ROLLING_VERSION = 1
ROLLING_STRIPE_FRAMES = 4096
ROLLING_MIN_CAPACITY = 128
ROLLING_MAX_CAPACITY = 4096
ROLLING_MAX_PCM = 64 * 1024 * 1024
ROLLING_MAX_FRAMES = 1 << 48
ROLLING_MAX_STRIPES = ROLLING_MAX_FRAMES // ROLLING_STRIPE_FRAMES  # 2**36
ROLLING_MAX_REGIONS = 8
ROLLING_MAX_VIEW_STRIPES = 8
ROLLING_MANIFEST = 'manifest.json'
ROLLING_RING = 'ring.bin'
ROLLING_TMP_PREFIX = '.roll-tmp-'
ROLLING_CRASH_ENV = 'WAVE_CUES_ROLLING_CRASH'


def _rolling_crash_hook(point):
    """Test-only deterministic crash injection (inert unless env is set).

    Our own acceptance scripts arm ``WAVE_CUES_ROLLING_CRASH`` with the exact
    library point name.  The hook also recognizes the point vocabulary used by
    the repository's other crash acceptances (``before-manifest`` etc.), so an
    external driver written against the convention hits the same window.
    """
    configured = os.environ.get(ROLLING_CRASH_ENV)
    if not configured:
        return
    if configured == point:
        os.kill(os.getpid(), signal.SIGKILL)
        return
    if point == 'after-ring-fsync' and configured in (
            'before-manifest', 'before-commit', 'pre-commit',
            'after-ring', 'after-write', 'commit'):
        # Ring stripe is durable; the manifest commit has not been published.
        os.kill(os.getpid(), signal.SIGKILL)
    if point == 'after-commit' and configured in (
            'after-manifest', 'after-commit', 'committed', 'after-receipt'):
        os.kill(os.getpid(), signal.SIGKILL)


def _rolling_read_manifest(directory):
    manifest_path = os.path.join(directory, ROLLING_MANIFEST)
    try:
        with open(manifest_path, 'rb') as handle:
            manifest = json.loads(handle.read().decode('utf-8'))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WaveError('invalid rolling manifest') from exc
    if not isinstance(manifest, dict):
        raise WaveError('invalid rolling manifest')
    return manifest


def _rolling_write_manifest(directory, manifest):
    """Atomically publish the rolling manifest (temp + replace + dir fsync)."""
    payload = (json.dumps(manifest, separators=(',', ':')) + '\n').encode('utf-8')
    fd, tmp = tempfile.mkstemp(prefix=ROLLING_TMP_PREFIX, dir=directory)
    try:
        with os.fdopen(fd, 'wb') as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, os.path.join(directory, ROLLING_MANIFEST))
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    _fsync_directory(directory)


def _rolling_cleanup_temps(directory):
    """Remove staging leftovers from a writer killed during manifest publish."""
    for name in os.listdir(directory):
        if name.startswith(ROLLING_TMP_PREFIX):
            try:
                os.unlink(os.path.join(directory, name))
            except FileNotFoundError:
                pass


def _check_rolling_manifest(manifest):
    if manifest.get('format') != ROLLING_FORMAT \
            or manifest.get('version') != ROLLING_VERSION:
        raise WaveError('not a rolling capture directory')
    try:
        channels = manifest['channels']
        bits = manifest['bits']
        rate = manifest['rate']
        capacity = manifest['capacity']
        stripe_frames = manifest['stripe_frames']
        stripe_bytes = manifest['bytes_per_stripe']
        ring_slots = manifest['ring_slots']
        next_stripe = manifest['next']
    except KeyError as exc:
        raise WaveError('invalid rolling manifest') from exc
    if isinstance(channels, bool) or not isinstance(channels, int) \
            or not 1 <= channels <= 8:
        raise WaveError('invalid rolling manifest channels')
    if bits not in (8, 16, 24, 32):
        raise WaveError('invalid rolling manifest bits')
    if isinstance(rate, bool) or not isinstance(rate, int) or rate < 1:
        raise WaveError('invalid rolling manifest rate')
    if isinstance(capacity, bool) or not isinstance(capacity, int) \
            or not ROLLING_MIN_CAPACITY <= capacity <= ROLLING_MAX_CAPACITY:
        raise WaveError('invalid rolling manifest capacity')
    width = bits // 8
    expected_stripe_bytes = ROLLING_STRIPE_FRAMES * channels * width
    if stripe_frames != ROLLING_STRIPE_FRAMES \
            or stripe_bytes != expected_stripe_bytes \
            or ring_slots != capacity + 1:
        raise WaveError('invalid rolling manifest geometry')
    if capacity * expected_stripe_bytes > ROLLING_MAX_PCM:
        raise WaveError('invalid rolling manifest window size')
    if isinstance(next_stripe, bool) or not isinstance(next_stripe, int) \
            or not 0 <= next_stripe <= ROLLING_MAX_STRIPES:
        raise WaveError('invalid rolling manifest position')


def _pwrite_all(fd, data, offset):
    view = memoryview(data)
    done = 0
    while done < len(data):
        written = os.pwrite(fd, view[done:], offset + done)
        if not written or written <= 0:
            raise OSError('short ring write')
        done += written


def _pread_all(fd, length, offset):
    buffer = bytearray(length)
    done = 0
    while done < length:
        chunk = os.pread(fd, length - done, offset + done)
        if not chunk:
            raise OSError('unexpected end of ring file')
        buffer[done:done + len(chunk)] = chunk
        done += len(chunk)
    return bytes(buffer)


def _coerce_rolling_region(item):
    if not isinstance(item, Region):
        raise WaveError('each rolling region must be a Region value')
    cue = _coerce_int(item.cue, 'region cue')
    first_frame = _coerce_int(item.first_frame, 'first_frame')
    frame_count = _coerce_int(item.frame_count, 'frame_count')
    if first_frame < 0:
        raise WaveError('region first_frame must be non-negative')
    if frame_count <= 0:
        raise WaveError('rolling regions must have a positive frame count')
    if first_frame + frame_count > ROLLING_MAX_FRAMES:
        raise WaveError('region extends beyond the 2^48-frame recording limit')
    return item


def _coerce_rolling_regions(regions):
    if isinstance(regions, (str, bytes)):
        raise WaveError('regions must be a sequence of Region values')
    try:
        items = list(regions)
    except TypeError as exc:
        raise WaveError('regions must be a sequence of Region values') from exc
    if not 1 <= len(items) <= ROLLING_MAX_REGIONS:
        raise WaveError('snapshot accepts between 1 and 8 regions')
    result = []
    seen_cues = set()
    for item in items:
        region = _coerce_rolling_region(item)
        if region.cue in seen_cues:
            raise WaveError('region cue ids must be distinct')
        seen_cues.add(region.cue)
        result.append(region)
    return result


def _region_stripe_span(region):
    """Half-open-ish inclusive stripe-index interval touched by a region."""
    first = region.first_frame // ROLLING_STRIPE_FRAMES
    last = (region.first_frame + region.frame_count - 1) \
        // ROLLING_STRIPE_FRAMES
    return first, last


def _merged_stripe_count(spans):
    """Count distinct stripe indices covered by a list of [first, last] spans."""
    merged = []
    for lo, hi in sorted(spans):
        if merged and lo <= merged[-1][1] + 1:
            if hi > merged[-1][1]:
                merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return sum(hi - lo + 1 for lo, hi in merged)


def _subtract_frame_intervals(lo, hi, selected):
    """Return the pieces of half-open ``[lo, hi)`` not covered by ``selected``."""
    pieces = [(lo, hi)]
    for start, end in sorted(selected):
        remaining = []
        for x, y in pieces:
            if end <= x or start >= y:
                remaining.append((x, y))
                continue
            if start > x:
                remaining.append((x, min(start, y)))
            if end < y:
                remaining.append((max(end, x), y))
        pieces = [(x, y) for x, y in remaining if y > x]
    return pieces


def _window_bounds(manifest):
    next_stripe = manifest['next']
    capacity = manifest['capacity']
    start = max(0, next_stripe - capacity) * ROLLING_STRIPE_FRAMES
    end = next_stripe * ROLLING_STRIPE_FRAMES
    return start, end


def _check_range_against_window(first_frame, end_frame, w0, w1):
    """Raise the mandated expired / not-recorded WaveError for an uncovered range."""
    has_expired = first_frame < w0
    has_unrecorded = end_frame > w1
    if has_expired:
        message = (
            f'rolling range [{first_frame}, {end_frame}) contains expired '
            f'frames outside the current window [{w0}, {w1})')
        if has_unrecorded:
            message += ' and not recorded frames beyond the window end'
        raise WaveError(message)
    if has_unrecorded:
        raise WaveError(
            f'rolling range [{first_frame}, {end_frame}) contains not '
            f'recorded frames beyond the current window end {w1}')


def _read_region_from_ring(ring_fd, region, stride, stripe_bytes, ring_slots):
    """Read one region's exact interleaved PCM from the committed ring."""
    first = region.first_frame
    end = first + region.frame_count
    output = bytearray(region.frame_count * stride)
    first_stripe, last_stripe = _region_stripe_span(region)
    for stripe in range(first_stripe, last_stripe + 1):
        stripe_first = stripe * ROLLING_STRIPE_FRAMES
        stripe_last = stripe_first + ROLLING_STRIPE_FRAMES
        lo = max(first, stripe_first)
        hi = min(end, stripe_last)
        if hi <= lo:
            continue
        slot = stripe % ring_slots
        source_offset = slot * stripe_bytes + (lo - stripe_first) * stride
        length = (hi - lo) * stride
        chunk = _pread_all(ring_fd, length, source_offset)
        destination = (lo - first) * stride
        output[destination:destination + length] = chunk
    return bytes(output)


class RollingView:
    """Fixed read view of a :class:`RollingCapture`.

    Every selected region's PCM is copied into this process at selection or
    ``add`` time, so the bytes stay exact until :meth:`close` even after the
    writer slides the window and reuses ring slots.  Reads are served from
    those copies and never touch the directory.
    """

    def __init__(self, directory, channels, bits, capacity, entries):
        self._directory = directory
        self._channels = channels
        self._bits = bits
        self._capacity = capacity
        self._stride = channels * (bits // 8)
        self._stripe_bytes = ROLLING_STRIPE_FRAMES * self._stride
        self._ring_slots = capacity + 1
        # Entries in selection order: list of (Region, exact PCM bytes).
        self._entries = list(entries)
        self._closed = False

    @property
    def regions(self):
        return tuple(region for region, _pcm in self._entries)

    def read(self, cue):
        if self._closed:
            raise WaveError('rolling view is closed')
        for region, pcm in self._entries:
            if region.cue == cue:
                return pcm
        raise WaveError('unknown cue')

    def add(self, region):
        """Add one new region with an unused cue id; return ``None``.

        Every frame of the new range must already be selected in this view
        or still lie inside the current window.  Expired frames that were
        never selected are rejected with ``expired``; frames the writer has
        not recorded yet are rejected with ``not recorded``.  A failed add
        leaves the view unchanged.
        """
        if self._closed:
            raise WaveError('rolling view is closed')
        region = _coerce_rolling_region(region)
        if any(existing.cue == region.cue for existing, _pcm in self._entries):
            raise WaveError('cue id already used by this rolling view')
        if len(self._entries) >= ROLLING_MAX_REGIONS:
            raise WaveError('a rolling view holds at most 8 regions')

        spans = [_region_stripe_span(existing) for existing, _pcm in self._entries]
        spans.append(_region_stripe_span(region))
        if _merged_stripe_count(spans) > ROLLING_MAX_VIEW_STRIPES:
            raise WaveError(
                'a rolling view may cover at most 8 distinct stripes')

        selected_intervals = [
            (existing.first_frame,
             existing.first_frame + existing.frame_count)
            for existing, _pcm in self._entries
        ]
        first = region.first_frame
        end = first + region.frame_count

        lock = _DirectoryLock(self._directory, shared=True)
        try:
            manifest = _rolling_read_manifest(self._directory)
            w0, w1 = _window_bounds(manifest)
            # Only frames not already selected are demanded from the live
            # window; per-frame (not per-stripe) semantics.
            pieces = _subtract_frame_intervals(first, end, selected_intervals)
            has_expired = any(piece_start < w0
                              for piece_start, _piece_end in pieces)
            has_unrecorded = any(piece_end > w1
                                 for _piece_start, piece_end in pieces)
            if has_expired:
                raise WaveError(
                    f'added range [{first}, {end}) contains expired frames '
                    f'outside the current window [{w0}, {w1})')
            if has_unrecorded:
                raise WaveError(
                    f'added range [{first}, {end}) contains not recorded '
                    f'frames beyond the current window end {w1}')

            blob = self._assemble_added_region(region, w0, w1)
        except WaveError:
            raise
        except OSError as exc:
            raise WaveError(f'rolling view add I/O failure: {exc}') from exc
        finally:
            lock.release()

        # Publish the new entry only after every validation and read succeeded.
        self._entries.append((region, blob))
        return None

    def _assemble_added_region(self, region, w0, w1):
        """Build the new region's full interleaved bytes.

        Frames still in the window come from the ring; frames outside it can
        only be frames already selected by this view and are copied from the
        retained blobs.  Existing blobs are also overlaid on in-window
        overlaps (the confirmed stripe bytes are immutable and identical).
        """
        stride = self._stride
        first = region.first_frame
        end = first + region.frame_count
        output = bytearray(region.frame_count * stride)

        ring_path = os.path.join(self._directory, ROLLING_RING)
        ring_fd = os.open(ring_path, os.O_RDONLY)
        try:
            first_stripe, last_stripe = _region_stripe_span(region)
            for stripe in range(first_stripe, last_stripe + 1):
                stripe_first = stripe * ROLLING_STRIPE_FRAMES
                stripe_last = stripe_first + ROLLING_STRIPE_FRAMES
                lo = max(first, stripe_first)
                hi = min(end, stripe_last)
                if hi <= lo:
                    continue
                ring_lo = max(lo, w0)
                ring_hi = min(hi, w1)
                if ring_hi <= ring_lo:
                    continue
                slot = stripe % self._ring_slots
                source_offset = slot * self._stripe_bytes \
                    + (ring_lo - stripe_first) * stride
                length = (ring_hi - ring_lo) * stride
                chunk = _pread_all(ring_fd, length, source_offset)
                destination = (ring_lo - first) * stride
                output[destination:destination + length] = chunk
        finally:
            os.close(ring_fd)

        for existing, existing_pcm in self._entries:
            existing_end = existing.first_frame + existing.frame_count
            lo = max(first, existing.first_frame)
            hi = min(end, existing_end)
            if hi <= lo:
                continue
            source_start = (lo - existing.first_frame) * stride
            length = (hi - lo) * stride
            destination = (lo - first) * stride
            output[destination:destination + length] = \
                existing_pcm[source_start:source_start + length]
        return bytes(output)

    def close(self):
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()


class RollingCapture:
    """Fixed-capacity rolling interleaved PCM recorder.

    One writer appends strictly sequential 4096-frame stripes; a directory
    may host one writer and up to two independent reader processes.  The
    committed window is the newest ``capacity`` stripes and is reported by
    :meth:`window`; :meth:`snapshot` returns immutable-in-content review
    views that keep their selected bytes after eviction.
    """

    def __init__(self, directory, manifest):
        self.directory = os.path.abspath(directory)
        self._manifest = manifest
        self.channels = manifest['channels']
        self.bits = manifest['bits']
        self.sample_rate = manifest['rate']
        self.capacity = manifest['capacity']
        self._width = self.bits // 8
        self._stride = self.channels * self._width
        self._stripe_bytes = ROLLING_STRIPE_FRAMES * self._stride
        self._ring_slots = self.capacity + 1
        self._next = manifest['next']
        self._ring_fd = -1
        ring_path = os.path.join(self.directory, ROLLING_RING)
        self._ring_fd = os.open(ring_path, os.O_RDWR)

    # ------------------------------------------------------------- lifecycle

    @classmethod
    def create(cls, directory, channels, bits, rate, capacity):
        directory = os.path.abspath(directory)
        if not os.path.isdir(directory):
            raise WaveError('rolling capture directory does not exist')
        if os.listdir(directory):
            raise WaveError('rolling capture directory must be empty')

        channels = _coerce_int(channels, 'channels')
        bits = _coerce_int(bits, 'bits')
        rate = _coerce_int(rate, 'rate')
        capacity = _coerce_int(capacity, 'capacity')
        if not 1 <= channels <= 8:
            raise WaveError('channels must be between 1 and 8')
        if bits not in (8, 16, 24, 32):
            raise WaveError('bits must be 8, 16, 24 or 32')
        if rate < 1:
            raise WaveError('rate must be positive')
        if not ROLLING_MIN_CAPACITY <= capacity <= ROLLING_MAX_CAPACITY:
            raise WaveError(
                'capacity must be between 128 and 4096 stripes')
        stripe_bytes = ROLLING_STRIPE_FRAMES * channels * (bits // 8)
        if capacity * stripe_bytes > ROLLING_MAX_PCM:
            raise WaveError('rolling window exceeds the 64 MiB PCM limit')

        manifest = {
            'format': ROLLING_FORMAT,
            'version': ROLLING_VERSION,
            'channels': channels,
            'bits': bits,
            'rate': rate,
            'capacity': capacity,
            'stripe_frames': ROLLING_STRIPE_FRAMES,
            'bytes_per_stripe': stripe_bytes,
            'ring_slots': capacity + 1,
            'next': 0,
        }

        # The ring is preallocated to capacity+1 slots (the extra slot is the
        # crash-safe write target of the next append; see module comment).
        lock = _DirectoryLock(directory, shared=False)
        try:
            ring_path = os.path.join(directory, ROLLING_RING)
            ring_fd = os.open(ring_path, os.O_RDWR | os.O_CREAT | os.O_EXCL,
                              0o600)
            try:
                os.ftruncate(ring_fd, (capacity + 1) * stripe_bytes)
                os.fsync(ring_fd)
            finally:
                os.close(ring_fd)
            _rolling_write_manifest(directory, manifest)
        finally:
            lock.release()
        return cls(directory, manifest)

    @classmethod
    def open(cls, directory):
        directory = os.path.abspath(directory)
        if not os.path.isfile(os.path.join(directory, ROLLING_MANIFEST)):
            raise WaveError('not a rolling capture directory')
        manifest = _rolling_read_manifest(directory)
        _check_rolling_manifest(manifest)

        lock = _DirectoryLock(directory, shared=False)
        try:
            _rolling_cleanup_temps(directory)
            ring_path = os.path.join(directory, ROLLING_RING)
            expected_size = manifest['ring_slots'] * manifest['bytes_per_stripe']
            if not os.path.exists(ring_path):
                ring_fd = os.open(ring_path, os.O_RDWR | os.O_CREAT, 0o600)
                try:
                    os.ftruncate(ring_fd, expected_size)
                    os.fsync(ring_fd)
                finally:
                    os.close(ring_fd)
            else:
                ring_fd = os.open(ring_path, os.O_RDWR)
                try:
                    if os.fstat(ring_fd).st_size < expected_size:
                        os.ftruncate(ring_fd, expected_size)
                        os.fsync(ring_fd)
                finally:
                    os.close(ring_fd)
        finally:
            lock.release()
        return cls(directory, manifest)

    def close(self):
        if self._ring_fd >= 0:
            try:
                os.close(self._ring_fd)
            except OSError:
                pass
            self._ring_fd = -1

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()

    # ---------------------------------------------------------------- window

    def window(self):
        """Return the current readable absolute half-open frame interval.

        A newly opened view can request exactly the frames in this interval.
        An empty recording returns ``(0, 0)``.
        """
        manifest = _rolling_read_manifest(self.directory)
        return _window_bounds(manifest)

    # ---------------------------------------------------------------- append

    def append(self, first_frame, pcm):
        """Append the stripe immediately following the last confirmed stripe.

        ``first_frame`` must be a 4096-frame boundary and ``pcm`` exactly one
        stripe of raw interleaved PCM.  Returns ``'ok'`` for a new stripe and
        ``'duplicate'`` for an identical retry of the last confirmed stripe.
        Any illegal input, skipped sequence number, stale retransmission or
        same-start/different-content retry raises :class:`WaveError` with
        the window and all confirmed bytes unchanged.
        """
        first_frame = _coerce_int(first_frame, 'first_frame')
        if first_frame < 0 or first_frame % ROLLING_STRIPE_FRAMES != 0:
            raise WaveError(
                'first_frame must be a non-negative multiple of 4096')
        stripe_index = first_frame // ROLLING_STRIPE_FRAMES
        if stripe_index >= ROLLING_MAX_STRIPES:
            raise WaveError('recording exceeds the 2^48-frame limit')
        if isinstance(pcm, str) or not isinstance(
                pcm, (bytes, bytearray, memoryview)):
            raise WaveError('pcm must be raw interleaved PCM bytes')
        pcm = bytes(pcm)
        if len(pcm) != self._stripe_bytes:
            raise WaveError(
                f'pcm must be exactly one stripe '
                f'({self._stripe_bytes} bytes), got {len(pcm)}')

        lock = _DirectoryLock(self.directory, shared=False)
        try:
            manifest = _rolling_read_manifest(self.directory)
            _check_rolling_manifest(manifest)
            if manifest['channels'] != self.channels \
                    or manifest['bits'] != self.bits \
                    or manifest['capacity'] != self.capacity:
                raise WaveError('rolling capture geometry mismatch')
            next_stripe = manifest['next']

            if next_stripe == 0:
                if stripe_index != 0:
                    raise WaveError('the first stripe must start at frame 0')
                outcome = STATUS_OK
            elif stripe_index == next_stripe - 1:
                # The only idempotent retry the protocol accepts: the last
                # confirmed stripe, same start and byte-identical content.
                last_slot = (next_stripe - 1) % self._ring_slots
                last_pcm = _pread_all(
                    self._ring_fd, self._stripe_bytes,
                    last_slot * self._stripe_bytes)
                if last_pcm != pcm:
                    raise WaveError(
                        'same stripe start with different PCM content')
                return 'duplicate'
            elif stripe_index == next_stripe:
                outcome = STATUS_OK
            elif stripe_index < next_stripe - 1:
                raise WaveError(
                    f'stripe {stripe_index} is older than the last confirmed '
                    f'stripe {next_stripe - 1}: stale retransmission rejected')
            else:
                raise WaveError(
                    f'stripe sequence gap: expected stripe {next_stripe} '
                    f'(frame {next_stripe * ROLLING_STRIPE_FRAMES}), '
                    f'got stripe {stripe_index}')

            slot = stripe_index % self._ring_slots
            _pwrite_all(self._ring_fd, pcm, slot * self._stripe_bytes)
            os.fsync(self._ring_fd)
            # Test-only crash point: the new stripe is fully written and
            # durable in the ring, but the manifest commit has not happened.
            _rolling_crash_hook('after-ring-fsync')

            new_manifest = dict(manifest)
            new_manifest['next'] = next_stripe + 1
            # Single commit point: the atomic manifest replace publishes the
            # new window (and the one-stripe slide when the window is full).
            _rolling_write_manifest(self.directory, new_manifest)
            self._manifest = new_manifest
            self._next = next_stripe + 1
            # Test-only crash window: committed and durable, but the receipt
            # (return value) has not reached the caller.
            _rolling_crash_hook('after-commit')
            return outcome
        except WaveError:
            raise
        except OSError as exc:
            raise WaveError(f'rolling append I/O failure: {exc}') from exc
        finally:
            lock.release()

    # -------------------------------------------------------------- snapshot

    def snapshot(self, regions):
        """Create a fixed review view of 1–8 current-window regions.

        All requested frames must lie inside :meth:`window`; regions together
        may touch at most 8 distinct stripes.  The returned view owns copies
        of the selected bytes and supports ``.regions``, ``.read(cue)`` and
        ``.add(region)`` / ``.close()``.
        """
        region_list = _coerce_rolling_regions(regions)
        spans = [_region_stripe_span(region) for region in region_list]
        if _merged_stripe_count(spans) > ROLLING_MAX_VIEW_STRIPES:
            raise WaveError(
                'a rolling view may cover at most 8 distinct stripes')

        lock = _DirectoryLock(self.directory, shared=True)
        try:
            manifest = _rolling_read_manifest(self.directory)
            w0, w1 = _window_bounds(manifest)
            for region in region_list:
                end_frame = region.first_frame + region.frame_count
                if region.first_frame < w0 or end_frame > w1:
                    _check_range_against_window(
                        region.first_frame, end_frame, w0, w1)
            entries = [
                (region, _read_region_from_ring(
                    self._ring_fd, region, self._stride,
                    self._stripe_bytes, self._ring_slots))
                for region in region_list
            ]
        except WaveError:
            raise
        except OSError as exc:
            raise WaveError(f'rolling snapshot I/O failure: {exc}') from exc
        finally:
            lock.release()
        return RollingView(
            self.directory, self.channels, self.bits, self.capacity, entries)


# ====================================================================== Redaction
#
# In-place, crash-safe WAVE redaction.  The archive inode is mutated
# directly (never replaced), so every pre-existing hard link and open read
# handle observes the redacted bytes.  A single framed journal next to the
# archive records every overwritten byte range; recovery replays the journal
# either as a rollback to the pre-edit archive (default) or as a roll-forward
# to the complete redacted archive.  Journal bytes are streamed in bounded
# blocks so the extra Python heap stays far below 12 MiB even for the 8 MiB
# covered-PCM limit.

class _RedactJournalCorrupt(Exception):
    pass


class _RedactLock:
    """Exclusive flock on the per-archive redaction lock file.

    The lock is tied to the open file description; a hard-killed caller
    releases it by kernel cleanup.
    """

    def __init__(self, lock_path):
        self._fd = os.open(lock_path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            fcntl.flock(self._fd, fcntl.LOCK_EX)
        except OSError:
            os.close(self._fd)
            raise

    def release(self):
        if self._fd >= 0:
            try:
                fcntl.flock(self._fd, fcntl.LOCK_UN)
            finally:
                os.close(self._fd)
                self._fd = -1

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()


def _crash_hook(point):
    """Test-only deterministic crash injection (inert unless env is set).

    The acceptance worker arms ``WAVE_CUES_REDACT_CRASH`` and is then killed
    with SIGKILL at the named mid-write point, exercising the same crash
    semantics as an external ``kill -9``.
    """
    if os.environ.get('WAVE_CUES_REDACT_CRASH') == point:
        os.kill(os.getpid(), signal.SIGKILL)


def _redact_paths(path):
    if isinstance(path, os.PathLike):
        path = os.fspath(path)
    if isinstance(path, bytes):
        path = os.fsdecode(path)
    if not isinstance(path, str) or not path:
        raise WaveError('path must be a non-empty file path')
    archive = os.path.abspath(path)
    directory = os.path.dirname(archive)
    base = os.path.basename(archive)
    if not directory or not base:
        raise WaveError('invalid archive path')
    prefix = os.path.join(directory, '.' + base + '.redact')
    return archive, directory, prefix + '-lock', prefix + '-journal'


def _frame(tag, payload):
    return struct.pack('<4sI', tag, len(payload)) + payload


def _read_frame_header(handle):
    header = handle.read(8)
    if len(header) != 8:
        raise _RedactJournalCorrupt('truncated journal frame header')
    tag, length = struct.unpack('<4sI', header)
    return tag, length


def _load_redaction_journal(journal_path):
    """Parse the journal enough to obtain manifest and latest state.

    Large UNDO/REDO blobs are skipped with seeks rather than buffered.
    A torn trailing STATE frame (only state is ever appended) is ignored.
    """
    try:
        with open(journal_path, 'rb') as handle:
            if handle.read(len(REDACT_JOURNAL_MAGIC)) != REDACT_JOURNAL_MAGIC:
                raise _RedactJournalCorrupt('bad journal magic')
            file_size = os.fstat(handle.fileno()).st_size
            manifest = None
            state = REDACT_STATE_PREPARED
            while True:
                header = handle.read(8)
                if not header:
                    break
                if len(header) < 8:
                    break  # torn append
                tag, length = struct.unpack('<4sI', header)
                if length > REDACT_MAX_PCM + MAX_METADATA * 4:
                    raise _RedactJournalCorrupt('journal frame too large')
                if tag == b'MANI':
                    payload = handle.read(length)
                    if len(payload) != length:
                        raise _RedactJournalCorrupt('truncated manifest')
                    try:
                        manifest = json.loads(payload.decode('utf-8'))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        raise _RedactJournalCorrupt('invalid manifest') from exc
                elif tag == b'STAT':
                    payload = handle.read(length)
                    if len(payload) != length:
                        break  # torn state append; previous state stands
                    try:
                        state = json.loads(payload.decode('utf-8')).get(
                            'state', state)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        break
                else:
                    if handle.tell() + length > file_size:
                        raise _RedactJournalCorrupt('truncated journal blob')
                    handle.seek(length, os.SEEK_CUR)
            if manifest is None:
                raise _RedactJournalCorrupt('journal has no manifest')
            if state not in (REDACT_STATE_PREPARED, REDACT_STATE_COMMITTED,
                             REDACT_STATE_ROLLED_BACK):
                state = REDACT_STATE_PREPARED
            return {'manifest': manifest, 'state': state}
    except OSError as exc:
        raise _RedactJournalCorrupt(str(exc)) from exc


def _append_journal_state(journal_path, state):
    payload = json.dumps({'state': state}, separators=(',', ':')).encode('utf-8')
    with open(journal_path, 'ab') as handle:
        handle.write(_frame(b'STAT', payload))
        handle.flush()
        os.fsync(handle.fileno())


def _fsync_directory(directory):
    fd = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _copy_range(src, dst, offset, length):
    """Copy exactly ``length`` bytes from src[offset:] to dst."""
    src.seek(offset)
    done = 0
    while done < length:
        chunk = src.read(min(REDACT_COPY_BLOCK, length - done))
        if not chunk:
            raise WaveError('unexpected end while backing up archive bytes')
        dst.write(chunk)
        done += len(chunk)


def _copy_journal_blob(journal, wave, length, offset, crash_after_first=False,
                       crash_point=None):
    """Stream ``length`` journal bytes onto ``wave`` at ``offset``."""
    wave.seek(offset)
    done = 0
    first = True
    while done < length:
        chunk = journal.read(min(REDACT_COPY_BLOCK, length - done))
        if not chunk:
            raise _RedactJournalCorrupt('journal blob ended early')
        wave.write(chunk)
        done += len(chunk)
        if first:
            first = False
            if crash_after_first and crash_point is not None:
                _crash_hook(crash_point)


def _write_silence(wave, offset, length, value, crash_after_first=False,
                   crash_point=None):
    """Overwrite ``length`` bytes at ``offset`` with one sample's silence."""
    wave.seek(offset)
    block = bytes([value]) * REDACT_WRITE_BLOCK
    done = 0
    first = True
    while done < length:
        size = min(REDACT_WRITE_BLOCK, length - done)
        wave.write(block[:size])
        done += size
        if first:
            first = False
            if crash_after_first and crash_point is not None:
                _crash_hook(crash_point)


def _assert_silence_range(handle, offset, length, value):
    handle.seek(offset)
    expected = bytes([value]) * REDACT_COPY_BLOCK
    done = 0
    while done < length:
        want = min(REDACT_COPY_BLOCK, length - done)
        chunk = handle.read(want)
        if not chunk:
            raise WaveError('unexpected end while verifying redaction')
        if chunk != expected[:len(chunk)]:
            raise WaveError('redacted PCM is not silence')
        done += len(chunk)


def _validate_redact_cues(cues, view):
    if isinstance(cues, (str, bytes)):
        raise WaveError('cues must be a sequence of cue ids')
    try:
        cue_ids = list(cues)
    except TypeError as exc:
        raise WaveError('cues must be a sequence of cue ids') from exc
    if not 1 <= len(cue_ids) <= REDACT_MAX_REQUESTS:
        raise WaveError('cues must contain between 1 and 32 cue ids')
    result = []
    seen = set()
    for cue_id in cue_ids:
        if isinstance(cue_id, bool) or not isinstance(cue_id, int):
            raise WaveError('cue id must be an integer')
        if cue_id in seen:
            raise WaveError('cue ids must be distinct')
        seen.add(cue_id)
        region = view._regions.get(cue_id)
        if region is None:
            raise WaveError('unknown cue')
        if region.frame_count <= 0:
            raise WaveError('each requested cue must be an interval with length')
        result.append(cue_id)
    return result


def _scan_redaction_layout(handle, file_size):
    """Record exact absolute spans of the cue chunk and adtl subchunks."""
    handle.seek(0)
    exact(handle, 12)  # envelope already validated by WaveCues
    cue_info = None
    subchunks = []
    for kind, payload_start, size in chunks(handle, file_size):
        if kind == b'cue ':
            if size < 4 or size > MAX_METADATA:
                raise WaveError('invalid cue size')
            count, = struct.unpack('<I', exact(handle, 4))
            if size != 4 + 24 * count:
                raise WaveError('cue count does not match chunk size')
            records = exact(handle, 24 * count)
            slots = {}
            for index in range(count):
                record = records[24 * index:24 * (index + 1)]
                cue_id, _position, record_kind, _c, _b, _off = \
                    struct.unpack('<II4sIII', record)
                if record_kind == REDACT_CUE_MAGIC:
                    continue  # tombstone from an earlier committed redaction
                slots[cue_id] = payload_start + 4 + 24 * index
            cue_info = {
                'header': payload_start - 8,
                'payload': payload_start,
                'size': size,
                'count': count,
                'slots': slots,
            }
        elif kind == b'LIST':
            if exact(handle, 4) != b'adtl':
                continue
            end = payload_start + size
            for sub_kind, sub_start, sub_size in chunks(handle, end):
                cue_id = None
                if sub_kind in (b'labl', b'ltxt') and sub_size >= 4:
                    cue_id, = struct.unpack('<I', exact(handle, 4))
                subchunks.append({
                    'kind': sub_kind,
                    'hdr': sub_start - 8,
                    'payload': sub_start,
                    'size': sub_size,
                    'span': 8 + sub_size + (sub_size & 1),
                    'cue': cue_id,
                })
    if cue_info is None:
        raise WaveError('WAVE has no cue chunk')
    return {'cue': cue_info, 'subchunks': subchunks}


def _build_redaction_plan(archive, handle, view, cues):
    cue_ids = _validate_redact_cues(cues, view)
    stride = view._stride
    bits = view._bits
    data_start = view._data_start
    pcm_bytes = view._total_frames * stride
    if pcm_bytes > REDACT_MAX_PCM:
        raise WaveError('PCM exceeds the 64 MiB redaction limit')

    layout = _scan_redaction_layout(handle, os.fstat(handle.fileno()).st_size)
    if layout['cue']['count'] > REDACT_MAX_CUES:
        raise WaveError('cue count exceeds the 256 cue limit')

    # Merge the selected frame intervals into disjoint mute spans.  Distinct
    # covered PCM bytes are the union of these frame spans times the stride.
    selected = [view._regions[cid] for cid in cue_ids]
    ordered = sorted((r.first_frame, r.first_frame + r.frame_count)
                     for r in selected)
    mute_spans = []
    for first, end in ordered:
        if mute_spans and first <= mute_spans[-1][1]:
            if end > mute_spans[-1][1]:
                mute_spans[-1][1] = end
        else:
            mute_spans.append([first, end])
    covered_bytes = sum(end - first for first, end in mute_spans) * stride
    if covered_bytes > REDACT_MAX_COVERED:
        raise WaveError('selected intervals cover more than 8 MiB of PCM')

    silence = 0x80 if bits == 8 else 0x00  # 8-bit PCM is unsigned

    removed = []
    for region in view.regions:
        if region.frame_count > 0:
            a = region.first_frame
            b = a + region.frame_count
            hits = any(a < mute_end and mute_start < b
                       for mute_start, mute_end in mute_spans)
        else:
            point = region.first_frame
            hits = any(mute_start <= point < mute_end
                       for mute_start, mute_end in mute_spans)
        if hits:
            removed.append(region.cue)
    removed_set = set(removed)
    if not set(cue_ids).issubset(removed_set):
        raise WaveError('internal redaction plan error')

    patches = []
    for first, end in mute_spans:
        patches.append({
            't': 'pcm',
            'off': data_start + first * stride,
            'len': (end - first) * stride,
        })

    tombstone = struct.pack('<II4sIII', 0xFFFFFFFF, 0, REDACT_CUE_MAGIC,
                            0, 0, 0)
    for cue_id in removed:
        slot = layout['cue']['slots'].get(cue_id)
        if slot is None:
            raise WaveError('cue record missing for cue %d' % cue_id)
        patches.append({'t': 'meta', 'off': slot, 'len': 24,
                         'new': tombstone})

    for sub in layout['subchunks']:
        if sub['kind'] not in (b'labl', b'ltxt') or sub['cue'] not in removed_set:
            continue
        handle.seek(sub['hdr'])
        span_bytes = exact(handle, sub['span'])
        new_span = bytearray(span_bytes)
        # Turn the withdrawn annotation subchunk into an unknown padding
        # subchunk of identical span and zero its payload (cue id + text).
        new_span[0:4] = b'pad '
        new_span[8:8 + sub['size']] = b'\0' * sub['size']
        patches.append({
            't': 'meta',
            'off': sub['hdr'],
            'len': sub['span'],
            'new': bytes(new_span),
        })

    manifest = {
        'format': 'wave-cues-redaction-journal',
        'version': 1,
        'path': archive,
        'size': os.path.getsize(archive),
        'silence': silence,
        'stride': stride,
        'data_start': data_start,
        'mute_spans': mute_spans,
        'removed': removed,
        'baseline_regions': [
            [r.cue, r.first_frame, r.frame_count, r.label]
            for r in view.regions
        ],
        'patches': [
            {'t': p['t'], 'off': p['off'], 'len': p['len']}
            for p in patches
        ],
    }
    return manifest, patches


def _write_redaction_journal(journal_path, directory, wave_handle,
                              patches, manifest):
    manifest_bytes = json.dumps(
        manifest, separators=(',', ':'), ensure_ascii=False).encode('utf-8')
    undo_total = sum(p['len'] for p in patches)
    redo_total = sum(len(p['new']) for p in patches if p['t'] == 'meta')
    with open(journal_path, 'wb') as journal:
        journal.write(REDACT_JOURNAL_MAGIC)
        journal.write(_frame(b'MANI', manifest_bytes))
        journal.write(struct.pack('<4sI', b'UNDO', undo_total))
        for patch in patches:
            _copy_range(wave_handle, journal, patch['off'], patch['len'])
        journal.write(struct.pack('<4sI', b'REDO', redo_total))
        for patch in patches:
            if patch['t'] == 'meta':
                journal.write(patch['new'])
        journal.flush()
        os.fsync(journal.fileno())
    _fsync_directory(directory)


def _apply_redaction(wave_handle, patches, silence):
    pcm_seen = False
    for patch in patches:
        if patch['t'] == 'pcm':
            hook = 'edit-pcm-partial' if not pcm_seen else None
            pcm_seen = True
            _write_silence(wave_handle, patch['off'], patch['len'], silence,
                            crash_after_first=hook is not None,
                            crash_point=hook)
        else:
            wave_handle.seek(patch['off'])
            wave_handle.write(patch['new'])
        # Push each patch out of Python's userspace buffer so a kill at any
        # point leaves a recoverable on-disk prefix of the planned edits.
        wave_handle.flush()
    wave_handle.flush()
    os.fsync(wave_handle.fileno())


def _verify_redacted_state(archive, expected_regions, removed_ids,
                           mute_spans, data_start, stride, silence):
    with open(archive, 'rb') as handle:
        view = WaveCues(handle)
        if view.regions != tuple(expected_regions):
            raise WaveError('redaction verification failed: '
                            'annotation directory mismatch')
        for cue_id in removed_ids:
            if cue_id in view._regions:
                raise WaveError('withdrawn cue %d is still registered' % cue_id)
        for first, end in mute_spans:
            _assert_silence_range(
                handle, data_start + first * stride,
                (end - first) * stride, silence)
    return view


def _open_journal_payloads(journal_path):
    """Open journal and position at the start of its UNDO frame payload."""
    journal = open(journal_path, 'rb')
    try:
        if journal.read(len(REDACT_JOURNAL_MAGIC)) != REDACT_JOURNAL_MAGIC:
            raise _RedactJournalCorrupt('bad journal magic')
        tag, length = _read_frame_header(journal)
        if tag != b'MANI':
            raise _RedactJournalCorrupt('journal does not start with manifest')
        journal.seek(length, os.SEEK_CUR)
        tag, undo_length = _read_frame_header(journal)
        if tag != b'UNDO':
            raise _RedactJournalCorrupt('missing undo frame')
        return journal, undo_length
    except BaseException:
        journal.close()
        raise


def redact_wave(path, cues):
    """In-place redact privacy-marked intervals in a sealed WAVE archive.

    Mutes every channel of the selected cue intervals with the format's
    silence sample, withdraws overlapping range annotations and in-range
    point annotations (erasing their cue records and label text), and leaves
    the file length, PCM start, format and every unrelated chunk at its
    original offset.  The same inode is mutated, so hard links and open
    handles see the result.

    Returns ``None`` on success.  Validation/format/I/O failures raise
    :class:`WaveError` with the archive untouched; a killed or failed edit
    leaves a journal that :func:`recover_redaction` can replay.
    """
    archive, directory, lock_path, journal_path = _redact_paths(path)
    try:
        lock = _RedactLock(lock_path)
    except OSError as exc:
        raise WaveError('redaction failed: %s' % exc) from exc
    try:
        state = None
        if os.path.isfile(journal_path):
            try:
                state = _load_redaction_journal(journal_path)['state']
            except _RedactJournalCorrupt:
                state = 'corrupt'
        if state == REDACT_STATE_PREPARED:
            raise WaveError(
                'an unrecovered redaction is pending; '
                'call recover_redaction(path) first')
        # A terminal (committed/rolled-back) or corrupt journal belongs to a
        # previous transaction; _write_redaction_journal truncates it when
        # the new transaction is published.  Validation failures before that
        # point leave the previous terminal state's journal untouched.

        stat_result = os.stat(archive)
        if not stat.S_ISREG(stat_result.st_mode):
            raise WaveError('redaction target must be a regular WAVE file')
        if not os.access(archive, os.W_OK):
            raise WaveError('redaction target is not writable')

        try:
            with open(archive, 'r+b') as wave_handle:
                view = WaveCues(wave_handle)
                manifest, patches = _build_redaction_plan(
                    archive, wave_handle, view, cues)
                _write_redaction_journal(
                    journal_path, directory, wave_handle, patches, manifest)
                _apply_redaction(wave_handle, patches, manifest['silence'])

            expected_regions = [
                region for region in view.regions
                if region.cue not in set(manifest['removed'])
            ]
            _verify_redacted_state(
                archive, expected_regions, manifest['removed'],
                manifest['mute_spans'], manifest['data_start'],
                manifest['stride'], manifest['silence'])
            _append_journal_state(journal_path, REDACT_STATE_COMMITTED)
        except WaveError:
            raise
        except OSError as exc:
            raise WaveError('redaction I/O failure: %s' % exc) from exc
        return None
    except WaveError:
        raise
    except OSError as exc:
        raise WaveError('redaction failed: %s' % exc) from exc
    finally:
        lock.release()


def recover_redaction(path, target=None):
    """Recover an interrupted :func:`redact_wave` on the same inode.

    With the default (``target=None`` or ``'original'``) the journal's
    backed-up bytes are written back, restoring the complete pre-edit
    archive.  With ``target='redacted'`` the planned patches are replayed to
    completion, restoring the complete redacted archive.  Recovery is
    idempotent and safe to kill and re-run; when no transaction is pending
    it is a no-op that leaves the archive unchanged.  Returns ``None``.
    """
    if target is None:
        target = REDACT_TARGET_ORIGINAL
    if target not in (REDACT_TARGET_ORIGINAL, REDACT_TARGET_REDACTED):
        raise WaveError('recovery target must be %r or %r'
                        % (REDACT_TARGET_ORIGINAL, REDACT_TARGET_REDACTED))
    archive, _directory, lock_path, journal_path = _redact_paths(path)
    try:
        lock = _RedactLock(lock_path)
    except OSError as exc:
        raise WaveError('recovery failed: %s' % exc) from exc
    try:
        if not os.path.isfile(journal_path):
            return None
        try:
            journal = _load_redaction_journal(journal_path)
        except _RedactJournalCorrupt:
            # A journal that never became complete can only have been killed
            # while it was being written, before any WAVE byte changed.
            try:
                os.unlink(journal_path)
            except OSError:
                pass
            return None
        if journal['state'] != REDACT_STATE_PREPARED:
            return None

        manifest = journal['manifest']
        try:
            if target == REDACT_TARGET_ORIGINAL:
                _replay_rollback(archive, journal_path, manifest)
                baseline = [Region(*entry)
                             for entry in manifest['baseline_regions']]
                _verify_redacted_state(
                    archive, baseline, [], [],
                    manifest['data_start'], manifest['stride'],
                    manifest['silence'])
                _append_journal_state(journal_path,
                                       REDACT_STATE_ROLLED_BACK)
            else:
                _replay_rollforward(archive, journal_path, manifest)
                expected = [
                    Region(*entry)
                    for entry in manifest['baseline_regions']
                    if entry[0] not in set(manifest['removed'])
                ]
                _verify_redacted_state(
                    archive, expected, manifest['removed'],
                    manifest['mute_spans'], manifest['data_start'],
                    manifest['stride'], manifest['silence'])
                _append_journal_state(journal_path,
                                       REDACT_STATE_COMMITTED)
        except _RedactJournalCorrupt:
            # Defensive: a truncated blob means the journal creation was
            # interrupted before the edit phase; the WAVE is still original.
            try:
                os.unlink(journal_path)
            except OSError:
                pass
            return None
        except WaveError:
            raise
        except OSError as exc:
            raise WaveError('recovery I/O failure: %s' % exc) from exc
        return None
    except WaveError:
        raise
    except OSError as exc:
        raise WaveError('recovery failed: %s' % exc) from exc
    finally:
        lock.release()


def _replay_rollback(archive, journal_path, manifest):
    patches = manifest['patches']
    expected_undo = sum(p['len'] for p in patches)
    wave = open(archive, 'r+b')
    journal, undo_length = _open_journal_payloads(journal_path)
    try:
        if undo_length != expected_undo:
            raise _RedactJournalCorrupt('undo length mismatch')
        first_patch = True
        for patch in patches:
            _copy_journal_blob(
                journal, wave, patch['len'], patch['off'],
                crash_after_first=first_patch,
                crash_point='recover-original-partial')
            first_patch = False
        wave.flush()
        os.fsync(wave.fileno())
    finally:
        journal.close()
        wave.close()


def _replay_rollforward(archive, journal_path, manifest):
    patches = manifest['patches']
    silence = manifest['silence']
    wave = open(archive, 'r+b')
    journal, undo_length = _open_journal_payloads(journal_path)
    try:
        # Skip the UNDO blob and locate the REDO frame of meta new bytes.
        journal.seek(undo_length, os.SEEK_CUR)
        tag, redo_length = _read_frame_header(journal)
        if tag != b'REDO':
            raise _RedactJournalCorrupt('missing redo frame')
        expected_redo = sum(p['len'] for p in patches if p['t'] == 'meta')
        if redo_length != expected_redo:
            raise _RedactJournalCorrupt('redo length mismatch')
        pcm_seen = False
        for patch in patches:
            if patch['t'] == 'pcm':
                hook = 'recover-redact-partial' if not pcm_seen else None
                pcm_seen = True
                _write_silence(
                    wave, patch['off'], patch['len'], silence,
                    crash_after_first=hook is not None, crash_point=hook)
            else:
                _copy_journal_blob(journal, wave, patch['len'], patch['off'])
        wave.flush()
        os.fsync(wave.fileno())
    finally:
        journal.close()
        wave.close()
