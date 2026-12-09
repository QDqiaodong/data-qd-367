"""Seek to labeled sample regions in a RIFF/WAVE PCM recording."""
from dataclasses import dataclass
import hashlib
import hmac
import os
import shutil
import struct
import tempfile

MAX_METADATA = 1024 * 1024
MAX_READ = 4 * 1024 * 1024
MAX_REQUESTS = 32
SEGMENT_FRAMES = 4096
DIGEST_SIZE = 32
STATUS_OK = 'ok'
STATUS_DAMAGED = 'damaged'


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
