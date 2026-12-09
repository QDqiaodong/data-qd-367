"""Seek to labeled sample regions in a RIFF/WAVE PCM recording."""
from dataclasses import dataclass
import struct

MAX_METADATA = 1024 * 1024
MAX_READ = 4 * 1024 * 1024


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
