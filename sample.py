"""Generate a synthetic marked stereo recording with Python's wave writer."""
from io import BytesIO
import struct
import wave

FRAMES = struct.pack('<8h', 9, -9, 18, -18, 27, -27, 36, -36)


def chunk(kind, data):
    return struct.pack('<4sI', kind, len(data)) + data + bytes(len(data) & 1)


def recording(*, region_count=2, cue_id=7):
    sink = BytesIO()
    with wave.open(sink, 'wb') as writer:
        writer.setparams((2, 2, 8000, 0, 'NONE', ''))
        writer.writeframes(FRAMES)
    original = sink.getvalue()
    cue = chunk(b'cue ', struct.pack('<III4sIII', 1, 7, 1, b'data', 0, 0, 1))
    label = chunk(b'labl', struct.pack('<I', cue_id) + b'calibration\0')
    length = chunk(b'ltxt', struct.pack('<II4sHHHH', 7, region_count, b'rgn ', 0, 0, 0, 0))
    metadata = chunk(b'JUNK', b'odd') + chunk(b'LIST', b'adtl' + label + length) + cue
    return struct.pack('<4sI', b'RIFF', len(original) + len(metadata) - 8) + original[8:] + metadata
