from pathlib import Path
import struct
from tempfile import TemporaryDirectory

from sample import recording
from wave_cues import WaveCues, WaveError

with TemporaryDirectory() as tmp:
    path = Path(tmp) / 'receipt.wav'
    path.write_bytes(recording())
    with path.open('rb') as source:
        view = WaveCues(source)
        region, = view.regions
        samples = list(struct.iter_unpack('<hh', view.read(region.cue)))
        assert samples == [(18, -18), (27, -27)]
        print(f'{region.label} at frame {region.first_frame}: {samples}')
    path.write_bytes(recording(region_count=4))
    with path.open('rb') as source:
        try:
            WaveCues(source)
        except WaveError as exc:
            print(f'Rejected invalid region: {exc}')
        else:
            raise AssertionError('accepted out-of-range region')
