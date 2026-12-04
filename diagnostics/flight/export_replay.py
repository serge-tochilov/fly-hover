"""Export the recorded bilateral flight to static files for the browser."""

import argparse
import gzip
import json
import struct
from pathlib import Path

import numpy as np

from serve_wake import Recording


def export(archive, output):
    recording = Recording(archive)
    meta = json.loads(recording.meta)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Choose an empty output directory.")

    style = meta["waveLines"]
    frames, sites, step = len(meta["times"]), style["sites"], style["chunkFrames"]
    waves = output / "waves"
    waves.mkdir()
    with recording.wave_file.open("rb") as source:
        header = source.read(12 + 12 * sites + 4 * (frames + 1))
        if struct.unpack_from("<4sII", header) != (b"WAV3", frames, sites):
            raise ValueError("Expected the recorded wake with vorticity.")
        offsets = np.frombuffer(header, "<u4", frames + 1, offset=12 + 12 * sites)
        if offsets[0] != 0 or np.any(offsets[1:] < offsets[:-1]):
            raise ValueError("Invalid wake offsets.")
        (waves / "header.bin").write_bytes(header)
        for first in range(0, frames, step):
            last = min(first + step, frames)
            size = 24 * (int(offsets[last]) - int(offsets[first]))
            block = source.read(size)
            if len(block) != size:
                raise ValueError(f"Missing line records at frame {first}.")
            path = waves / f"{first // step}.bin.gz"
            path.write_bytes(gzip.compress(block, compresslevel=1, mtime=0))
        if source.read(1):
            raise ValueError("Unexpected bytes after the final frame.")

    style["pageFiles"] = True
    meta["wingMembrane"] = "wing-membrane.png"
    meta["surfaceLoads"]["url"] = "surface-loads.bin"
    (output / "wings.bin").write_bytes(recording.wings)
    (output / "surface-loads.bin").write_bytes(recording.surface_bytes)
    (output / "recording.json").write_text(json.dumps(meta, separators=(",", ":")) + "\n")
    print(f"Exported {frames} frames and {int(offsets[-1]):,} line records.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    export(args.archive, args.output)
