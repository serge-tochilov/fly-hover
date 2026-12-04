"""Color recorded wake lines with the magnitude of the lab-frame velocity curl."""

import argparse
from pathlib import Path
import struct
from tempfile import NamedTemporaryFile

import h5py
import numpy as np

from wake_lines import MAGIC, RECORD, sample, wave_path


CURL_RECORD = np.dtype(RECORD.descr + [("curl", "<f4")])  # s⁻¹; NaN means unresolved.


def peak_curl(path):
    with path.open("rb") as stream:
        magic, frames, sites = struct.unpack("<4sII", stream.read(12))
    if magic != b"WAV3":
        raise ValueError("Expected measured curl in the wake recording.")
    start = 12 + 12*sites + 4*(frames+1)
    if start == path.stat().st_size:
        return 0.
    records = np.memmap(path, dtype=CURL_RECORD, offset=start, mode="r")
    return float(np.fmax.reduce(records["curl"], initial=0.))


def native_curl(velocity, mask, step_m):
    """Curl at cell centers. Only adjacent fluid–fluid edges enter a derivative."""
    fluid = mask == 1
    measured = fluid.copy()
    field = np.zeros((*mask.shape, 4), dtype=np.float32)
    for axis, spacing in enumerate(step_m):  # vector xyz, array zyx
        before, after = [slice(None)] * 3, [slice(None)] * 3
        before[2-axis], after[2-axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(before), tuple(after)
        edges = fluid[lo] & fluid[hi]
        neighbors = np.zeros(mask.shape, dtype=np.uint8)
        neighbors[lo] = edges
        neighbors[hi] += edges
        measured &= neighbors > 0
        # Two edges give a centered difference; a single edge gives a one-sided one.
        scale = np.divide(1. / spacing, neighbors, where=neighbors > 0,
                          out=np.zeros(mask.shape, dtype=np.float32))
        j, k = (axis+1) % 3, (axis+2) % 3
        for component, target, sign in ((j, k, 1), (k, j, -1)):
            edge_change = np.subtract(velocity[hi+(component,)], velocity[lo+(component,)],
                                      where=edges, out=np.zeros(edges.shape, dtype=np.float32))
            change = np.zeros(mask.shape, dtype=np.float32)
            change[lo] = edge_change
            change[hi] += edge_change
            field[..., target] += sign * change * scale
    field[~measured] = 0
    field[..., 3] = measured
    return field


def site_curl(velocity, mask, points_mm, origin_mm, step_mm):
    field = native_curl(velocity, mask, step_mm * .001)
    return sample(field, mask, points_mm, origin_mm, step_mm, missing=np.nan)


def colored_wave_path(archive, progress=False):
    archive = Path(archive)
    waves = wave_path(archive, progress)
    cached = waves.with_suffix(".curl-v1.bin")
    if cached.is_file():
        return cached
    with waves.open("rb") as base, h5py.File(archive, "r") as src:
        magic, frames, sites = struct.unpack("<4sII", base.read(12))
        if magic != MAGIC or len(src["time_s"]) != frames:
            raise ValueError("The line records do not match the velocity recording.")
        anchors = np.fromfile(base, "<f4", 3*sites).reshape(sites, 3)
        offsets = np.fromfile(base, "<u4", frames+1)
        if waves.stat().st_size != base.tell() + int(offsets[-1])*RECORD.itemsize:
            raise ValueError("The source line records are incomplete.")
        axes = [src[f"grid/{axis}_m"][:] * 1000. for axis in "xyz"]
        origin = np.array([a[0] for a in axes])
        spacing = np.array([a[1]-a[0] for a in axes])
        tmp = NamedTemporaryFile(dir=cached.parent, prefix=".curl-", delete=False)
        path = Path(tmp.name)
        try:
            with tmp as out:
                out.write(struct.pack("<4sII", b"WAV3", frames, sites))
                anchors.tofile(out)
                offsets.tofile(out)
                for frame, count in enumerate(np.diff(offsets)):
                    records = np.fromfile(base, RECORD, int(count))
                    colored = np.empty(len(records), dtype=CURL_RECORD)
                    for name in RECORD.names:
                        colored[name] = records[name]
                    if len(records):
                        g = src[f"frames/{frame:04d}"]
                        omega = site_curl(g["velocity"][:], g["fluid"][:], anchors[records["site"]], origin, spacing)
                        colored["curl"] = np.linalg.norm(omega, axis=1)
                    colored.tofile(out)
                    if progress and frame % 50 == 0:
                        print(f"{frame+1}/{frames} curl fields", flush=True)
            path.replace(cached)
        finally:
            path.unlink(missing_ok=True)
    return cached


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(colored_wave_path(parser.parse_args().archive, progress=True))
