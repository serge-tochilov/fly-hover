"""Sample short streamlines at stationary, irregularly spaced laboratory sites."""

import argparse
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
import struct

import h5py
import numpy as np


SITES = 262144
DISPLAY_FRACTION = 0.50
MAGIC = b"WAV2"
SEED = 71206
# Displacements from the fixed seed to the midpoint and tip are in 0.1 micrometres.
RECORD = np.dtype([("site", "<u4"), ("ends", "<i2", (2, 3)), ("strength", "u1"),
                   ("alpha", "u1"), ("phase", "<u2")])


def sites_in_box(low, high, rng, count):
    """Random sequential placement with a minimum separation, in physical coordinates."""
    radius = 0.45 * (np.prod(high - low) / count) ** (1 / 3)
    buckets = {}
    points = []
    offsets = tuple(product((-1, 0, 1), repeat=3))
    while len(points) < count:
        for p in rng.uniform(low, high, (count - len(points) + 32, 3)):
            key = tuple(np.floor((p - low) / radius).astype(int).tolist())
            if any(np.dot(p - q, p - q) < radius ** 2
                   for dx, dy, dz in offsets
                   for q in buckets.get((key[0] + dx, key[1] + dy, key[2] + dz), ())):
                continue
            buckets.setdefault(key, []).append(p)
            points.append(p)
            if len(points) == count:
                break
    return np.asarray(points, dtype="<f4")


def native_field(velocity, mask):
    """Pack each recorded velocity and its fluid weight for off-grid interpolation."""
    valid = mask == 1
    field = np.zeros((*mask.shape, 4), dtype=np.float32)
    np.copyto(field[..., :3], velocity, where=valid[..., None])
    field[..., 3] = valid
    return field


def sample(field, mask, points, origin, dx, missing=0.):
    """Trilinearly interpolate the native samples, renormalizing over fluid corners."""
    cell = (points - origin) / dx
    shape = np.array(mask.shape[::-1])
    inside = np.all((cell >= 0) & (cell <= shape - 1), axis=1)
    ix, iy, iz = np.clip(np.floor(cell + 0.5).astype(int), 0, shape - 1).T
    inside &= mask[iz, iy, ix] == 1
    pos = np.clip(cell, 0, shape - 1)
    base = np.minimum(pos.astype(int), shape - 2)
    frac = pos - base
    total = np.zeros((len(points), 4), dtype=np.float32)
    ix, iy, iz = base.T
    for x, y, z in product(range(2), repeat=3):
        weight = ((frac[:, 0] if x else 1 - frac[:, 0]) *
                  (frac[:, 1] if y else 1 - frac[:, 1]) *
                  (frac[:, 2] if z else 1 - frac[:, 2]))
        total += field[iz + z, iy + y, ix + x] * weight[:, None]
    good = inside & (total[:, 3] >= 0.5)
    return np.divide(total[:, :3], total[:, 3:4], where=good[:, None],
                     out=np.full_like(total[:, :3], missing))


def speed_style(speed, rank):
    strength = speed / (speed + 0.45)
    admitted = np.clip((0.13 + 0.85 * strength - rank) / 0.10, 0, 1)
    alpha = 0.90 * strength ** 1.30 * admitted ** 2 * (3 - 2 * admitted)
    # A crest advances fewer than 0.18 cycles per stored frame in the flight recording.
    cycles_per_ms = 1.24 * strength
    return strength, alpha, cycles_per_ms


def unit(v):
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, n, where=n > 0, out=np.zeros_like(v))


def frame_lines(field, mask, anchors, ranks, phase, old_rate, dt_ms, origin, dx):
    v = sample(field, mask, anchors, origin, dx)
    strength, alpha, rate = speed_style(np.linalg.norm(v, axis=1), ranks)
    phase = (phase + 0.5 * dt_ms * (old_rate + rate)) % 1
    ids = np.flatnonzero(alpha * 255 >= 0.5)
    points = anchors[ids].copy()
    tangent = unit(v[ids])
    step = (0.09 + 0.45 * strength[ids, None]) / 4
    ends = np.zeros((len(ids), 2, 3), dtype=np.float32)
    live = np.ones(len(ids), dtype=bool)
    for k in range(4):
        mid = sample(field, mask, points + 0.5 * step * tangent, origin, dx)
        next_point = points + step * unit(mid)
        tail = sample(field, mask, next_point, origin, dx)
        live &= np.any(mid != 0, axis=1) & np.any(tail != 0, axis=1)
        points = np.where(live[:, None], next_point, points)
        tangent = unit(tail)
        if k in (1, 3):
            ends[:, k // 2] = points - anchors[ids]
    # Taper out a line shortened by a moving solid or the domain boundary.
    fraction = np.clip(np.linalg.norm(ends[:, 1], axis=1) / (4 * step[:, 0]), 0, 1)
    opacity = np.rint(255 * alpha[ids] * fraction).astype("u1")
    records = np.empty(len(ids), dtype=RECORD)
    records["site"] = ids
    records["ends"] = np.rint(ends * 10000)
    records["strength"] = np.rint(255 * strength[ids])
    records["alpha"] = opacity
    records["phase"] = np.rint(65535 * phase[ids])
    return records[opacity > 0], phase, rate


def wave_path(archive, progress=False):
    archive = Path(archive)
    stat = archive.stat()
    if SITES - 1 > np.iinfo(RECORD["site"]).max:
        raise ValueError("Sampling sites exceed the range of the stored site index.")
    cached = archive.with_suffix(f".waves-v4-{stat.st_size}-{stat.st_mtime_ns}.bin")
    if cached.is_file():
        return cached
    with h5py.File(archive, "r") as src:
        axes = [1000 * src[f"grid/{a}_m"][:] for a in "xyz"]
        origin = np.array([a[0] for a in axes])
        dx = np.array([a[1] - a[0] for a in axes])
        rng = np.random.default_rng(SEED)
        anchors = sites_in_box(origin + dx, np.array([a[-1] for a in axes]) - dx, rng, SITES)
        ranks, phase = rng.random((2, SITES))
        times = 1000 * src["time_s"][:]
        rate = np.zeros(SITES)
        offsets = [0]
        with NamedTemporaryFile(dir=cached.parent, prefix=".waves-", delete=False) as out:
            tmp = Path(out.name)
        try:
            with tmp.open("wb") as out:
                out.write(struct.pack("<4sII", MAGIC, len(times), SITES))
                out.write(anchors.tobytes())
                table = out.tell()
                out.write(bytes(4 * (len(times) + 1)))
                for frame, dt in enumerate(np.diff(times, prepend=times[0])):
                    g = src[f"frames/{frame:04d}"]
                    mask = g["fluid"][:]
                    field = native_field(g["velocity"][:], mask)
                    lines, phase, rate = frame_lines(field, mask, anchors, ranks, phase, rate,
                                                     dt, origin, dx)
                    out.write(lines.tobytes())
                    offsets.append(offsets[-1] + len(lines))
                    if progress and frame % 50 == 0:
                        print(f"{frame + 1}/{len(times)} fields", flush=True)
                out.seek(table)
                out.write(np.asarray(offsets, dtype="<u4").tobytes())
            tmp.replace(cached)
        finally:
            tmp.unlink(missing_ok=True)
    return cached


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(wave_path(parser.parse_args().archive, progress=True))
