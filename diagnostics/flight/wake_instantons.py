"""Place stationary dots along the air velocity measured at randomly timed origins."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

from wake_particles import random_seeds, sample


SLOTS = 2048
DISPLAY_SLOTS = 768
RADIUS_MM = 0.006
PEAK_OPACITY = 0.48
SPACING_MM = 0.060
SPEED_STEP_M_S = 0.10
MAX_SECONDARIES = 12
DELAY_MS = 1 / 7
FADE_MS = 3.6
PEAK_DROP = 0.055
LAYOUT_VERSION = 2
CACHE_SUFFIX = f".instantons-v{LAYOUT_VERSION}.npz"
# One row per stationary dot: lab x, y, z in mm, birth in ms from release,
# initial opacity, primary slot. All renderers consume these same rows.
ROW_SIZE = 6


def velocity_at(field, fluid, q):
    """Trilinear velocity at a continuous position in cell-center coordinates."""
    shape = np.asarray(fluid.shape[::-1])
    low = np.floor(q).astype(int)
    if np.any(low < 0) or np.any(low + 1 >= shape):
        return None
    block = tuple(slice(k, k + 2) for k in low[::-1])
    v, valid = sample(field[block], fluid[block], (q - low)[None], np.zeros(3), 1)
    return v[0] if valid[0] else None


def clear_steps(fluid, start, step, count):
    """Clip the straight trace at the first solid, missing field, or grid edge."""
    if count == 0:
        return 0
    subdivisions = max(1, int(np.ceil(np.linalg.norm(step) / 0.5)))
    along = np.arange(1, count * subdivisions + 1) / subdivisions
    coords = start + along[:, None] * step
    low = np.floor(coords).astype(int)
    inside = ((low >= 0) & (low + 1 < np.asarray(fluid.shape[::-1]))).all(axis=1)
    low = low[:np.count_nonzero(np.logical_and.accumulate(inside))]
    if not len(low):
        return 0
    first, last = low.min(axis=0), low.max(axis=0) + 2
    mask = fluid[tuple(slice(a, b) for a, b in zip(first[::-1], last[::-1]))]
    local = (low - first).T
    frac = coords[:len(low)] - low
    clear = np.ones(len(low), dtype=bool)
    for z, y, x in np.ndindex(2, 2, 2):
        weight = np.prod(np.where([x, y, z], frac, 1 - frac), axis=1)
        clear &= (mask[local[2] + z, local[1] + y, local[0] + x] == 1) | (weight < 1e-12)
    return int(np.count_nonzero(np.logical_and.accumulate(clear))) // subdivisions


def burst(point_m, velocity, birth_ms, slot, fluid, origin_m, dx_m):
    speed = np.linalg.norm(velocity)
    count = min(MAX_SECONDARIES, int(np.floor(speed / SPEED_STEP_M_S + 1e-7)))
    step_mm = velocity * (SPACING_MM / speed) if count else np.zeros(3)
    count = clear_steps(fluid, (point_m - origin_m) / dx_m, step_mm / (1000 * dx_m), count)
    rank = np.arange(count + 1)
    rows = np.empty((len(rank), ROW_SIZE), dtype="<f4")
    rows[:, :3] = 1000 * point_m + rank[:, None] * step_mm
    rows[:, 3] = birth_ms + rank * DELAY_MS
    rows[:, 4] = 1 - rank * PEAK_DROP
    rows[:, 5] = slot
    return rows


def compute_dots(archive, seed=37):
    rng = np.random.default_rng(seed)
    with h5py.File(archive, "r") as f:
        times = f["time_s"][:]
        elapsed = (times - times[0]) * 1000
        com = f["pose/com_m"][:]
        wings = np.stack([f[f"pose/{s}_wing_m"][:] for s in ("left", "right")
                          if f"{s}_wing_m" in f["pose"]], axis=1)
        axes = [f[f"grid/{c}_m"][:] for c in "xyz"]
        origin, upper = np.array([a[0] for a in axes]), np.array([a[-1] for a in axes])
        dx = axes[0][1] - axes[0][0]
        interval = rng.uniform(4.2, 6.8, SLOTS)
        initial_age = rng.random(SLOTS) * interval
        next_birth = interval - initial_age
        rows = []
        for i, t in enumerate(elapsed):
            if i == 0:
                # The release field already has a wake. Stagger its display ages
                # using only that first snapshot, so all dots do not flash at once.
                slots = np.flatnonzero(initial_age < FADE_MS)
                births = -initial_age[slots]
            else:
                slots = np.flatnonzero(next_birth <= t)
                births = np.full(len(slots), t)
                next_birth[slots] = t + rng.uniform(4.2, 6.8, len(slots))
            if not len(slots):
                continue
            points = random_seeds(rng, len(slots), wings[i], com[i], origin, upper)
            frame = f[f"frames/{i:04d}"]
            field, fluid = frame["velocity"], frame["fluid"]
            for slot, born, p in zip(slots, births, points):
                v = velocity_at(field, fluid, (p - origin) / dx)
                if v is not None:
                    rows.append(burst(p, v, born, slot, fluid, origin, dx))
    if not rows:
        return np.empty((0, ROW_SIZE), dtype="<f4")
    dots = np.concatenate(rows)
    dots = dots[(dots[:, 3] <= elapsed[-1] + 1e-5) & (dots[:, 3] + FADE_MS * dots[:, 4] > 0)]
    return dots[np.argsort(dots[:, 3], kind="stable")]


def visible_dots(dots, elapsed_ms, slots=DISPLAY_SLOTS):
    # Match the float shader clock at exact onsets when playing or seeking.
    clock = np.float32(elapsed_ms)
    start, end = dots[:, 3].searchsorted([clock - FADE_MS, clock], side="right")
    active = dots[start:end]
    alpha = active[:, 4] - (clock - active[:, 3]) / FADE_MS
    visible = (alpha > 0) & (active[:, 5] < slots)
    return active[visible, :3], alpha[visible]


def cached_dots(archive, cache=None):
    archive = Path(archive)
    path = cache or archive.with_suffix(CACHE_SUFFIX)
    stat = archive.stat()
    if path.is_file():
        with np.load(path) as data:
            if ("layout_version" in data and data["layout_version"] == LAYOUT_VERSION
                    and data["source_bytes"] == stat.st_size and data["source_mtime_ns"] == stat.st_mtime_ns):
                return data["dots"]
    if cache is not None:
        raise ValueError(f"The selected instanton file does not match this dot layout and recording: {cache}")
    return compute_dots(archive)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    path = args.archive.with_suffix(CACHE_SUFFIX)
    stat = args.archive.stat()
    dots = compute_dots(args.archive)
    with TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        np.savez_compressed(staged, dots=dots, layout_version=LAYOUT_VERSION,
                            source_bytes=stat.st_size, source_mtime_ns=stat.st_mtime_ns)
        staged.replace(path)
    print(f"{path}: {int((dots[:, 4] == 1).sum())} primaries, {len(dots)} dots")
