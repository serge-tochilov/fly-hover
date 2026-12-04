"""Advect passive tracers through successive measured 3-D velocity fields."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np

PROBE_COUNT = 768
DISPLAY_COUNT = 384
PROBE_SHAPE = {"radiusMm": 0.029, "stretchMs": 0.19, "maxExtensionMm": 0.26}
FADE_SECONDS = 0.00055


def sample(field, mask, points, origin, spacing):
    """Trilinear interpolation in inertial x,y,z. Reject masked stencils."""
    shape = np.array(mask.shape[::-1])
    pos = (points - origin) / spacing
    valid = ((pos >= 0) & (pos < shape - 1)).all(axis=1)
    pos = np.clip(pos, 0, shape - 1.000001)
    low = np.floor(pos).astype(int)
    frac = pos - low
    v = np.zeros_like(points, dtype=float)
    for z in (0, 1):
        for y in (0, 1):
            for x in (0, 1):
                ix, iy, iz = (low + [x, y, z]).T
                w = (
                    (frac[:, 0] if x else 1 - frac[:, 0])
                    * (frac[:, 1] if y else 1 - frac[:, 1])
                    * (frac[:, 2] if z else 1 - frac[:, 2])
                )
                fluid = mask[iz, iy, ix] == 1
                v += w[:, None] * np.where(fluid[:, None], field[iz, iy, ix], 0)
                valid &= fluid | (w < 1e-12)
    return v, valid


def advance(points, first, second, origin, spacing, dt):
    """Time-linear fields and midpoint stepping limited by displacement per cell."""
    old, old_mask, old_bound = first
    new, new_mask, new_bound = second
    n = max(1, int(np.ceil(dt * max(old_bound, new_bound) / (0.5 * spacing))))
    step = dt / n
    location = points.copy()
    alive = np.ones(len(points), dtype=bool)

    def at(p, u):
        v0, ok0 = sample(old, old_mask, p, origin, spacing)
        v1, ok1 = sample(new, new_mask, p, origin, spacing)
        return (1 - u) * v0 + u * v1, ok0 & ok1

    for j in range(n):
        start, ok = at(location, j / n)
        middle, ok_mid = at(location + 0.5 * step * start, (j + 0.5) / n)
        location += step * middle
        alive &= ok & ok_mid
    end, valid = sample(new, new_mask, location, origin, spacing)
    return location, alive & valid, np.linalg.norm(end, axis=1)


def frame(f, i):
    g = f[f"frames/{i:04d}"]
    u, mask = g["velocity"][:], g["fluid"][:]
    u[mask != 1] = 0
    bound = np.sqrt(3) * max(abs(float(u.min())), abs(float(u.max())))
    return u, mask, bound


def random_seeds(rng, count, wings, com, lower, upper):
    """Draw continuous lab coordinates near either measured wing and throughout the air."""
    side = rng.integers(len(wings), size=count)
    span = rng.integers(wings.shape[1] // 5, wings.shape[1], size=count)
    chord = rng.integers(wings.shape[2], size=count)
    near = wings[side, span, chord] + rng.normal(0, 0.00057, (count, 3))
    wake_low = [-0.0034, -0.0038, -0.0042]
    wake_high = [0.0032, 0.0038, 0.0018]
    if len(wings) == 1:
        wake_low[1] = 0.0001
    wake = com + rng.uniform(wake_low, wake_high, (count, 3))
    domain = rng.uniform(lower, upper, (count, 3))
    where = rng.random((count, 1))
    return np.where(where < 0.55, near, np.where(where < 0.90, wake, domain))


def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def compute_tracks(archive, count=PROBE_COUNT, seed=37, persistent=False):
    if count < 1:
        raise ValueError("At least one tracer is required.")
    rng = np.random.default_rng(seed)
    with h5py.File(archive, "r") as f:
        times = f["time_s"][:]
        com = f["pose/com_m"][:]
        wing_names = [f"pose/{side}_wing_m" for side in ("left", "right") if f"pose/{side}_wing_m" in f]
        wings = np.stack([f[name][:] for name in wing_names], axis=1)
        grid = json.loads(f.attrs["grid_json"])
        dx = grid["spacing_m"]
        origin = np.array(grid["first_center_xyz_m"])
        pos = np.zeros((count, 3))
        upper = origin + dx * (np.array(grid["shape_xyz"]) - 1)
        born = np.zeros(count)
        lifetime = np.zeros(count)
        ready = np.full(count, times[0])
        coast_start = np.full(count, -np.inf)
        coast_end = np.full(count, -np.inf)
        coast_position = np.zeros_like(pos)
        coast_velocity = np.zeros_like(pos)
        coast_opacity = np.zeros(count)
        active = np.zeros(count, dtype=bool)
        generation = np.zeros(count, dtype=np.int32)
        positions = np.full((len(times), count, 3), np.nan, dtype=np.float32)
        velocity = np.zeros_like(positions)
        opacity = np.zeros((len(times), count), dtype=np.float32)
        coasting = np.zeros((len(times), count), dtype=bool)
        ids = np.full((len(times), count), -1, dtype=np.int32)
        current = frame(f, 0)
        for i, t in enumerate(times):
            if i:
                dt = t - times[i - 1]
                nxt = frame(f, i)
                slots = np.flatnonzero(active)
                continued, alive, _ = advance(pos[slots], current, nxt, origin, dx, dt)
                pos[slots] = continued
                active[slots[~alive]] = False
                current = nxt
                if not persistent:
                    active &= t < born + lifetime
                departed = slots[~active[slots]]
                ready[departed] = t + rng.uniform(0.00015, 0.00085, len(departed))
                outside = np.any((continued < origin) | (continued >= upper), axis=1)
                exiting = slots[~alive & outside]
                if len(exiting):
                    # Only the exterior of the recorded volume permits a brief
                    # graphical coast. A wing or an unmeasured internal region
                    # ends the track at the last known air sample.
                    coast_start[exiting] = times[i - 1]
                    coast_end[exiting] = times[i - 1] + FADE_SECONDS
                    if not persistent:
                        coast_end[exiting] = np.minimum(coast_end[exiting], born[exiting] + lifetime[exiting])
                    coast_position[exiting] = positions[i - 1, exiting]
                    coast_velocity[exiting] = velocity[i - 1, exiting]
                    coast_opacity[exiting] = opacity[i - 1, exiting]
                    ready[exiting] = np.maximum(ready[exiting], coast_end[exiting])
            new = np.flatnonzero(~active & (t >= ready))
            if len(new):
                pos[new] = random_seeds(rng, len(new), wings[i], com[i], origin, upper)
                _, valid = sample(current[0], current[1], pos[new], origin, dx)
                new = new[valid]
                lifetime[new] = rng.uniform(0.003, 0.009, len(new))
                # The release snapshot already contains air in motion. Stagger its
                # ages so the initial seeds do not blanch or disappear together.
                born[new] = t - (rng.random(len(new)) * lifetime[new] if i == 0 else 0)
                generation[new] += 1
                active[new] = True
            velocities, _ = sample(current[0], current[1], pos[active], origin, dx)
            positions[i, active] = pos[active]
            velocity[i, active] = velocities
            age = t - born[active]
            alpha = smoothstep(age / FADE_SECONDS)
            if not persistent:
                alpha *= 1 - smoothstep(age / lifetime[active])
            opacity[i, active] = alpha
            ids[i, active] = generation[active]
            coast = t < coast_end
            positions[i, coast] = coast_position[coast] + (t - coast_start[coast, None]) * coast_velocity[coast]
            velocity[i, coast] = coast_velocity[coast]
            # The terminal taper below also applies to a coasting generation.
            opacity[i, coast] = coast_opacity[coast]
            ids[i, coast] = generation[coast]
            coasting[i] = coast
    # If a measured trajectory ends early at a wing or volume boundary, taper
    # its final samples too. Leave the final recording frame at its actual age.
    ends = np.full(count, np.inf)
    for i in range(len(times) - 2, -1, -1):
        changed = ids[i] != ids[i + 1]
        ends[changed] = times[i + 1]
        opacity[i] *= smoothstep((ends - times[i]) / FADE_SECONDS)
    return dict(
        time_s=times,
        world_xyz_m=positions,
        generation=ids,
        velocity_m_s=velocity,
        opacity=opacity,
        coasting=coasting,
        speed_m_s=np.linalg.norm(velocity, axis=2),
        com_m=com,
        seed=seed,
        persistent=persistent,
    )


def trace(archive, output, count=PROBE_COUNT, seed=37, persistent=False):
    tracks = compute_tracks(archive, count, seed, persistent)
    stat = Path(archive).stat()
    with TemporaryDirectory(dir=Path(output).parent) as staging:
        staged = Path(staging) / "tracks.npz"
        np.savez_compressed(staged, **tracks, source_bytes=stat.st_size, source_mtime_ns=stat.st_mtime_ns)
        staged.replace(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--count", type=int, default=PROBE_COUNT, help="number of tracer slots")
    p.add_argument(
        "--persistent",
        action="store_true",
        help="follow each seed until it exits the resolved view or meets a masked cell",
    )
    args = p.parse_args()
    trace(args.archive, args.output, count=args.count, persistent=args.persistent)
