"""Assemble synchronized body pressure, wing pressure loading and elastic wing displacement."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import h5py
import numpy as np
from scipy.fft import next_fast_len
from scipy.spatial import cKDTree

from pressure_recovery import AIR_DENSITY, interpolate, pressure_increments, pressure_volume, wing_jump


LAB = Path(__file__).resolve().parents[2]


def tilt(angle):
    """Positive body pitch raises the forward axis, as in mechanics.jl."""
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c,0,-s], [0,1,0], [s,0,c]])


class BodyPanels:
    """The calibrated hull and leg panel law from airframe.jl and bilateral_mechanics.jl."""

    def __init__(self, body, skin):
        self.joint = np.array(body["abdomen_joint"])*.001
        self.hinge_y = body["hinge"][1]*.001
        proxies = [(p["name"], np.array(p["center"])*.001, np.array(p["radii"])*.001, tilt(p["angle"]))
                   for p in body["proxies"]]
        pos, area, group = [], [], []
        z, az = np.meshgrid((2*np.arange(1,11)-1)/10-1, np.pi*(2*np.arange(1,21)-1)/20, indexing="ij")
        r = np.sqrt(1-z*z)
        unit = np.stack((r*np.cos(az), r*np.sin(az), z), axis=-1).reshape(-1,3)
        for name, origin, axes, rot in proxies:
            surface = origin + (unit*axes) @ rot.T
            outside = np.ones(len(unit), bool)
            for other, middle, radii, frame in proxies:
                if other != name:
                    outside &= np.linalg.norm((surface-middle) @ frame / radii, axis=1) >= 1
            pos.extend(surface[outside])
            area.extend((4*np.pi/len(unit)*np.prod(axes)*(unit/axes) @ rot.T)[outside])
            group.extend([name]*outside.sum())
        hull = np.array(area)
        trunk = proxies[0][1]-proxies[2][1]
        dorsal = np.array([-trunk[2],0,trunk[0]])/np.linalg.norm(trunk)
        projected = np.maximum(hull @ dorsal, 0)
        norm = np.linalg.norm(hull, axis=1)
        self.coefficient = 1.41*projected.sum()/(norm*(projected/norm)**3).sum()
        self.hull_count = len(pos)
        for leg in body["legs"]:
            a, b = np.array(leg["ends"])*.001
            pos.append((a+b)/2); area.append(2*.001*leg["radius"]*(b-a)); group.append("leg")
        self.pos, self.area, group = np.array(pos), np.array(area), np.array(group)
        self.abdomen = group == "abdomen"
        thorax = group == "thorax"
        self.phi = np.where(thorax, (self.pos[:,1]/self.hinge_y)**2, 0.)
        self.phi[self.hull_count:] = [(leg["socket"][1]/body["hinge"][1])**2 for leg in body["legs"]]
        self.gradphi = np.where(thorax, 2*self.pos[:,1]/self.hinge_y**2, 0.)
        self.side = (self.pos[:,1]<0).astype(int)
        # Map each drawn skin vertex to nearby panels of its own anatomical compartment.
        indices, weights = [], []
        for part in skin:
            ids = np.flatnonzero(group == part["group"])
            distances, neighbors = cKDTree(self.pos[ids]).query(np.asarray(part["vertices"])*.001, k=3)
            inverse = 1/np.maximum(distances, 1e-12)**2
            indices.append(ids[neighbors]); weights.append(inverse/inverse.sum(axis=1, keepdims=True))
        self.indices, self.weights = np.concatenate(indices), np.concatenate(weights)

    def pressure(self, origin, rotation, sockets, angle, rates, wind, first, dx):
        arm = (self.pos[self.abdomen]-self.joint) @ tilt(angle).T
        local = self.pos.copy()
        local[self.abdomen] = self.joint+arm
        local[:,2] += sockets[self.side]*self.phi
        lever = local @ rotation.T
        local_v = np.zeros_like(local)
        local_v[self.abdomen] = rates[8]*np.column_stack((-arm[:,2], np.zeros(len(arm)), arm[:,0]))
        local_v[:,2] += .001*rates[6+self.side]*self.phi
        panel_v = .001*rates[:3]+np.cross(rates[3:6],lever)+local_v @ rotation.T
        relative = panel_v-interpolate(wind, (origin+lever-first)/dx)
        area = self.area.copy()
        area[self.abdomen] = area[self.abdomen] @ tilt(angle).T
        area[:,1] -= sockets[self.side]*self.gradphi*self.area[:,2]
        unit = (area/np.linalg.norm(area,axis=1)[:,None]) @ rotation.T
        inward = (relative*unit).sum(axis=1)
        p = .5*AIR_DENSITY*self.coefficient*np.maximum(0,inward)**2
        legs = slice(self.hull_count,None)
        crossflow = relative[legs]-unit[legs]*inward[legs,None]
        p[legs] = .5*AIR_DENSITY*2.96*(crossflow**2).sum(axis=1)
        return np.r_[(p[self.indices]*self.weights).sum(axis=1), p[legs]]


def deflection_um(wing, flat_xy):
    """Measure height above the moving rigid root plane using invariant material x and y."""
    rel = wing.reshape(-1,3)-wing[0,0]
    axes = np.linalg.lstsq(rel, flat_xy, rcond=1e-6)[0]
    normal = np.cross(*axes.T)
    normal /= np.linalg.norm(normal)
    return np.abs(rel @ normal)*1e6


class FlightFields:
    def __init__(self, src):
        self.src = src
        self.t = src["time_s"][:]
        self.dt = np.diff(self.t).mean()
        grid = [src[f"grid/{axis}_m"][:] for axis in "xyz"]
        self.first = np.array([v[0] for v in grid])
        self.dx = grid[0][1]-grid[0][0]
        self.shape = np.array([len(v) for v in grid])
        pose = src["pose"]
        self.wings = np.stack([pose[f"{side}_wing_m"][:] for side in ("left","right")], axis=1)
        self.com, self.origin = pose["com_m"][:], pose["body_origin_m"][:]
        self.rotation, self.sockets = pose["body_to_world"][:], pose["sockets_left_right_m"][:]
        self.abdomen = pose["abdomen_pitch_rad"][:]
        dyn = src["dynamics"]
        times = dyn["t"][:]
        indices = np.searchsorted(times, self.t)
        if not np.allclose(times[indices], self.t, atol=1e-10, rtol=0):
            raise ValueError("Could not align body velocities to the recorded wake")
        self.rates = dyn["body_velocity"][:][indices]
        body, skin = [json.loads(src[f"anatomy/{name}.json"][()]) for name in ("body","surface")]
        self.body = BodyPanels(body, skin)
        rows = np.asarray(json.loads((LAB/"diagnostics/flow3d/planform.json").read_text())["rows"])*.001
        fraction = np.linspace(0,1,self.wings.shape[3])
        x = rows[:,1,None]*(1-fraction)+rows[:,2,None]*fraction
        self.flat_xy = np.column_stack((x.ravel(), np.broadcast_to(rows[:,0,None], x.shape).ravel()))

    def local_flow(self, i):
        wing = (self.wings[i]-self.first)/self.dx
        xyz = wing.reshape(-1,3)
        center = (self.com[i]-self.first)/self.dx
        low = np.maximum(np.floor(np.minimum(xyz.min(0),center-15)).astype(int)-14, 0)
        high = np.minimum(np.ceil(np.maximum(xyz.max(0),center+15)).astype(int)+15, self.shape)
        size = np.minimum([next_fast_len(n+1,real=True)-1 for n in high-low],self.shape)
        low = np.minimum(low,self.shape-size)
        box = tuple(slice(k,k+s) for k,s in zip(low[::-1],size[::-1]))

        def read(j):
            if j<0 or j>=len(self.t):
                return None
            g = self.src[f"frames/{j:04d}"]
            return np.nan_to_num(g["velocity"][box],copy=False), g["fluid"][box] == 1

        present = read(i)
        increments, wet = pressure_increments(read(i-1),present,read(i+1),self.dx,self.dt)
        return low, box, present, pressure_volume(increments,wet), wet

    def frame(self, i):
        low, _, present, pressure, valid = self.local_flow(i)
        first = self.first+low*self.dx
        body = self.body.pressure(self.origin[i], self.rotation[i], self.sockets[i], self.abdomen[i], self.rates[i],
                                  present[0], first, self.dx)
        wings = self.wings[i]
        jumps = [wing_jump(pressure,valid,(wing-first)/self.dx).ravel() for wing in wings]
        bends = [deflection_um(wing,self.flat_xy) for wing in wings]
        values = np.concatenate((body, *np.abs(jumps), *bends)).astype("<f4")
        if not np.isfinite(values).all():
            raise ValueError(f"Unresolved surface at frame {i}")
        return values


@lru_cache(maxsize=1)
def open_flight(path):
    return FlightFields(h5py.File(path, "r"))


def frame_job(job):
    path, frame = job
    return open_flight(path).frame(frame)


def surface_cache(path):
    path = Path(path)
    stat = path.stat()
    return path.with_suffix(f".surface-v1-{stat.st_size}-{stat.st_mtime_ns}.npz")


def build(path, workers=1):
    cache = surface_cache(path)
    if cache.is_file():
        return cache
    with h5py.File(path) as f:
        n = len(f["time_s"])
        _,rows,cols,_ = f["pose/left_wing_m"].shape
    jobs = [(str(path),i) for i in range(n)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        frames = []
        for i, values in enumerate(pool.map(frame_job,jobs,chunksize=3)):
            frames.append(values)
            if (i+1)%50 == 0:
                print(f"{i+1}/{n} surface fields",flush=True)
    fields = np.array(frames,dtype="<f4")
    wing_nodes = 2*rows*cols
    limit = fields.shape[1]-wing_nodes
    pressure_max, bend_max = fields[:,:limit].max(), fields[:,limit:].max()
    # Store a compact frame-major stream. The global maxima themselves encode as 65535.
    units = np.r_[np.full(limit,pressure_max),np.full(wing_nodes,bend_max)]
    normalized = np.divide(fields,units,out=np.zeros_like(fields),where=units>0)
    scaled = np.rint(normalized*65535).astype("<u2")
    metadata = dict(pressurePa=float(pressure_max), bendUm=float(bend_max), valuesPerFrame=fields.shape[1],
                    bodyValues=limit-2*(rows-1)*(cols-1), panelsPerWing=(rows-1)*(cols-1), nodesPerWing=rows*cols)
    with NamedTemporaryFile(dir=cache.parent,suffix=".npz",delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        np.savez_compressed(staged, metadata=json.dumps(metadata), surface=scaled)
        staged.replace(cache)
    finally:
        staged.unlink(missing_ok=True)
    print(metadata,flush=True)
    return cache


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    cli.add_argument("--workers",type=int,default=1)
    args = cli.parse_args()
    print(build(args.archive,args.workers))
