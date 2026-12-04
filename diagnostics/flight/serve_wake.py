"""Serve the interactive flight replay directly from its recorded HDF5 fields."""

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit

import h5py
import numpy as np
from flight_kinematics import flight_measurements
from wake_particles import DISPLAY_COUNT, PROBE_SHAPE, compute_tracks
from wake_instantons import DISPLAY_SLOTS, FADE_MS, PEAK_OPACITY, RADIUS_MM, SLOTS, cached_dots
from wake_lines import DISPLAY_FRACTION, SITES
from wake_vorticity import colored_wave_path, peak_curl
from surface_fields import build as build_surface_fields

LAB = Path(__file__).resolve().parents[2]
WING_BOUNDS_MM = ((-3.5, 2.8), (0.6, 3.1), (-2.9, 2.2))
STRIDES = (1, 2, 3, 4)
STATIC = {
    "/": (LAB / "web/wake/index.html", "text/html; charset=utf-8"),
    "/wake.js": (LAB / "build/replay/wake.js", "application/javascript"),
    "/wake.css": (LAB / "web/wake/style.css", "text/css"),
    "/wing-membrane.png": (LAB / "web/wake/wing-membrane.png", "image/png"),
}

def pack_probes(tracks):
    """Frame-major records: lab xyz (mm), velocity (m/s), and visibility."""
    xyz = np.nan_to_num(tracks["world_xyz_m"]) * 1000
    samples = np.concatenate((xyz, tracks["velocity_m_s"], tracks["opacity"][..., None]), axis=2)
    return samples.astype("<f4", copy=False).tobytes()


class Recording:
    def __init__(self, path):
        self.path = path
        self.probe_lock = Lock()
        self.probe_bytes = None
        self.dot_bytes = None
        self.wave_file = colored_wave_path(path)
        self.surface_bytes = None
        with h5py.File(path, "r") as src:
            bilateral = "pose/right_wing_m" in src
            axes = [src[f"grid/{axis}_m"][:] * 1000 for axis in "xyz"]
            times = src["time_s"][:] * 1000
            self.frames = len(times)
            spacing = float(axes[0][1] - axes[0][0])
            self.selections = {}
            regions = {}
            bounds_mm = WING_BOUNDS_MM
            if bilateral:
                wings = [1000 * src[f"pose/{side}_wing_m"][:] for side in ("left", "right")]
                xyz = np.concatenate([w.reshape(-1, 3) for w in wings])
                bounds_mm = list(zip(xyz.min(axis=0) - 0.5, xyz.max(axis=0) + 0.5))
            for name, bounds in (("wing", bounds_mm), ("full", None)):
                indices = [
                    np.arange(len(axis))
                    if bounds is None
                    else np.flatnonzero((axis >= bounds[i][0]) & (axis <= bounds[i][1]))
                    for i, axis in enumerate(axes)
                ]
                box = tuple(slice(idx[0], idx[-1] + 1) for idx in indices[::-1])
                levels = {}
                for stride in STRIDES:
                    shape = [len(idx[::stride]) for idx in indices]
                    frame_bytes = int(np.prod(shape)) * 3 * 4
                    chunk = max(1, min(12, (1024 * 1024) // frame_bytes))
                    levels[stride] = {"shape": shape, "chunk": chunk}
                    self.selections[name, stride] = box, chunk
                regions[name] = {
                    "first": [axis[idx[0]] for axis, idx in zip(axes, indices)],
                    "levels": levels,
                }
            pose = src["pose"]
            surface = json.loads(src["anatomy/surface.json"][()])
            body = json.loads(src["anatomy/body.json"][()])
            rotation = pose["body_to_world"][:] if bilateral else None
            com_mm = 1000 * pose["com_m"][:]
            model = json.loads(src.attrs["model_json"])
            has_surface_loads = bilateral and "sockets_left_right_m" in pose and "dynamics/body_velocity" in src
            metadata = {
                    "gridShape": [len(axis) for axis in axes],
                    "bilateral": bilateral,
                    "bodyRotation": rotation.reshape(-1, 9).tolist() if bilateral else None,
                    "sagittalPitch": np.unwrap(np.arctan2(rotation[:,2,0],rotation[:,0,0])).tolist() if bilateral else None,
                    "forwardComMm": model.get("forward_com_shift_mm",0.),
                    "spacing": spacing,
                    "probeShape": PROBE_SHAPE,
                    "displayProbes": DISPLAY_COUNT,
                    "instantons": {"slots": SLOTS, "displaySlots": DISPLAY_SLOTS, "radiusMm": RADIUS_MM,
                                   "peakOpacity": PEAK_OPACITY, "fadeMs": FADE_MS},
                    "waveLines": {"sites": SITES, "displaySites": round(DISPLAY_FRACTION * SITES),
                                  "chunkFrames": 8, "curlMax": peak_curl(self.wave_file)},
                    "times": times.tolist(),
                    "regions": regions,
                    "origin": (1000 * pose["body_origin_m"][:]).tolist(),
                    "com": com_mm.tolist(),
                    "measurements": flight_measurements(pose, rotation, com_mm),
                    "pitch": pose["body_pitch_rad"][:].tolist(),
                    "abdomenPitch": pose["abdomen_pitch_rad"][:].tolist(),
                    "socket": (1000 * pose["socket_m"][:]).tolist(),
                    "sockets": (1000 * pose["sockets_left_right_m"][:]).tolist() if "sockets_left_right_m" in pose else None,
                    "hinge": body["hinge"],
                    "abdomenJoint": body["abdomen_joint"],
                    "legs": body["legs"],
                    "skin": surface,
                    "wingMembrane": "/wing-membrane.png",
                    "abdomenAngle": next((p.get("angle") for p in body.get("proxies", [])
                                          if p["name"] == "abdomen"), None),
                    "wingShape": list(pose["left_wing_m"].shape[1:3]),
                }
            self.wings = (1000 * pose["left_wing_m"][:]).astype("<f4").tobytes()
            if bilateral:
                self.wings += wings[1].astype("<f4").tobytes()
        if has_surface_loads:
            with np.load(build_surface_fields(path)) as derived:
                metadata["surfaceLoads"] = dict(json.loads(derived["metadata"].item()), url="/surface-loads.bin")
                self.surface_bytes = derived["surface"].astype("<u2", copy=False).tobytes()
        self.meta = json.dumps(metadata, separators=(",", ":")).encode()

    def probes(self):
        with self.probe_lock:
            if self.probe_bytes is None:
                cache = self.path.with_suffix(".probes-v1.npz")
                stat = self.path.stat()
                if cache.is_file():
                    with np.load(cache) as tracks:
                        if tracks["source_bytes"] == stat.st_size and tracks["source_mtime_ns"] == stat.st_mtime_ns:
                            self.probe_bytes = pack_probes(tracks)
                if self.probe_bytes is None:
                    self.probe_bytes = pack_probes(compute_tracks(self.path))
            return self.probe_bytes

    def field(self, region, stride, first):
        box, chunk = self.selections[region, stride]
        if not 0 <= first < self.frames or first % chunk:
            raise KeyError(first)
        samples = []
        with h5py.File(self.path, "r") as src:
            for frame in range(first, min(self.frames, first + chunk)):
                group = src[f"frames/{frame:04d}"]
                # Reading a contiguous box inflates each HDF5 chunk once.
                air = group["fluid"][box][::stride, ::stride, ::stride]
                v = group["velocity"][box][::stride, ::stride, ::stride]
                v[air != 1] = 0
                samples.append(v.astype("<f4", copy=False).tobytes(order="C"))
        return b"".join(samples)

    def instantons(self):
        with self.probe_lock:
            if self.dot_bytes is None:
                self.dot_bytes = cached_dots(self.path).astype("<f4", copy=False).tobytes()
            return self.dot_bytes


class WakeHandler(BaseHTTPRequestHandler):
    def serve_waves(self, file):
        length = file.stat().st_size
        start, end = 0, length - 1
        requested = self.headers.get("Range")
        if requested is not None:
            try:
                unit, interval = requested.split("=", 1)
                first, last = interval.split("-", 1)
                if unit != "bytes" or not (first or last) or any(s and not s.isdecimal() for s in (first, last)):
                    raise ValueError
                if first:
                    start = int(first)
                    end = min(int(last), end) if last else end
                else:
                    start = max(0, length - int(last))
                if start > end:
                    raise ValueError
            except ValueError:
                self.send_response(416)
                self.send_header("Content-Range", f"bytes */{length}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
        self.send_response(206 if requested is not None else 200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        if requested is not None:
            self.send_header("Content-Range", f"bytes {start}-{end}/{length}")
        remaining = end - start + 1
        self.send_header("Content-Length", str(remaining))
        self.end_headers()
        try:
            with file.open("rb") as src:
                src.seek(start)
                while remaining:
                    block = src.read(min(remaining, 1024 * 1024))
                    if not block:
                        break
                    self.wfile.write(block)
                    remaining -= len(block)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The viewer can close while a range is in flight.

    def do_GET(self):
        path = urlsplit(self.path).path
        recording = self.server.recording
        if path in STATIC:
            file, content_type = STATIC[path]
            data = file.read_bytes()
        elif path == "/recording.json":
            content_type, data = "application/json", recording.meta
        elif path == "/wings.bin":
            content_type, data = "application/octet-stream", recording.wings
        elif path == "/surface-loads.bin" and recording.surface_bytes is not None:
            content_type, data = "application/octet-stream", recording.surface_bytes
        elif path == "/probes.bin":
            content_type, data = "application/octet-stream", recording.probes()
        elif path == "/instantons.bin":
            content_type, data = "application/octet-stream", recording.instantons()
        elif path == "/waves.bin":
            self.serve_waves(recording.wave_file)
            return
        elif path.startswith("/field/"):
            try:
                _, _, region, stride, first = path.split("/")
                data = recording.field(region, int(stride), int(first))
            except (ValueError, KeyError):
                self.send_error(404)
                return
            content_type = "application/octet-stream"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # Seeking or changing density can cancel an in-flight chunk.

    def log_request(self, code="-", size="-"):
        if code not in (200, 206):
            super().log_request(code, size)


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--archive", type=Path, required=True)
    args.add_argument("--port", type=int, default=8074)
    opts = args.parse_args()
    if not STATIC["/wake.js"][0].is_file():
        args.error("Run npm run build to build the viewer.")
    recording = Recording(opts.archive)
    with ThreadingHTTPServer(("127.0.0.1", opts.port), WakeHandler) as server:
        server.recording = recording
        print(
            f"Wingbeat Lab wake viewer at http://127.0.0.1:{server.server_port}/",
            flush=True,
        )
        server.serve_forever()
