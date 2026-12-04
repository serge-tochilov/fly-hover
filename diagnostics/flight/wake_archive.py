"""Package a flight and its time-resolved, collocated air vectors for replay."""

import argparse
import gzip
import json
import os
import time
from pathlib import Path
from xml.etree import ElementTree as ET

import h5py
import numpy as np
from analyze import HERE, read_run


def load_field(folder, row, shape):
    with gzip.open(folder / row["file"], "rb") as f:
        data = f.read()
    nx, ny, nz = shape
    n = nx * ny * nz
    if len(data) != 13 * n:
        raise ValueError(f"incomplete vector field at step {row['step']}")
    u = np.frombuffer(data, "<f4", 3 * n).reshape(3, nz, ny, nx).transpose(1, 2, 3, 0)
    fluid = np.frombuffer(data, "u1", n, 12 * n).reshape(nz, ny, nx)
    if not np.isfinite(u).all() or fluid.max() > 1 or fluid.max() == fluid.min():
        raise ValueError(f"invalid fluid field or wing mask at step {row['step']}")
    return u, fluid


def save_xdmf(path, times, shape):
    tree = ET.Element("Xdmf", Version="3.0")
    domain = ET.SubElement(tree, "Domain")
    series = ET.SubElement(
        domain, "Grid", Name="Flight", GridType="Collection", CollectionType="Temporal"
    )
    dims = " ".join(map(str, reversed(shape)))

    def item(parent, name, dimensions, number_type, precision):
        el = ET.SubElement(
            parent,
            "DataItem",
            Dimensions=dimensions,
            NumberType=number_type,
            Precision=str(precision),
            Format="HDF",
        )
        el.text = f"{path.name}:/{name}"

    for i, time in enumerate(times):
        grid = ET.SubElement(series, "Grid", Name="Air", GridType="Uniform")
        ET.SubElement(grid, "Time", Value=format(time, ".15g"))
        ET.SubElement(grid, "Topology", TopologyType="3DRectMesh", Dimensions=dims)
        geometry = ET.SubElement(grid, "Geometry", GeometryType="VXVYVZ")
        for axis, n in zip("xyz", shape):
            item(geometry, f"grid/{axis}_m", str(n), "Float", 8)
        for name, label, kind, dim, typ, p in (
            ("velocity", "Air velocity (m/s)", "Vector", dims + " 3", "Float", 4),
            ("fluid", "Resolved fluid", "Scalar", dims, "UInt", 1),
        ):
            attribute = ET.SubElement(
                grid, "Attribute", Name=label, Center="Node", AttributeType=kind
            )
            item(attribute, f"frames/{i:04d}/{name}", dim, typ, p)
    ET.indent(tree)
    sidecar = path.with_suffix(".xdmf")
    tmp = sidecar.with_suffix(".xdmf.tmp")
    ET.ElementTree(tree).write(tmp, encoding="utf-8", xml_declaration=True)
    os.replace(tmp, sidecar)


FIELD_OPTIONS = dict(compression="gzip", compression_opts=1, shuffle=True, fletcher32=True)


def recorded_extent(grid, step):
    for earlier in grid.get("earlier_grids", []):
        if step <= earlier["through_step"]:
            return earlier["shape_xyz"], earlier["offset_x"]
    return grid["shape_xyz"], 0


def store_field(f, index, folder, row, grid):
    shape, start = recorded_extent(grid, row["step"])
    u, fluid = load_field(folder, row, shape)
    frame = f.create_group(f"frames/{index:04d}")
    full = tuple(reversed(grid["shape_xyz"]))
    velocity = frame.create_dataset("velocity", full + (3,), dtype=u.dtype, fillvalue=np.nan, chunks=(12, 24, 24, 3), **FIELD_OPTIONS)
    mask = frame.create_dataset("fluid", full, dtype=fluid.dtype, fillvalue=2, chunks=(12, 24, 24), **FIELD_OPTIONS)
    recorded = slice(start, start+shape[0])
    velocity[:,:,recorded,:] = u
    mask[:,:,recorded] = fluid


def stage_fields(run, output, pid):
    """Write the dense fields while the GPU continues. Only pack() publishes the archive."""
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    folder = run / "wake"
    meta = json.loads((run / "meta.json").read_text())
    grid = json.loads((folder / "grid.json").read_text())
    dt, stride = meta["dt_max_s"], meta["wake_stride"]
    first = max(0 if "resolved_wings" in grid else 1, round(meta["hold_ms"] * .001 / dt))
    last = round(meta["ms"] * .001 / dt)
    with h5py.File(output.with_suffix(".h5.tmp"), "x") as f:
        for index, step in enumerate(range((first+stride-1)//stride*stride, last+1, stride)):
            filename = f"field-{step:06d}.raw.gz"
            while not (folder / filename).is_file():
                os.kill(pid, 0)
                time.sleep(1)
            store_field(f, index, folder, dict(file=filename, step=step), grid)
            if index % 50 == 0:
                print(f"Archived field {index + 1} at {step*dt*1000:.3f} ms", flush=True)
    # The field is renamed before the producer flushes the matching final pose.
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        time.sleep(1)


def pack(run, output, accepted_only=False, follow_pid=None):
    folder = run / "wake"
    if follow_pid:
        if accepted_only:
            raise ValueError("live packaging requires a complete run")
        stage_fields(run, output, follow_pid)
    meta, trace = read_run(run, allow_partial=accepted_only)
    grid = json.loads((folder / "grid.json").read_text())
    rows = [json.loads(s) for s in (folder / "frames.jsonl").read_text().splitlines()]
    shape = tuple(grid["shape_xyz"])
    t = np.array([row["t"] for row in rows])
    steps = np.array([row["step"] for row in rows])
    stride = meta["wake_stride"]
    bilateral = "resolved_wings" in grid
    first = max(0 if bilateral else 1, round(meta["hold_ms"] * 0.001 / meta["dt_max_s"]))
    last = round(trace["t"][-1] / meta["dt_max_s"])
    np.testing.assert_equal(
        steps, np.arange((first + stride - 1) // stride * stride, last + 1, stride)
    )
    np.testing.assert_allclose(t, steps * meta["dt_max_s"], atol=1e-10, rtol=0)
    sample = np.searchsorted(trace["t"], t)
    np.testing.assert_allclose(t, trace["t"][sample], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        [r["com"] for r in rows], trace["com"][sample], atol=1e-11, rtol=0
    )
    np.testing.assert_allclose(
        [r["vcom"] for r in rows], trace["P"][sample] / meta["mass_kg"], atol=1e-10
    )
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".h5.tmp")
    options = FIELD_OPTIONS
    with h5py.File(tmp, "r+" if follow_pid else "w") as f:
        f.attrs["grid_json"] = json.dumps(grid)
        f.attrs["model_json"] = json.dumps(meta)
        f.attrs["velocity_layout"] = (
            "frames/NNNN/velocity[z,y,x,component], components x,y,z in m/s, inertial frame"
        )
        if bilateral:
            f.attrs["body_frame"] = "Fixed world axes forward, left, up. Body-to-world rotation and both wings recorded independently."
            f.attrs["resolved_geometry"] = "Two elastic moving wings in one pressure projection. Body and leg loads use panels sampling that field."
            for key, values in trace.items():
                f.create_dataset(f"dynamics/{key}", data=values, **options)
        else:
            f.attrs["body_frame"] = "Translating COM available in pose/com_m. Positive body pitch raises the nose. Model mirror plane y=0."
            f.attrs["resolved_geometry"] = "One deforming left wing. Body and leg loads use panels. Body and opposite wing are outside the resolved fluid boundary."
        f.attrs["last_accepted_s"] = trace["t"][-1]
        f.create_dataset("time_s", data=t)
        for axis, n, origin in zip("xyz", shape, grid["first_center_xyz_m"]):
            f.create_dataset(
                f"grid/{axis}_m", data=origin + grid["spacing_m"] * np.arange(n)
            )
        for key, unit in (
            ("com", "m"),
            ("vcom", "m_s"),
            ("body_origin", "m"),
            ("body_pitch", "rad"),
            ("socket", "m"),
            ("abdomen_pitch", "rad"),
            ("sweep_tilt", "rad"),
        ):
            f.create_dataset(f"pose/{key}_{unit}", data=[r[key] for r in rows])
        f.create_dataset(
            "pose/left_wing_m",
            data=np.asarray([r["wing"] for r in rows]).reshape(len(t), 21, 9, 3),
            **options,
        )
        if bilateral:
            rotations = np.array([r["body_rotation"] for r in rows]).reshape(-1, 3, 3).transpose(0, 2, 1)
            np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-9)
            np.testing.assert_allclose(rotations @ rotations.transpose(0, 2, 1), np.broadcast_to(np.eye(3), rotations.shape), atol=1e-9)
            f.create_dataset("pose/body_to_world", data=rotations)
            if "sockets" in rows[0]:
                f.create_dataset("pose/sockets_left_right_m", data=[r["sockets"] for r in rows])
            f.create_dataset("pose/right_wing_m", data=np.asarray([r["right_wing"] for r in rows]).reshape(len(t), 21, 9, 3), **options)
            f.create_dataset("pose/boundary_clearance_cells", data=[r["boundary_clearance_cells"] for r in rows])
        for name in ("body.json", "surface.json", "FlyBody-LICENSE.txt"):
            f.create_dataset(
                "anatomy/" + name, data=(HERE / "anatomy" / name).read_text()
            )
        if follow_pid:
            assert len(f["frames"]) == len(rows)
        else:
            for i, row in enumerate(rows):
                store_field(f, i, folder, row, grid)
        # Round trip complete vector fields distributed across the recorded interval.
        for i in sorted({0, len(t) // 2, len(t) - 1}):
            native_shape, start = recorded_extent(grid, rows[i]["step"])
            u, fluid = load_field(folder, rows[i], native_shape)
            vset, mset = f[f"frames/{i:04d}/velocity"], f[f"frames/{i:04d}/fluid"]
            native = slice(start, start+native_shape[0])
            np.testing.assert_array_equal(vset[:,:,native,:], u)
            np.testing.assert_array_equal(mset[:,:,native], fluid)
            if start:
                for edge in (0,shape[0]-1):
                    assert np.all(mset[:,:,edge] == 2) and np.isnan(vset[:,:,edge,:]).all()
    os.replace(tmp, output)
    save_xdmf(output, t, shape)
    print(
        f"{len(t)} fields, {1000 * t[0]:.3f} to {1000 * t[-1]:.3f} ms, {output.stat().st_size:,} bytes"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--follow-pid", type=int, help="pack fields as a running solver writes them")
    p.add_argument(
        "--accepted-only",
        action="store_true",
        help="package all available accepted steps after a numerical stop",
    )
    args = p.parse_args()
    pack(args.run, args.output, args.accepted_only, args.follow_pid)
