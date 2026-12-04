"""Export a compact flight body from the public FlyBody anatomy (dimensions in mm)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import urllib.request
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation


REV = "fb36886b3023db08c198264e1e9956ab202c3e3b"
URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{REV}/flybody/"
HERE = Path(__file__).resolve().parent


def numbers(s):
    return np.fromstring(s, sep=" ")


def quat(node):
    q = numbers(node.get("quat", "1 0 0 0"))
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


def read_obj(path):
    vertices, faces = [], []
    for line in path.read_text().splitlines():
        if line.startswith("v "):
            vertices.append(numbers(line[2:])[:3])
        if line.startswith("f "):
            face = [int(s.partition("/")[0]) - 1 for s in line.split()[1:]]
            faces.extend([face[0], a, b] for a, b in zip(face[1:-1], face[2:]))
    return np.array(vertices), np.asarray(faces)


def decimate(vertices, faces, step=.035):
    cells, index = np.unique(np.rint(vertices / step).astype(int), axis=0, return_inverse=True)
    index = index.ravel()
    reduced = np.zeros((len(cells), 3))
    np.add.at(reduced, index, vertices)
    reduced /= np.bincount(index)[:, None]
    f = index[faces]
    f = f[np.all(f != np.roll(f, 1, axis=1), axis=1)]
    _, keep = np.unique(np.sort(f, axis=1), axis=0, return_index=True)
    return reduced.round(5).tolist(), f[keep].tolist()


def build(cache, dest):
    cache.mkdir(exist_ok=True, parents=True)
    dest.mkdir(exist_ok=True, parents=True)

    def fetch(rel):
        path = cache / Path(rel).name
        if not path.exists():
            with urllib.request.urlopen(URL + rel, timeout=45) as response:
                data = response.read()
            path.write_bytes(data)
        return path

    root = ET.parse(fetch("fruitfly.xml")).getroot()
    meshes = {m.get("name"): m.get("file") for m in root.findall("asset/mesh")}
    parts = {"head", "thorax", "abdomen", *(f"abdomen_{i}" for i in range(2, 8))}
    files = {meshes[g.get("mesh")] for b in root.findall(".//worldbody//body") if b.get("name") in parts
             for g in b.findall("geom") if g.get("mesh")}
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(fetch, ("assets/" + name for name in sorted(files))))
    (dest / "FlyBody-LICENSE.txt").write_bytes(fetch("LICENSE").read_bytes())
    joint_defaults = {}

    def defaults(node, prior):
        child = node.find("joint")
        current = prior | (child.attrib if child is not None else {})
        joint_defaults[node.get("class", "")] = current
        for sub in node.findall("default"):
            defaults(sub, current)

    defaults(root.find("default"), {})
    positions, surfaces, legs = {}, [], []
    groups = {p: [] for p in ("head", "thorax", "abdomen")}
    palette = {"red": "#8d352d", "black": "#473329", "ocelli": "#c18b62",
               "lower": "#c69b68", "body": "#ae8055"}

    def visit(b, parent_pos, parent_rot):
        name = b.get("name")
        pos = parent_pos + parent_rot @ (10 * numbers(b.get("pos", "0 0 0")))
        R = parent_rot @ quat(b)
        if "_T" in name:
            for j in b.findall("joint"):
                prop = joint_defaults[j.get("class")] | j.attrib
                angle = float(prop.get("springref", 0))
                R = R @ Rotation.from_rotvec(angle * numbers(prop.get("axis", "0 0 1"))).as_matrix()
        positions[name] = pos
        for g in b.findall("geom"):
            if name in parts and g.get("mesh"):
                v, f = read_obj(cache / meshes[g.get("mesh")])
                # Default mesh scaling 0.1 in cm cancels conversion from cm to mm.
                v = pos + (10 * numbers(g.get("pos", "0 0 0")) + v @ quat(g).T) @ R.T
                group = "abdomen" if name.startswith("abdomen") else name
                groups[group].append(v)
                vv, ff = decimate(v, f)
                surfaces.append(dict(group=group, color=palette.get(g.get("material", "body"), "#a77851"),
                                     vertices=vv, faces=ff))
            if "_T" in name and g.get("class") == "collision":
                size = 10 * numbers(g.get("size"))
                if g.get("fromto"):
                    ends = pos + 10 * numbers(g.get("fromto")).reshape(2, 3) @ R.T
                    radius = size[0]
                elif g.get("type") == "ellipsoid":
                    center = pos + R @ (10 * numbers(g.get("pos", "0 0 0")))
                    axis = size.argmax()
                    arm = (R @ quat(g))[:, axis] * size[axis]
                    ends, radius = np.array([center-arm, center+arm]), min(size)
                else:
                    continue
                legs.append(dict(leg=name[name.index("_T")+1:], ends=ends.tolist(), radius=radius))
        for child in b.findall("body"):
            visit(child, pos, R)

    visit(root.find("worldbody/body"), np.zeros(3), np.eye(3))
    # A single oriented ellipsoid represents the bulk of each body part in the flow.
    # Fit the sagittal principal direction, then use the actual symmetric extents.
    proxies = []
    for name, clouds in groups.items():
        v = np.vstack(clouds)
        _, vec = np.linalg.eigh(np.cov(v[:, [0, 2]].T))
        axis = vec[:, -1] * np.sign(vec[0, -1])
        angle = np.arctan2(axis[1], axis[0])
        R = Rotation.from_rotvec([0, -angle, 0]).as_matrix()
        xyz = v @ R
        lo, hi = np.percentile(xyz, [0.15, 99.85], axis=0)
        center = R @ ((hi+lo)/2)
        center[1] = 0
        proxies.append(dict(name=name, center=center.tolist(), radii=((hi-lo)/2).tolist(), angle=angle))
    hinge = positions["wing_left"]
    legs = [dict(**leg, socket=positions["coxa_" + leg["leg"]].tolist()) for leg in legs]
    old = json.loads((HERE / "../../data/recording.json").read_text())
    old_centers = {part["name"]: np.asarray(part["rings"]).reshape(-1, 3).mean(0) for part in old["geometry"]["body"]}
    old_axis = old_centers["head"] - old_centers["abdomen"]
    axis = np.array(proxies[0]["center"]) - proxies[2]["center"]
    angle = np.arctan2(old_axis[2], old_axis[0]) - np.arctan2(axis[2], axis[0])
    body = dict(revision=REV, length_unit="mm", hinge=hinge.tolist(), abdomen_joint=positions["abdomen"].tolist(),
                head_joint=positions["head"].tolist(), proxies=proxies, legs=legs, launch_pitch_rad=float(angle),
                source_stroke_plane_deg=old["planeDeg"], masses_mg=dict(head=.15, thorax=.34, abdomen=.38,
                per_leg=.0162, per_wing=.00161))
    (dest / "body.json").write_text(json.dumps(body, indent=1) + "\n")
    (dest / "surface.json").write_text(json.dumps(surfaces, separators=(",", ":")) + "\n")
    print("Hinge (mm)", hinge, "registration (deg)", np.rad2deg(angle),
          "leg segments", len(legs), "visual triangles", sum(len(s["faces"]) for s in surfaces))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("--output", type=Path, default=HERE / "anatomy")
    a = p.parse_args()
    build(a.cache, a.output)
