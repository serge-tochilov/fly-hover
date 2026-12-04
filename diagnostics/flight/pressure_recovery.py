"""Recover pressure differences in fluid from a time-resolved, collocated velocity field."""

from functools import lru_cache

import numpy as np
from scipy.fft import dstn, idstn
from scipy.sparse import diags
from scipy.sparse.linalg import LinearOperator, cg


AIR_DENSITY = 1.225  # kg/m³, as in Flow3D.jl
AIR_VISCOSITY = 1.5e-5  # kinematic, m²/s


def pressure_increments(past, present, future, dx, dt):
    """Return the momentum-equation pressure gradient times dx, in Pa, and its support."""
    u, fluid = present
    change = np.zeros_like(u)
    temporal_neighbors = np.zeros(fluid.shape, dtype=np.uint8)
    for other, sign in ((past, -1), (future, 1)):
        if other is not None:
            v, available = other
            valid = fluid & available
            change += np.where(valid[..., None], sign*(v-u), 0.)
            temporal_neighbors += valid
    acceleration = change * (dx/dt / np.maximum(temporal_neighbors, 1))[..., None]
    supported = fluid & (temporal_neighbors > 0)
    for xyz in range(3):
        axis = 2-xyz
        left = np.roll(fluid, 1, axis=axis)
        right = np.roll(fluid, -1, axis=axis)
        first, last = [slice(None)]*3, [slice(None)]*3
        first[axis], last[axis] = 0, -1
        left[tuple(first)], right[tuple(last)] = False, False
        ul, ur = np.roll(u, 1, axis=axis), np.roll(u, -1, axis=axis)
        dl, dr = u-ul, ur-u
        both = left & right
        gradient = (dl*left[..., None] + dr*right[..., None]) / (1+both.astype(np.float32))[..., None]
        acceleration += u[..., xyz, None]*gradient
        lap = np.where(both[..., None], dr-dl, 0.)
        # At a fluid boundary a second difference is still available along a one-sided stencil.
        ll = left & ~right & np.roll(left, 1, axis=axis)
        rr = right & ~left & np.roll(right, -1, axis=axis)
        lap += np.where(ll[..., None], dl - np.roll(dl, 1, axis=axis), 0.)
        lap += np.where(rr[..., None], np.roll(dr, -1, axis=axis) - dr, 0.)
        acceleration -= (AIR_VISCOSITY/dx)*lap
        supported &= left | right
    return -AIR_DENSITY*acceleration, supported


@lru_cache(maxsize=12)
def inverse_box_laplacian(shape):
    modes = [2-2*np.cos(np.pi*np.arange(1, n+1)/(n+1)) for n in shape]
    return np.asarray(1/(modes[0][:,None,None]+modes[1][None,:,None]+modes[2][None,None,:]), dtype=np.float32)


def pressure_volume(increments, fluid):
    """Least-squares integration on fluid–fluid edges, with ambient pressure outside the crop."""
    shape = fluid.shape
    rhs = np.zeros(shape, dtype=np.float32)
    center = np.zeros_like(rhs)
    diagonals, offsets = [], []
    for axis, stride in enumerate((shape[1]*shape[2], shape[2], 1)):
        lo, hi = [slice(None)]*3, [slice(None)]*3
        lo[axis], hi[axis] = slice(None, -1), slice(1, None)
        lo, hi = tuple(lo), tuple(hi)
        edge = fluid[lo] & fluid[hi]
        grad = increments[..., 2-axis]
        difference = .5*(grad[lo]+grad[hi])*edge
        rhs[lo] -= difference
        rhs[hi] += difference
        center[lo] += edge
        center[hi] += edge
        lower = np.zeros_like(rhs)
        lower[lo] = -edge.astype(np.float32)
        diagonals.extend((lower.ravel()[:-stride], lower.ravel()[:-stride]))
        offsets.extend((-stride, stride))
        for end in (0, -1):
            face = [slice(None)]*3
            face[axis] = end
            center[tuple(face)] += fluid[tuple(face)]
    center[center == 0] = 1
    matrix = diags([center.ravel(), *diagonals], [0, *offsets], format="csr", dtype=np.float32)
    inverse = inverse_box_laplacian(shape)

    def precondition(residual):
        modes = dstn(residual.reshape(shape), type=1, norm="ortho")
        modes *= inverse
        return idstn(modes, type=1, norm="ortho", overwrite_x=True).ravel()

    pre = LinearOperator(matrix.shape, matvec=precondition, dtype=np.float32)
    p, status = cg(matrix, rhs.ravel(), M=pre, rtol=2e-4, atol=0, maxiter=200)
    if status:
        raise RuntimeError(f"Fluid pressure solve did not converge ({status})")
    return p.reshape(shape)


def interpolate(values, points, fluid=None):
    """Trilinear interpolation at xyz cell coordinates, excluding masked corners."""
    shape = np.array(values.shape[:3][::-1])
    xyz = np.clip(points, 0, shape-1)
    base = np.minimum(xyz.astype(int), shape-2)
    f = xyz-base
    extended = values.ndim == 4
    result = np.zeros((len(points), values.shape[3]) if extended else len(points))
    total = np.zeros(len(points))
    for z, y, x in np.ndindex(2, 2, 2):
        index = (base[:,2]+z, base[:,1]+y, base[:,0]+x)
        weight = (f[:,0] if x else 1-f[:,0])*(f[:,1] if y else 1-f[:,1])*(f[:,2] if z else 1-f[:,2])
        if fluid is not None:
            weight *= fluid[index]
        total += weight
        result += values[index]*(weight[:,None] if extended else weight)
    total[(total<.1) | (xyz != points).any(axis=1)] = np.nan
    return result / (total[:,None] if extended else total)


def wing_faces(wing):
    corners = (wing[:-1,:-1], wing[1:,:-1], wing[1:,1:], wing[:-1,1:])
    a, b, c, d = corners
    centers = .25*(a+b+c+d)
    areas = .5*np.cross(c-a, d-b)
    normals = areas/np.linalg.norm(areas, axis=-1, keepdims=True)
    return centers.reshape(-1,3), normals.reshape(-1,3), areas


def wing_jump(p, fluid, wing_cells):
    """Pressure on the two exterior faces, using the solver's physical sampling offset."""
    centers, normals, _ = wing_faces(wing_cells)
    sides = []
    for sign in (-1, 1):
        result = np.full(len(centers), np.nan)
        for extra in (0., .5, 1., 2., 3., 5., 8.):
            missing = ~np.isfinite(result)
            if not missing.any():
                break
            offset = sign*((1+np.sqrt(3))/2+.8+extra)
            points = centers[missing]+offset*normals[missing]
            result[missing] = interpolate(p, points, fluid)
        for i in np.flatnonzero(~np.isfinite(result)):
            # The two wings can enclose a narrow gap. As in the solver, search into
            # the same fluid half-space around the nominal probe when its ray is blocked.
            outward = sign*normals[i]
            probe = centers[i]+((1+np.sqrt(3))/2+.8)*outward
            shape_xyz = np.array(fluid.shape[::-1])
            for radius in (2, 4, 7):
                anchor = np.rint(probe).astype(int)
                lo, hi = np.maximum(anchor-radius, 0), np.minimum(anchor+radius+1, shape_xyz)
                if (hi <= lo).any():
                    continue
                box = tuple(slice(a,b) for a,b in zip(lo[::-1],hi[::-1]))
                cells = np.argwhere(fluid[box])[:,::-1]+lo
                delta = cells-probe
                r2 = np.einsum("ij,ij->i", delta, delta)
                keep = (r2 <= radius**2) & (delta @ outward >= -.25)
                if keep.any():
                    result[i] = np.average(p[tuple(cells[keep,::-1].T)], weights=(.25+r2[keep])**-2)
                    break
            if not np.isfinite(result[i]):
                raise ValueError(f"No exterior wing pressure near {probe} in {shape_xyz}")
        sides.append(result)
    return (sides[0]-sides[1]).reshape(np.subtract(wing_cells.shape[:2], 1))
