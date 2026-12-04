"""Numerical controls for tracer speed, frame of reference and masking."""

import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from wake_particles import advance, compute_tracks, sample


class TracerTests(unittest.TestCase):
    def test_time_varying_uniform_wind_and_translating_camera(self):
        dims = (9, 10, 11)
        fluid = np.ones(dims, np.uint8)
        shape = dims + (3,)
        a = np.broadcast_to([0.1, 0.2, -0.2], shape)
        b = np.broadcast_to([0.2, -0.1, -0.3], shape)
        p = np.array([[0.003, 0.004, 0.005]])
        dt = 0.004
        result, live, _ = advance(
            p, (a, fluid, 0.4), (b, fluid, 0.4), np.zeros(3), 0.001, dt
        )
        delta = 0.5 * dt * (a[0, 0, 0] + b[0, 0, 0])
        np.testing.assert_allclose(result, p + delta, atol=1e-14)
        # A camera translating with this parcel sees a stationary particle.
        np.testing.assert_allclose(result - (p[0] + delta), p - p[0], atol=1e-14)
        self.assertTrue(live[0])

    def test_solid_rotation(self):
        z, y, x = np.mgrid[-10:11, -10:11, -10:11]
        u = np.stack((-y, x, 0 * z), axis=-1) * 0.01
        field = (u, np.ones(z.shape, np.uint8), 0.15)
        p = np.array([[0.004, 0.0, 0.0]])
        for _ in range(50):
            p, live, _ = advance(p, field, field, [-0.01] * 3, 0.001, 0.002)
            self.assertTrue(live[0])
        np.testing.assert_allclose(
            p[0], 0.004 * np.array([np.cos(1.0), np.sin(1.0), 0.0]), atol=4e-7
        )

    def test_wing_and_grid_exit(self):
        mask = np.ones((7, 8, 9), np.uint8)
        mask[3, 3, 3] = 0
        u = np.ones(mask.shape + (3,))
        _, valid = sample(
            u,
            mask,
            np.array(
                [[3.0, 3.0, 3.0], [2.5, 3.0, 3.0], [5.0, 4.0, 2.0], [9.0, 4.0, 2.0]]
            ),
            np.zeros(3),
            1.0,
        )
        np.testing.assert_array_equal(valid, [False, False, True, False])

    def test_unmeasured_cells_and_zero_weight_neighbors(self):
        mask = np.ones((4, 4, 4), dtype=np.uint8)
        field = np.ones(mask.shape + (3,))
        mask[2, 2, 2] = 2
        field[2, 2, 2] = np.nan
        velocity, valid = sample(field, mask, np.array([[1., 1., 1.], [1.5, 1.5, 1.5]]), np.zeros(3), 1.)
        np.testing.assert_equal(valid, [True, False])
        np.testing.assert_equal(velocity[0], np.ones(3))

    def test_lifecycle_and_off_grid_bilateral_motion(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "wind.h5"
            times = np.arange(65) * 0.0002
            origin = np.array([-0.0012] * 3)
            with h5py.File(path, "w") as f:
                f.attrs["grid_json"] = json.dumps(dict(first_center_xyz_m=origin.tolist(), spacing_m=0.0002, shape_xyz=[13]*3))
                f["time_s"] = times
                f["pose/com_m"] = np.zeros((len(times), 3))
                for side, y in (("left", 0.0005), ("right", -0.0005)):
                    f[f"pose/{side}_wing_m"] = np.broadcast_to([0, y, 0], (len(times), 5, 3, 3))
                for i in range(len(times)):
                    f[f"frames/{i:04d}/velocity"] = np.broadcast_to([0.32, 0, 0], (13, 13, 13, 3))
                    f[f"frames/{i:04d}/fluid"] = np.ones((13, 13, 13), dtype="u1")
            tracks = compute_tracks(path, 90, seed=9)
            again = compute_tracks(path, 90, seed=9)
        x, generation = tracks["world_xyz_m"], tracks["generation"]
        np.testing.assert_equal(x, again["world_xyz_m"])
        valid = generation >= 0
        self.assertTrue((x[:, :, 1][valid] > 0).any() and (x[:, :, 1][valid] < 0).any())
        same = valid[1:] & (generation[1:] == generation[:-1])
        np.testing.assert_allclose(np.diff(x, axis=0)[same], np.tile([0.32 * 0.0002, 0, 0], (same.sum(), 1)), atol=3e-10)
        positive = tracks["opacity"] > 0
        self.assertTrue((tracks["coasting"] & (x[:, :, 0] > 0.0012) & positive).any())
        self.assertTrue(np.all(tracks["opacity"][~valid] == 0))
        self.assertTrue(((tracks["opacity"][1:] < tracks["opacity"][:-1]) & same).any())
        self.assertTrue(((tracks["opacity"][1:] > tracks["opacity"][:-1]) & same).any())
        self.assertTrue(np.max(generation) > 2)


if __name__ == "__main__":
    unittest.main()
