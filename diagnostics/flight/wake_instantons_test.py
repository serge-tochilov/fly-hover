"""Check the mapping from the recorded wind to stationary, sequential dots."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from wake_instantons import DELAY_MS, FADE_MS, LAYOUT_VERSION, MAX_SECONDARIES, SPACING_MM, burst, cached_dots, velocity_at, visible_dots


class InstantonTest(unittest.TestCase):
    def setUp(self):
        self.fluid = np.ones((30, 30, 30), dtype=np.uint8)
        self.origin = np.zeros(3)
        self.spacing = 0.0001
        self.point = self.spacing * np.array([9.4, 10.2, 11.75])

    def rows(self, wind):
        return burst(self.point, np.asarray(wind, dtype=float), 8, 12,
                     self.fluid, self.origin, self.spacing)

    def test_count_and_direction(self):
        for speed, count in [(0, 0), (.09, 0), (.1, 1), (.2, 2), (.6, 6), (1.2, 12), (8, MAX_SECONDARIES)]:
            self.assertEqual(len(self.rows([speed, 0, 0])), count + 1)
        for direction in (np.array([.6, -.8, 0]), np.array([-.6, .8, 0])):
            rows = self.rows(.8 * direction)
            expected = 1000 * self.point + np.arange(9)[:, None] * SPACING_MM * direction
            np.testing.assert_allclose(rows[:, :3], expected, atol=1e-6)
            np.testing.assert_allclose(np.diff(rows[:, 3]), DELAY_MS, atol=1e-6)
            self.assertTrue(np.all(np.diff(rows[:, 4]) < 0))

    def test_birth_fade_and_lifetime(self):
        rows = self.rows([.6, 0, 0])
        for k, row in enumerate(rows):
            self.assertEqual(len(visible_dots(rows, row[3] - 1e-4)[0]), k)
            xyz, alpha = visible_dots(rows, row[3])
            np.testing.assert_array_equal(xyz, rows[:k + 1, :3])
            self.assertAlmostEqual(alpha[-1], row[4])
        at_last, alpha = visible_dots(rows, rows[-1, 3])
        later, faded = visible_dots(rows, rows[-1, 3] + .5)
        np.testing.assert_array_equal(at_last, later)
        np.testing.assert_allclose(alpha - faded, .5 / FADE_MS, atol=1e-6)
        extinction = rows[:, 3] + rows[:, 4] * FADE_MS
        self.assertTrue(np.all(np.diff(extinction) < 0))
        self.assertEqual(len(visible_dots(rows, extinction[-1] + .01)[0]), len(rows) - 1)
        self.assertEqual(len(visible_dots(rows, extinction[0] + .01)[0]), 0)
        self.assertEqual(len(visible_dots(rows, rows[-1, 3], slots=12)[0]), 0)

    def test_mask_stops_downstream_dots(self):
        for mask in (0, 2):
            self.fluid[:, :, 13] = mask
            rows = self.rows([3, 0, 0])
            self.assertEqual(len(rows), 5)
            self.assertLess(rows[-1, 0], 1.3)
            self.assertIsNone(velocity_at(np.zeros(self.fluid.shape + (3,)), self.fluid,
                                          np.array([12.6, 10.2, 11.75])))
        self.point[0] = 27 * self.spacing
        self.assertEqual(len(self.rows([3, 0, 0])), 4)

    def test_cache_requires_current_spacing_layout(self):
        with TemporaryDirectory() as directory:
            archive = Path(directory) / "flight.h5"
            archive.touch()
            cache = Path(directory) / "dots.npz"
            stat = archive.stat()
            fields = dict(source_bytes=stat.st_size, source_mtime_ns=stat.st_mtime_ns, dots=self.rows([.6, 0, 0]))
            np.savez(cache, **fields)
            with self.assertRaises(ValueError):
                cached_dots(archive, cache)
            np.savez(cache, layout_version=LAYOUT_VERSION, **fields)
            np.testing.assert_array_equal(cached_dots(archive, cache), fields["dots"])

    def test_off_grid_velocity(self):
        z, y, x = np.indices(self.fluid.shape)
        field = np.stack((x + 2*y, -y + z/3, x - z), axis=-1)
        q = np.array([9.4, 10.2, 11.75])
        np.testing.assert_allclose(velocity_at(field, self.fluid, q),
                                   [q[0] + 2*q[1], -q[1] + q[2]/3, q[0] - q[2]])


if __name__ == "__main__":
    unittest.main()
