import struct
import unittest

import numpy as np

from wake_lines import frame_lines, native_field, sample, sites_in_box, speed_style


class WakeLineTests(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((20, 20, 20), dtype=np.uint8)
        self.velocity = np.zeros((*self.mask.shape, 3), dtype=np.float32)
        self.dx = np.full(3, 0.11)
        self.origin = np.zeros(3)
        self.anchors = np.array([[0.55, 0.9, 0.85], [1.0, 1.0, 1.0]])

    def glyphs(self, phase, rate, dt):
        return frame_lines(native_field(self.velocity, self.mask), self.mask, self.anchors,
                           np.zeros(2), phase, rate, dt, self.origin, self.dx)

    def test_stationary_air_has_no_strokes_or_phase_drift(self):
        p = np.array([0.2, 0.7])
        lines, phase, rate = self.glyphs(p, np.zeros(2), 0.143)
        self.assertEqual(len(lines), 0)
        np.testing.assert_array_equal(phase, p)
        np.testing.assert_array_equal(rate, 0)

    def test_opposing_native_cells_cancel_at_the_midpoint(self):
        self.velocity[..., 0] = 1
        self.velocity[:, :, ::2, 0] = -1
        points = np.array([[x, 10, 10] for x in (8, 8.25, 8.5, 8.75, 9)]) * self.dx
        v = sample(native_field(self.velocity, self.mask), self.mask, points, self.origin, self.dx)
        np.testing.assert_allclose(v[:, 0], [-1, -0.5, 0, 0.5, 1], atol=1e-6)

    def test_single_cell_impulse_has_only_trilinear_support(self):
        self.velocity[8, 8, 8] = [1, 2, -3]
        p = np.array([[8, 8, 8], [8.25, 8.5, 8.75], [9, 8, 8]]) * self.dx
        v = sample(native_field(self.velocity, self.mask), self.mask, p, self.origin, self.dx)
        weights = np.array([1, 0.75 * 0.5 * 0.25, 0])
        np.testing.assert_allclose(v, weights[:, None] * [1, 2, -3], atol=1e-6)

    def test_masks_and_constant_flow(self):
        self.velocity[..., 0] = 0.5
        self.mask[:, :, :7] = 2
        self.mask[9, 9, 9] = 0
        self.velocity[self.mask != 1] = np.nan
        p = np.array([[8, 10, 10], [6.75, 10, 10], [9, 9, 9], [3, 11, 10], [-1, 5, 5]]) * self.dx
        v = sample(native_field(self.velocity, self.mask), self.mask, p, self.origin, self.dx)
        np.testing.assert_allclose(v, [[0.5, 0, 0], [0.5, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], atol=1e-6)

    def test_speed_selects_more_lines_and_brighter_faster_crests(self):
        ranks = np.linspace(0, 1, 2001)
        slow, fast = [speed_style(s, ranks) for s in (0.015, 1.5)]
        self.assertLess(slow[0], fast[0])
        self.assertLess(np.count_nonzero(slow[1]), np.count_nonzero(fast[1]))
        self.assertLess(slow[1].max(), 0.02)
        self.assertGreater(fast[1].max(), 0.5)
        self.assertLess(slow[2], fast[2])
        self.assertLess(speed_style(1e9, 0)[2] * 0.143, 0.18)

    def test_wave_propagates_along_the_flow_with_reproducible_phase(self):
        self.velocity[..., 1] = 0.8
        p = np.array([0.1, 0.35])
        first, p0, rate = self.glyphs(p, np.zeros(2), 0)
        second, p1, _ = self.glyphs(p0, rate, 0.143)
        np.testing.assert_allclose(p1, p + 0.143 * rate)
        np.testing.assert_array_equal(first["ends"], second["ends"])
        np.testing.assert_array_equal(first["ends"][:, :, [0, 2]], 0)
        self.assertTrue(np.all(first["ends"][:, 1, 1] > first["ends"][:, 0, 1]))
        self.assertTrue(np.all(first["phase"] < second["phase"]))

    def test_stroke_turns_with_a_vortex_and_stops_at_a_solid(self):
        _, y, x = np.indices(self.mask.shape)
        self.velocity[..., 0] = -(y * self.dx[1] - 1)
        self.velocity[..., 1] = x * self.dx[0] - 1
        self.anchors[:] = [1.55, 1, 1]
        curved, _, _ = self.glyphs(np.zeros(2), np.zeros(2), 0)
        mid, tip = curved["ends"][0] / 10000
        self.assertGreater(mid[1], 0)
        self.assertLess(tip[0], 2 * mid[0])
        self.velocity[:] = [1, 0, 0]
        self.mask[:, :, 10:12] = 0
        self.anchors[:] = [0.75, 1, 1]
        clipped, _, _ = self.glyphs(np.zeros(2), np.zeros(2), 0)
        x_tip = self.anchors[0, 0] + clipped["ends"][0, 1, 0] / 10000
        self.assertGreater(x_tip, 0.75)
        self.assertLess(x_tip, 9.5 * self.dx[0])

    def test_sites_are_fixed_but_have_no_grid_phase(self):
        xyz = lambda: sites_in_box(np.zeros(3), np.full(3, 8.), np.random.default_rng(12), 600)
        sites = xyz()
        np.testing.assert_array_equal(sites, xyz())
        for axis in sites.T:
            self.assertTrue(np.all(np.histogram(axis % 1, bins=10, range=(0, 1))[0] > 30))
        d = np.linalg.norm(sites[:, None, :] - sites[None, :, :], axis=2)
        np.fill_diagonal(d, np.inf)
        self.assertGreaterEqual(d.min(), 0.45 * (512/600) ** (1/3) - 1e-6)

    def test_sparse_records_preserve_site_ids_above_65535(self):
        self.velocity[:] = [0.5, 0, 0]
        anchors = np.tile(self.anchors[0], (65538, 1))
        ranks = np.ones(len(anchors))
        ranks[[2, 65536, 65537]] = 0
        phase = np.zeros(len(anchors))
        lines, _, _ = frame_lines(native_field(self.velocity, self.mask), self.mask, anchors,
                                  ranks, phase, phase, 0, self.origin, self.dx)
        rows = list(struct.iter_unpack("<I6hBBH", lines.tobytes()))
        self.assertEqual([row[0] for row in rows], [2, 65536, 65537])
        self.assertTrue(all(row[4] > row[1] > 0 and row[8] > 0 for row in rows))


if __name__ == "__main__":
    unittest.main()
