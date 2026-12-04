import unittest

import numpy as np

from wake_vorticity import site_curl


class VorticityTests(unittest.TestCase):
    def setUp(self):
        self.step = np.array([0.21, 0.13, 0.35])  # mm
        z, y, x = np.indices((9,10,12))
        self.xyz_m = np.stack((x,y,z), axis=-1) * self.step * .001
        self.mask = np.ones(x.shape, dtype=np.uint8)

    def at(self, velocity, coordinates):
        return site_curl(velocity.astype(np.float32), self.mask, np.asarray(coordinates)*self.step,
                         np.zeros(3), self.step)

    def test_rotating_fluid_recovers_twice_angular_velocity_up_to_fluid_boundary(self):
        spin = np.array([27.,-19.,93.])
        v = np.cross(spin, self.xyz_m) + np.array([.24,-.17,.39])
        self.mask[:, :, :3] = 0
        self.mask[-1] = 2
        v[self.mask != 1] = np.nan
        result = self.at(v, [[4.3,3.7,2.2],[3,5,4],[7,4,7],[2,4,4],[5,4,8]])
        np.testing.assert_allclose(result[:3], np.tile(2*spin,(3,1)), atol=.001)
        self.assertTrue(np.isnan(result[3:]).all())

    def test_straight_shear_has_curl_and_extensional_flow_has_zero_curl(self):
        x, y, _ = np.moveaxis(self.xyz_m,-1,0)
        v = np.zeros_like(self.xyz_m)
        v[..., 0] = 350*y
        np.testing.assert_allclose(self.at(v, [[4.2,5.7,3]]), [[0.,0.,-350.]], atol=.001)
        v[..., 0], v[..., 1] = 350*x, -350*y
        np.testing.assert_allclose(self.at(v, [[4.2,5.7,3]]), 0, atol=.001)

    def test_interpolation_cancels_opposite_signed_vorticities(self):
        x = self.xyz_m[...,0] - 4.5*self.step[0]*.001
        v = np.zeros_like(self.xyz_m)
        v[...,1] = 1e6*x*x
        omega = self.at(v, [[4,3,3],[4.5,3,3],[5,3,3]])
        np.testing.assert_allclose(omega[:,2], [-210.,0.,210.], atol=.001)

    def test_translation_near_a_solid_has_no_spurious_curl(self):
        self.mask[:,:,1:4] = 2
        v = np.full_like(self.xyz_m,0.8); v[self.mask != 1] = 0
        np.testing.assert_array_equal(self.at(v,[[4.1,4,5],[4,3.5,5.5]]),0)
        self.mask[:, :, 5:] = 0
        self.assertTrue(np.isnan(self.at(v,[[4,4,5]])).all())


if __name__ == "__main__":
    unittest.main()
