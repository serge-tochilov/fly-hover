import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from pressure_recovery import AIR_DENSITY, pressure_increments, pressure_volume, wing_jump
from surface_fields import deflection_um


class SurfaceFieldsTest(unittest.TestCase):
    def test_accelerating_and_rotating_air(self):
        dx, dt, spin = .002, .001, 27.
        z, y, x = (np.indices((9,10,11), dtype=np.float32)-4)*dx
        u = np.stack((-spin*y, spin*x, 0*z), axis=-1)
        mask = np.ones(x.shape, bool)
        mask[:, :, :2] = False
        accel = np.array([0.,0.,3.], dtype=np.float32)
        increments, valid = pressure_increments((u-accel*dt,mask), (u,mask), (u+accel*dt,mask), dx, dt)
        expected = AIR_DENSITY*dx*np.stack((spin**2*x,spin**2*y,-3*np.ones_like(z)), axis=-1)
        np.testing.assert_allclose(increments[valid], expected[valid], atol=1e-6)

    def test_integrating_an_interior_pressure_peak(self):
        # A compact separable pressure distribution with exactly consistent edge differences.
        x = np.arange(-7,8)
        s = np.maximum(1.-abs(x)/4, 0)**2
        p = s[:,None,None]*s[None,:,None]*s[None,None,:]
        increments = np.empty((*p.shape,3), dtype=np.float32)
        for axis in range(3):
            values = np.moveaxis(p,axis,0)
            gradient = np.zeros_like(values)
            for i in range(len(values)-1):
                gradient[i+1] = 2*(values[i+1]-values[i])-gradient[i]
            increments[...,2-axis] = np.moveaxis(gradient,0,axis)
        wet = np.ones(p.shape,bool)
        wet[3,:4,6:8] = False
        recovered = pressure_volume(increments,wet)
        np.testing.assert_allclose(recovered[wet], p[wet], atol=3e-4)

    def test_two_sided_pressure_and_blocked_normal(self):
        z, y, x = np.indices((25,25,25))
        p = np.where(z < 12, 4., -2.)
        wing = np.array([[[8.,8.,12.],[8.,14.,12.]],[[14.,8.,12.],[14.,14.,12.]]])
        wet = np.ones(p.shape, bool)
        wet[:,10:13,10:13] = False
        self.assertAlmostEqual(abs(wing_jump(p, wet, wing).item()),6.)

    def test_bending_survives_hinge_motion(self):
        y,x = np.mgrid[0:5,0:3]*.0002
        xy = np.column_stack((x.ravel(),y.ravel()))
        rotation = Rotation.from_rotvec([1., -.8, .45]).as_matrix()
        for height in (0*y, .00011*(x/x.max())**2*(y/y.max())):
            xyz = np.stack((x,y,height),axis=-1) @ rotation.T + [.012, .004, -.008]
            np.testing.assert_allclose(deflection_um(xyz,xy),height.ravel()*1e6,atol=1e-7)


if __name__ == "__main__":
    unittest.main()
