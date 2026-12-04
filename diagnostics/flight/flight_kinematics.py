"""Laboratory-frame attitude and center-of-mass measurements."""

import numpy as np


def angles(rot):
    """Roll, nose-up pitch, and yaw in degrees from body-to-lab matrices."""
    return np.rad2deg(np.column_stack((
        np.arctan2(rot[:, 2, 1], rot[:, 2, 2]),
        np.arcsin(rot[:, 2, 0].clip(-1, 1)),
        np.arctan2(rot[:, 1, 0], rot[:, 0, 0]),
    )))


def flight_measurements(pose, rotation, com_mm):
    if rotation is None:
        pitch = np.rad2deg(pose["body_pitch_rad"][:])
        attitude = np.column_stack((np.zeros_like(pitch), pitch, np.zeros_like(pitch)))
    else:
        attitude = angles(rotation)
    displacement = com_mm - com_mm[0]
    speed = np.linalg.norm(pose["vcom_m_s"][:], axis=1) * 1000
    values = np.column_stack((attitude, displacement, np.linalg.norm(displacement, axis=1), speed))
    return dict(zip(("roll", "pitch", "yaw", "x", "y", "z", "drift", "speed"), values.T.tolist()))
