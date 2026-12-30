# imu_tilt.py
"""The robot's tilt estimate in training: accelerometer + gyro, as scripts/deploy/walk_control.py's TiltFilter.

tests/test_true_legs.py holds the two filters together."""
import mujoco
import numpy as np


def specific_force(model, data) -> np.ndarray:
    """What an accelerometer at the pelvis' centre of mass reads, in g, in the base frame (+1 up at rest)."""
    base = int(model.jnt_bodyid[0])
    r = np.zeros(6)
    mujoco.mj_objectAcceleration(model, data, mujoco.mjtObj.mjOBJ_BODY, base, r, 0)
    return data.xmat[base].reshape(3, 3).T @ r[3:] / abs(float(model.opt.gravity[2]))


class TiltEstimate:
    """Gravity's direction in the body frame, from the gyro, corrected slowly by the accelerometer."""

    def __init__(self, tau_s: float = 1.0, range_g: float = 2.0):
        self.tau_s, self.range_g, self.g = float(tau_s), float(range_g), None

    def update(self, accel_g, gyro, dt: float) -> np.ndarray:
        a = np.clip(np.asarray(accel_g, dtype=np.float64), -self.range_g, self.range_g)
        if self.g is None:
            self.g = -a / max(float(np.linalg.norm(a)), 1e-6)
        else:
            g = self.g + dt * np.cross(self.g, np.asarray(gyro, dtype=np.float64))
            g = g + min(dt / self.tau_s, 1.0) * (-a - g)
            self.g = g / max(float(np.linalg.norm(g)), 1e-6)
        return self.g.astype(np.float32)
