"""The corrections the robot makes under a walking network, for the training env: steer back to the heading of the first step, and
bend the knees against a lean.

A copy of WalkController._hold_heading and ._lean_knee (scripts/deploy/walk_control.py, which must run on the Pi with numpy only);
tests/test_true_legs.py compares the two frame for frame, so change both.

WHY UNDER THE NETWORK (12/30/2026). On legs with play the step alone fell 11 of 16 times in the training sim. With these two, the
robot's --steady, it is the best thing known to stay up while the feet lift: the network starts there instead of from a falling step."""
import numpy as np

LEAN_BACK_MAX_DEG, LEAN_KNEE_MAX_DEG, LEAN_ADJUST_MAX_DEG, LEAN_TAU_S, TURN_MAX_DEG = 8.0, 12.0, 8.0, 0.15, 12.0


class WalkFeedback:
    """One episode's state. Call turn() and knee() once per control step, with what the robot senses and the gait clock."""

    def __init__(self, dt, period, turn_gain=0.0, lean_gain=0.0, lean_adjust=0.0):
        if lean_gain > 0.0 and lean_adjust <= 0.0:
            raise ValueError("walk_lean_adjust must be > 0 with walk_lean_gain (the one-way version is not copied here)")
        self.dt, self.period = float(dt), float(period)
        self.turn_gain, self.lean_gain, self.lean_adjust = float(turn_gain), float(lean_gain), float(lean_adjust)
        self.reset()

    def reset(self):
        self.turned_deg, self._turns = 0.0, []
        self._lean, self._lean_w, self._adjust, self._stepped = 0.0, 0.0, 0.0, False

    def fade(self, g):
        return 0.0 if g < 0.0 else min(1.0, g / self.period)

    def turn(self, proj_grav, ang_vel, g, phase) -> float:
        """Hip-yaw swing (rad) now: + on the right, - on the left."""
        if self.turn_gain <= 0.0 or g < 0.0:
            return 0.0
        up = -np.asarray(proj_grav, dtype=np.float64)
        self.turned_deg += np.degrees(float(np.dot(ang_vel, up) / max(np.linalg.norm(up), 1e-6))) * self.dt
        self._turns = (self._turns + [self.turned_deg])[-int(round(self.period / self.dt)):]
        swing = np.clip(self.turn_gain * np.mean(self._turns), -TURN_MAX_DEG, TURN_MAX_DEG)
        return float(np.radians(swing) * self.fade(g) * np.sin(2.0 * np.pi * phase))

    def knee(self, proj_grav, g) -> float:
        """Extra bend of both knees (rad) against a lean."""
        if self.lean_gain <= 0.0:
            return 0.0
        lean = float(np.degrees(np.arctan2(proj_grav[0], -proj_grav[2])))
        self._lean += min(self.dt / LEAN_TAU_S, 1.0) * (lean - self._lean)
        self._stepped = self._stepped or g >= 0.0
        self._lean_w = max(self.fade(g), self._lean_w)
        if self._stepped:
            self._adjust = float(np.clip(self._adjust + self.lean_adjust * self.dt * np.clip(self._lean, -6.0, 6.0),
                                         -LEAN_ADJUST_MAX_DEG, LEAN_ADJUST_MAX_DEG))
        return float(np.radians(self._lean_w * float(np.clip(self.lean_gain * self._lean, -LEAN_BACK_MAX_DEG, LEAN_KNEE_MAX_DEG))
                                + self._adjust))
