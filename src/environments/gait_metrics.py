# gait_metrics.py
"""Sway, bob, roll and foot lift of a recorded walk: the numbers a gait is judged by next to its
video (the user rejected three gaits that stayed up on ~105 of 120 episodes)."""
import numpy as np

MEAN_S = 3.0           # sway and bob are about a mean of whole gait cycles, at least this long:
                       # about a 0.7 s mean, a slow 10 cm hip sway would read as 2 cm
AIR_M = 0.005          # a sole whose LOWEST corner is this high is off the floor


def about_running_mean(x, window: int) -> np.ndarray:
    """x minus its centred mean over `window` samples, so walking off to the side
    or settling lower is not read as sway or bob. Empty when x is shorter than two windows."""
    x = np.asarray(x, dtype=np.float64)
    n = max(int(window) | 1, 3)                      # odd, so the mean is centred
    if len(x) < 2 * n:
        return np.zeros(0)
    return x[n // 2: len(x) - n // 2] - np.convolve(x, np.ones(n) / n, mode="valid")


def swing_range(x) -> float:
    """p5 to p95: the usual side-to-side range, without the odd stumble."""
    return float(np.ptp(np.percentile(x, [5, 95]))) if len(x) else float("nan")


def gait_metrics(rec: dict, period_s: float, dt: float) -> dict:
    """rec: per-step lists com_y, com_z, roll, waist_roll, waist_pitch, torso_rate, sole_z_R, sole_z_L while the
    gait runs. NaN where the episode was too short to say."""
    n = int(round(np.ceil(MEAN_S / period_s) * period_s / dt))
    out = {"sway_cm": 100 * swing_range(about_running_mean(rec["com_y"], n)),
           "bob_cm": 100 * swing_range(about_running_mean(rec["com_z"], n)),
           "pelvis_roll_swing_deg": float(np.degrees(swing_range(rec["roll"]))),
           "waist_roll_swing_deg": float(np.degrees(swing_range(rec["waist_roll"]))),
           "waist_pitch_swing_deg": float(np.degrees(swing_range(rec["waist_pitch"]))),
           "torso_rate_p95_dps": float(np.degrees(np.percentile(rec["torso_rate"], 95))) if len(rec["torso_rate"]) else float("nan")}
    if "torso_lean" in rec:                          # the chest in the world, waist spring included
        out["torso_lean_swing_deg"] = float(np.degrees(swing_range(rec["torso_lean"])))
        r = rec["torso_lean_rate"]
        out["torso_lean_rate_p95_dps"] = float(np.degrees(np.percentile(r, 95))) if len(r) else float("nan")
    for f in "RL":
        z = np.asarray(rec[f"sole_z_{f}"])
        out[f"air_{f}_pct"] = 100 * float(np.mean(z > AIR_M)) if len(z) else float("nan")
        out[f"lift_{f}_cm"] = 100 * float(np.percentile(z, 98)) if len(z) else float("nan")
    return out
