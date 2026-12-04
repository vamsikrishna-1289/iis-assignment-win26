"""Shared parameters and helpers for Tutorial 4 (planar 3-DOF mobile manipulator).

All angles in radians internally, lengths in metres, masses in kg.
"""
import numpy as np

# ---- Mobile base -----------------------------------------------------------
W_BASE, H_BASE = 0.50, 0.25
M_BASE = 25.0
R_W = 0.10
X_BASE0 = 0.30
SHOULDER_OFFSET = np.array([0.15, 0.45])   # shoulder relative to (x_base, 0)

# ---- Arm -------------------------------------------------------------------
L1, L2, LG = 0.45, 0.40, 0.12
M1, M2, MG = 3.0, 2.0, 0.5
G = 9.81

# ---- Table / carton --------------------------------------------------------
H_TABLE = 0.72
M_MILK = 1.06
W_MILK = 0.08
MILK_CENTER = np.array([1.48, 0.82])
MU_DRY, MU_WET = 0.35, 0.18
K_OBJ = 800.0
DD_MAX = 0.030


def shoulder_pos(x_base):
    """World position of the shoulder pivot for a given base x."""
    return np.array([x_base + SHOULDER_OFFSET[0], SHOULDER_OFFSET[1]])


def fk(x_base, q):
    """TCP pose [x_tcp, y_tcp, phi_g] (E5)."""
    q1, q2, q3 = q
    xs, ys = shoulder_pos(x_base)
    x = xs + L1*np.cos(q1) + L2*np.cos(q1+q2) + LG*np.cos(q1+q2+q3)
    y = ys + L1*np.sin(q1) + L2*np.sin(q1+q2) + LG*np.sin(q1+q2+q3)
    return np.array([x, y, q1+q2+q3])


def jacobian(q):
    """3x3 analytical Jacobian d[x,y,phi]/d[q1,q2,q3] (independent of x_base)."""
    q1, q2, q3 = q
    s1, s12, s123 = np.sin(q1), np.sin(q1+q2), np.sin(q1+q2+q3)
    c1, c12, c123 = np.cos(q1), np.cos(q1+q2), np.cos(q1+q2+q3)
    return np.array([
        [-L1*s1 - L2*s12 - LG*s123, -L2*s12 - LG*s123, -LG*s123],
        [ L1*c1 + L2*c12 + LG*c123,  L2*c12 + LG*c123,  LG*c123],
        [1.0, 1.0, 1.0],
    ])


def ik_horizontal(x_base, target_xy, elbow="up"):
    """IK for phi_g = 0. Returns (q, wrist_distance). q is None if unreachable.

    Following the assignment's convention, 'elbow-up' means q2 < 0.
    """
    xs, ys = shoulder_pos(x_base)
    xw, yw = target_xy[0] - LG, target_xy[1]          # wrist target (phi_g = 0)
    dx, dy = xw - xs, yw - ys
    d = np.hypot(dx, dy)
    c2 = (d**2 - L1**2 - L2**2) / (2*L1*L2)
    if abs(c2) > 1.0:
        return None, d
    q2 = -np.arccos(c2) if elbow == "up" else np.arccos(c2)
    q1 = np.arctan2(dy, dx) - np.arctan2(L2*np.sin(q2), L1 + L2*np.cos(q2))
    q3 = -(q1 + q2)                                   # phi_g = q1+q2+q3 = 0
    return np.array([q1, q2, q3]), d


def gravity_torques(q):
    """Point-mass gravity torques at the joints (masses at distal link ends).

    tau_i = sum over masses distal to joint i of m*g*(horizontal lever arm).
    """
    q1, q2, q3 = q
    p0 = np.zeros(2)                                   # shoulder (relative frame)
    p1 = p0 + L1*np.array([np.cos(q1), np.sin(q1)])    # elbow  (m1 here)
    p2 = p1 + L2*np.array([np.cos(q1+q2), np.sin(q1+q2)])  # wrist (m2 here)
    p3 = p2 + LG*np.array([np.cos(q1+q2+q3), np.sin(q1+q2+q3)])  # TCP (mg here)
    joints = [p0, p1, p2]
    masses = [(M1, p1), (M2, p2), (MG, p3)]
    tau = np.zeros(3)
    for i, pj in enumerate(joints):
        for k, (m, pm) in enumerate(masses):
            if k >= i:                                 # mass k is distal to joint i
                tau[i] += m * G * (pm[0] - pj[0])
    return tau


def deg(x):
    return np.degrees(x)