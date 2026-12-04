"""Part 2 (E5-E8): kinematics, Jacobian velocity control, singularity analysis."""
import numpy as np
from common import *

np.set_printoptions(precision=4, suppress=True)


def e5_forward_kinematics():
    print("=== E5: Forward kinematics ===")
    print("x_tcp = x_base + 0.15 + L1*cos(q1) + L2*cos(q1+q2) + Lg*cos(q1+q2+q3)")
    print("y_tcp =          0.45 + L1*sin(q1) + L2*sin(q1+q2) + Lg*sin(q1+q2+q3)")
    print("phi_g = q1 + q2 + q3")
    # numerical examples
    for name, xb, q in [("stretched arm, base 0.30 m", X_BASE0, np.zeros(3)),
                        ("E6 solution, base 0.55 m", 0.55, ik_horizontal(0.55, MILK_CENTER)[0])]:
        p = fk(xb, q)
        print(f"  {name}: q = {deg(q)} deg -> TCP = ({p[0]:.4f}, {p[1]:.4f}) m, phi_g = {deg(p[2]):.2f} deg")


def e6_inverse_kinematics():
    print("=== E6: Inverse kinematics ===")
    # (a) reachability with base at 0.30 m
    _, d = ik_horizontal(X_BASE0, MILK_CENTER)
    reach = L1 + L2
    print(f"Base at {X_BASE0} m: shoulder = {shoulder_pos(X_BASE0)}, "
          f"wrist target = ({MILK_CENTER[0]-LG:.2f}, {MILK_CENTER[1]:.2f})")
    print(f"  required shoulder-wrist distance d = {d:.4f} m  vs max reach L1+L2 = {reach:.2f} m")
    print(f"  -> {'reachable' if d <= reach else 'NOT reachable'} (short by {d-reach:.4f} m)")

    # (b) base moved to 0.55 m, elbow-up (q2<0)
    xb = 0.55
    q, d = ik_horizontal(xb, MILK_CENTER, elbow="up")
    print(f"\nBase at {xb} m: shoulder = {shoulder_pos(xb)}, d = {d:.4f} m (<= {reach:.2f}, reachable)")
    print(f"  q1 = {deg(q[0]):8.3f} deg   q2 = {deg(q[1]):8.3f} deg   q3 = {deg(q[2]):8.3f} deg")
    pose = fk(xb, q)
    print(f"  FK check: TCP = ({pose[0]:.4f}, {pose[1]:.4f}), phi_g = {deg(pose[2]):.4f} deg")
    assert np.allclose(pose, [*MILK_CENTER, 0.0], atol=1e-9)
    return xb, q


def e7_jacobian(q):
    print("\n=== E7: Jacobian and joint velocities at the E6 configuration ===")
    J = jacobian(q)
    print("J(q) =\n", J)
    print(f"det J = {np.linalg.det(J):.5f}   (analytic: L1*L2*sin(q2) = {L1*L2*np.sin(q[1]):.5f})")
    xdot = np.array([0.15, 0.0, 0.0])
    qdot = np.linalg.solve(J, xdot)
    print(f"xdot = {xdot}  ->  qdot = {qdot} rad/s = {deg(qdot)} deg/s")
    assert np.allclose(J @ qdot, xdot)

    # numerical check of the analytic Jacobian by finite differences
    eps = 1e-6
    Jn = np.column_stack([(fk(0, q + eps*e) - fk(0, q - eps*e)) / (2*eps) for e in np.eye(3)])
    assert np.allclose(J, Jn, atol=1e-6)
    return qdot


def e8_singularity():
    print("\n=== E8: Singularity analysis & base compensation ===")
    target = np.array([1.67, 0.45])
    xs, ys = shoulder_pos(X_BASE0)
    wrist = target - np.array([LG, 0.0])
    d = np.hypot(wrist[0]-xs, wrist[1]-ys)
    print(f"Base at {X_BASE0} m, target {target}: shoulder-wrist distance = {d:.3f} m, "
          f"max wrist reach = {L1+L2:.2f} m")
    # Fully stretched arm (q = 0) is the boundary singularity
    q_sing = np.zeros(3)
    tcp_max = fk(X_BASE0, q_sing)
    print(f"Fully stretched arm q=[0,0,0]: TCP = ({tcp_max[0]:.2f}, {tcp_max[1]:.2f}), "
          f"det J = {np.linalg.det(jacobian(q_sing)):.2e}")
    print(f"  -> the target lies {target[0]-tcp_max[0]:.2f} m beyond the stretched arm's reach: "
          f"the arm saturates at q2=q3=0 (boundary singularity) and still falls short.")
    J = jacobian(q_sing)
    print("J at singularity =\n", J)
    print("  rank =", np.linalg.matrix_rank(J),
          "-> the x-row of J is all zeros: no joint velocity can produce TCP velocity along +x")

    # Base translation so that q2 = -45 deg, phi_g = 0 with wrist at same height as shoulder
    q2 = np.radians(-45.0)
    d_w = np.sqrt(L1**2 + L2**2 + 2*L1*L2*np.cos(q2))   # shoulder-wrist distance
    q1 = np.arctan2(0.0, 1.0) - np.arctan2(L2*np.sin(q2), L1 + L2*np.cos(q2))
    q3 = -(q1 + q2)
    q = np.array([q1, q2, q3])
    xs_new = wrist[0] - d_w                              # wrist & shoulder both at y = 0.45
    xb_new = xs_new - SHOULDER_OFFSET[0]
    dx = xb_new - X_BASE0
    dphi = dx / R_W
    print(f"\nComfortable pose q2=-45 deg: d = {d_w:.4f} m, q = {deg(q)} deg")
    pose = fk(xb_new, q)
    print(f"  FK check: TCP = ({pose[0]:.4f}, {pose[1]:.4f}), phi_g = {deg(pose[2]):.3f} deg")
    assert np.allclose(pose, [*target, 0.0], atol=1e-9)
    print(f"  new base x = {xb_new:.4f} m   ->  delta x_base = {dx:.4f} m")
    print(f"  wheel rotation delta_phi_w = dx/r_w = {dphi:.4f} rad = {deg(dphi):.2f} deg "
          f"({dphi/(2*np.pi):.3f} revolutions)")
    # minimal translation that makes the target merely reachable (stretched arm)
    dx_min = target[0] - (L1+L2+LG) - shoulder_pos(X_BASE0)[0]
    print(f"  (for reference: minimum translation to just touch it, fully stretched = {dx_min:.3f} m)")


if __name__ == "__main__":
    e5_forward_kinematics()
    print()
    xb, q = e6_inverse_kinematics()
    e7_jacobian(q)
    e8_singularity()