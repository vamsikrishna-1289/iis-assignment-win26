"""Part 4 (E12-E15): grasp force, object compliance, wet carton, wrench transmission."""
import numpy as np
from common import *

np.set_printoptions(precision=4, suppress=True)
A_Y = 2.0


def fn_min(mu, a_y=A_Y):
    """Per-finger normal force from 2*mu*Fn >= m(g+a)."""
    return M_MILK * (G + a_y) / (2*mu)


def e12():
    print("=== E12: Minimum grasp force (dry) ===")
    load = M_MILK*(G + A_Y)
    print(f"Vertical balance: 2*mu*Fn - m*g = m*a  ->  required friction = m(g+a) = {load:.3f} N")
    print(f"Fn_min = m(g+a)/(2 mu_s) = {fn_min(MU_DRY):.3f} N per finger "
          f"(weight alone: {M_MILK*G:.2f} N, inertial extra: {M_MILK*A_Y:.2f} N)")


def e12_free_body_diagram(path="fbd_carton.png"):
    """Draw the free-body diagram of the carton during the vertical lift (E12)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from pathlib import Path

    fn, w = fn_min(MU_DRY), M_MILK*G
    f_fric = MU_DRY*fn                        # friction per pad
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.add_patch(Rectangle((-0.04, -0.10), 0.08, 0.20, fc="#e6e6f2", ec="k", lw=1.5))
    ax.text(0, -0.055, f"carton\nm = {M_MILK} kg", ha="center", va="center", fontsize=9)
    for side in (-1, 1):                      # left / right finger pad
        x_edge = side*0.04
        ax.add_patch(Rectangle((x_edge + (0.0 if side > 0 else -0.03), -0.07), 0.03, 0.14, fc="#f28c1a", ec="k"))
        ax.annotate("", xy=(x_edge, 0.0), xytext=(x_edge + side*0.075, 0.0),
                    arrowprops=dict(arrowstyle="-|>", color="tab:blue", lw=2.5))
        ax.text(x_edge + side*0.085, 0.0, f"$F_n$ = {fn:.1f} N", ha="center", va="bottom", color="tab:blue", fontsize=10)
        ax.annotate("", xy=(x_edge, 0.07), xytext=(x_edge, -0.01),
                    arrowprops=dict(arrowstyle="-|>", color="tab:green", lw=2.5))
        ax.text(x_edge + side*0.035, 0.105, f"$\\mu F_n$ = {f_fric:.1f} N", ha="center", color="tab:green", fontsize=10)
    ax.annotate("", xy=(0, -0.10 - 0.001), xytext=(0, -0.20),
                arrowprops=dict(arrowstyle="<|-", color="tab:red", lw=2.5))
    ax.text(0.01, -0.215, f"weight $mg$ = {w:.2f} N", color="tab:red", fontsize=10)
    ax.annotate("", xy=(0, 0.20), xytext=(0, 0.11),
                arrowprops=dict(arrowstyle="-|>", color="k", lw=2, ls="--"))
    ax.text(0.01, 0.20, f"$a_y$ = {A_Y} m/s$^2$ (up)", fontsize=10)
    ax.set_xlim(-0.2, 0.2); ax.set_ylim(-0.26, 0.26); ax.set_aspect("equal"); ax.axis("off")
    ax.set_title("E12: free-body diagram of the carton during the lift\n"
                 f"$2\\mu F_n - mg = m a_y$  ->  $F_{{n,min}}$ = m(g+a)/(2$\\mu$) = {fn:.2f} N", fontsize=11)
    out = Path(__file__).resolve().parent / path
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"saved {out.name}")


def e13():
    print("\n=== E13: Admissible force corridor ===")
    f_lo, f_hi = fn_min(MU_DRY), K_OBJ*DD_MAX
    d_lo, d_hi = f_lo/K_OBJ, f_hi/K_OBJ
    print(f"Fn_max = k*dd_max = {f_hi:.2f} N;  corridor = [{f_lo:.2f}, {f_hi:.2f}] N")
    print(f"indentation per side: [{d_lo*1000:.2f}, {d_hi*1000:.2f}] mm")
    print(f"closure width w_grip = w_m - 2*dd: [{(W_MILK-2*d_hi)*1000:.1f}, {(W_MILK-2*d_lo)*1000:.1f}] mm "
          f"(min force -> {(W_MILK-2*d_lo)*1000:.1f} mm, max force -> {(W_MILK-2*d_hi)*1000:.1f} mm)")
    print(f"safety margin Fn_max/Fn_min = {f_hi/f_lo:.2f}")


def e14():
    print("\n=== E14: Wet carton ===")
    f_wet, f_hi = fn_min(MU_WET), K_OBJ*DD_MAX
    dd = f_wet/K_OBJ
    print(f"Fn_min,wet = {f_wet:.2f} N  (dry: {fn_min(MU_DRY):.2f} N, x{f_wet/fn_min(MU_DRY):.2f})")
    print(f"required indentation = {dd*1000:.1f} mm vs limit {DD_MAX*1000:.0f} mm; Fn_max = {f_hi:.0f} N")
    ok = f_wet <= f_hi
    print(f"-> {'SAFE' if ok else 'NOT SAFE: friction demand exceeds the denting limit'}")
    f_static = M_MILK*G/(2*MU_WET)
    a_max = 2*MU_WET*f_hi/M_MILK - G
    print(f"Even static holding needs {f_static:.2f} N (> {f_hi:.0f} N); max a_y at Fn_max = {a_max:.2f} m/s^2 (<0)")


def e15():
    print("\n=== E15: Wrench transmission at the E2 grasp configuration ===")
    xb = 0.55                                  # same configuration as Part 2 / E6
    q, _ = ik_horizontal(xb, MILK_CENTER, elbow="up")
    J = jacobian(q)
    f_ext = np.array([0.0, -M_MILK*G, 0.0])
    d_tau = -J.T @ f_ext
    print(f"q = {deg(q)} deg;  f_ext = {f_ext}")
    print("J^T =\n", J.T)
    print(f"delta_tau = -J^T f_ext = {d_tau} N*m  (= m*g * horizontal lever arm per joint)")
    # lever-arm cross-check: TCP x minus joint x
    xs = 0.0
    xe = L1*np.cos(q[0]); xw = xe + L2*np.cos(q[0]+q[1]); xt = xw + LG
    arms = np.array([xt-xs, xt-xe, xt-xw])
    assert np.allclose(d_tau, M_MILK*G*arms)
    print(f"lever arms (TCP - joint, x) = {arms} m")
    g_q = gravity_torques(q)
    print(f"arm gravity g(q) (point masses) = {g_q} N*m")
    print(f"tau_hold = g(q) + delta_tau = {g_q + d_tau} N*m")
    print(f"payload share of shoulder torque: {d_tau[0]/(g_q+d_tau)[0]*100:.1f} %")


if __name__ == "__main__":
    e12(); e12_free_body_diagram(); e13(); e14(); e15()