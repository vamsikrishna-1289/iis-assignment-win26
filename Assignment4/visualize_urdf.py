"""URDF-based validation and visualisation for Assignment 4.

1. Loads mobile_manipulator.urdf and checks its forward kinematics against the
   analytic FK in common.py (E5) for the Part 2 configurations and 200 random poses.
2. Renders the scene for E6 (base 0.30 m / 0.55 m) and E8 (singular / comfortable)
   -> urdf_scenes.png
3. Animates the approach (base slides, arm reaches the carton) -> urdf_approach.gif
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Circle
from matplotlib.animation import FuncAnimation, PillowWriter
import yourdfpy

from common import *

HERE = Path(__file__).resolve().parent
robot = yourdfpy.URDF.load(str(HERE / "mobile_manipulator.urdf"),
                           build_scene_graph=True, load_meshes=False,
                           build_collision_scene_graph=False)
COLORS = {"grey": "#8c8c99", "blue": "#3366cc", "orange": "#f28c1a",
          "wood": "#997a4d", "milk": "#e6e6f2"}


def set_cfg(x_base, q):
    """Move the URDF. base_x joint origin is at 0.30, so joint value = x_base - 0.30."""
    robot.update_cfg({"base_x": x_base - X_BASE0, "q1": q[0], "q2": q[1], "q3": q[2]})


def urdf_tcp_pose():
    T = robot.get_transform("tcp", "world")
    return np.array([T[0, 3], T[1, 3], np.arctan2(T[1, 0], T[0, 0])])


# ---------------------------------------------------------------- validation
def validate():
    print("=== URDF vs analytic forward kinematics ===")
    cases = {
        "E6 solution (base 0.55)": (0.55, ik_horizontal(0.55, MILK_CENTER)[0]),
        "E8 comfortable pose": (0.6145, np.array([np.radians(21.1042), np.radians(-45), np.radians(23.8958)])),
        "E8 stretched (singular)": (0.30, np.zeros(3)),
    }
    for name, (xb, q) in cases.items():
        set_cfg(xb, q)
        u, a = urdf_tcp_pose(), fk(xb, q)
        print(f"{name:26s} URDF = ({u[0]:.4f}, {u[1]:.4f}, {deg(u[2]):6.2f} deg)   "
              f"analytic = ({a[0]:.4f}, {a[1]:.4f}, {deg(a[2]):6.2f} deg)")
        assert np.allclose(u, a, atol=1e-6)
    rng = np.random.default_rng(0)
    for _ in range(200):
        xb, q = rng.uniform(0.3, 1.0), rng.uniform(-np.pi, np.pi, 3)
        set_cfg(xb, q)
        u, a = urdf_tcp_pose(), fk(xb, q)
        assert np.allclose(u[:2], a[:2], atol=1e-6)
        assert np.isclose(np.cos(u[2]), np.cos(a[2]), atol=1e-6) and np.isclose(np.sin(u[2]), np.sin(a[2]), atol=1e-6)
    print("200 random configurations: URDF FK == analytic FK  (max err < 1e-6)  OK")


# ------------------------------------------------------------------ drawing
def draw_robot(ax, x_base, q, alpha=1.0):
    set_cfg(x_base, q)
    for link in robot.robot.links:
        for vis in link.visuals:
            g = vis.geometry
            T = robot.get_transform(link.name, "world")
            if vis.origin is not None:
                T = T @ vis.origin
            col = COLORS.get(vis.material.name if vis.material else "", "#888888")
            if g.box is not None:
                sx, sy = g.box.size[0] / 2, g.box.size[1] / 2
                pts = np.array([[-sx, -sy, 0, 1], [sx, -sy, 0, 1], [sx, sy, 0, 1], [-sx, sy, 0, 1]])
                xy = (T @ pts.T).T[:, :2]
                ax.add_patch(Polygon(xy, closed=True, fc=col, ec="k", lw=0.8, alpha=alpha, zorder=3))
            elif g.cylinder is not None:      # wheel: show as circle in the x-y plane
                c = T[:2, 3]
                ax.add_patch(Circle(c, g.cylinder.radius, fc=col, ec="k", lw=0.8, alpha=alpha, zorder=3))
    # joints
    set_cfg(x_base, q)
    for j in ("q1", "q2", "q3"):
        p = robot.get_transform(robot.joint_map[j].child, "world")[:2, 3]
        ax.plot(*p, "ko", ms=4, zorder=5)
    p = urdf_tcp_pose()
    ax.plot(p[0], p[1], "r*", ms=11, zorder=6)
    return p


def setup_axes(ax, title):
    ax.set_xlim(-0.1, 2.0); ax.set_ylim(-0.05, 1.25)
    ax.set_aspect("equal"); ax.grid(alpha=0.3)
    ax.axhline(0, color="k", lw=1.5)
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_title(title, fontsize=10)


def scene_plot():
    xb1, q1_ = 0.55, ik_horizontal(0.55, MILK_CENTER)[0]
    q_c = np.array([np.radians(21.1042), np.radians(-45), np.radians(23.8958)])
    fig, axs = plt.subplots(2, 2, figsize=(13, 8))

    # (a) E6: base 0.30 -> target unreachable
    ax = axs[0, 0]; setup_axes(ax, "E6a: base at 0.30 m - carton wrist target out of reach")
    q_aim = np.array([np.arctan2(MILK_CENTER[1] - 0.45, MILK_CENTER[0] - 0.45), 0, 0])
    draw_robot(ax, X_BASE0, q_aim, alpha=0.9)
    ax.add_patch(Circle(shoulder_pos(X_BASE0), L1 + L2, fill=False, ls="--", ec="r"))
    ax.annotate("max wrist reach 0.85 m\nrequired 0.982 m", (0.5, 1.02), color="r", fontsize=9)
    ax.plot(*MILK_CENTER, "gx", ms=10, mew=2, zorder=7)

    # (b) E6: solution
    ax = axs[0, 1]; setup_axes(ax, "E6b: base at 0.55 m - elbow-up IK, phi_g = 0")
    draw_robot(ax, xb1, q1_)
    ax.add_patch(Circle(shoulder_pos(xb1), L1 + L2, fill=False, ls="--", ec="g"))
    ax.text(0.05, 1.12, f"q = ({deg(q1_[0]):.1f}, {deg(q1_[1]):.1f}, {deg(q1_[2]):.1f}) deg", fontsize=9)

    # (c) E8: singular
    ax = axs[1, 0]; setup_axes(ax, "E8a: base 0.30 m - fully stretched (boundary singularity)")
    draw_robot(ax, X_BASE0, np.zeros(3))
    ax.plot(1.67, 0.45, "gx", ms=10, mew=2, zorder=7)
    ax.annotate("", xy=(1.67, 0.45), xytext=(1.42, 0.45), arrowprops=dict(arrowstyle="<->", color="r"))
    ax.text(1.28, 0.36, "0.25 m short", color="r", fontsize=9)
    ax.text(0.05, 1.12, "x-row of J = 0  ->  no +x velocity possible", fontsize=9)

    # (d) E8: comfortable
    ax = axs[1, 1]; setup_axes(ax, "E8b: base moved to 0.6145 m (dx = 0.3145 m, 180.2 deg wheel)")
    draw_robot(ax, 0.6145, q_c)
    ax.plot(1.67, 0.45, "gx", ms=10, mew=2, zorder=7)
    ax.text(0.05, 1.12, "q2 = -45 deg, phi_g = 0", fontsize=9)

    fig.suptitle("Tutorial 4 mobile manipulator - rendered from mobile_manipulator.urdf", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "urdf_scenes.png", dpi=140)
    print("saved urdf_scenes.png")


def animate():
    xb_end, q_end = 0.55, ik_horizontal(0.55, MILK_CENTER)[0]
    q_start = np.array([np.radians(80), np.radians(-100), np.radians(20)])   # folded carry pose
    n_move, n_hold = 45, 10
    s = np.concatenate([np.linspace(0, 1, n_move), np.ones(n_hold)])
    s = 0.5 - 0.5 * np.cos(np.pi * s)                                       # ease in/out
    trace = []
    fig, ax = plt.subplots(figsize=(8, 5.5))

    def frame(i):
        ax.clear(); setup_axes(ax, "Approach: base drives to 0.55 m while the arm moves to the IK pose")
        xb = X_BASE0 + s[i] * (xb_end - X_BASE0)
        q = q_start + s[i] * (q_end - q_start)
        p = draw_robot(ax, xb, q)
        trace.append(p[:2])
        t = np.array(trace)
        ax.plot(t[:, 0], t[:, 1], "r-", lw=1, zorder=2)
        ax.text(0.05, 1.12, f"x_base = {xb:.3f} m   wheel angle = {(xb - X_BASE0) / R_W:.2f} rad", fontsize=9)

    anim = FuncAnimation(fig, frame, frames=len(s), interval=80)
    anim.save(HERE / "urdf_approach.gif", writer=PillowWriter(fps=12))
    print("saved urdf_approach.gif")


if __name__ == "__main__":
    validate()
    scene_plot()
    animate()