"""Part 3 (E9-E11): simplified planar dynamics, M(q)qdd + g(q) = tau."""
import numpy as np
from common import *


def e9_base():
    print("=== E9: Mobile base ===")
    m_total = M_BASE + M1 + M2 + MG
    a = 0.8
    F = m_total * a                    # m_total * xdd_base = F_wheel
    tau_w = F * R_W
    print(f"m_total = {m_total:.1f} kg;  F_wheel = m_total * a = {F:.2f} N;  "
          f"tau_w = F * r_w = {tau_w:.3f} N*m")


def e10_gravity():
    print("\n=== E10: Static gravity-holding torques at q = [0,0,0] ===")
    tau = np.array([
        G * (M1*L1 + M2*(L1+L2) + MG*(L1+L2+LG)),
        G * (M2*L2 + MG*(L2+LG)),
        G * (MG*LG),
    ])
    print(f"tau_g1 = {tau[0]:.3f} N*m, tau_g2 = {tau[1]:.3f} N*m, tau_g3 = {tau[2]:.3f} N*m")
    assert np.allclose(tau, gravity_torques(np.zeros(3)))   # cross-check with generic routine
    return tau


def e11_dynamic(tau_g):
    print("\n=== E11: Elbow torque under q2dd = 1.5 rad/s^2 ===")
    I22 = M2*L2**2 + MG*(L2+LG)**2
    qdd2 = 1.5
    tau2 = I22*qdd2 + tau_g[1]
    print(f"I22 = {I22:.4f} kg*m^2;  I22*qdd2 = {I22*qdd2:.4f} N*m;  "
          f"tau_2 = {tau2:.3f} N*m (gravity share {tau_g[1]/tau2*100:.1f} %)")


if __name__ == "__main__":
    e9_base()
    tau_g = e10_gravity()
    e11_dynamic(tau_g)