"""
irb4600_kinematics.py
Forward and inverse kinematics of the ABB IRB 4600-40-255 (ROBT 501, Part 2).

Joint i is the screw displacement  A_i = [R_i, (I - R_i) s_oi; 0 0 0 1]
and the tool pose is               T(theta) = A1 A2 A3 A4 A5 A6 M0.

Contents
    fk(q)          FK as the product of the screw displacements (Part 1)
    fk_closed(q)   closed-form FK derived by hand (report, Section 3)
    ik(Td, q_ref)  analytic IK, all solutions (report, Section 4)
    pose_error     position / orientation error between two poses
Running this file prints the test-pose results and the two numerical checks
used in the report (closed form vs product, IK round trip).

Requires: numpy
"""
import numpy as np

# ---------------------------------------------------------------------------
# Geometry (metres), labelled as in Table 1 of the report.
# Only the coordinates perpendicular to each joint axis are needed.
# ---------------------------------------------------------------------------
a1 = 0.175        # x of joint 2 and joint 3 axes
a3 = 0.3355       # z of joint 2 axis
a5 = 1.4305       # z of joint 3 axis
a7 = 1.6055       # z of joint 4, 5, 6 axes
a8 = 1.445        # x of joint 5 axis (= x of the wrist centre)
d = 0.13494       # wrist centre -> tool point, along axis 6

Q0 = np.array([a8 + d, 0.0, a7])                              # tool point at home
R0 = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]], float)     # tool frame at home
P0 = np.array([a8, 0.0, a7])                                  # wrist centre at home

J = a8 - a1                 # 1.27   forearm, x part
K = a7 - a5                 # 0.175  forearm, z part
L2 = a5 - a3                # 1.095  upper arm
L3 = np.hypot(J, K)         # 1.2820 forearm length

# point on each joint axis, s_oi (perpendicular part only)
S0 = [np.array([0, 0, 0.]), np.array([a1, 0, a3]), np.array([a1, 0, a5]),
      np.array([0, 0, a7]), np.array([a8, 0, a7]), np.array([0, 0, a7])]


def Rx(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


ROT = [Rz, Ry, Ry, Rx, Ry, Rx]      # joint axes z, y, y, x, y, x


def wrap(a):
    """Wrap angles to [-pi, pi)."""
    return (a + np.pi) % (2 * np.pi) - np.pi


def M0():
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R0, Q0
    return T


# ---------------------------------------------------------------------------
# Forward kinematics
# ---------------------------------------------------------------------------
def A(i, t):
    """Screw displacement A_{i+1}(t), i = 0..5  (report, eq. (3))."""
    R = ROT[i](t)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, (np.eye(3) - R) @ S0[i]
    return T


def fk(q):
    """Tool pose T = A1 A2 A3 A4 A5 A6 M0 (4x4) for joint angles q [rad]."""
    T = np.eye(4)
    for i in range(6):
        T = T @ A(i, q[i])
    return T @ M0()


def fk_closed(q):
    """Closed-form FK, written out as in the report (eqs. (4)-(7))."""
    t1, t2, t3, t4, t5, t6 = q
    c1, s1, c2, s2 = np.cos(t1), np.sin(t1), np.cos(t2), np.sin(t2)
    c23, s23 = np.cos(t2 + t3), np.sin(t2 + t3)
    c4, s4, c5, s5, c6, s6 = (np.cos(t4), np.sin(t4), np.cos(t5),
                              np.sin(t5), np.cos(t6), np.sin(t6))
    # orientation R06, eq. (4)
    al = [c1*s23*s4 - s1*c4, s1*s23*s4 + c1*c4, c23*s4]
    be = [c1*s23*c4 + s1*s4, s1*s23*c4 - c1*s4, c23*c4]
    r1 = [c1*c23, s1*c23, -s23]
    ga = [r1[k]*s5 + be[k]*c5 for k in range(3)]
    R06 = np.array([[r1[k]*c5 - be[k]*s5, al[k]*c6 + ga[k]*s6, -al[k]*s6 + ga[k]*c6]
                    for k in range(3)])
    # position p of A1..A6, eq. (6)
    E = a8*(1 - c5) - a7*s5
    F = a7*(1 - c5) + a8*s5
    t = a1*(1 - c23) - a5*s23 + (a5 - a3)*s2
    h = a1*s23 - a5*c23 + (a5 - a3)*c2 + a3
    p = np.array([
        a7*s6*al[0] + a7*(1 - c6)*ga[0] + c1*c23*E + be[0]*F - a7*s1*s4 + a7*c1*s23*(1 - c4) + c1*t,
        a7*s6*al[1] + a7*(1 - c6)*ga[1] + s1*c23*E + be[1]*F + a7*c1*s4 + a7*s1*s23*(1 - c4) + s1*t,
        a7*s6*al[2] + a7*(1 - c6)*ga[2] - s23*E + be[2]*F + a7*c23*(1 - c4) + h])
    # final result, eq. (7): T = [R06 R0, R06 q0 + p; 0 1]
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R06 @ R0, R06 @ Q0 + p
    return T


# ---------------------------------------------------------------------------
# Inverse kinematics (report, Section 4)
# ---------------------------------------------------------------------------
def ik(Td, q_ref=None):
    """All analytic solutions (up to 8) for the tool pose Td (4x4).
    Returns an (n, 6) array in rad, sorted by distance to q_ref if given."""
    Rd, qd = Td[:3, :3], Td[:3, 3]
    wd = Rd[:, 2]                                   # approach vector (tool z-axis)

    # Step 1: wrist centre, eq. (8):  p_w = q_d - d w_d
    pw = qd - d * wd

    # Step 2: theta1, eq. (10):  g = +-sqrt(pwx^2 + pwy^2)
    g_abs = np.hypot(pw[0], pw[1])
    if g_abs > 1e-9:
        th1_list = [np.arctan2(pw[1], pw[0]), np.arctan2(-pw[1], -pw[0])]   # front, back
    else:                                           # wrist centre on the base axis
        th1_list = [0.0 if q_ref is None else q_ref[0]]

    sols = []
    for th1 in th1_list:
        g = np.cos(th1) * pw[0] + np.sin(th1) * pw[1]          # = +g or -g
        xb, zb = g - a1, pw[2] - a3                            # relative to joint 2

        # Step 3: theta3, eq. (12):  K c3 - J s3 = D
        D = (xb**2 + zb**2 - L2**2 - J**2 - K**2) / (2 * L2)
        if abs(D) > L3 + 1e-12:
            continue                                           # out of reach
        root = np.sqrt(max(L3**2 - D**2, 0.0))
        for elbow in (+1, -1):
            th3 = np.arctan2(-J, K) + elbow * np.arctan2(root, D)

            # Step 4: theta2 from the linear system, eqs. (13)-(14)
            Aa = L2 + K * np.cos(th3) - J * np.sin(th3)
            Bb = J * np.cos(th3) + K * np.sin(th3)
            th2 = np.arctan2(Aa * xb - Bb * zb, Aa * zb + Bb * xb)

            # Steps 5-6: R4R5R6 = (R1R2R3)^T Rd R0^T, eqs. (15)-(16)
            r = (Rz(th1) @ Ry(th2 + th3)).T @ Rd @ R0.T
            s5_abs = np.hypot(r[0, 1], r[0, 2])
            for wrist in (+1, -1):
                if s5_abs < 1e-9:                              # wrist singularity
                    if wrist < 0:
                        continue
                    th4 = 0.0 if q_ref is None else q_ref[3]
                    th5 = 0.0 if r[0, 0] > 0 else np.pi
                    th6 = np.arctan2(r[2, 1], r[1, 1]) - th4   # only th4 + th6 defined
                else:
                    th5 = np.arctan2(wrist * s5_abs, r[0, 0])
                    th4 = np.arctan2(wrist * r[1, 0], -wrist * r[2, 0])
                    th6 = np.arctan2(wrist * r[0, 1], wrist * r[0, 2])
                sols.append(wrap(np.array([th1, th2, th3, th4, th5, th6])))

    sols = np.array(sols).reshape(-1, 6)
    if q_ref is not None and len(sols):
        sols = sols[np.argsort([np.linalg.norm(wrap(s - q_ref)) for s in sols])]
    return sols


def pose_error(T1, T2):
    """(position error [m], orientation error [rad]) between two 4x4 poses."""
    dp = np.linalg.norm(T1[:3, 3] - T2[:3, 3])
    Re = T1[:3, :3].T @ T2[:3, :3]
    v = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]])
    return dp, np.arctan2(np.linalg.norm(v) / 2, (np.trace(Re) - 1) / 2)


# ---------------------------------------------------------------------------
# Checks reported in the paper
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    np.set_printoptions(suppress=True)

    # 1) test poses (Table 2) and all IK solutions of the third one (Table 3)
    tests = [[0, 0, 0, 0, 0, 0], [0, -45, 0, 0, 0, 0], [30, -20, 40, 10, -30, 60]]
    for q_deg in tests:
        T = fk_closed(np.radians(q_deg))
        print(f"theta = {q_deg} deg ->  q = {np.round(T[:3, 3], 4)} m")
    q_deg = tests[2]
    T = fk(np.radians(q_deg))
    print(f"\nIK solutions for theta = {q_deg} deg:")
    for s in ik(T, q_ref=np.radians(q_deg)):
        ep, eo = pose_error(fk(s), T)
        print(f"  {np.round(np.degrees(s), 2)}   |q - q_d| = {ep:.1e} m")

    rng = np.random.default_rng(1)

    # 2) closed-form FK against the product A1..A6 M0
    e = max(np.abs(fk_closed(q) - fk(q)).max()
            for q in rng.uniform(-np.pi, np.pi, (5000, 6)))
    print(f"\nClosed form vs product over 5,000 poses: max difference {e:.1e}")

    # 3) IK round trip
    N, found, ep_max, eo_max, counts = 10000, 0, 0.0, 0.0, {}
    for q in rng.uniform(-np.pi, np.pi, (N, 6)):
        T = fk(q)
        sols = ik(T, q_ref=q)
        counts[len(sols)] = counts.get(len(sols), 0) + 1
        found += len(sols) > 0 and np.linalg.norm(wrap(sols[0] - q)) < 1e-6
        for s in sols:
            ep, eo = pose_error(fk(s), T)
            ep_max, eo_max = max(ep_max, ep), max(eo_max, eo)
    print(f"IK round trip over {N:,} poses: original found {found:,} times, "
          f"max error {ep_max:.1e} m / {eo_max:.1e} rad, "
          f"number of solutions {dict(sorted(counts.items()))}")
