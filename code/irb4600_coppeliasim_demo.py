"""
irb4600_coppeliasim_demo.py
Inverse-kinematics demonstration for the ABB IRB 4600-40-255 in CoppeliaSim
(ZeroMQ remote API), using the analytic IK of irb4600_kinematics.py.

Demo 1 - Test poses: for each test configuration, compute the target pose with
         the FK, solve the IK (all branches), drive the robot to every solution
         inside the joint limits and compare the simulated tool pose with the
         target.
Demo 2 - Writing: the tool tip writes a text (default "ROBT 501") on a
         vertical plane in front of the robot with a fixed tool orientation,
         lifting the pen between strokes; the strokes are drawn in the scene.

Usage: open the IRB4600 scene in CoppeliaSim, then run
    python irb4600_coppeliasim_demo.py --demo poses     # Demo 1
    python irb4600_coppeliasim_demo.py --demo text      # Demo 2 (writes "ROBT 501")
    python irb4600_coppeliasim_demo.py --demo text --text "HELLO"
    python irb4600_coppeliasim_demo.py                  # both (default)
Requires: pip install coppeliasim-zmqremoteapi-client numpy
"""
import time
import numpy as np
from irb4600_kinematics import fk, ik, pose_error

BASE = '/IRB4600'          # scene paths as in Part 1
TOL_POS = 1e-3             # [m]   pass threshold for the simulator check
TOL_ORI = 1e-3             # [rad]
STEP_DELAY = 0.02          # [s]   pause between animation frames


def jpath(n):
    return BASE + '/joint' + '/link/joint' * (n - 1)


class Robot:
    """Thin wrapper around the CoppeliaSim objects of the arm."""

    def __init__(self, sim):
        self.sim = sim
        self.joints = [sim.getObject(jpath(n)) for n in range(1, 7)]
        self.conn = sim.getObject(BASE + '/joint' + '/link/joint' * 5 + '/link/connection')
        # joint limits read from the scene (cyclic joints -> +-inf)
        self.lo, self.hi = np.full(6, -np.inf), np.full(6, np.inf)
        for i, h in enumerate(self.joints):
            cyclic, interval = sim.getJointInterval(h)
            if not cyclic:
                self.lo[i], self.hi[i] = interval[0], interval[0] + interval[1]
        # fixed base frame {0}: Joint-1 frame captured at home (as in Part 1)
        self.set_q(np.zeros(6))
        self.base_home = self.m4_world(self.joints[0])
        self.base_home_inv = np.linalg.inv(self.base_home)

    # ---------- low-level access ----------
    def m4_world(self, h):
        return np.vstack([np.array(self.sim.getObjectMatrix(h, -1)).reshape(3, 4), [0, 0, 0, 1]])

    def get_q(self):
        return np.array([self.sim.getJointPosition(h) for h in self.joints])

    def set_q(self, q):
        for h, qi in zip(self.joints, q):
            self.sim.setJointPosition(h, float(qi))

    def pose(self):
        """End-effector pose in the base frame {0}."""
        return self.base_home_inv @ self.m4_world(self.conn)

    # ---------- motion helpers ----------
    def move_to(self, q_goal, duration=1.5):
        """Joint-space linear interpolation so the motion is visible."""
        q_start = self.get_q()
        n = max(2, int(duration / STEP_DELAY))
        for k in range(1, n + 1):
            self.set_q(q_start + (q_goal - q_start) * k / n)
            time.sleep(STEP_DELAY)

    def nearest_in_limits(self, q, q_ref):
        """Shift each angle by multiples of 2*pi to be closest to q_ref and
        inside the joint limits. Returns None if no shift fits the limits."""
        out = np.empty(6)
        for i in range(6):
            cands = q[i] + 2 * np.pi * np.arange(-2, 3)
            cands = cands[(cands >= self.lo[i] - 1e-9) & (cands <= self.hi[i] + 1e-9)]
            if cands.size == 0:
                return None
            out[i] = cands[np.argmin(np.abs(cands - q_ref[i]))]
        return out

    def valid_solutions(self, T_target, q_ref, continuous=False):
        """IK solutions inside the joint limits, sorted by distance to q_ref.
        continuous=True unwinds angles towards q_ref (for paths); otherwise the
        principal values in [-pi, pi] are kept whenever the limits allow it."""
        sols = []
        for s in ik(T_target, q_ref=q_ref):
            s_lim = self.nearest_in_limits(s, q_ref if continuous else s)
            if s_lim is not None:
                sols.append(s_lim)
        return sols

    def mark_target(self, T_target, size=0.05):
        """Draw a small dummy at the target pose (world frame)."""
        d = self.sim.createDummy(size)
        Tw = self.base_home @ T_target
        self.sim.setObjectMatrix(d, -1, Tw[:3, :].reshape(-1).tolist())
        return d


def demo_test_poses(rob):
    print('=== Demo 1: IK for the test poses ===')
    tests = [[0, -45, 0, 0, 0, 0], [30, -20, 40, 10, -30, 60], [-60, 10, -30, 45, 60, -90]]
    all_pass = True
    for q_deg in tests:
        q_true = np.radians(q_deg)
        T_target = fk(q_true)
        marker = rob.mark_target(T_target)
        sols = rob.valid_solutions(T_target, q_ref=rob.get_q())
        print(f'\nTarget from q = {q_deg} deg: {len(sols)} solution(s) inside the joint limits')
        for k, s in enumerate(sols, 1):
            rob.move_to(s)
            time.sleep(0.5)
            ep, eo = pose_error(rob.pose(), T_target)
            ok = ep < TOL_POS and eo < TOL_ORI
            all_pass &= ok
            print(f'  sol {k}: q = {np.round(np.degrees(s), 2)} deg | '
                  f'pos err {ep:.2e} m, ori err {eo:.2e} rad -> {"PASS" if ok else "FAIL"}')
        rob.sim.removeObjects([marker])
    print('\nDemo 1 overall:', 'PASS' if all_pass else 'FAIL')
    return all_pass


# ---------------------------------------------------------------------------
# Demo 2: writing text with the tool tip
# ---------------------------------------------------------------------------
def _arc(cx, cy, rx, ry, n=28):
    a = np.linspace(0, 2 * np.pi, n + 1)
    return list(zip(cx + rx * np.cos(a), cy + ry * np.sin(a)))

# Single-stroke glyphs in a box 0.6 wide x 1.0 high (origin bottom-left).
GLYPHS = {
    'R': [[(0, 0), (0, 1), (0.45, 1), (0.6, 0.85), (0.6, 0.65), (0.45, 0.5), (0, 0.5)],
          [(0.25, 0.5), (0.6, 0)]],
    'O': [_arc(0.3, 0.5, 0.3, 0.5)],
    'B': [[(0, 0), (0, 1), (0.4, 1), (0.55, 0.88), (0.55, 0.62), (0.4, 0.5), (0, 0.5)],
          [(0.4, 0.5), (0.6, 0.37), (0.6, 0.13), (0.45, 0), (0, 0)]],
    'T': [[(0, 1), (0.6, 1)], [(0.3, 1), (0.3, 0)]],
    '5': [[(0.6, 1), (0, 1), (0, 0.55), (0.4, 0.55), (0.6, 0.4), (0.6, 0.15), (0.45, 0), (0, 0)]],
    '0': [_arc(0.3, 0.5, 0.27, 0.5), [(0.1, 0.15), (0.5, 0.85)]],
    '3': [[(0, 1), (0.6, 1), (0.25, 0.55), (0.45, 0.55), (0.6, 0.4), (0.6, 0.15), (0.45, 0), (0, 0)]],
    'H': [[(0, 0), (0, 1)], [(0.6, 0), (0.6, 1)], [(0, 0.5), (0.6, 0.5)]],
    'E': [[(0.6, 1), (0, 1), (0, 0), (0.6, 0)], [(0, 0.5), (0.45, 0.5)]],
    'L': [[(0, 1), (0, 0), (0.6, 0)]],
    'I': [[(0.3, 0), (0.3, 1)], [(0.1, 1), (0.5, 1)], [(0.1, 0), (0.5, 0)]],
    '1': [[(0.15, 0.8), (0.35, 1), (0.35, 0)], [(0.1, 0), (0.6, 0)]],
    '2': [[(0, 0.8), (0.15, 1), (0.45, 1), (0.6, 0.85), (0.6, 0.6), (0, 0), (0.6, 0)]],
    '-': [[(0.1, 0.5), (0.5, 0.5)]],
}


def text_strokes(text, height=0.22, spacing=0.3):
    """Strokes of `text` as lists of (u, v) points in metres:
    u runs along the line of text, v upwards. Unknown characters are skipped."""
    strokes, u0 = [], 0.0
    for ch in text.upper():
        if ch == ' ':
            u0 += 0.6 * height
            continue
        for st in GLYPHS.get(ch, []):
            strokes.append([(u0 + height * x, height * y) for x, y in st])
        u0 += (0.6 + spacing) * height
    width = u0 - spacing * height
    return strokes, width


def densify(points, step):
    """Insert points so that consecutive points are at most `step` apart."""
    out = [np.asarray(points[0], float)]
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(np.ceil(np.linalg.norm(b - a) / step)))
        out += [a + (b - a) * k / n for k in range(1, n + 1)]
    return out


def text_path(text, plane_x=1.5, centre_z=1.2, height=0.22, step=0.005, lift=0.06):
    """Tool positions (base frame) and pen flags for writing `text` on the plane
    x = plane_x, facing the robot's +x direction, centred at y = 0, z = centre_z.
    Seen from behind the robot (looking along +x), the text reads left to right."""
    strokes, width = text_strokes(text, height)
    to3d = lambda u, v, dx=0.0: np.array([plane_x - dx, width / 2 - u, centre_z - height / 2 + v])
    path, pen, cur = [], [], None
    for st in strokes:
        start = to3d(*st[0])
        travel = [start + [-lift, 0, 0]] if cur is None else [cur + [-lift, 0, 0], start + [-lift, 0, 0]]
        for p in densify(travel + [start], step * 4):          # pen up: lift, move, lower
            path.append(p); pen.append(False)
        for u, v in densify(st, step)[1:]:                     # pen down: draw the stroke
            path.append(to3d(u, v)); pen.append(True)
        cur = path[-1]
    path += [p for p in densify([cur, cur + [-lift, 0, 0]], step * 4)[1:]]
    pen += [False] * (len(path) - len(pen))
    return np.array(path), np.array(pen)


def demo_text(rob, text='ROBT 501'):
    print(f'\n=== Demo 2: writing "{text}" ===')
    T_target = fk(np.zeros(6))                   # fixed home orientation: approach w along +x0
    path, pen = text_path(text)
    # go to a comfortable start configuration above the first point
    T_target[:3, 3] = path[0]
    start = rob.valid_solutions(T_target, q_ref=np.zeros(6))
    if not start:
        print(f'  start point {np.round(path[0], 3)} m is unreachable within the joint limits; skipping')
        return None
    q_prev = start[0]
    rob.move_to(q_prev)
    ink = rob.sim.addDrawingObject(rob.sim.drawing_lines, 4, 0, -1, 20000, [0.1, 0.3, 0.9])
    max_ep, skipped, prev_w = 0.0, 0, None
    for p, down in zip(path, pen):
        T_target[:3, 3] = p
        sols = rob.valid_solutions(T_target, q_ref=q_prev, continuous=True)
        if not sols:
            skipped += 1
            prev_w = None
            continue
        q_prev = sols[0]
        rob.set_q(q_prev)
        time.sleep(STEP_DELAY)
        max_ep = max(max_ep, pose_error(rob.pose(), T_target)[0])
        w = list((rob.base_home @ np.append(p, 1))[:3])
        if down and prev_w is not None:
            rob.sim.addDrawingObjectItem(ink, prev_w + w)
        prev_w = w if down else None
    print(f'  {len(path)} waypoints, {int(pen.sum())} drawn, {skipped} unreachable; '
          f'max position error {max_ep:.2e} m')
    time.sleep(3.0)
    return ink


def main(sim, demo='all', text='ROBT 501'):
    rob = Robot(sim)
    print('Joint limits from the scene (deg):')
    for i in range(6):
        print(f'  J{i+1}: [{np.degrees(rob.lo[i]):8.1f}, {np.degrees(rob.hi[i]):8.1f}]')
    if demo in ('poses', 'all'):
        demo_test_poses(rob)
    if demo in ('text', 'all'):
        unknown = sorted({ch for ch in text.upper() if ch != ' ' and ch not in GLYPHS})
        if unknown:
            print(f'Warning: no glyph for {" ".join(unknown)}; these characters are skipped')
        demo_text(rob, text)                     # the drawing stays in the scene
    rob.move_to(np.zeros(6))                     # back home


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='IK demonstration for the IRB 4600 in CoppeliaSim')
    parser.add_argument('--demo', choices=['poses', 'text', 'all'], default='all',
                        help='poses = Demo 1 (IK for the test poses), '
                             'text = Demo 2 (write text), all = both (default)')
    parser.add_argument('--text', default='ROBT 501',
                        help='text for Demo 2 (letters R O B T H E L I, digits 0 1 2 3 5, space, -)')
    args = parser.parse_args()
    from coppeliasim_zmqremoteapi_client import RemoteAPIClient
    client = RemoteAPIClient()
    main(client.require('sim'), demo=args.demo, text=args.text)
