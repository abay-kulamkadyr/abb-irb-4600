# ABB IRB 4600-40-255 — Closed-Form FK and Analytic IK

Kinematics project for the ABB IRB 4600-40-255 six-axis industrial robot:

- **Forward kinematics (FK)** in two forms: the product of exponentials / screw displacements
  `T(θ) = A1 A2 A3 A4 A5 A6 M0`, and a hand-derived closed form.
- **Inverse kinematics (IK)** solved analytically using the spherical wrist (Pieper decoupling).
  It returns *all* solutions (up to 8) with no initial guess needed.
- **CoppeliaSim demo** that drives the simulated robot to every IK solution and writes text on a
  plane with the tool tip.

The full derivation and results are in [`report.pdf`](report.pdf).

## Requirements

- Python 3.9+ (tested with 3.14)
- `numpy`
- For the simulator demo only: [CoppeliaSim](https://www.coppeliarobotics.com/) and
  `coppeliasim-zmqremoteapi-client`
- For the tests only: `pytest`

```bash
pip install -r requirements.txt
```

## Usage

### Kinematics self-check

```bash
cd code
python irb4600_kinematics.py
```

This prints the test poses from the report (Tables 2–3) and runs two numerical checks:

| Check | Result |
|---|---|
| Closed-form FK vs. product `A1…A6 M0`, 5,000 random poses | max difference ≈ 2e-15 |
| IK round trip, 10,000 random poses | original configuration recovered every time; max error ≈ 3e-15 m / 2e-13 rad |
| Number of IK solutions per pose | 8 for most poses, 4 when the back-facing branch is out of reach |

### Tests

```bash
cd code
pytest
```

The tests cover the report's Table 2 poses, closed-form vs. product FK, the IK round trip on
random poses, unreachable targets, the wrist singularity, the wrist centre on the base axis, and
the helper functions.

### Using the library

```python
import numpy as np
from irb4600_kinematics import fk, fk_closed, ik, pose_error

q = np.radians([30, -20, 40, 10, -30, 60])
T = fk(q)                      # 4x4 tool pose in the base frame

sols = ik(T, q_ref=q)          # (n, 6) array of joint vectors [rad], closest to q_ref first
for s in sols:
    print(np.degrees(s), pose_error(fk(s), T))
```

| Function | Description |
|---|---|
| `fk(q)` | Tool pose as the product of screw displacements `A1…A6 M0` |
| `fk_closed(q)` | Closed-form FK (report, eqs. 4–7) |
| `ik(Td, q_ref=None)` | All analytic IK solutions for pose `Td`, wrapped to [-π, π), optionally sorted by distance to `q_ref` |
| `pose_error(T1, T2)` | `(position error [m], orientation error [rad])` |

Angles are in radians and lengths in metres. At a wrist singularity (θ5 = 0 or π) only θ4 + θ6 is
defined; `ik` then takes θ4 from `q_ref` (or 0). If the wrist centre lies on the base axis, θ1 is
taken from `q_ref` (or 0).

### CoppeliaSim demo

1. Start CoppeliaSim and load the robot. The ABB IRB 4600 model ships with the standard
   CoppeliaSim installation: in the **Model browser**, open `robots` → `non-mobile` and drag
   the **ABB IRB 4600** model into an empty scene. The scripts expect it at the scene path
   `/IRB4600` (the default alias of the model).
2. Start the simulation (the ZeroMQ remote API add-on runs by default) and run:

```bash
cd code
python irb4600_coppeliasim_demo.py --demo poses               # Demo 1: IK for the test poses
python irb4600_coppeliasim_demo.py --demo text                # Demo 2: writes "ROBT 501"
python irb4600_coppeliasim_demo.py --demo text --text "HELLO"
python irb4600_coppeliasim_demo.py                            # both demos
```

- **Demo 1** computes target poses with the FK, solves the IK, moves the robot to every solution
  within the scene's joint limits, and checks the simulated tool pose against the target
  (pass threshold 1 mm / 1 mrad).
- **Demo 2** writes text on the vertical plane x = 1.5 m with a fixed tool orientation, lifting
  the pen between strokes and drawing the strokes in the scene. Supported characters:
  `R O B T H E L I 0 1 2 3 5`, space and `-`. Other characters are skipped with a warning.

## Robot geometry

Parameters used in the code (metres, see report Table 1):

| Symbol | Meaning | Value |
|---|---|---|
| a1 | x of joint 2, 3 axes | 0.175 |
| a3 | z of joint 2 axis | 0.3355 |
| a5 | z of joint 3 axis | 1.4305 |
| a7 | z of joint 4, 5, 6 axes | 1.6055 |
| a8 | x of joint 5 axis (wrist centre) | 1.445 |
| d | wrist centre → tool point | 0.13494 |

## Contributors
- [@wizkio](https://github.com/wizkio)
- [@abay-kulamkadyr](https://github.com/abay-kulamkadyr)
