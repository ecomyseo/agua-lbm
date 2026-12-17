"""Physical sanity checks. Exit code 0 only if all of them pass.

    python tests/check.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agualbm

dx, speed = 0.125, 2.0
nx, ny, nz = 256, 96, 20
failed = 0


def check(name, ok, detail):
    global failed
    failed += not ok
    print('PASS' if ok else 'FAIL', name, '|', detail, flush=True)


# 1. Square column, 2 m x 2 m, full depth.
solid = np.zeros((nz, ny, nx), bool)
solid[:, ny // 2 - 8:ny // 2 + 8, 64:80] = True
r = agualbm.simulate(solid, dx=dx, speed=speed, seconds=80, n_frames=0)

cd = r.force[:, 0].mean() / (0.5 * 1000 * speed ** 2 * 2.0 * nz * dx)
check('drag coefficient of a square column', 1.2 <= cd <= 2.6, f'Cd {cd:.2f}, expected 1.2 to 2.6')

flux = [r.mean[0, :, :, i][~solid[:, :, i]].sum() for i in (30, 110, 160, 200)]
spread = 100 * (max(flux) - min(flux)) / np.mean(flux)
check('water in equals water out', spread < 5, f'flow rate varies {spread:.2f} %, expected < 5 %')

side = 100 * abs(r.force[:, 1].mean()) / r.force[:, 0].mean()
check('symmetric obstacle, no mean side force', side < 12, f'{side:.1f} % of the drag, expected < 12 %')

# 2. Empty channel: nothing to push on.
e = agualbm.simulate(np.zeros((nz, ny, nx), bool), dx=dx, speed=speed, seconds=12, n_frames=0)
check('no obstacle, no force', np.abs(e.force).max() < 1e-6 if e.force.size else True, f'{e.force.shape[0]} samples')

sys.exit(1 if failed else 0)
