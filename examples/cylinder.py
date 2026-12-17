"""Water at 2 m/s past a round column, 2 m wide, in a river 2.5 m deep. Writes a GIF of the wake.

    python examples/cylinder.py [out.gif]
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import agualbm

dx = 0.125
nx, ny, nz = 256, 96, 20
x = (np.arange(nx) + 0.5) * dx - 8.0
y = (np.arange(ny) + 0.5) * dx - ny * dx / 2
solid = np.broadcast_to((x[None, :] ** 2 + y[:, None] ** 2 < 1.0)[None], (nz, ny, nx)).copy()

r = agualbm.simulate(solid, dx=dx, speed=2.0, seconds=80, n_frames=110, frame_every=0.2)
drag = r.force[:, 0].mean()
cd = drag / (0.5 * 1000 * 2.0 ** 2 * 2.0 * nz * dx)
print(f'{r.device}: {r.wall_time:.0f} s of computing; drag {drag / 1000:.2f} kN, Cd {cd:.2f}')

fig, ax = plt.subplots(figsize=(7.2, 3.1), dpi=100, facecolor='#0f2a2e')
fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.02)
ax.set_title('Water speed, seen from above (agua-lbm)', color='#f2efe6', fontsize=10)
ax.set_xticks([])
ax.set_yticks([])
cmap = plt.get_cmap('turbo').copy()
cmap.set_bad('#d9cdb4')


def speed(t):
    v = np.sqrt((r.frames[t].astype(np.float32) ** 2).sum(axis=0))
    v[r.solid[0]] = np.nan
    return v


im = ax.imshow(speed(0), origin='lower', cmap=cmap, vmin=0, vmax=3.5, interpolation='bilinear')
images = []
for t in range(len(r.frames)):
    im.set_data(speed(t))
    fig.canvas.draw()
    images.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy()).convert('RGB').quantize(128))
out = Path(sys.argv[1] if len(sys.argv) > 1 else 'cylinder.gif')
images[0].save(out, save_all=True, append_images=images[1:], duration=90, loop=0, optimize=True)
print(f'wrote {out}')
