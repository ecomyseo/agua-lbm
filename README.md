# agua-lbm

3D water flow around obstacles, on the GPU you already have. One Python file, no compiler to install, no CUDA.

It runs on anything with OpenCL: NVIDIA, AMD, Intel, **including integrated graphics**. It was written and used on the integrated GPU of an AMD Ryzen 5 5600GT.

![Wake behind a round column](docs/cylinder.gif)

*Leer en castellano: [README.es.md](README.es.md)*

## Install

```bash
pip install -r requirements.txt
python examples/cylinder.py      # simulates and writes cylinder.gif
python tests/check.py            # physical sanity checks
```

## Use

You describe the obstacles as a boolean voxel array `[z, y, x]` and get the flow and the force back.

```python
import numpy as np
import agualbm

solid = np.zeros((20, 96, 256), bool)   # 2.5 m deep, 12 m wide, 32 m long
solid[:, 40:56, 64:80] = True           # a 2 m square column

r = agualbm.simulate(solid, dx=0.125, speed=2.0, seconds=80)

r.mean     # (3, nz, ny, nx)  time-averaged velocity, m/s
r.frames   # (n, 3, ny, nx)   snapshots of a horizontal slice, for animations
r.force    # (samples, 2)     drag and lateral force on the obstacles, N
```

## What is inside

| Part | Method |
|---|---|
| Solver | Lattice-Boltzmann, D3Q19 lattice, BGK collision, pull scheme |
| Turbulence | Smagorinsky subgrid model, eddy viscosity from the non-equilibrium stress |
| Obstacles and bed | Halfway bounce-back (no-slip) |
| Free surface | Approximated as a free-slip rigid lid |
| Inlet / outlet | Fixed speed with small noise / fixed density with a sponge layer |
| Sides | Periodic |
| Forces | Momentum exchange |

## Limitations

Read this before trusting a number.

- The surface is a **rigid lid**: no waves, no water piling up, no hydraulic jumps. Only reasonable at low Froude numbers.
- The effective Reynolds number is set by the grid and the subgrid model, far below that of a real river. There is **no wall function**.
- Obstacles are voxels: curved and slanted faces are staircases.
- Good for **comparing shapes against each other** and for seeing wakes and recirculation. It is **not** a validated design tool and it does not replace a laboratory test or an engineer.
- `tests/check.py` checks plausibility (drag range, mass conservation, symmetry), not accuracy against a benchmark.

## Based on

No code was copied from another solver. The implementation follows these published methods:

- P. L. Bhatnagar, E. P. Gross, M. Krook (1954). *A model for collision processes in gases.* Phys. Rev. 94, 511. [doi:10.1103/PhysRev.94.511](https://doi.org/10.1103/PhysRev.94.511)
- Y. H. Qian, D. d'Humières, P. Lallemand (1992). *Lattice BGK models for Navier-Stokes equation.* Europhys. Lett. 17, 479. [doi:10.1209/0295-5075/17/6/001](https://doi.org/10.1209/0295-5075/17/6/001)
- J. Smagorinsky (1963). *General circulation experiments with the primitive equations.* Mon. Weather Rev. 91, 99. [doi:10.1175/1520-0493(1963)091<0099:GCEWTP>2.3.CO;2](https://doi.org/10.1175/1520-0493(1963)091%3C0099:GCEWTP%3E2.3.CO;2)
- S. Hou, J. Sterling, S. Chen, G. D. Doolen (1996). *A lattice Boltzmann subgrid model for high Reynolds number flows.* Fields Inst. Commun. 6, 151. [arXiv:comp-gas/9401004](https://arxiv.org/abs/comp-gas/9401004)
- A. J. C. Ladd (1994). *Numerical simulations of particulate suspensions via a discretized Boltzmann equation. Part 1.* J. Fluid Mech. 271, 285. [doi:10.1017/S0022112094001771](https://doi.org/10.1017/S0022112094001771)
- T. Krüger et al. (2017). *The Lattice Boltzmann Method: Principles and Practice.* Springer. [doi:10.1007/978-3-319-44649-3](https://doi.org/10.1007/978-3-319-44649-3)

It runs on [PyOpenCL](https://github.com/inducer/pyopencl) by Andreas Klöckner and contributors, [NumPy](https://numpy.org), and for the example [Matplotlib](https://matplotlib.org) and [Pillow](https://python-pillow.org).

If you need a fast, mature, full-featured GPU LBM, look at [FluidX3D](https://github.com/ProjectPhysX/FluidX3D) by Moritz Lehmann. agua-lbm is not derived from it; it aims to be small enough to read in one sitting.

The code was written with the help of an AI assistant (Claude, by Anthropic).

## License

[MIT](LICENSE). Free for any use.
