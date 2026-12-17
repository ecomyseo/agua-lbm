"""agua-lbm: 3D water flow around obstacles on any OpenCL GPU (NVIDIA, AMD or Intel, integrated included).

Lattice-Boltzmann D3Q19, BGK collision, Smagorinsky subgrid model, momentum-exchange forces.
You give it a boolean voxel array with the obstacles; it gives you the flow and the force on them.

    import agualbm
    r = agualbm.simulate(solid, dx=0.1, speed=2.0, seconds=60)

See README.md for the method, the references and the limitations.
"""
import time
from dataclasses import dataclass

import numpy as np
import pyopencl as cl

__version__ = '1.0.0'

KERNEL = r'''
__constant int CX[19]={0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0};
__constant int CY[19]={0,0,0,1,-1,0,0,1,-1,-1,1,0,0,0,0,1,-1,1,-1};
__constant int CZ[19]={0,0,0,0,0,1,-1,0,0,0,0,1,-1,-1,1,1,-1,-1,1};
__constant int OP[19]={0,2,1,4,3,6,5,8,7,10,9,12,11,14,13,16,15,18,17};   // opposite direction (bounce-back)
__constant int MZ[19]={0,1,2,3,4,6,5,7,8,9,10,13,14,11,12,17,18,15,16};   // mirrored in z (free-slip lid)
__constant float W[19]={1.f/3,1.f/18,1.f/18,1.f/18,1.f/18,1.f/18,1.f/18,1.f/36,1.f/36,1.f/36,1.f/36,
 1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36,1.f/36};
float feq(int i,float r,float ux,float uy,float uz){
  float cu=3.f*(CX[i]*ux+CY[i]*uy+CZ[i]*uz);
  return W[i]*r*(1.f+cu+0.5f*cu*cu-1.5f*(ux*ux+uy*uy+uz*uz));}

__kernel void lbm_step(__global const float* a, __global float* b, __global const uchar* s, __global float* vel,
                   const float u0, const int seed){
  int x=get_global_id(0), y=get_global_id(1), z=get_global_id(2);
  int c=x+NX*(y+NY*z);
  if(s[c]){ vel[c]=0; vel[N+c]=0; vel[2*N+c]=0; return; }
  float f[19];
  for(int i=0;i<19;i++){
    int xs=x-CX[i], ys=(y-CY[i]+NY)%NY, zs=z-CZ[i];
    if(xs<0||xs>=NX){ f[i]=a[i*N+c]; continue; }
    if(zs<0){ f[i]=a[OP[i]*N+c]; continue; }
    if(zs>=NZ){ int k=MZ[i]; int q=xs+NX*(ys+NY*z);
      f[i]= s[q]? a[OP[i]*N+c] : a[k*N+q]; continue; }
    int q=xs+NX*(ys+NY*zs);
    f[i]= s[q]? a[OP[i]*N+c] : a[i*N+q];
  }
  float r=0,ux=0,uy=0,uz=0;
  for(int i=0;i<19;i++){ r+=f[i]; ux+=CX[i]*f[i]; uy+=CY[i]*f[i]; uz+=CZ[i]*f[i]; }
  ux/=r; uy/=r; uz/=r;
  if(x==0){                                   // inlet: fixed speed plus a little noise to trigger the wake
    uint h=(uint)(c*2654435761u)^(uint)(seed*40503u); h^=h>>13; h*=1274126177u;
    float noise=((h&65535u)/65535.f-0.5f);
    r=1.f; ux=u0; uy=0.06f*u0*noise; uz=0;
    for(int i=0;i<19;i++) b[i*N+c]=feq(i,r,ux,uy,uz);
  } else if(x==NX-1){                         // outlet: fixed density, velocity copied from upstream
    int q=c-1; float rr=0,vx=0,vy=0,vz=0;
    for(int i=0;i<19;i++){ float t=a[i*N+q]; rr+=t; vx+=CX[i]*t; vy+=CY[i]*t; vz+=CZ[i]*t; }
    vx/=rr; vy/=rr; vz/=rr; r=1.f; ux=vx; uy=vy; uz=vz;
    for(int i=0;i<19;i++) b[i*N+c]=feq(i,r,ux,uy,uz);
  } else {                                    // BGK collision with Smagorinsky eddy viscosity
    float e[19], pxx=0,pyy=0,pzz=0,pxy=0,pxz=0,pyz=0;
    for(int i=0;i<19;i++){ e[i]=feq(i,r,ux,uy,uz); float d=f[i]-e[i];
      pxx+=CX[i]*CX[i]*d; pyy+=CY[i]*CY[i]*d; pzz+=CZ[i]*CZ[i]*d;
      pxy+=CX[i]*CY[i]*d; pxz+=CX[i]*CZ[i]*d; pyz+=CY[i]*CZ[i]*d; }
    float Q=sqrt(pxx*pxx+pyy*pyy+pzz*pzz+2.f*(pxy*pxy+pxz*pxz+pyz*pyz));
    float t0=TAU0;
    if(x>NX-SPONGE) t0+=0.25f*(x-(NX-SPONGE))/(float)SPONGE;
    float tau=0.5f*(t0+sqrt(t0*t0+SMAG*Q/r));
    for(int i=0;i<19;i++) b[i*N+c]=f[i]-(f[i]-e[i])/tau;
  }
  vel[c]=ux; vel[N+c]=uy; vel[2*N+c]=uz;
}

__kernel void accumulate(__global const float* vel, __global float* acc){
  int i=get_global_id(0); acc[i]+=vel[i];
}

__kernel void force(__global const float* a, __global const uchar* s, __global float* out){
  int x=get_global_id(0), y=get_global_id(1), z=get_global_id(2);
  int c=x+NX*(y+NY*z);
  float fx=0,fy=0;
  if(!s[c] && x>0 && x<NX-1){
    for(int i=1;i<19;i++){
      int xs=x+CX[i], ys=(y+CY[i]+NY)%NY, zs=z+CZ[i];
      if(zs<0||zs>=NZ) continue;
      if(s[xs+NX*(ys+NY*zs)]){ float t=2.f*a[i*N+c]-2.f*W[i]; fx+=CX[i]*t; fy+=CY[i]*t; }
    }
  }
  out[c]=fx; out[N+c]=fy;
}
'''


@dataclass
class Result:
    mean: np.ndarray      # (3, nz, ny, nx) time-averaged velocity, m/s
    frames: np.ndarray    # (n, 3, ny, nx) velocity snapshots on a horizontal slice, m/s
    force: np.ndarray     # (samples, 2) force on all obstacles, N: [:, 0] drag (x), [:, 1] lateral (y)
    solid: np.ndarray     # (nz, ny, nx) the obstacles you passed in
    dx: float
    seconds: float
    wall_time: float
    device: str


def devices():
    """All OpenCL devices found, GPUs first."""
    found = [d for p in cl.get_platforms() for d in p.get_devices()]
    return sorted(found, key=lambda d: not d.type & cl.device_type.GPU)


def simulate(solid, dx=0.1, speed=2.0, seconds=60.0, average_from=0.45, n_frames=120, frame_every=0.125,
             slice_at=0.75, density=1000.0, u_lattice=0.06, tau0=0.503, smagorinsky=0.60, sponge=40,
             device=None, log=print):
    """Simulate water flowing in +x past the obstacles in `solid`.

    solid         boolean array indexed [z, y, x]; True = obstacle. z=0 is the river bed.
    dx            voxel size, m.
    speed         inflow speed, m/s.
    seconds       simulated time, s.
    average_from  fraction of the run after which the mean flow and the forces are sampled.
    n_frames      number of slice snapshots kept from the end of the run.
    frame_every   simulated seconds between snapshots.
    slice_at      height of the snapshot slice, as a fraction of the depth.
    device        a pyopencl Device; default is the first GPU (or the first device if there is none).

    Boundaries: fixed-speed inlet at x=0, outlet with a sponge layer at x=max, periodic in y,
    no-slip bed at z=0, free-slip rigid lid at z=max.
    """
    s = np.ascontiguousarray(solid).astype(np.uint8)
    if s.ndim != 3:
        raise ValueError('solid must be a 3D array indexed [z, y, x]')
    nz, ny, nx = s.shape
    n = nx * ny * nz
    if 19 * n * 4 > 2 ** 31 - 1:
        raise ValueError(f'grid too large for 32-bit indexing: {n / 1e6:.1f} M cells (limit ~28 M)')
    dev = device or devices()[0]
    ctx = cl.Context([dev])
    q = cl.CommandQueue(ctx)
    head = (f'#define NX {nx}\n#define NY {ny}\n#define NZ {nz}\n#define N {n}\n'
            f'#define TAU0 {float(tau0)!r}f\n#define SMAG {float(smagorinsky)!r}f\n#define SPONGE {int(sponge)}\n')
    prg = cl.Program(ctx, head + KERNEL).build()
    k_step, k_acc, k_force = (cl.Kernel(prg, k) for k in ('lbm_step', 'accumulate', 'force'))

    w = np.array([1/3] + [1/18] * 6 + [1/36] * 12, np.float32)
    cx = np.array([0,1,-1,0,0,0,0,1,-1,1,-1,1,-1,1,-1,0,0,0,0], np.float32)
    eq = w * (1 + 3 * cx * u_lattice + 4.5 * (cx * u_lattice) ** 2 - 1.5 * u_lattice ** 2)
    f0 = np.repeat(eq[:, None], n, 1).astype(np.float32)
    M = cl.mem_flags
    a = cl.Buffer(ctx, M.READ_WRITE | M.COPY_HOST_PTR, hostbuf=f0)
    b = cl.Buffer(ctx, M.READ_WRITE | M.COPY_HOST_PTR, hostbuf=f0)
    del f0
    sb = cl.Buffer(ctx, M.READ_ONLY | M.COPY_HOST_PTR, hostbuf=s)
    vel = cl.Buffer(ctx, M.READ_WRITE, 12 * n)
    acc = cl.Buffer(ctx, M.READ_WRITE | M.COPY_HOST_PTR, hostbuf=np.zeros(3 * n, np.float32))
    fo = cl.Buffer(ctx, M.READ_WRITE, 8 * n)

    scale = speed / u_lattice
    dt = dx / scale
    steps = int(seconds / dt)
    start_avg = int(steps * average_from)
    every = max(1, int(frame_every / dt))
    first_frame = max(0, steps - every * n_frames)
    level = min(nz - 1, int(nz * slice_at))
    h = np.empty((3, nz, ny, nx), np.float32)
    hf = np.empty((2, n), np.float32)
    frames, forces, samples = [], [], 0
    clock = time.time()
    for k in range(steps):
        k_step(q, (nx, ny, nz), None, a, b, sb, vel, np.float32(u_lattice * min(1.0, k / 2000)), np.int32(k // 25))
        a, b = b, a
        if k >= start_avg and k % 10 == 0:
            k_acc(q, (3 * n,), None, vel, acc)
            samples += 1
        if k >= start_avg and k % 100 == 0:
            k_force(q, (nx, ny, nz), None, a, sb, fo)
            cl.enqueue_copy(q, hf, fo)
            forces.append(hf.sum(1, dtype=np.float64))
        if n_frames and k >= first_frame and (k - first_frame) % every == 0 and len(frames) < n_frames:
            cl.enqueue_copy(q, h, vel)
            frames.append((h[:, level] * scale).astype(np.float16))
        if k % 500 == 499:
            q.finish()
            cl.enqueue_copy(q, h, vel)
            vmax = float(np.abs(h).max()) if np.isfinite(h).all() else float('nan')
            if not np.isfinite(vmax) or vmax > 0.45:
                raise RuntimeError(f'simulation became unstable at step {k} (max lattice speed {vmax})')
            if k % 5000 == 4999:
                log(f'{k + 1}/{steps} steps, {n * (k + 1) / (time.time() - clock) / 1e6:.0f} M cells/s')
    mean = np.empty((3, nz, ny, nx), np.float32)
    cl.enqueue_copy(q, mean, acc)
    mean *= scale / max(samples, 1)
    force = np.array(forces).reshape(-1, 2) * (density * dx ** 2 * scale ** 2)
    return Result(mean, np.array(frames), force, s.astype(bool), dx, seconds, time.time() - clock, dev.name.strip())
