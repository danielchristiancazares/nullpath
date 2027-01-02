# NullPath photon trajectories

NullPath solves the separated Kerr equations in CUDA C++17. Trace a batch of rays to a radius, find where each ray crosses a latitude, or sample a ray at equal intervals of affine time. Building and running the solver requires only the CUDA toolkit, a C++17 compiler and Make.

## Build and run

Run these commands **from the repository root**. The examples target an A100. Change `SM=80` to `SM=89` for an L4.

```sh
make SM=80 trajectories
echo "0.01 0.1 -0.8 0.5 2 36 1 1 direct" | ./bin/trajectories
echo "0.01 0.1 -0.8 0.5 2 36 1 1 return" | ./bin/trajectories
```

Both rows describe the same photon. It starts at 100 M and meets the sphere at 10 M twice. The solver separates the two events.

| Visit | Radial turns | Polar turns | μ | φ (rad) | t | Affine parameter |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inward | 0 | 0 | −0.361331 | 0.336596 | 97.012041 | 91.784707 |
| Outward | 1 | 1 | 0.445101 | 3.555883 | 125.098127 | 111.260152 |

## Input and output

Give one row per ray on standard input. Blank lines and lines beginning with `#` are ignored. Each mode prints a header followed by rows in input order. The [public header](include/nullpath.h) declares the host functions and their array types. Compile callers from the repository root with `-Itrajectories/include` and `#include "nullpath.h"`. C++ callers use the namespace `nullpath`. C callers can use `nullpath_sample_affine` directly. A CUDA error applies to a whole batch. Each orbit code describes one ray.

Lengths use M = 1 and the photon has energy E = 1. Choose finite endpoints outside the event horizon. Set `u0` to the initial inverse radius 1/r, `mu0` to cos θ and `a` to the signed spin with |a| < 1. `L` is the axial angular momentum and `Q` is the Carter constant, which can be negative. In Boyer–Lindquist coordinates,

```text
Q = p_theta² + mu0² (L² / (1 − mu0²) − a²)
```

`su` and `sm` are the initial signs (+1 or −1) of the changes in inverse radius and μ respectively. Positive `su` points inward. Positive `sm` points north. The solver follows a future directed photon and reports changes in t and φ starting at zero. It keeps every winding in φ. To compare the endpoint with the renderer’s backward camera trace, use the signs of the stored p_r and p_θ for `su` and `sm`, then negate the reported φ.

### Prescribe a radius

```text
--radius    u0 uf mu0 a L Q su sm first|direct|return
```

This is the default. Set `uf` to the destination inverse radius. `first` chooses the direct leg if reachable and otherwise follows the photon through a radial turn. `direct` requires zero turns. `return` requires one, including when the starting and ending radii coincide. Set `uf = 0` for the sky. For a path from infinity back to infinity, use `u0 = uf = 0` and `return`.

`nullpath_trace` returns the orbit code, radial and polar turn counts, elapsed Mino time, μ, φ, coordinate time and affine distance. At infinity the two latter quantities diverge. A nonpositive orbit code indicates that the requested event has no computed coordinates.

### Prescribe a latitude

```text
--latitude  u0 target_mu mu0 a L Q su sm encounter
```

`nullpath_cross` finds an isolated intersection with μ = `target_mu`. Count from 1, excluding the launch event. The first output column gives the inverse radius. The remaining columns are the same as for a prescribed radius. These commands find the two equatorial crossings of the example photon.

```sh
echo "0.01 0 -0.8 0.5 2 36 1 1 1" | ./bin/trajectories --latitude
echo "0.01 0 -0.8 0.5 2 36 1 1 2" | ./bin/trajectories --latitude
```

### Prescribe affine times

```text
--affine    u0 uf mu0 a L Q start step count
```

`nullpath_sample_affine` returns `count` samples at `start + i × step` for i starting at zero. Each row gives affine time, u, μ, φ and t. Here `uf` selects the initial direction. Values at least as large as `u0` point inward. The initial polar velocity points toward the equator, or north from the equator. Start at finite radius and choose nonnegative times outside the horizon. The last sample may lie beyond a turn.

### Orbit codes

The positive codes use the numbering in [Dexter and Agol (2009), Table 1](https://doi.org/10.1088/0004-637X/696/2/1616).

| Code | Meaning |
| ---: | --- |
| 1, 2 | Outer or inner region of a cubic with three real roots |
| 3 | Cubic with a complex pair |
| 4 | Constant radial potential |
| 5 | Quartic with two real roots |
| 6 | Quartic without real roots |
| 7, 8 | Outer or inner region of a quartic with four real roots |
| 0 | Invalid parameters or disconnected radial regions |
| −1 | Requested radial branch does not exist |
| −2 | Critical or unresolved double radial root |
| −3 | Impossible polar motion or no isolated encounter at the requested latitude |
| −4 | Numerical integration did not resolve the coordinates |
| −5 | A ray aimed at the sky falls into the hole |
| −6 | The requested latitude encounter lies beyond the horizon or infinity |

## How the solver works

The [endpoint solver](src/endpoints.cu) separates the motion using Mino time τ. Define K = Q + (L − a)² and C = Q + L² − a². The affine parameter λ satisfies dλ/dτ = r² + a²μ².

```text
(du/dτ)² = 1 − C u² + 2 K u³ − a² Q u⁴
(dμ/dτ)² = Q − C μ² − a² μ⁴
```

For a ray that turns, the solver finds the one radial zero the photon can reach. The slope and curvature there set the scale of a change of variable that removes the singularity. On a return, the solver integrates the interval that the photon traverses twice just once and doubles its contribution. For a plunge close to capture, it [factors out the pair of complex roots](../docs/KERR_ENDPOINTS.md#plunges-near-capture) that causes the radial speed to change rapidly. The same 15 Gauss–Legendre nodes on each panel give Mino time, azimuth, coordinate time and affine distance.

The solver follows the polar phase through each latitude turn. It separates the mean squared speed from the oscillation to keep phase errors small over many turns. It calculates the rapid change in azimuth near the axis as the angle around an ellipse. The remaining rates stay finite as L approaches zero. A prescribed latitude fixes the phase first. On an orbit with a radial turn, the solver then doubles the time from the turn using the tangent formula for a cubic. The radial integrals give an independent check on the event time.

The [affine sampler](src/affine.cuh) uses the Biermann–Weierstrass formula to advance both coordinates and their signed velocities in Mino time. The sampler estimates how fast the photon moves toward or away from the horizon, infinity and the axis. It [chooses the quadrature nodes and step size together](../docs/KERR_ENDPOINTS.md#choose-the-step-and-the-quadrature-nodes-together) and corrects the final step to land at the requested affine time. The [renderer](../src/render.cu) uses a separate solver for images.

## Verification

From the root, `make SM=80 run-trajectories` checks Carlson integrals, the eight radial classes, the camera grid, branch selection, 291 independent endpoints, latitude crossings and affine samples. `make SM=80 run-camera-grid` runs the renderer’s camera checks on the CPU after compilation.

Run `make -C trajectories SM=80 benchmark` to time [seven batches](benchmarks/benchmark.cu) on an A100. The program reports time in the CUDA kernel and time for the entire host call separately. See [the equations, measurements and accuracy comparisons](../docs/KERR_ENDPOINTS.md).

The [validation guide](validation/README.md) explains the independent calculations and the 56 ray study. To regenerate the camera and elliptic values, install `python-flint` and run `make -C trajectories SM=80 reference-data`. This replaces the fixtures under `validation/test_data/`.

The [symmetric integrals](../include/nullpath/carlson.h) follow [Carlson (1995)](https://arxiv.org/abs/math/9409227). The Schwarzschild solver and the CUDA tests use the same implementation of $R_F$. The Kerr solver computes its own radial and polar integrals.
