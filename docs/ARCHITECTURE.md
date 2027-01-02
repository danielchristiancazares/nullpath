# NullPath Architecture

This document describes the architecture, design decisions, and physics conventions used in the NullPath black hole ray tracer.

## Overview

NullPath provides three CUDA programs. The renderer and the trajectory solver each solve the Kerr equations. They share reference data for tests and use different numerical methods.

| Program | Entry point | Implementation |
| --- | --- | --- |
| `bin/render` | [Kerr renderer](../src/render.cu) | The camera, disk and sky use the Kerr headers in [`include/nullpath/`](../include/nullpath). |
| `bin/nullpath` | [Schwarzschild demo](../src/schwarzschild_precompute.cu) | The demo builds a table of scattering angles and answers queries about first arrivals. |
| `bin/trajectories` | [Trajectory CLI](../trajectories/src/cli.cu) | The CLI calls the public interface in `trajectories/include/`. CUDA kernels live in `trajectories/src/`. |

The [file reference](#file-reference) links to the equations, tests and independent calculations for each program.

## Module Hierarchy

### Layer 0: Foundation (`common.h`)

The base layer providing:
- **Physical constants**: Pi, epsilon values for numerical stability
- **Unit system constants**: Schwarzschild radius multiplier (Rs = 2M), photon sphere multiplier (r_ph = 1.5 Rs)
- **Integrator parameters**: Tolerances for adaptive RK4
- **Utility functions**: Clamping, safe division, safe sin^2 for pole handling
- **Ray classification**: `RayStatus` enum (Escaped, Captured, PhotonSphere, Inconclusive)
- **CUDA error handling**: `BH_CUDA_CHECK` macro

All other modules depend on this layer.

### Layer 1: Type Definitions (`geodesic_types.h`)

Core data structures used throughout:

- **`SchwarzschildMetric`**: Stores black hole mass M and Schwarzschild radius Rs. Provides covariant metric component accessors `g_tt(r)`, `g_rr(r)`, etc.

- **`GeodesicState`**: The 8-component phase space state (t, r, theta, phi, pt, pr, ptheta, pphi) representing a photon's position and covariant 4-momentum.

- **`GeodesicLookupTable`**: Host-side storage for precomputed geodesic data including impact parameters, deflection angles, bending angles, closest approaches, and ray status arrays.

### Layer 2: Metric-Specific Physics

#### Schwarzschild (`schwarzschild.h`)

Implements geodesic integration in Schwarzschild spacetime:
- **Hamiltonian**: `hamiltonian_schwarzschild()` computes H = (1/2) g^{uv} p_u p_v (should be ~0 for null geodesics)
- **Derivatives**: `computeGeodesicDerivatives()` computes dx^u/dlambda and dp_u/dlambda using Hamilton's equations
- **Integrator**: `integrateGeodesic()` performs one RK4 step
- **Closed form**: `schwarzschild_orbit()` returns the fate, turning radius and bending angle of a photon from infinity without integrating

#### Kerr (`kerr.h`)

The module provides both Hamilton's equations in Boyer–Lindquist coordinates and Carter's separated equations for the renderer.

- **Metric blocks**: `kerr_blocks_cov()` and `kerr_blocks_contra()` compute covariant and contravariant metric components
- **Analytic derivatives**: `kerr_blocks_contra_derivs()` provides closed-form partial derivatives of inverse metric w.r.t. r and theta
- **Hamiltonian**: `hamiltonian_kerr()` for constraint monitoring
- **Derivatives and integrators**: Both FP32 and FP64 implementations
- **Camera initialization**: `init_ray_from_camera_general_d()` (static observer) and `init_ray_from_camera_zamo_d()` (ZAMO frame), both FP64
- **Disk edge**: `kerr_isco()` returns the innermost stable circular orbit, where the disk ends: 6M without spin, 2.3M at spin 0.9, 8.7M at spin -0.9
- `doppler_g_general_d()` computes the energy shift between the orbiting gas and the camera.
- `KerrMotion` supplies the constants of motion, initial state and accelerations in Mino time.
- **Closed form**: `kerr_photon_captured()` returns whether a photon falls into the hole without integrating
- **Sky**: `kerr_photon_origin()` returns the point of the sky a photon came from, at infinity itself

#### Equatorial crossings

The [disk solver](KERR_DISK.md) solves for the crossing times, radii and radial velocities. The renderer shades the disk and combines the contributions from different orders.

## Data Flow

### Schwarzschild precomputation

```
1. Generate impact parameter array b[] (logarithmic spacing around b_crit)
2. Copy b[] to GPU
3. Launch precomputeGeodesicsKernel:
   For each ray:
   a. Fate from the sign of b^2 - 27 M^2, which FP64 evaluates exactly for float inputs
   b. Compute the swept angle with Carlson's R_F. For |b| >= 10000 M, use a series in M/|b|
      to compute weak bending directly, even when the swept angle rounds to pi.
   c. Store the swept angle, bend (NaN for capture), closest approach and fate
4. Copy results to host
5. Build GeodesicLookupTable
```

### Rendering

```
1. Parse and validate the options, including tile sizes and ray counts.
2. For each frame and pass, launch the GPU kernel on tiles of rows.
   The kernel repeats these steps for each sample within a pixel.
   a. Normalize the arriving photon's direction in FP64.
   b. Use the camera's local frame (static or ZAMO) to obtain covariant momenta.
   c. Classify capture from the constants of motion.
   d. Find equatorial crossing times, evaluate the radius at each event and sum disk emission.
   e. If no crossing emitted light, use black for capture and the sky for escape.
   f. Add the sample to the tile in linear color.
3. The host sums tiles across passes.
4. At each checkpoint and at the end, the host averages the samples, applies
   exposure, tone mapping and gamma, and writes the frame as a PPM image.
```

## Physics Conventions

### Unit System

NullPath uses **geometric units** where G = c = 1:
- Mass M is the fundamental scale
- Schwarzschild radius: Rs = 2M
- Photon sphere radius: r_ph = 3M = 1.5 Rs
- Critical impact parameter: b_crit = 3*sqrt(3)*M = (3*sqrt(3)/2)*Rs

All lengths are measured in units of M (or equivalently Rs/2). Time has the same units as length.

### Coordinate Systems

**Schwarzschild**: Standard Schwarzschild coordinates (t, r, theta, phi)
- Line element: ds^2 = -(1-Rs/r)dt^2 + (1-Rs/r)^{-1}dr^2 + r^2(dtheta^2 + sin^2(theta)dphi^2)

**Kerr**: Boyer-Lindquist coordinates (t, r, theta, phi)
- Sigma = r^2 + a^2 cos^2(theta)
- Delta = r^2 - 2Mr + a^2
- A = (r^2 + a^2)^2 - a^2 Delta sin^2(theta)
- The metric has off-diagonal g_{t,phi} term encoding frame dragging

### Sign Conventions

- **Metric signature**: (-,+,+,+) (timelike intervals have ds^2 < 0)
- **4-momentum**: Covariant components (p_t, p_r, p_theta, p_phi) are stored
- The conserved energy `E = -p_t` can be zero or negative inside the ergosphere. In that case the photon cannot reach infinity.
- Positive axial angular momentum `L = p_phi` follows the disk's sense of rotation.
- **Impact parameter**: b = L/E = p_phi / (-p_t)
- **Ingoing rays**: p_r < 0 (decreasing radius)
- The affine parameter λ increases toward the camera. The renderer uses backward Mino time, `dτ = −dλ/Σ`, which increases away from the camera.

### Hamiltonian Formulation

The null geodesic equation is derived from the Hamiltonian:

```
H = (1/2) g^{uv} p_u p_v = 0
```

Hamilton's equations give:
```
dx^u / dlambda = dH/dp_u = g^{uv} p_v
dp_u / dlambda = -dH/dx^u = -(1/2) (d g^{ab}/dx^u) p_a p_b
```

For cyclic coordinates (t in stationary spacetimes, phi in axisymmetric spacetimes), the corresponding momenta are conserved: dp_t/dlambda = 0 and dp_phi/dlambda = 0.

## Integrator Design

### RK4 (Fixed Step)

Both Schwarzschild and Kerr modules provide a classic 4th-order Runge-Kutta integrator:

```
k1 = f(y_n)
k2 = f(y_n + h/2 * k1)
k3 = f(y_n + h/2 * k2)
k4 = f(y_n + h * k3)
y_{n+1} = y_n + h/6 * (k1 + 2*k2 + 2*k3 + k4)
```

### Direct Kerr disk crossings

The renderer solves Carter's equations in backward Mino time. Frame dragging changes the azimuth. The axisymmetric disk needs only the radius at each equatorial crossing. The [derivation and measurements](KERR_DISK.md) describe how the renderer computes those radii.

1. Separate the polar motion. The time to the first equatorial crossing and the interval between crossings follow from Carlson's symmetric integral $R_F$.
2. For a captured photon, express the radial quartic in terms of a cubic centered at a stationary point of the potential. Translate from the camera to each requested time. A test against the inner edge ends the search before the solution can continue into the hole.
3. For a photon that escapes, bracket its closest approach and refine the root with Halley's method. One $R_F$ gives the time to the turn. Use the same cubic evaluator on either side of that turn.
4. For each requested crossing, evaluate the cubic with a short series and exact algebraic identities for doubling its argument. Reconstruct the radius once. No intermediate sample of the trajectory is needed.

### First arrivals

The [first arrival calculations](../include/nullpath/first_arrival.h) use the stationary geometry in [OpenAI, *Vacuum gravitational collapse VI*, section 18.9](https://github.com/openai/math/blob/main/preprints/Vacuum-gravitational-collapse-VI-Black-hole-formation-and-the-concealment-of-vacuum-singularities-December-30-2026/paper.pdf). The source lies on the past horizon. The receiver measures retarded time at infinity. The image renderer does not use the source or add light to captured rays from it.

In Schwarzschild set $x=M/r$, $\beta=b/M$ and $s=\sqrt{1-\beta^2 x^2(1-2x)}$. The sweep $\Phi$ and the delay $T$ relative to a radial ray obey

$$
\Phi(\beta)=\int_0^{1/2}\frac{\beta}{s}\,dx,\qquad
T(\beta)=\frac{\Delta u}{M}=\int_0^{1/2}\frac{\beta^2}{s(1+s)}\,dx,\qquad
T'(\beta)=\beta\Phi'(\beta).
$$

The shortest sweep arrives first. Newton's method inverts $\Phi$ for separations up to $\pi$. Since $\Phi$ is convex, $\Phi'(0)=1/2$ and $\Phi(4.458)>\pi$, the smaller of twice the separation and 4.458 is an upper bound on the root. Expanding $\Phi/\beta$ gives terms $c_0=1/2$ and

$$
c_{n+1}=c_n\frac{\beta^2(2n+1)^2}{12(3n+4)(3n+2)}.
$$

The same sums give $\Phi'=\sum_n(2n+1)c_n$ and $T=\beta^2\sum_n (2n+1)c_n/(2n+2)$. The tests compare all three quantities to independent quadrature and reverse each integer degree of sweep through the Schwarzschild elliptic integral.

At the antipode let $\Phi(\beta_0)=\pi$ and $I=\Phi'(\beta_0)$. Paper VI reduces the second variation of arrival time to a coefficient $D$ with

$$
2\beta_0^2D=(\beta_0^2-27)I+12-\frac{\beta_0^2}{4}+\frac{15\pi}{2\beta_0}-\frac{1}{I}.
$$

For small Kerr spin $\chi=a/M$ and source colatitude $\theta$ with $|\cos\theta|\le 1/2$, write $q=\chi^2\sin^2\theta$. The arc where two rays arrive first has length $\ell\sim4D\beta_0 q$. The maximum jump in the angular gradient of arrival time approaches $2M\beta_0$. Its integral along the arc is asymptotic to $2\pi M D\beta_0^2 q$. These angles describe directions at infinity, separate from the shadow on the camera's screen.

### Disk crossings and termination

The camera itself never counts as a crossing. Every subsequent crossing counts toward `--disk-max-orders`, including those in the central gap or outside 40 M on the way in. Only crossings from the innermost stable circular orbit through 40 M emit light. The search ends at the requested order, inward past the inner edge for capture, or outward past 40 M for escape. `--no-disk` skips this search.

### Diagnostics

`--check-invariants` measures the null Hamiltonian, energy and axial angular momentum at the camera and at each evaluated crossing. The solver carries the energy as a constant. At a crossing it uses the conserved axial angular momentum to construct the angular velocity. The radial velocity comes from differentiating the solution. For captured rays the diagnostic uses ingoing momentum, which stays regular at the horizon.

Each checkpoint reports the maximum absolute Hamiltonian and relative errors in energy and axial angular momentum. The field `max disk steps/ray` counts the most equatorial crossings evaluated on one ray so far in the frame. It cannot exceed the requested order. Zero gives `camera only`. Accurate mode enables these checks automatically. The checks exclude the final sky direction.

The renderer marks unfinished samples magenta and reports their count for the frame.

### The Sky

Only escaping rays without disk emission need a sky direction. The renderer reuses the same radial turn $b$ and substitutes $u=b-s^2$ to remove the singularity there. A Gauss–Legendre rule with 16 nodes integrates the time and the azimuth from frame dragging. The panels double in extent toward infinity. The renderer solves for the polar phase at infinity and restores the azimuth. The public function `kerr_photon_origin()` uses the same calculation for rays that turn. For rays that travel directly to infinity in backward time, it uses Nyström's fifth order method in FP64. `make run-sky` checks directions to 1e-9 rad away from the shadow and allows for increased sensitivity near its edge.

The `gradient` sky runs from north to south, with a bright band in the plane of the disk. The `point` sky is one star straight behind the hole for a camera at azimuth 0. It stays put when the camera moves (`--phi0`, `--turns`), so its Einstein ring opens and closes.

### Brightness

The renderer scales specific intensity by `g³`, where g is the ratio of observed to emitted photon energy. Both cameras assign the photon unit energy in their own frame. For the disk, `g = 1 / E_em`, where the orbiting gas measures `E_em`. For the sky, `g = 1 / (−p_t)`. Around a Schwarzschild black hole, a static camera at 50 Rs sees the sky about 3% brighter than a viewer at infinity. At 3 Rs it sees the sky about 1.8 times as bright.

## Camera Models

Right is +phi and up points toward the north pole. The renderer takes `--rcam` in Schwarzschild radii and converts it to units of M. It computes the projection and normalizes each direction in FP64. At either pole, the ray's transverse direction selects its meridian while the camera stays on the axis. At the equator, the initial `n_z` is exactly zero.

The `fast` and `balanced` modes use the static frame where `g_tt < −1e-12`. They switch to a ZAMO at the static limit, within roundoff of it, and inside the ergosphere. The `accurate` mode always uses a ZAMO. All modes require the camera to lie outside the horizon.

### Static Observer

Valid outside the ergosphere (where g_{tt} < 0). The observer's 4-velocity is proportional to the timelike Killing vector:

```
u^t = 1/sqrt(-g_{tt}), u^r = u^theta = u^phi = 0
```

An orthonormal tetrad is constructed with:
- e_(t) along u (time direction)
- e_(r) in the radial direction
- e_(theta) in the polar direction
- e_(phi) in the azimuthal direction, toward +phi

Ray directions in the camera frame are converted to covariant 4-momenta using this tetrad.

### ZAMO (Zero Angular Momentum Observer)

Valid everywhere outside the horizon. ZAMOs are dragged by the black hole's rotation but have zero angular momentum (L = 0). Their 4-velocity is:

```
u^t = 1/alpha, u^phi = omega/alpha
```

where alpha is the lapse and omega is the frame-dragging angular velocity. The ZAMO tetrad provides a locally non-rotating reference frame.

## Key Design Decisions

### Shared equations of motion

Inline functions in the headers let CPU tests and CUDA kernels use the same equations of motion. The renderer uses the direct solver for disk crossings and handles shading separately.

### Separate FP32 and FP64 Paths

The renderer uses FP64 by default. Setting `BH_FP64_GEODESIC=0` uses FP32 in the cubic duplication for captured rays. The camera, capture test, polar phase and escaping trajectories remain in FP64. The `render-fast` build enables CUDA fast math independently of the choice of disk precision and camera mode.

### Analytic Metric Derivatives

Rather than using finite differences, `kerr.h` provides closed-form expressions for all partial derivatives of the inverse metric. This:
- Eliminates finite-difference errors
- Reduces numerical noise in momentum evolution
- Enables more aggressive step sizes

### Backward Ray Tracing

Rays are traced backward from the camera into the scene (standard in ray tracing). This naturally handles:
- Gravitational lensing (multiple images map to same sky position)
- Disk emission at equatorial crossings
- Shadow computation (rays that never escape = black hole silhouette)

### Logarithmic Impact Parameter Sampling

The precomputation kernel uses logarithmic spacing for impact parameters, concentrating resolution near the critical value b_crit where deflection diverges. This provides better accuracy for strong-field lensing without excessive samples in the weak-field regime.

## File Reference

| File | Purpose |
|------|---------|
| [`include/nullpath/common.h`](../include/nullpath/common.h) | Constants, utilities, macros |
| [`include/nullpath/geodesic_types.h`](../include/nullpath/geodesic_types.h) | Core data structures |
| [`include/nullpath/schwarzschild.h`](../include/nullpath/schwarzschild.h) | Schwarzschild geodesics |
| [`include/nullpath/carlson.h`](../include/nullpath/carlson.h) | Real symmetric elliptic integrals, including principal values |
| [`include/nullpath/kerr.h`](../include/nullpath/kerr.h) | Kerr geodesics, camera models, radial turn and sky direction |
| [`include/nullpath/kerr_disk.h`](../include/nullpath/kerr_disk.h) | Equatorial crossings of captured and escaping photons |
| [`include/nullpath/first_arrival.h`](../include/nullpath/first_arrival.h) | First arrivals in Schwarzschild and at small Kerr spin |
| [`src/schwarzschild_precompute.cu`](../src/schwarzschild_precompute.cu) | Precomputation demo |
| [`src/render.cu`](../src/render.cu) | Full black hole renderer |

### Renderer and geometry tests

| File | Purpose |
| --- | --- |
| [`tests/schwarzschild/test_precompute.cu`](../tests/schwarzschild/test_precompute.cu) | Check GPU radii against the turning point cubic and the horizon (`make quick-test`) |
| [`tests/schwarzschild/test_scattering.cu`](../tests/schwarzschild/test_scattering.cu) | Closed form against proven values (`make run-exact`) |
| [`tests/fixtures/schwarzschild_scattering.h`](../tests/fixtures/schwarzschild_scattering.h) | Those values, generated by [`tools/make_schwarzschild_scattering.py`](../tools/make_schwarzschild_scattering.py) |
| [`tools/schwarzschild_ref.py`](../tools/schwarzschild_ref.py) | Independent Schwarzschild reference solver in ball arithmetic |
| [`tests/kerr/test_derivatives.cu`](../tests/kerr/test_derivatives.cu) | Kerr derivatives and the uncharged [Kerr–Newman Penrose equality](https://github.com/openai/math/blob/main/preprints/The-Kerr-Newman-Penrose-Inequality-for-Axisymmetric-Electrovacuum-Exteriors-October-5-2026/paper.pdf) for the outer horizon |
| [`tests/kerr/test_capture.cu`](../tests/kerr/test_capture.cu) | Kerr shadow test against published photon orbits (`make run-capture`) |
| [`tests/kerr/test_sky.cu`](../tests/kerr/test_sky.cu) | Points of the sky behind photons against proven values (`make run-sky`) |
| [`tests/fixtures/kerr_sky.h`](../tests/fixtures/kerr_sky.h) | Those values, generated by [`tools/make_kerr_sky.py`](../tools/make_kerr_sky.py) |
| [`tests/kerr/test_camera_grid.cu`](../tests/kerr/test_camera_grid.cu) | Shadow and sky directions against FLINT (`make run-camera-grid`) |
| [`tests/renderer/test_picture.cu`](../tests/renderer/test_picture.cu) | Check pictures in FP64, FP32 and fast math builds, including distant and polar cameras, disk orders and rapid spin (`make run-picture`) |
| [`tests/fixtures/kerr_crossings.h`](../tests/fixtures/kerr_crossings.h) | Times, radii and directions from independent inversion of the radial integral in [`tools/make_kerr_crossings.py`](../tools/make_kerr_crossings.py) |
| [`tests/fixtures/kerr_pixels.h`](../tests/fixtures/kerr_pixels.h) | Expected colors from Carlson elliptic integrals and interval arithmetic in [`tools/make_kerr_pixels.py`](../tools/make_kerr_pixels.py) |
| [`tests/renderer/test_cli.py`](../tests/renderer/test_cli.py) | Check arguments, sample counts, tiles, frame names and invariant reports (`make run-cli`) |

### Trajectories and independent checks

| File | Purpose |
| --- | --- |
| [`trajectories/validation/test_data/geodesic_reference.dat`](../trajectories/validation/test_data/geodesic_reference.dat) | Camera grid and independent values from [`tools/make_camera_grid.py`](../tools/make_camera_grid.py) |
| [`trajectories/include/nullpath.h`](../trajectories/include/nullpath.h) | [CUDA trajectories](../trajectories/README.md) at prescribed radius, latitude or affine time |
| [`trajectories/src/endpoints.cu`](../trajectories/src/endpoints.cu) | [Radial roots, quadrature, polar phase and turn counts](KERR_ENDPOINTS.md) for the CUDA trajectory solver |
| [`trajectories/src/affine.cuh`](../trajectories/src/affine.cuh) | Sample Kerr trajectories with a change of variable that balances the distances to the nearest poles |
| [`trajectories/validation/src/hamiltonian.c`](../trajectories/validation/src/hamiltonian.c) | Independent Taylor integration of the canonical momenta in affine time |
| [`trajectories/tests/`](../trajectories/tests) | Tests of Carlson integrals, endpoints, sky directions and affine samples |
| [`trajectories/benchmarks/benchmark.cu`](../trajectories/benchmarks/benchmark.cu) | Timings for CUDA kernels and complete host calls |
| [`trajectories/validation/tests/`](../trajectories/validation/tests) | Tests of the CPU solver, grids and error reports |
| [`trajectories/validation/accuracy.py`](../trajectories/validation/accuracy.py) | Independent integration at increasing precision |

## References

- Misner, Thorne, Wheeler (1973): Gravitation (Hamiltonian geodesics)
- Chandrasekhar (1983): The Mathematical Theory of Black Holes
- Bardeen, Press, Teukolsky (1972): Rotating Black Holes (LNRF, circular orbits)
- Luminet (1979): Image of a spherical black hole with thin accretion disk
- Dexter & Agol (2009): A Fast New Public Code for Computing Photon Orbits in a Kerr Spacetime
