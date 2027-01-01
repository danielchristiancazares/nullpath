# NullPath Architecture

This document describes the architecture, design decisions, and physics conventions used in the NullPath black hole ray tracer.

## Overview

NullPath is a CUDA-accelerated null geodesic integrator and black hole renderer. It traces photon paths through curved spacetime around Schwarzschild (non-rotating) and Kerr (rotating) black holes, producing physically accurate visualizations of gravitational lensing, photon spheres, and accretion disk emission.

```
+------------------+     +-------------------+     +------------------+
|   Application    |     |    Renderer       |     |   Precompute     |
| (nullpath demo)  |     |   (render.cu)     |     |   (lookup tables)|
+--------+---------+     +---------+---------+     +--------+---------+
         |                         |                        |
         v                         v                        v
+--------+---------+     +---------+---------+     +--------+---------+
|  bh_schwarzschild.h   |  bh_kerr.h        |     |  bh_schwarzschild.h
|  (Schwarzschild       |  (Kerr metric,    |     |  (geodesic        |
|   geodesics)          |   geodesics)      |     |   integration)    |
+--------+---------+     +---------+---------+     +--------+---------+
         |                         |                        |
         +-----------+-------------+------------------------+
                     |
                     v
         +-----------+-----------+
         |      bh_types.h       |
         |  (GeodesicState,      |
         |   SchwarzschildMetric,|
         |   GeodesicLookupTable)|
         +-----------+-----------+
                     |
                     v
         +-----------+-----------+
         |     bh_common.h       |
         |  (constants, helpers, |
         |   RayStatus, macros)  |
         +------------------------+
```

## Module Hierarchy

### Layer 0: Foundation (`bh_common.h`)

The base layer providing:
- **Physical constants**: Pi, epsilon values for numerical stability
- **Unit system constants**: Schwarzschild radius multiplier (Rs = 2M), photon sphere multiplier (r_ph = 1.5 Rs)
- **Integrator parameters**: Default step sizes, RK tolerances, step limits
- **Utility functions**: Clamping, safe division, safe sin^2 for pole handling
- **Ray classification**: `RayStatus` enum (Escaped, Captured, PhotonSphere, Inconclusive)
- **CUDA error handling**: `BH_CUDA_CHECK` macro

All other modules depend on this layer.

### Layer 1: Type Definitions (`bh_types.h`)

Core data structures used throughout:

- **`SchwarzschildMetric`**: Stores black hole mass M and Schwarzschild radius Rs. Provides covariant metric component accessors `g_tt(r)`, `g_rr(r)`, etc.

- **`GeodesicState`**: The 8-component phase space state (t, r, theta, phi, pt, pr, ptheta, pphi) representing a photon's position and covariant 4-momentum.

- **`GeodesicLookupTable`**: Host-side storage for precomputed geodesic data including impact parameters, deflection angles, bending angles, closest approaches, and ray status arrays.

### Layer 2: Metric-Specific Physics

#### Schwarzschild (`bh_schwarzschild.h`)

Implements geodesic integration in Schwarzschild spacetime:
- **Hamiltonian**: `hamiltonian_schwarzschild()` computes H = (1/2) g^{uv} p_u p_v (should be ~0 for null geodesics)
- **Derivatives**: `computeGeodesicDerivatives()` computes dx^u/dlambda and dp_u/dlambda using Hamilton's equations
- **Integrator**: `integrateGeodesic()` performs one RK4 step
- **Closed form**: `schwarzschild_orbit()` returns the fate, turning radius and bending angle of a photon from infinity without integrating

#### Kerr (`bh_kerr.h`)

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

## Data Flow

### Precomputation Path (schwarzschild_blackhole.cu)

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

### Rendering Path (render.cu)

```
1. Parse and validate the options, including tile sizes and ray counts.
2. For each frame and pass, launch the GPU kernel on tiles of rows.
   The kernel repeats these steps for each sample within a pixel.
   a. Normalize the arriving photon's direction in FP64.
   b. Use the camera's local frame (static or ZAMO) to obtain covariant momenta.
   c. Classify capture from the constants of motion.
   d. Follow the ray backward and sum emission at eligible crossings of the disk.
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
- The affine parameter λ increases along the photon's path. The renderer takes positive steps in backward Mino time, `dτ = −dλ/Σ`.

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

### Rays that turn back toward the sky

The renderer solves Carter's equations in backward Mino time. Frame dragging changes the azimuth but leaves the disk crossings unchanged. In units of $M$, let $u=1/r$, $D=(1-u)^2-(1-a^2)u^2$ and $P=E+a(aE-L)u^2$. The radial equation is

$$
(u')^2=R(u)=P^2-Ku^2 D.
$$

For a ray that escapes, the renderer brackets its first turning point $b$ between the camera and the first minimum of $R$. Integrating through the turn in short time steps can amplify a small error in $b$ into a large error in the deflection. Instead, both legs use the same root and the substitution $u=b-s^2$. Factoring $s^2$ out of $R$ removes the singularity. A 16 point Gauss–Legendre rule integrates the time and azimuth from frame dragging. The panels start small near the turn and double in extent toward infinity.

The polar phase $\chi$ advances monotonically, with $\cos\theta=z_{\max}\sin\chi$. The code integrates the time and the residual azimuth by a binomial expansion, accounting for the fast azimuth change near a pole using Cartesian coordinates. Consecutive equatorial crossings occur half a polar period apart. Each crossing has a known time relative to closest approach.

To find the radius at that time, write $y=(b-u)/[-R'(b)]$. Then $(y')^2=y(1+p y+q y^2+r y^3)$ for the coefficients of the factored radial equation. The reciprocal $X=1/y$ satisfies a cubic equation for $(X')^2$. The renderer evaluates the even Taylor series for $y$ close to the turn and repeatedly doubles the time using the tangent formula for the cubic. Differentiating this formula gives the velocity for the Hamiltonian check.

### Rays that fall into the hole

For a captured ray the disk solver uses RK4. It follows $w=1/r$ and the Cartesian direction $n$ in a frame that removes the azimuth from frame dragging. The constants of motion, including Carter's constant K, set the maximum step for each ray. The base step `h_base` comes from `INTEGRATION_STEP_SIZE` (default 0.01).

```
K     = p_theta^2 + (a E sin(theta) - L / sin(theta))^2
h_max = h_base / sqrt(K + 3 (a E)^2 + 2 |a (a E - L) E| + E^2)
```

At a pole the camera chooses the ray's meridian so the azimuthal term vanishes. The energy term keeps the step finite for radial rays. On the inward leg (`dw/dτ > 0`), the solver also caps the step at `(1/r_horizon − w) / (2 dw/dτ)`. This lets it resolve crossings near the horizon even when the spin approaches one.

All modes evolve the ingoing radial momentum $y=(P-w')/D$ with $D=(1-w)^2-(1-a^2)w^2$, $B=a(aE-L)$ and $P=E+Bw^2$. The equations are

$$
w' = P-Dy, \qquad y'=Kw-2Bwy+(a^2 w-1)y^2.
$$

Both equations remain regular near the horizon. To initialize the inward branch, use the null constraint to rationalize the numerator, as in the radial Hamiltonian in [section 18.9 of Paper VI](#first-arrivals). In the renderer's variables this gives

$$
y=\frac{Kw^2}{P+w'},\qquad w'=\Delta w^2 p_r,\qquad
\Delta=(r-M)^2-(M-a)(M+a).
$$

The camera and the initial velocity use the same expression for $\Delta$. Both $P$ and $w'$ are positive at the camera for these rays, including those with negative energy in the ergosphere. The radial contribution to the Hamiltonian is $-y(2P-Dy)$. Both the initial momentum and the diagnostic avoid dividing a small difference by $D$.

In FP64, accurate mode compares the increments from one full step and two half steps. It divides each absolute difference by $10^{-12}+10^{-10}\max(|\mathrm{full}|,|\mathrm{half}|)$. If any ratio exceeds one, it retries with a smaller step. On acceptance it also computes three equal substeps. Richardson extrapolation cancels the leading two error terms. The solver carries the rounding residual into the next accepted step, which may grow by at most a factor of two.

### First arrivals

The [first arrival calculations](../include/bh_first_arrival.h) use the stationary geometry in [OpenAI, *Vacuum gravitational collapse VI*, section 18.9](https://github.com/openai/math/blob/main/preprints/Vacuum-gravitational-collapse-VI-Black-hole-formation-and-the-concealment-of-vacuum-singularities-December-30-2026/paper.pdf). The source lies on the past horizon. The receiver measures retarded time at infinity. The image renderer does not use the source or add light to captured rays from it.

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

For the RK4 solver, a crossing occurs when `n_z` reaches or passes zero from either side. The solver includes the end of each step and excludes its start. Cubic Hermite interpolation of `n_z` and `w` gives the radius within the step. The solver checks for a crossing before testing whether the ray has passed the disk edge.

Both solvers exclude the camera itself. Every subsequent crossing counts toward `--disk-max-orders`, even in the central gap or beyond 40 M. Only crossings from the innermost stable circular orbit through 40 M contribute disk emission. The search ends when it reaches the requested order, a captured ray moves inward past the inner edge, or an escaping ray moves outward past 40 M. `--no-disk` skips the search.

### Diagnostics

`--check-invariants` measures the null Hamiltonian, energy and axial angular momentum at the camera and after each disk step. A disk step means an accepted RK4 step for a captured ray or an evaluated equatorial crossing for an escaping ray. The solver carries the energy as a constant and reconstructs the angular momentum from the vector and its derivative. Each checkpoint reports the maximum |H|, relative errors in E and L, and the largest number of accepted disk steps for any ray so far in the frame. The report says `camera only` when that count is zero. These checks exclude the final direction on the sky. Accurate mode enables them automatically.

The RK4 solver allows `MAX_INTEGRATION_STEPS` trials per ray, including retries. If it runs out of trials or either solver fails to finish a ray, the renderer marks the sample magenta and reports the number of unfinished rays for the frame.

### The Sky

For escaping rays without disk emission, the renderer solves for the polar phase at infinity and restores the azimuth from frame dragging. The public function `kerr_photon_origin()` uses the same calculation for rays that turn. For rays that travel directly to infinity in backward time, it uses Nyström's fifth order method in FP64. `make run-sky` checks directions to 1e-9 rad away from the shadow and allows for increased sensitivity near its edge.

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

Inline functions in the headers let CPU tests and CUDA kernels use the same equations of motion. The renderer supplies its own RK4 steps, crossing tests and disk shading.

### Separate FP32 and FP64 Paths

The renderer integrates captured rays in FP64 by default (`BH_FP64_GEODESIC=1`). Setting `BH_FP64_GEODESIC=0` switches their RK4 steps to FP32 and disables step doubling in every mode. The camera, capture test and all calculations of escaping trajectories remain in FP64. The `render-fast` build enables CUDA fast math independently of the choice of disk precision and camera mode.

### Analytic Metric Derivatives

Rather than using finite differences, `bh_kerr.h` provides closed-form expressions for all partial derivatives of the inverse metric. This:
- Eliminates finite-difference errors
- Reduces numerical noise in momentum evolution
- Enables more aggressive step sizes

### Backward Ray Tracing

Rays are traced backward from the camera into the scene (standard in ray tracing). This naturally handles:
- Gravitational lensing (multiple images map to same sky position)
- Disk emission (intersections detected during integration)
- Shadow computation (rays that never escape = black hole silhouette)

### Logarithmic Impact Parameter Sampling

The precomputation kernel uses logarithmic spacing for impact parameters, concentrating resolution near the critical value b_crit where deflection diverges. This provides better accuracy for strong-field lensing without excessive samples in the weak-field regime.

## File Reference

| File | Purpose |
|------|---------|
| `include/bh_common.h` | Constants, utilities, macros |
| `include/bh_types.h` | Core data structures |
| `include/bh_schwarzschild.h` | Schwarzschild geodesics |
| `include/bh_carlson.h` | Real symmetric elliptic integrals, including principal values |
| `include/bh_kerr.h` | Kerr geodesics, camera models |
| `schwarzschild_blackhole.cu` | Precomputation demo |
| `render.cu` | Full black hole renderer |
| `tests/bh_sanity_test.cu` | Check GPU radii against the turning point cubic and the horizon (`make quick-test`) |
| `tests/schwarzschild_exact_test.cu` | Closed form against proven values (`make run-exact`) |
| `tests/schwarzschild_golden.h` | Those values, generated by `tools/make_schwarzschild_golden.py` |
| `tools/schwarzschild_ref.py` | Independent Schwarzschild reference solver in ball arithmetic |
| `tests/test_kerr_derivs.cu` | Kerr derivatives and the uncharged [Kerr–Newman Penrose equality](https://github.com/openai/math/blob/main/preprints/The-Kerr-Newman-Penrose-Inequality-for-Axisymmetric-Electrovacuum-Exteriors-October-5-2026/paper.pdf) for the outer horizon |
| `tests/test_kerr_capture.cu` | Kerr shadow test against published photon orbits (`make run-capture`) |
| `tests/test_kerr_sky.cu` | Points of the sky behind photons against proven values (`make run-sky`) |
| `tests/kerr_golden.h` | Those values, generated by `tools/make_kerr_golden.py` |
| `tests/test_kerr_camera_grid.cu` | Shadow and sky directions against FLINT (`make run-camera-grid`) |
| `trajectories/validation/test_data/geodesic_reference.dat` | Camera grid and independent values from `make_geodesic_inputs.py` |
| `trajectories/cuda/nullpath.h` | [CUDA trajectories](../trajectories/README.md) at prescribed radius, latitude or affine time |
| `trajectories/cuda/endpoints.cu` | [Radial roots, quadrature, polar phase and turn counts](KERR_ENDPOINTS.md) for the CUDA trajectory solver |
| `trajectories/cuda/affine.cuh` | Sample Kerr trajectories with a change of variable that balances the distances to the nearest poles |
| `trajectories/validation/hamiltonian.c` | Independent Taylor integration of the canonical momenta in affine time |
| `tests/render_test.cu` | Check pictures in FP64, FP32 and fast math builds, including distant and polar cameras, disk orders and rapid spin (`make run-picture`) |
| `tests/kerr_pixels.h` | Expected colors from Carlson elliptic integrals and interval arithmetic in `tools/make_kerr_pixels.py` |
| `tests/render_cli_test.py` | Check arguments, sample counts, tiles, frame names and invariant reports (`make run-cli`) |

## References

- Misner, Thorne, Wheeler (1973): Gravitation (Hamiltonian geodesics)
- Chandrasekhar (1983): The Mathematical Theory of Black Holes
- Bardeen, Press, Teukolsky (1972): Rotating Black Holes (LNRF, circular orbits)
- Luminet (1979): Image of a spherical black hole with thin accretion disk
- Dexter & Agol (2009): A Fast New Public Code for Computing Photon Orbits in a Kerr Spacetime
