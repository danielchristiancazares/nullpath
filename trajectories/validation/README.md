# Checking Kerr trajectories

NullPath checks photon coordinates with four independent calculations. Each one uses the exact input values supplied to the solver, including the choice of radial branch.

| Question | Calculation | Command from the repository root |
| --- | --- | --- |
| Does the ray reach the sky? Where does it appear? | FLINT encloses the radial roots and evaluates the separated integrals on 384 rays. | `make SM=80 run-camera-grid run-trajectories` |
| Does the solver reach the right branch and recover all coordinates? | Independent quadrature and Jacobi functions give 291 endpoints. | `make SM=80 run-trajectories` |
| Does CUDA advance to each requested affine time? | A CPU solver integrates the canonical momenta with 128 bit arithmetic. | `make -C trajectories/validation SM=80 test` |
| How much do the coordinates differ at fixed radius and fixed affine time? | Python integrates Hamilton’s equations at increasing precision for 56 rays. | `make -C trajectories SM=80 accuracy` |

Use `SM=80` for an A100 and `SM=89` for an L4. The GPU tests use the current CUDA sources. None of these commands calls an external trajectory solver.

## Camera rays

[The generator](../../tools/make_camera_grid.py) selects four spins, two inclinations and six directions on the camera screen. Seven impact parameters bracket the edge of the shadow at 1000 M. An eighth ray starts outward at 10 M. The estimate of the shadow size only places the rays. [FLINT](../../tools/make_kerr_sky.py) determines capture from the roots of the radial polynomial and computes both sky coordinates using 200 bits of working precision.

The data start with a row count. Each row gives spin, camera radius, polar angle in radians, axial angular momentum, polar momentum, sign of radial momentum, whether the ray reaches the sky, μ and φ. For a captured photon the last two columns are unused. The camera looks backward, so the CUDA test reverses the sign of the azimuth. At an initial polar extremum, rounding Q can change the recovered polar speed by the square root of the roundoff. The CUDA test allows 10⁻⁸ there and 10⁻¹⁰ elsewhere.

The [elliptic integral generator](../../tools/make_elliptic_reference.py) evaluates the 5,000 Carlson inputs separately. The validator also checks scaling and special values. Ordinary tests read the supplied values. `make -C trajectories SM=80 reference-data` regenerates both sets with `python-flint`.

For exploratory work, run [`python tools/make_trajectory_cases.py`](../../tools/make_trajectory_cases.py) from the repository root with NumPy and Matplotlib installed. It writes sample parameters and a coverage plot to `trajectories/build/`. The tests read only the tables in `test_data/`.

## Uniform affine grids

Run from this directory on Linux with GCC, glibc supporting `_Float128`, GNU Make and CUDA. The first command runs on the CPU alone.

```sh
make SM=80 test-validator native
make SM=80 test
./build/gkval init --run-id EXAMPLE --profile bitexact --size 4096 --grid uniform_affine --delta 0.026862026862026864
./build/gkval validate EXAMPLE
```

The example starts at 100 M, turns near 4.97 M and returns outward. The inverse radius 0.1 selects the initial direction. The grid controls how far the solver follows the photon. The example ends at affine parameter 110, before the photon returns to 10 M.

The [CPU solver](src/hamiltonian.c) expands Hamilton’s equations in affine time to order 20, evolving r, μ, pᵣ, pμ, t and φ. It shortens the last step to end at each requested sample. [CUDA](../src/affine.cuh) advances u and μ in Mino time with the Biermann–Weierstrass formula. It [moves the quadrature nodes](../../docs/KERR_ENDPOINTS.md#choose-the-step-and-the-quadrature-nodes-together) according to the distances to the horizon, infinity and the spin axis. It uses 16 Gauss–Legendre nodes for full steps and eight for short corrections. Both solvers calculate the same five fields at the same binary64 times.

The default profile checks absolute and relative tolerances and limits differences to two units in the last place (ULPs). The `bitexact` profile requires identical binary64 representations, including signed zeros. Both reject nonfinite values. The tests run in a fresh subdirectory of `build/`. Manual runs write their settings and results to `runs/`. When a comparison fails, `fail_windows/` holds the values around the first mismatch. Each validation recomputes the trajectory. Use `init` to create a fresh run. Version 2 of the manifest omits the old external solver fields.

## Independent accuracy study

[The study](accuracy.py) runs on Linux with Python 3.10 or newer, `mpmath` and CUDA. From this directory run `make -C .. SM=80 accuracy`. The program writes `../build/accuracy.csv`.

The 56 rays span all eight radial classes, both signs of spin, both initial radial directions, nearly axial paths, latitude turns, equatorial and vortical paths, and both sides of the unstable orbit at 3 M. The CPU calculation runs at 48 and 56 decimal digits of working precision. If the rounded values disagree, a pass at 64 digits must confirm the finer result.

| Value in the `fixed` column | How the study identifies an event | Quantities compared | Error measure |
| --- | --- | --- | --- |
| `radius` | Bracket the chosen visit to the prescribed radius and solve for its affine time with the canonical radial velocity. | Affine time, μ, t, φ | Absolute difference divided by max(1, magnitude of the reference). Each value must be below 10⁻¹⁰. |
| `affine` | Divide the duration into twelve intervals and add early samples at 0.01, 0.1, 1 and 6 when they lie inside the path. | Inverse radius, μ, t, φ | Difference in ULPs. Each value must be within two. |

A photon can visit the same radius twice. Comparing the outgoing visit to the incoming one gives a different latitude, azimuth and arrival time. The study checks the sign of the radial momentum at the requested visit before comparing coordinates.

## Results on a Colab NVIDIA A100

The CUDA build targeted `SM=80`. The camera test classified all 384 photons correctly, with 96 captures. Over the 288 sky rays the largest difference in either μ or φ was 2.66 × 10⁻⁹. The separate renderer test on the CPU had a maximum sky direction error of 2.2 × 10⁻¹² radians. See [the numerical guide](../../docs/KERR_ENDPOINTS.md#measurements) for the comparison and timings.

| Check | Result |
| --- | --- |
| Carlson integrals and identities | 15,012 passed |
| Independent endpoints near the axis and the capture boundary | 291 passed with maximum scaled error 5.10 × 10⁻¹⁶ |
| Uniform grid through a radial turn | All five fields at 4,096 times matched the CPU solver bit for bit |
| 56 rays at 893 prescribed affine times | All 3,572 coordinates matched the rounded Hamiltonian solutions |
| The same 56 rays at prescribed radii | Maximum scaled absolute error of 2.22 × 10⁻¹⁶ across 224 coordinates |

The endpoint tests also cover the nearest binary64 values of Q on both sides of two critical orbits at 3 M. For zero spin use L = 2 and Q = 23 at the boundary. For spin 0.9 use L = −1.8 and Q = 27. The smaller neighboring value plunges and the larger one returns. The solver reports the double root itself as critical.

The [CUDA tests](../tests/test_endpoints.cu) also sample those four neighbors at prescribed affine times. The stored values come from canonical Hamiltonian integration at 70 and 84 decimal digits. Other cases check the last representable affine time before the Schwarzschild horizon, a photon confined close to the spin axis, and a partial CUDA block. The tests require each of those coordinates to agree within two ULPs.

## Additional endpoints

The [supplementary table](test_data/endpoint_quadrature.csv) contains the 291 rays in the numerical guide. After the group name, each row gives the nine inputs to `--radius`, followed by the reference values of Mino time, μ, unwrapped φ, t and λ. The CUDA tests read the table on every run. They check the requested branch and require each scaled error to stay below 2 × 10⁻¹⁵. These rays are separate from the Hamiltonian study. To send all the inputs to the solver on Linux, run the following commands from the repository root.

```sh
make SM=80 trajectories
awk -F, 'NR>1 {print $2,$3,$4,$5,$6,$7,$8,$9,$10}' trajectories/validation/test_data/endpoint_quadrature.csv | ./bin/trajectories --radius
```
