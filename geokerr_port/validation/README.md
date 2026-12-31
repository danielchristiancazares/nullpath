# GEOKERR VALIDATION FRAMEWORK

This tool compares one photon path from the original Fortran GeoKerr with a CUDA calculation. The renderer uses a separate solver.

The example starts at 100 M, turns near 4.97 M and returns to 10 M. It replaces an earlier example whose initial polar momentum was not real. The length of the requested grid determines how much of this path the validator samples.

## What the two builds compare

Both programs run the same CUDA kernel. It integrates the signed radial and polar velocities to each requested affine time. It carries a second double for rounding errors and extrapolates six modified midpoint solutions. Each of the five outputs is a double.

GeoKerr evaluates elliptic integrals at a sequence of inverse radii. The wrapper adds the initial event, then uses Neville interpolation to find inverse radius, latitude, coordinate time and unwrapped azimuth at each requested affine time.

| Program | Fortran calculation | Minimum samples from GeoKerr | Points per interpolation |
|---|---|---:|---:|
| `gkval-native` | Original source with the same double precision flags as the batch solver | 4,096 | 8 |
| `gkval` | Quadruple precision with tighter convergence tolerances | 8,192 | 16 |

The build creates a separate copy for quadruple precision and tightens the stopping criteria for root finding, elliptic functions and Carlson integrals. It also corrects two cases in that copy. A ray without a radial turn now has a grid that ends at the requested inverse radius, even if a radial root lies behind the camera. A radial Schwarzschild photon retains its initial latitude. The native build and the original source stay unchanged. The larger grid resolves the wider intervals in affine time near the radial turn.

Both programs apply the requested absolute and relative tolerances **and** the ULP limit. One ULP is the gap between adjacent floating point numbers at the value in question. A very small azimuth can differ by many ULPs even with an absolute difference below 1e-15 radians. The default limit is two ULPs. The bitexact profile requires identical double representations, including the sign of zero, and disables quantization. Both reject nonfinite samples.

## Run the comparisons

Run these commands from this directory on Linux with GCC, GNU Fortran, sed and CUDA. Set SM for the GPU. The A100 uses SM 80.

```bash
make SM=80 test native
./build/gkval init --run-id DEFAULT --profile bitexact
./build/gkval validate DEFAULT
./build/gkval init --run-id ORIGINAL
./build/gkval-native validate ORIGINAL
```

The last command reports the original FP64 discrepancy and exits with a nonzero status on a mismatch. Each program prints its reference precision, the first differing values and their ULP distance. Keep separate run names to distinguish the two comparisons.

`make test` checks the default grid and a second grid from affine time 0 to 110 that passes through the turn. It uses a fresh directory under `build`. The second grid requires bitwise equality. The parent directory's `make compare` also checks CUDA against radial Schwarzschild motion and independent solutions of Hamilton's equations. The renderer uses neither of these affine samplers.

`make test-validator` tests grid generation, coordinate time offsets, numerical comparisons, invalid settings and mismatch reporting with a C compiler alone. `make clean` removes the build directory and preserves saved runs under `runs`.

The commands `audit` and `diff`, resuming partway through a case and batches of cases remain unfinished. A repeated validation compares the complete case. The saved cursor cannot substitute for previously computed samples.

## Independent accuracy study

Run `make -C .. SM=80 accuracy` here on Linux with an A100, Python 3.10 or newer and mpmath. The calculation takes several minutes. CUDA evaluates the photon coordinates. CPU processes integrate Hamilton's equations in parallel. The command writes `../build/accuracy.csv` and reports exact matches and distances in ULPs.

The study spans 56 rays across all eight orbit classes. It includes both signs of spin, initial motion in both directions, a nearly axial ray, a ray very close to a latitude turn, and trajectories on both sides of the capture boundary. The critical cases approach the unstable orbit at radius 3 by varying the Carter constant. The inputs are the exact binary64 values supplied to both solvers.

The independent solver evolves radius, cosine of polar angle, their canonical momenta, coordinate time and unwrapped azimuth. It runs Taylor integration at 48 and 56 decimal digits of working precision with different orders and tolerances. If the rounded coordinates disagree, a third pass at 64 digits must confirm the finer result. Agreement after rounding tests convergence on these inputs.

The study calls the original double precision Fortran routine directly, without interpolation. It takes nine of the 4,096 samples along each trajectory and both neighbors of each radial turn. The CSV distinguishes three sets of samples.

| Comparison | What the study does |
|---|---|
| `both` | Evaluate CUDA and the independent solver at the exact affine time returned by GeoKerr. Compare inverse radius, latitude variable, time and azimuth. Error in the Fortran affine time can affect these differences. |
| `cuda` | Test extra times near the camera, plus forward times on paths where GeoKerr supplied a backward grid. |
| `backward` | Retain the original negative times and coordinates separately. These samples cannot serve as forward inputs. |

For each common sample, the study also inverts the independent radius with Newton's method and checks the direction of motion. The columns containing `at_u` evaluate GeoKerr on its own terms. At fixed inverse radius they compare affine time, latitude variable, time and azimuth. Each comparison scores four dependent coordinates. The prescribed input never counts as a match. Signed zeros compare equal in this study.

### A100 results

The A100 run used CUDA 13 and GNU Fortran 13. Both independent integrations agreed after rounding. Of the 56 rays, 53 supplied positive affine times in increasing order. For the three outward paths at spins 0.9, 0.998 and 0.99999, the original routine returned negative times. The 27 selected samples on those paths remain in the CSV.

| Calculation | Coordinates tested | Exact after rounding | Within two ULPs |
|---|---:|---:|---:|
| CUDA at all 780 forward points | 3,120 | 3,120 | 3,120 |
| CUDA at 535 common points | 2,140 | 2,140 | 2,140 |
| Original GeoKerr at the same 535 affine times | 2,140 | 185 | 702 |
| Original GeoKerr at its 535 prescribed radii | 2,140 | 183 | 661 |

Most differences were small. At fixed inverse radius the original solver's median absolute error in azimuth was 2.22 × 10⁻¹⁵ radians. The largest reached 0.00139 radians for the plunging photon at spin 0.9 with Q just below 27. On the radial Schwarzschild path, the original solver returned μ = 0 instead of retaining μ = −0.6. The exact counts measure agreement with rounded binary64 values on this set of rays. They do not establish exactness for arbitrary inputs.

## What the validator saves

Each run has a directory under `runs/`. The manifest describes the grid and numerical tolerances. The ledger records the result of each case. When values disagree, `fail_windows/` holds the samples around the first mismatch.

## Integration

The validator calls the CUDA function `geokerr_complete_stream_cuda` and the Fortran function `geokerr_eval_lambda` in a shared library. It does not launch the batch executable. Each case recomputes the reference and retains all five arrays in memory until the comparison finishes.

## Build Requirements

- GCC with C99 support
- NVIDIA CUDA toolkit (nvcc)
- Existing GEOKERR CUDA implementation
- GNU Fortran with real128 support and sed for the extended precision build
