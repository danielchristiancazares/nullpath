# GEOKERR CUDA PORT PROJECT

An unfinished CUDA port of GeoKerr (Dexter & Agol 2009). GeoKerr finds the path of light around a spinning black hole from elliptic integrals instead of many small steps.

NullPath's renderer uses nothing from the port. It uses the original GeoKerr as an outside check: `make run-geokerr` in the main folder.

## Status

| Part | State |
|---|---|
| Original GeoKerr in `reference/geokerr_original.f` | The renderer agrees with its 384 capture and sky checks. The independent study below also checks coordinates and affine times on a separate set of rays. |
| Elliptic integrals in `cuda/carlson_elliptic.cu` | All 15,005 checks pass, including 5,000 reference values, scaled arguments and special cases. |
| Numerical geodesics in `cuda/geokerr_cuda.cu` and `geokerr_improved.cu` | Both trace inward rays with nonnegative initial polar velocity in μ. Each agrees with GeoKerr on 64 captures, 160 radial turns and all 160 sky directions to 0.001 radian. |
| Endpoint solver in `cuda/geokerr_complete.cu` | Computes Mino time and final latitude. Tests cover all eight orbit classes, unreachable paths and 288 sky latitudes. This solver does not compute sky azimuth. |
| Mino time: `cuda/mino_time_cuda.cu` | Unfinished. There are no reference values to check it with. |
| Ray tracers: `cuda/blackhole_raytracer.cu`, `geokerr_ray_tracer.cu` | Outlines that call no solver. In the first every ray falls into the hole, in the second every ray escapes. |
| `validation/`: gkval | CUDA integrates to each requested affine time. The Fortran wrapper interpolates at those times. The validation directory can build both the original FP64 reference and a more precise reference. The original FP64 calculation can differ by more than two ULPs. |

## Checks

```bash
make validate         # Carlson elliptic integrals
make compare          # Orbit classes, Mino times and latitudes
make accuracy         # Independent Hamiltonian study of 56 rays on Linux with Python and mpmath
make directions       # Inward motion, radial turns, captures and sky directions
make test             # All three checks above
make reference-data   # Regenerate reference photon data with Fortran and run the checks
make cuda             # Build all CUDA programs
make -C validation test    # Compare all five fields on two grids
make -C validation native  # Also build the original FP64 comparison
```

Run these commands in this directory. Set `SM` for your GPU, for example `make SM=90 test` for an H100. The separate validation directory tests sampling and how the comparison tool records the first mismatch.

The [accuracy study](validation/README.md#independent-accuracy-study) evaluates the original double precision routine directly. It also checks the CUDA affine solver over all eight orbit classes, including rays on either side of the capture boundary. This study uses neither interpolation nor the modified Fortran build.

## Test Data

In `validation/test_data/`:
- `elliptic_inputs.dat` and `elliptic_reference.dat`: arguments of the elliptic integrals and proven values. `make_elliptic_reference.py` writes the values.
- `geodesic_inputs.dat` and `geodesic_reference.dat`: photons, written by `make_geodesic_inputs.py`, and GeoKerr's answers, written by `reference/geodesic_batch.f`.
- `mino_time_inputs.dat`: cases without reference values.

## References

- Dexter & Agol (2009): "A Fast New Public Code for Computing Photon Orbits in a Kerr Spacetime"
- Carlson (1995): "Numerical computation of real or complex elliptic integrals"
- Original geokerr: https://faculty.washington.edu/agol/geokerr/
