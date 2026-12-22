# GEOKERR CUDA PORT PROJECT

An unfinished CUDA port of GeoKerr (Dexter & Agol 2009). GeoKerr finds the path of light around a spinning black hole from elliptic integrals instead of many small steps.

NullPath's renderer uses nothing from the port. It uses the original GeoKerr as an outside check: `make run-geokerr` in the main folder.

## Status

| Part | State |
|---|---|
| Original GeoKerr: `reference/geokerr_original.f` | Works. Its answers for 384 photons are in `validation/test_data/geodesic_reference.dat`, and NullPath agrees with them. |
| Elliptic integrals: `cuda/carlson_elliptic.cu` | Right. All 5,000 test values are within 1e-12 of proven ones. |
| Geodesic solvers: `cuda/geokerr_cuda.cu`, `geokerr_improved.cu`, `geokerr_complete.cu` | Unfinished and wrong. The first two miss all 112 photons they are tested with, the third misses 239 of 288. |
| Mino time: `cuda/mino_time_cuda.cu` | Unfinished. There are no reference values to check it with. |
| Ray tracers: `cuda/blackhole_raytracer.cu`, `geokerr_ray_tracer.cu` | Outlines that call no solver. In the first every ray falls into the hole, in the second every ray escapes. |
| `validation/`: gkval | Compares one path from `geokerr_complete.cu` with GeoKerr. All three recorded runs stopped at a mismatch. |

## Checks

```bash
make validate         # CUDA elliptic integrals against proven values
make reference-data   # asks GeoKerr again (needs a FORTRAN compiler), then checks NullPath and the elliptic integrals
make cuda             # builds the port and the programs below
cd build
./geokerr_validation        # geokerr_cuda.cu against GeoKerr
./geokerr_final_validation  # geokerr_improved.cu against GeoKerr
./geokerr_compare           # geokerr_complete.cu against GeoKerr
```

The last three fail until the solvers are finished.

## Test Data

In `validation/test_data/`:
- `elliptic_inputs.dat` and `elliptic_reference.dat`: arguments of the elliptic integrals and proven values. `make_elliptic_reference.py` writes the values.
- `geodesic_inputs.dat` and `geodesic_reference.dat`: photons, written by `make_geodesic_inputs.py`, and GeoKerr's answers, written by `reference/geodesic_batch.f`.
- `mino_time_inputs.dat`: cases without reference values.

## References

- Dexter & Agol (2009): "A Fast New Public Code for Computing Photon Orbits in a Kerr Spacetime"
- Carlson (1995): "Numerical computation of real or complex elliptic integrals"
- Original geokerr: https://faculty.washington.edu/agol/geokerr/
