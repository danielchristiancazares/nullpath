# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is an unfinished CUDA port of the GeoKerr FORTRAN code for semi-analytic Kerr geodesic computation. See `README.md` for the scope of each numerical test and the limits of the stream sampler. NullPath's renderer uses nothing from the port.

## Build Commands

### Primary Build System
```bash
make all          # Build both FORTRAN reference and CUDA implementations
make fortran      # Build FORTRAN reference implementations only
make cuda         # Build CUDA implementations only
make clean        # Clean all build artifacts
make help         # Show available targets
```

### Build Scripts
```bash
./scripts/build.sh       # Build FORTRAN reference implementations
make validate            # Run CUDA Carlson validation tests
```

### Validation and Testing
```bash
./scripts/run_validation.sh    # Ask the original GeoKerr again, check NullPath and the elliptic integrals
make test                      # Check elliptic integrals, endpoints and numerical trajectories
```

### Key Executables (built in `build/` directory)
- `carlson_validator` - Validates CUDA Carlson elliptic integral implementation
- `geokerr_validation`, `geokerr_final_validation`, `geokerr_compare` - Compare the three CUDA geodesic solvers with GeoKerr's answers. The first two check initially inward rays and the third checks final latitudes
- `blackhole_raytracer` - Outline of a ray tracer that calls no solver
- `elliptic_batch`/`geodesic_batch` - FORTRAN reference implementations

## Architecture Overview

### Core Components

**FORTRAN Reference (`reference/`)**
- `geokerr_original.f` - Original Dexter & Agol (2009) implementation
- `geokerr_batch.f`/`geodesic_batch.f` - Batch processing wrappers for validation

**CUDA Implementation (`cuda/`)**
- `carlson_elliptic.cu` - Carlson elliptic integrals (RF, RC, RD, RJ)
- `carlson_combined.cu` - Combined validator for elliptic integrals
- `geokerr_cuda.cu`, `geokerr_improved.cu`, `geokerr_complete.cu` - Numerical geodesic solvers and a latitude endpoint solver
- `blackhole_raytracer.cu` - Outline of a ray tracer that calls no solver

**Validation Infrastructure (`validation/`)**
- Reference datasets: `elliptic_reference.dat` (5000 proven values), `geodesic_reference.dat` (384 photons, answered by the original GeoKerr)
- Test input files: `elliptic_inputs.dat`, `geodesic_inputs.dat`

### Key Design Patterns

**Dual-Precision Architecture**: All CUDA kernels use double precision (`-fdefault-real-8` for FORTRAN, `double` for CUDA) to achieve ~1e-12 relative error targets.

**Validation-First Development**: Each component has corresponding reference implementation and validation suite. A validator must compare with a reference value and exit with an error on a mismatch. A calculation that returns some number has not passed.

**Modular Elliptic Integration**: Carlson elliptic integrals (RF, RC, RD, RJ) are implemented as separate device functions, reusable across geodesic solvers.

## Performance Targets & Status

- **Elliptic Integrals**: all 5000 test values within 1e-12 of proven ones
- **Geodesic Accuracy**: target 1e-10 relative error, not met by any solver
- **Ray Tracing Performance**: not measured, because no ray tracer calls a solver

## Development Workflow

1. **Reference Implementation**: Always start with FORTRAN reference using `make fortran`
2. **Reference Values**: `make_elliptic_reference.py` and `geodesic_batch` write them
3. **CUDA Implementation**: Implement in `cuda/` directory following existing patterns
4. **Validation**: Create corresponding validator (e.g., `carlson_validator`)
5. **Integration**: Add to main Makefile and test with `make validate`

## Compiler Requirements

- **CUDA**: nvcc with `-arch=sm_89 -std=c++17 -O3` (`make SM=…` for another GPU)
- **FORTRAN**: gfortran with `-O3 -fdefault-real-8 -fdefault-double-8 -ffixed-line-length-132`
- Alternative FORTRAN compilers: f77, ifort (auto-detected by build scripts)

## Key References

- Dexter & Agol (2009): "A Fast New Public Code for Computing Photon Orbits in a Kerr Spacetime"
- Carlson (1995): "Numerical computation of real or complex elliptic integrals"
- Original geokerr: https://faculty.washington.edu/agol/geokerr/