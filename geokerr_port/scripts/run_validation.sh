#!/bin/bash

# Asks the original GeoKerr again where the photons of geodesic_inputs.dat came from. Then checks NullPath against its
# answers, and the CUDA elliptic integrals against proven values. Stops with an error at the first check that fails.

set -e

cd "$(dirname "$0")/.."  # Go to geokerr_port root

./scripts/build.sh

cd validation/test_data
../../build/geodesic_batch
mv geodesic_outputs.dat geodesic_reference.dat
cd ../..

make -C .. run-geokerr
make validate

echo ""
echo "NullPath agrees with GeoKerr, and the CUDA elliptic integrals agree with proven values."
echo "The CUDA geodesic solvers were not checked. They are unfinished and wrong: see README.md."
