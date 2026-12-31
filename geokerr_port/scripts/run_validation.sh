#!/bin/bash

# Asks the original GeoKerr again where the photons of geodesic_inputs.dat came from. Then checks NullPath against its
# answers, and checks the CUDA integrals, endpoints and numerical trajectories. Stops with an error at the first check that fails.

set -e

cd "$(dirname "$0")/.."  # Go to geokerr_port root

./scripts/build.sh

cd validation/test_data
../../build/geodesic_batch
mv geodesic_outputs.dat geodesic_reference.dat
cd ../..

make -C .. run-geokerr
make test

echo ""
echo "NullPath agrees with GeoKerr, and the CUDA elliptic integrals agree with proven values."
echo "The CUDA endpoint and trajectory tests passed. Run make -C validation test for the full affine comparison."
