#pragma once

#include "geokerr_motion.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>

namespace geokerr_motion {

// Each column contains n consecutive doubles. The first six hold the
// initial data and the last four receive the coordinates at the endpoint.
template<Method method>
__global__ void trace_batch(double* columns, size_t n, int steps, double target) {
    const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const auto result = trace<method>(
        columns[n+i], columns[2*n+i], columns[i], columns[3*n+i],
        columns[4*n+i], columns[5*n+i], target, steps, {1, 1});
    columns[6*n+i] = result.r;
    columns[7*n+i] = result.mu;
    columns[8*n+i] = result.phi;
    columns[9*n+i] = result.t;
}

struct Batch {
    const double* inputs[6];
    double* outputs[4];
    int count, steps;
    double target;

    template<Method method>
    void solve() const {
        if (count <= 0) return;
        const size_t n = count;
        double* columns = nullptr;
        auto run = [&]() -> cudaError_t {
            for (auto input : inputs) if (!input) return cudaErrorInvalidValue;
            for (auto output : outputs) if (!output) return cudaErrorInvalidValue;
            cudaError_t status = cudaMalloc(&columns, 10*n*sizeof(double));
            if (status != cudaSuccess) return status;
            for (int i = 0; i < 6; ++i) {
                status = cudaMemcpy(columns+i*n, inputs[i], n*sizeof(double), cudaMemcpyHostToDevice);
                if (status != cudaSuccess) return status;
            }
            trace_batch<method><<<(n+255)/256, 256>>>(columns, n, steps, target);
            status = cudaGetLastError();
            if (status != cudaSuccess) return status;
            for (int i = 0; i < 4; ++i) {
                status = cudaMemcpy(outputs[i], columns+(6+i)*n, n*sizeof(double), cudaMemcpyDeviceToHost);
                if (status != cudaSuccess) return status;
            }
            return cudaSuccess;
        };
        const cudaError_t status = run();
        if (columns) cudaFree(columns);
        if (status != cudaSuccess) {
            // Neither exported C function returns a status. Invalidate every
            // output even if an earlier column had already been transferred.
            std::fprintf(stderr, "GeoKerr batch failed: %s\n", cudaGetErrorString(status));
            for (auto output : outputs) if (output) std::fill_n(output, n, NAN);
        }
    }
};

} // namespace geokerr_motion
