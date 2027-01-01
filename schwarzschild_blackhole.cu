// schwarzschild_blackhole.cu
// NullPath — Schwarzschild Null‑Geodesic Tracer (CUDA)
// Compile: nvcc -O3 -arch=sm_89 schwarzschild_blackhole.cu -o bin/nullpath

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <memory>
#include <limits>
#include <new>
#include <chrono>
#include <cstdlib>
#include <cerrno>
#include <cstring>
#include <stdexcept>

// Centralized constants and shared types
#include "include/bh_common.h"
#include "include/bh_types.h"
#include "include/bh_schwarzschild.h"
#include "include/bh_first_arrival.h"

// (Types moved to include/bh_types.h)

// Schwarzschild geodesics, integrated and closed form, live in include/bh_schwarzschild.h

// (GeodesicLookupTable moved to include/bh_types.h)

// CUDA kernel: fate, swept angle, bending angle and closest approach of photons from infinity.
// Every value is closed form (schwarzschild_orbit), so there is no step size, step limit or start radius.
__global__
void precomputeGeodesicsKernel(float mass, const float* impact_parameters,
                               float* deflection_angles, float* bending_angles, float* closest_approaches,
                               int* ray_status, int num_rays) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_rays) return;

    const SchwarzschildOrbit orbit = schwarzschild_orbit(mass, impact_parameters[idx]);
    deflection_angles[idx] = (float)orbit.dphi;
    bending_angles[idx] = (float)orbit.alpha; // retain weak bends even when dphi rounds to pi
    closest_approaches[idx] = (float)orbit.r_min;
    ray_status[idx] = (int)orbit.status;
}

// Overrides are measured in Schwarzschild radii. An unreadable bound
// must not silently change which rays the caller asked to sample.
static float impact_bound(const char* name, float fallback, float radius) {
    const char* text = std::getenv(name);
    if (!text) return fallback;
    char* end;
    const double value = std::strtod(text, &end) * radius;
    if (text == end || *end || !(value > 0 && value <= std::numeric_limits<float>::max())) return NAN;
    return static_cast<float>(value);
}

// Host function to precompute geodesic lookup table
GeodesicLookupTable* precomputeGeodesics(float mass, int num_rays) {
    printf("Precomputing %d geodesics for black hole mass %.2f...\n", num_rays, mass);
    if (num_rays < 2) {
        std::fprintf(stderr, "num_rays must be >= 2.\n");
        return nullptr;
    }
    if (!(mass > 0 && std::isfinite(mass))) {
        std::fprintf(stderr, "Expected a positive finite mass.\n");
        return nullptr;
    }
    // Reference values for comparison and GeoKerr alignment
    const float Rs = SCHWARZSCHILD_MULTIPLIER * mass;
    const float bcrit_Rs = bh_bcrit_from_Rs(Rs);
    const float bcrit_M  = bcrit_Rs / mass; // in units of M
    printf("[ref] r_ph = %.6f (%.3f Rs), b_crit = %.6f (%.6f M)\n",
           bh_r_ph(Rs), BH_PHOTON_SPHERE_MULTIPLIER, bcrit_Rs, bcrit_M);
    
    const float b_min = impact_bound("BH_B_MIN_RS", 0.30f * bcrit_Rs, Rs);
    const float b_max = impact_bound("BH_B_MAX_RS", 20.0f * bcrit_Rs, Rs);
    if (!(b_min > 0 && b_min < b_max && std::isfinite(b_max) && std::isfinite(bcrit_Rs))) {
        std::fprintf(stderr, "Expected finite bounds with 0 < BH_B_MIN_RS < BH_B_MAX_RS.\n");
        return nullptr;
    }

    // Allocate the output columns once. Keep ownership here until the
    // kernel and every transfer have completed.
    auto table = std::unique_ptr<GeodesicLookupTable>(new(std::nothrow) GeodesicLookupTable{});
    std::unique_ptr<float[]> h_impact_params(new(std::nothrow) float[num_rays]);
    std::unique_ptr<float[]> h_deflection_angles(new(std::nothrow) float[num_rays]);
    std::unique_ptr<float[]> h_closest_approaches(new(std::nothrow) float[num_rays]);
    std::unique_ptr<float[]> h_bending_angles(new(std::nothrow) float[num_rays]);
    std::unique_ptr<int[]> h_ray_status(new(std::nothrow) int[num_rays]);
    if (!table || !h_impact_params || !h_deflection_angles || !h_closest_approaches ||
        !h_bending_angles || !h_ray_status) {
        std::fprintf(stderr, "Could not allocate the host geodesic table.\n");
        return nullptr;
    }
    table->mass = mass;
    table->num_entries = num_rays;

    // The ratio can overflow float even when both endpoints are finite.
    const double ratio = static_cast<double>(b_max) / b_min;
    h_impact_params[0] = b_min;
    for (int i = 1; i < num_rays - 1; i++) {
        const double t = static_cast<double>(i) / (num_rays - 1);
        h_impact_params[i] = static_cast<float>(b_min * std::pow(ratio, t));
    }
    h_impact_params[num_rays-1] = b_max;

    // Allocate device memory
    float *d_impact_params = nullptr, *d_deflection_angles = nullptr, *d_closest_approaches = nullptr;
    float *d_bending_angles = nullptr;
    int *d_ray_status = nullptr;
    auto cleanup_device = [&]() {
        if (d_impact_params) cudaFree(d_impact_params);
        if (d_deflection_angles) cudaFree(d_deflection_angles);
        if (d_closest_approaches) cudaFree(d_closest_approaches);
        if (d_bending_angles) cudaFree(d_bending_angles);
        if (d_ray_status) cudaFree(d_ray_status);
    };

    cudaError_t err;
    err = cudaMalloc(&d_impact_params, num_rays * sizeof(float));
    if (err) { fprintf(stderr, "cudaMalloc d_impact_params failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }
    err = cudaMalloc(&d_deflection_angles, num_rays * sizeof(float));
    if (err) { fprintf(stderr, "cudaMalloc d_deflection_angles failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }
    err = cudaMalloc(&d_closest_approaches, num_rays * sizeof(float));
    if (err) { fprintf(stderr, "cudaMalloc d_closest_approaches failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }
    err = cudaMalloc(&d_bending_angles, num_rays * sizeof(float));
    if (err) { fprintf(stderr, "cudaMalloc d_bending_angles failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }
    err = cudaMalloc(&d_ray_status, num_rays * sizeof(int));
    if (err) { fprintf(stderr, "cudaMalloc d_ray_status failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }

    // Copy input data to device
    err = cudaMemcpy(d_impact_params, h_impact_params.get(), num_rays * sizeof(float), cudaMemcpyHostToDevice);
    if (err) { fprintf(stderr, "cudaMemcpy H2D impact_params failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }
    
    // Launch kernel
    int block_size = 256;
    int num_blocks = 1 + (num_rays - 1) / block_size;
    
    precomputeGeodesicsKernel<<<num_blocks, block_size>>>(
        mass, d_impact_params, d_deflection_angles, d_bending_angles, d_closest_approaches,
        d_ray_status, num_rays);
    
    // Check for launch errors and synchronize
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(launch_err));
        cleanup_device(); return nullptr;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel execution failed: %s\n", cudaGetErrorString(err));
        cleanup_device(); return nullptr;
    }
    
    // Copy results back to host
    err = cudaMemcpy(h_deflection_angles.get(), d_deflection_angles, num_rays * sizeof(float), cudaMemcpyDeviceToHost);
    if (err) { fprintf(stderr, "cudaMemcpy D2H deflection_angles failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }
    err = cudaMemcpy(h_bending_angles.get(), d_bending_angles, num_rays * sizeof(float), cudaMemcpyDeviceToHost);
    if (err) { fprintf(stderr, "cudaMemcpy D2H bending_angles failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }
    err = cudaMemcpy(h_closest_approaches.get(), d_closest_approaches, num_rays * sizeof(float), cudaMemcpyDeviceToHost);
    if (err) { fprintf(stderr, "cudaMemcpy D2H closest_approaches failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }
    err = cudaMemcpy(h_ray_status.get(), d_ray_status, num_rays * sizeof(int), cudaMemcpyDeviceToHost);
    if (err) { fprintf(stderr, "cudaMemcpy D2H ray_status failed: %s\n", cudaGetErrorString(err)); cleanup_device(); return nullptr; }

    table->impact_parameters = h_impact_params.release();
    table->deflection_angles = h_deflection_angles.release();
    table->closest_approaches = h_closest_approaches.release();
    table->bending_angles = h_bending_angles.release();
    table->ray_status = h_ray_status.release();

    // Clean up device memory
    cleanup_device();

    printf("Geodesic precomputation complete!\n");
    return table.release();
}

#ifndef BLACKHOLE_NO_MAIN
static double arrival_number(const char* text) {
    char* end;
    errno = 0;
    const double value = std::strtod(text, &end);
    if (text == end || *end || errno == ERANGE || !std::isfinite(value))
        throw std::invalid_argument("Expected a finite number.");
    return value;
}

// A single query uses the host version of the same functions tested on CUDA.
static void report_arrival(int argc, char** argv) {
    constexpr double radians = BH_PI_D / 180;
    if (argc == 3 && std::strcmp(argv[1], "--first-arrival") == 0) {
        const double separation = arrival_number(argv[2]);
        if (separation < 0 || separation > 180)
            throw std::invalid_argument("Separation must be between 0 and 180 degrees.");
        const auto ray = schwarzschild_first_arrival(separation * radians);
        std::printf("Schwarzschild first arrival from the past horizon to infinity\n"
                    "Separation %.15g deg, b/M=%.16g, delay/M=%.16g relative to the radial ray\n",
                    separation, ray.impact_over_M, ray.delay_over_M);
        return;
    }
    if (argc == 4 && std::strcmp(argv[1], "--kerr-arc") == 0) {
        const double spin = arrival_number(argv[2]), theta = arrival_number(argv[3]);
        if (spin == 0 || std::fabs(spin) >= 1)
            throw std::invalid_argument("The Kerr arc requires 0 < |a/M| < 1. Use a small spin.");
        if (theta < 60 || theta > 120)
            throw std::invalid_argument("Source colatitude must be between 60 and 120 degrees.");
        const auto arc = kerr_first_arrival_arc(spin, theta * radians);
        std::printf("Two earliest rays from the past Kerr horizon, leading terms for small |a/M|\n"
                    "a/M=%.12g, source colatitude %.12g deg, arc length=%.12g rad\n"
                    "Arrival time gradient jump, maximum/M=%.12g, integral/M=%.12g\n",
                    spin, theta, arc.length, arc.max_gradient_jump_over_M, arc.integrated_jump_over_M);
        return;
    }
    throw std::invalid_argument("Usage: nullpath [--first-arrival SEPARATION_DEG | --kerr-arc SPIN THETA_DEG]");
}

int main(int argc, char** argv) {
    if (argc > 1) {
        try {
            report_arrival(argc, argv);
            return 0;
        } catch (const std::invalid_argument& error) {
            std::fprintf(stderr, "%s\n", error.what());
            return 2;
        }
    }
    printf("NullPath — CUDA null-geodesic tracer (Schwarzschild)\n");
    printf("====================================================\n");
    
    // Initialize CUDA
    BH_CUDA_CHECK(cudaSetDevice(0));
    
    // Print device info
    cudaDeviceProp prop;
    BH_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Using GPU: %s\n", prop.name);
    printf("Streaming multiprocessors: %d\n", prop.multiProcessorCount);
    printf("Global Memory: %.1f GB\n", prop.totalGlobalMem / (1024.0*1024.0*1024.0));
    
    // Test parameters
    float black_hole_mass = 10.0f; // Solar masses
    int num_geodesics = 100000;    // default resolution
    
    // Precompute geodesics
    auto start = std::chrono::high_resolution_clock::now();
    GeodesicLookupTable* table = precomputeGeodesics(black_hole_mass, num_geodesics);
    if (!table) return 1; // it has already said why
    auto end = std::chrono::high_resolution_clock::now();
    
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    printf("Precomputation took %lld ms\n", (long long)duration.count());
    
    // Analysis results
    int captured = 0, escaped = 0;
    for (int i = 0; i < num_geodesics; i++) {
        switch (table->ray_status[i]) {
            case 0: escaped++; break;
            case 1: captured++; break;
        }
    }
    
    printf("\nResults for mass %.2f solar masses:\n", black_hole_mass);
    printf("Escaped rays: %d (%.1f%%)\n", escaped, 100.0f * escaped / num_geodesics);
    printf("Captured rays: %d (%.1f%%)\n", captured, 100.0f * captured / num_geodesics);
    
    // Clean up
    delete[] table->impact_parameters;
    delete[] table->deflection_angles;
    delete[] table->closest_approaches;
    delete[] table->bending_angles;
    delete[] table->ray_status;
    delete table;
    
    return 0;
}
#endif // BLACKHOLE_NO_MAIN
