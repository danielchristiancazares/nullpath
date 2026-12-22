// schwarzschild_blackhole.cu
// NullPath — Schwarzschild Null‑Geodesic Tracer (CUDA)
// Compile: nvcc -O3 -arch=sm_89 schwarzschild_blackhole.cu -o bin/nullpath

#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <chrono>
#include <cstring>
#include <cstdlib>

// Centralized constants and shared types
#include "include/bh_common.h"
#include "include/bh_types.h"
#include "include/bh_schwarzschild.h"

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
    bending_angles[idx] = (float)orbit.alpha; // pi was subtracted in FP64: weak bending keeps every float digit
    closest_approaches[idx] = (float)orbit.r_min;
    ray_status[idx] = (int)orbit.status;
}

// Host function to precompute geodesic lookup table
GeodesicLookupTable* precomputeGeodesics(float mass, int num_rays) {
    printf("Precomputing %d geodesics for black hole mass %.2f...\n", num_rays, mass);
    if (num_rays < 2) {
        std::fprintf(stderr, "num_rays must be >= 2.\n");
        return nullptr;
    }
    // Reference values for comparison and GeoKerr alignment
    const float Rs = SCHWARZSCHILD_MULTIPLIER * mass;
    const float bcrit_Rs = bh_bcrit_from_Rs(Rs);
    const float bcrit_M  = bcrit_Rs / mass; // in units of M
    printf("[ref] r_ph = %.6f (%.3f Rs), b_crit = %.6f (%.6f M)\n",
           bh_r_ph(Rs), BH_PHOTON_SPHERE_MULTIPLIER, bcrit_Rs, bcrit_M);
    
    // Allocate host memory
    GeodesicLookupTable* table = new GeodesicLookupTable();
    table->mass = mass;
    table->num_entries = num_rays;
    
    std::vector<float> h_impact_params(num_rays);
    std::vector<float> h_deflection_angles(num_rays);
    std::vector<float> h_closest_approaches(num_rays);
    std::vector<float> h_bending_angles(num_rays);
    std::vector<int> h_ray_status(num_rays);
    
    // Generate impact parameter range
    float b_min = 0.30f * bcrit_Rs;   // Focus resolution around the critical region
    float b_max = 20.0f * bcrit_Rs;   // Still spans far field
    if (const char* bmin_env = std::getenv("BH_B_MIN_RS")) {
        float v = strtof(bmin_env, nullptr); if (v > 0.f) b_min = v * Rs;
    }
    if (const char* bmax_env = std::getenv("BH_B_MAX_RS")) {
        float v = strtof(bmax_env, nullptr); if (v > 0.f) b_max = v * Rs;
    }
    if (b_min >= b_max) { b_min = Rs; b_max = 50.0f * Rs; }
    
    for (int i = 0; i < num_rays; i++) {
        float t = (float)i / (num_rays - 1);
        // Logarithmic spacing for better resolution near critical values
        h_impact_params[i] = b_min * powf(b_max / b_min, t);
    }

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
    if (err) { fprintf(stderr, "cudaMalloc d_impact_params failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }
    err = cudaMalloc(&d_deflection_angles, num_rays * sizeof(float));
    if (err) { fprintf(stderr, "cudaMalloc d_deflection_angles failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }
    err = cudaMalloc(&d_closest_approaches, num_rays * sizeof(float));
    if (err) { fprintf(stderr, "cudaMalloc d_closest_approaches failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }
    err = cudaMalloc(&d_bending_angles, num_rays * sizeof(float));
    if (err) { fprintf(stderr, "cudaMalloc d_bending_angles failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }
    err = cudaMalloc(&d_ray_status, num_rays * sizeof(int));
    if (err) { fprintf(stderr, "cudaMalloc d_ray_status failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }

    // Copy input data to device
    err = cudaMemcpy(d_impact_params, h_impact_params.data(), num_rays * sizeof(float), cudaMemcpyHostToDevice);
    if (err) { fprintf(stderr, "cudaMemcpy H2D impact_params failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }
    
    // Launch kernel
    int block_size = 256;
    int num_blocks = (num_rays + block_size - 1) / block_size;
    
    precomputeGeodesicsKernel<<<num_blocks, block_size>>>(
        mass, d_impact_params, d_deflection_angles, d_bending_angles, d_closest_approaches,
        d_ray_status, num_rays);
    
    // Check for launch errors and synchronize
    cudaError_t launch_err = cudaGetLastError();
    if (launch_err != cudaSuccess) {
        fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(launch_err));
        cleanup_device(); delete table; return nullptr;
    }

    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        fprintf(stderr, "Kernel execution failed: %s\n", cudaGetErrorString(err));
        cleanup_device(); delete table; return nullptr;
    }
    
    // Copy results back to host
    err = cudaMemcpy(h_deflection_angles.data(), d_deflection_angles, num_rays * sizeof(float), cudaMemcpyDeviceToHost);
    if (err) { fprintf(stderr, "cudaMemcpy D2H deflection_angles failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }
    err = cudaMemcpy(h_bending_angles.data(), d_bending_angles, num_rays * sizeof(float), cudaMemcpyDeviceToHost);
    if (err) { fprintf(stderr, "cudaMemcpy D2H bending_angles failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }
    err = cudaMemcpy(h_closest_approaches.data(), d_closest_approaches, num_rays * sizeof(float), cudaMemcpyDeviceToHost);
    if (err) { fprintf(stderr, "cudaMemcpy D2H closest_approaches failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }
    err = cudaMemcpy(h_ray_status.data(), d_ray_status, num_rays * sizeof(int), cudaMemcpyDeviceToHost);
    if (err) { fprintf(stderr, "cudaMemcpy D2H ray_status failed: %s\n", cudaGetErrorString(err)); cleanup_device(); delete table; return nullptr; }
    
    // Allocate and copy final results
    table->impact_parameters = new float[num_rays];
    table->deflection_angles = new float[num_rays];
    table->closest_approaches = new float[num_rays]; 
    table->bending_angles = new float[num_rays];
    table->ray_status = new int[num_rays];
    
    memcpy(table->impact_parameters, h_impact_params.data(), num_rays * sizeof(float));
    memcpy(table->deflection_angles, h_deflection_angles.data(), num_rays * sizeof(float));
    memcpy(table->closest_approaches, h_closest_approaches.data(), num_rays * sizeof(float));
    memcpy(table->bending_angles, h_bending_angles.data(), num_rays * sizeof(float));
    memcpy(table->ray_status, h_ray_status.data(), num_rays * sizeof(int));
    
    // Clean up device memory
    cleanup_device();
    
    printf("Geodesic precomputation complete!\n");
    return table;
}

// Simple test program
#ifndef BLACKHOLE_NO_MAIN
int main() {
    printf("NullPath — CUDA null-geodesic tracer (Schwarzschild)\n");
    printf("====================================================\n");
    
    // Initialize CUDA
    BH_CUDA_CHECK(cudaSetDevice(0));
    
    // Print device info
    cudaDeviceProp prop;
    BH_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Using GPU: %s\n", prop.name);
    printf("CUDA Cores (approx): ~%d\n", prop.multiProcessorCount * 128);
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
