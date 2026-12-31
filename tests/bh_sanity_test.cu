#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <limits>
#include <cuda_runtime.h>

#include "../include/bh_common.h"
#include "../include/bh_types.h"
#include "../include/bh_schwarzschild.h"

// Link against the Schwarzschild implementation unit.
__global__ void precomputeGeodesicsKernel(float mass, const float* impact_parameters,
                                          float* deflection_angles, float* bending_angles,
                                          float* closest_approaches, int* ray_status, int num_rays);
GeodesicLookupTable* precomputeGeodesics(float mass, int num_rays);

// Solve the turning point cubic independently of the kernel. Centering it at
// r = 3M avoids cancellation when the two positive roots almost coincide.
static double reference_radius(double mass, double b) {
    const double gap = b * b - 27.0 * mass * mass;
    if (gap < 0.0) return 2.0 * mass; // captured
    double lo = 3.0 * mass, hi = b;
    for (int i = 0; i < 40; ++i) {
        const double r = 0.5 * (lo + hi);
        const double d = r - 3.0 * mass;
        // r^3 - b^2 (r - 2M) = (r - 3M)^2 (r + 6M) - (b^2 - 27 M^2) (r - 2M)
        if (d * d * (r + 6.0 * mass) > gap * (r - 2.0 * mass)) hi = r;
        else lo = r;
    }
    return 0.5 * (lo + hi);
}

int main() {
    int device_count = 0;
    cudaGetDeviceCount(&device_count);
    if (device_count <= 0) {
        std::puts("[skip] No CUDA device detected; skipping sanity test.");
        return 0; // skip without failure in non-GPU environments
    }

    cudaSetDevice(0);
    cudaDeviceProp prop{};
    cudaGetDeviceProperties(&prop, 0);
    std::printf("[info] GPU: %s (CC %d.%d)\n", prop.name, prop.major, prop.minor);

    // Parameters
    float mass = 10.0f;                   // solar masses (geometric units)
    int num_rays = 20000;                 // resolution for b scan

    if (const char* s = std::getenv("BH_MASS")) {
        char* end;
        mass = std::strtof(s, &end);
        if (end == s || *end || !std::isfinite(mass) || mass <= 0) {
            std::fprintf(stderr, "[fail] Invalid BH_MASS.\n");
            return 1;
        }
    }
    if (const char* s = std::getenv("BH_NUM_RAYS")) {
        char* end;
        errno = 0;
        const long n = std::strtol(s, &end, 10);
        if (end == s || *end || errno == ERANGE || n < 2 || n > INT_MAX) {
            std::fprintf(stderr, "[fail] Invalid BH_NUM_RAYS.\n");
            return 1;
        }
        num_rays = std::max(1024, static_cast<int>(n));
    }

    std::printf("[info] mass=%.3f, rays=%d\n", mass, num_rays);
    const float Rs = SCHWARZSCHILD_MULTIPLIER * mass;
    const float bcrit_theory = bh_bcrit_from_Rs(Rs); // (3*sqrt(3)/2) * Rs

    GeodesicLookupTable* table = precomputeGeodesics(mass, num_rays);
    if (!table) {
        std::fprintf(stderr, "[fail] Geodesic precompute failed.\n");
        return 1;
    }

    auto release_table = [&]() {
        delete[] table->impact_parameters;
        delete[] table->deflection_angles;
        delete[] table->closest_approaches;
        delete[] table->bending_angles;
        delete[] table->ray_status;
        delete table;
    };

    // Find the transition around b_crit: last non-escaped, first escaped
    int idx_escape = -1;
    int idx_last_non_esc = -1;
    for (int i = 0; i < table->num_entries; ++i) {
        if (table->ray_status[i] == 0) { idx_escape = i; break; }
        idx_last_non_esc = i;
    }
    if (idx_escape < 0 || idx_last_non_esc < 0) {
        release_table();
        std::fprintf(stderr, "[fail] Could not bracket b_crit — check ray_status coverage.\n");
        return 1;
    }

    float bL = table->impact_parameters[idx_last_non_esc];
    float bR = table->impact_parameters[idx_escape];

    // Refine b_crit by bisection using the same CUDA kernel on a single ray
    auto classify_one = [&](float b, float mass, int& status_out, float& rmin_out) {
        float* d_b = nullptr; float* d_defl = nullptr; float* d_bend = nullptr; float* d_rmin = nullptr; int* d_stat = nullptr;
        BH_CUDA_CHECK(cudaMalloc(&d_b, sizeof(float)));
        BH_CUDA_CHECK(cudaMalloc(&d_defl, sizeof(float)));
        BH_CUDA_CHECK(cudaMalloc(&d_bend, sizeof(float)));
        BH_CUDA_CHECK(cudaMalloc(&d_rmin, sizeof(float)));
        BH_CUDA_CHECK(cudaMalloc(&d_stat, sizeof(int)));
        BH_CUDA_CHECK(cudaMemcpy(d_b, &b, sizeof(float), cudaMemcpyHostToDevice));
        precomputeGeodesicsKernel<<<1,1>>>(mass, d_b, d_defl, d_bend, d_rmin, d_stat, 1);
        BH_CUDA_CHECK(cudaGetLastError());
        BH_CUDA_CHECK(cudaDeviceSynchronize());
        int st = 0; float rmin = 0.0f;
        BH_CUDA_CHECK(cudaMemcpy(&st, d_stat, sizeof(int), cudaMemcpyDeviceToHost));
        BH_CUDA_CHECK(cudaMemcpy(&rmin, d_rmin, sizeof(float), cudaMemcpyDeviceToHost));
        BH_CUDA_CHECK(cudaFree(d_b));
        BH_CUDA_CHECK(cudaFree(d_defl));
        BH_CUDA_CHECK(cudaFree(d_bend));
        BH_CUDA_CHECK(cudaFree(d_rmin));
        BH_CUDA_CHECK(cudaFree(d_stat));
        status_out = st; rmin_out = rmin;
    };

    float refined_rmin = table->closest_approaches[idx_escape];
    for (int it = 0; it < 18; ++it) {
        float bM = bL + 0.5f * (bR - bL);
        int st = 3; float rmin_tmp = 0.0f;
        classify_one(bM, mass, st, rmin_tmp);
        if (st == 0) { bR = bM; refined_rmin = rmin_tmp; }
        else { bL = bM; }
    }
    const float bcrit_est = bL + 0.5f * (bR - bL);
    float b_rel_err = fabsf(bcrit_est - bcrit_theory) / bcrit_theory;

    // Each returned radius belongs to the exact b sent to the GPU. In particular,
    // refined_rmin belongs to the escaping endpoint bR, not the bracket midpoint.
    auto radius_error = [mass](float b, float radius) {
        if (!std::isfinite(b) || !std::isfinite(radius)) return std::numeric_limits<double>::infinity();
        return std::fabs(radius / reference_radius(mass, b) - 1.0);
    };
    double max_radius_error = radius_error(bR, refined_rmin);
    for (int i = 0; i < table->num_entries; ++i) {
        const double error = radius_error(table->impact_parameters[i], table->closest_approaches[i]);
        max_radius_error = std::max(max_radius_error, error);
    }
    constexpr double radius_tolerance = std::numeric_limits<float>::epsilon();
    bool ok_b = b_rel_err <= 0.05f;   // 5% tolerance

    std::printf("[check] b_crit est=%.6f (%.6f M), theory=%.6f (%.6f M), rel_err=%.3f\n",
                bcrit_est, bcrit_est / mass, bcrit_theory, bcrit_theory / mass, b_rel_err);
    std::printf("[check] r_min at b=%.9g: kernel=%.9g, cubic=%.9g, max relative error over all rays=%.3e\n",
                bR, refined_rmin, reference_radius(mass, bR), max_radius_error);

    // Monotonicity checks
    int violations_rmin = 0;
    for (int i = 1; i < table->num_entries; ++i) {
        float prev = table->closest_approaches[i - 1];
        float curr = table->closest_approaches[i];
        // allow tiny numerical jitter relative to Rs
        if (curr + 1e-3f * Rs < prev) violations_rmin++;
    }

    int violations_defl = 0;
    int samples_defl = 0;
    for (int i = idx_escape + 1; i < table->num_entries; ++i) {
        // For escaping rays, |deflection| should not increase with larger b
        if (table->ray_status[i] != 0 || table->ray_status[i - 1] != 0) continue;
        float prev = fabsf(table->deflection_angles[i - 1]);
        float curr = fabsf(table->deflection_angles[i]);
        samples_defl++;
        if (curr > prev + 1e-3f) violations_defl++;
    }
    int allowed_rmin = (int)(0.005f * table->num_entries) + 1; // 0.5% slack
    int allowed_defl = (int)(0.01f * fmaxf(1, samples_defl)) + 1; // 1% slack

    bool ok_rmin = violations_rmin <= allowed_rmin;
    bool ok_defl = violations_defl <= allowed_defl;

    std::printf("[check] r_min monotonic non-decreasing vs b: violations=%d (allowed %d)\n", violations_rmin, allowed_rmin);
    std::printf("[check] |deflection| monotonic non-increasing for escaping rays: violations=%d (allowed %d)\n", violations_defl, allowed_defl);

    release_table();

    if (ok_b && max_radius_error <= radius_tolerance && ok_rmin && ok_defl) {
        std::puts("[pass] Schwarzschild sanity checks within tolerance.");
        return 0;
    }

    if (!ok_b) std::fprintf(stderr, "[fail] b_crit relative error > 5%%.\n");
    if (max_radius_error > radius_tolerance) std::fprintf(stderr, "[fail] r_min relative error > %.3e.\n", radius_tolerance);
    if (!ok_rmin) std::fprintf(stderr, "[fail] r_min not monotonic vs b beyond slack.\n");
    if (!ok_defl) std::fprintf(stderr, "[fail] |deflection| not monotonic vs b for escaping rays.\n");
    return 1;
}
