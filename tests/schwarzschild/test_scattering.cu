// Check scattering against proven values, exact integer arithmetic and scale invariance.
// Check first arrivals separately against high precision quadrature.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "nullpath/common.h"
#include "nullpath/geodesic_types.h"
#include "nullpath/schwarzschild.h"
#include "nullpath/first_arrival.h"

__global__ void precomputeGeodesicsKernel(float mass, const float* impact_parameters,
                                          float* deflection_angles, float* bending_angles,
                                          float* closest_approaches, int* ray_status, int num_rays);

struct GoldenRow { float M, b; int escapes; double dphi, alpha, r_min; };
#include "fixtures/schwarzschild_scattering.h"

static const double ANGLE_TOL = 2e-14;  // radians, FP64
static const double RADIUS_TOL = 2e-15; // relative, FP64
static const int FLOAT_TOL = 1;         // float steps, in the stored table

__global__ void orbitKernel(const GoldenRow* rows, SchwarzschildOrbit* out, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = schwarzschild_orbit(rows[i].M, rows[i].b);
}

struct Table { std::vector<float> dphi, alpha, r_min; std::vector<int> status; };

static Table run_kernel(float M, const std::vector<float>& b) {
    const int n = (int)b.size();
    Table t{std::vector<float>(n), std::vector<float>(n), std::vector<float>(n), std::vector<int>(n)};
    float* d; int* s; // d holds b, dphi, alpha, r_min back to back
    BH_CUDA_CHECK(cudaMalloc(&d, 4 * n * sizeof(float)));
    BH_CUDA_CHECK(cudaMalloc(&s, n * sizeof(int)));
    BH_CUDA_CHECK(cudaMemcpy(d, b.data(), n * sizeof(float), cudaMemcpyHostToDevice));
    precomputeGeodesicsKernel<<<(n + 255) / 256, 256>>>(M, d, d + n, d + 2 * n, d + 3 * n, s, n);
    BH_CUDA_CHECK(cudaGetLastError());
    BH_CUDA_CHECK(cudaDeviceSynchronize());
    BH_CUDA_CHECK(cudaMemcpy(t.dphi.data(), d + n, n * sizeof(float), cudaMemcpyDeviceToHost));
    BH_CUDA_CHECK(cudaMemcpy(t.alpha.data(), d + 2 * n, n * sizeof(float), cudaMemcpyDeviceToHost));
    BH_CUDA_CHECK(cudaMemcpy(t.r_min.data(), d + 3 * n, n * sizeof(float), cudaMemcpyDeviceToHost));
    BH_CUDA_CHECK(cudaMemcpy(t.status.data(), s, n * sizeof(int), cudaMemcpyDeviceToHost));
    BH_CUDA_CHECK(cudaFree(d));
    BH_CUDA_CHECK(cudaFree(s));
    return t;
}

static int32_t bits(float x) { int32_t i; std::memcpy(&i, &x, 4); return i; }
static float from_bits(int32_t i) { float x; std::memcpy(&x, &i, 4); return x; }
static int64_t steps(float a, float b) { // float32 steps between two values; both NaN counts as equal
    return std::isnan(a) && std::isnan(b) ? 0 : std::isnan(a) || std::isnan(b) ? INT32_MAX : std::llabs((int64_t)bits(a) - bits(b));
}

// Exact fate near b_crit: a float is a 24-bit integer times a power of two, so both sides fit in int64.
static int true_status(float M, float b) {
    int em, eb;
    const int64_t m = (int64_t)std::ldexp(std::frexp(M, &em), 24), n = (int64_t)std::ldexp(std::frexp(b, &eb), 24);
    if (eb - em < 0 || eb - em > 5) std::abort();
    return ((n * n) << (2 * (eb - em))) > 27 * m * m ? 0 : 1;
}

static int failed = 0;
static void verdict(bool ok, const char* what) {
    std::printf("[%s] %s\n", ok ? "pass" : "FAIL", what);
    failed += !ok;
}

struct ArrivalGrid {
    SchwarzschildArrival rays[181];
    KerrArrivalArc equator, south;
};

__global__ void arrivalKernel(ArrivalGrid* grid) {
    const int degrees = threadIdx.x;
    grid->rays[degrees] = schwarzschild_first_arrival(degrees * (BH_PI_D / 180));
    if (degrees == 0) {
        grid->equator = kerr_first_arrival_arc(0.01, BH_PI_D / 2);
        grid->south = kerr_first_arrival_arc(-0.02, 2 * BH_PI_D / 3);
    }
}

static void check_arrivals() {
    ArrivalGrid *device, grid;
    BH_CUDA_CHECK(cudaMalloc(&device, sizeof(grid)));
    arrivalKernel<<<1, 181>>>(device);
    BH_CUDA_CHECK(cudaGetLastError());
    BH_CUDA_CHECK(cudaMemcpy(&grid, device, sizeof(grid), cudaMemcpyDeviceToHost));
    BH_CUDA_CHECK(cudaFree(device));

    // For x=M/r in [0,1/2], s=sqrt(1-b^2*x^2*(1-2*x)). Independently
    // invert integral b/s dx, then integrate b^2/(s*(1+s)) and 1/s^3
    // with 55 decimal digits. b here is in units of M.
    const struct { int degrees; double impact, delay, slope; } reference[] = {
        {0, 0, 0, 0.5},
        {1, 0.034906141997110698, 0.00030461548664020562, 0.50001903893394775},
        {90, 2.8476963313950621, 2.3483218232539583, 0.67886335611497798},
        {120, 3.5391462442088770, 4.0274189146268096, 0.85740529503695073},
        {180, 4.4572804181266542, 8.2650227635892434, 1.6268310812986671}
    };
    int wrong = 0;
    for (const auto& ref : reference) {
        const auto host = schwarzschild_first_arrival(ref.degrees * (BH_PI_D / 180));
        for (const auto& ray : {host, grid.rays[ref.degrees]}) {
            wrong += !(std::abs(ray.impact_over_M - ref.impact) <= 5e-15 * ref.impact &&
                       std::abs(ray.delay_over_M - ref.delay) <= 5e-15 * ref.delay &&
                       std::abs(ray.sweep_derivative - ref.slope) <= 5e-15 * ref.slope);
        }
    }
    verdict(wrong == 0, "Schwarzschild first arrivals on CPU and GPU, impact parameter, delay and angular derivative");

    // Reverse each ray. The existing elliptic integral must give the same
    // sweep from infinity to the horizon. Even the semicircle is captured.
    wrong = 0;
    for (int i = 0; i <= 180; ++i) {
        const auto orbit = schwarzschild_orbit(1, grid.rays[i].impact_over_M);
        wrong += orbit.status != RayStatus::Captured || !std::isnan(orbit.alpha) ||
                 !(std::abs(orbit.dphi - i * (BH_PI_D / 180)) < ANGLE_TOL);
        if (i > 0) wrong += !(grid.rays[i].delay_over_M > grid.rays[i-1].delay_over_M);
    }
    verdict(wrong == 0, "181 first arrivals invert the captured sweep with increasing delay");

    // Direct quadrature of the three second derivatives of the angular
    // Hamiltonian in section 18.9 gives D = 0.0025424305777497412.
    wrong = 0;
    auto check_arc = [&](const KerrArrivalArc& arc, double scale) {
        wrong += !(std::abs(arc.length / scale - 0.04532930411460143) < 2e-14 &&
                   std::abs(arc.max_gradient_jump_over_M - 8.914560836253308) < 2e-14 &&
                   std::abs(arc.integrated_jump_over_M / scale - 0.31737220294920533) < 2e-13);
    };
    check_arc(grid.equator, 1e-4);
    check_arc(grid.south, 3e-4);
    verdict(wrong == 0, "Kerr first arrival arc and jump in the time gradient at small spin");
}

int main() {
    int devices = 0;
    cudaGetDeviceCount(&devices);
    if (devices <= 0) { std::puts("[skip] No CUDA device detected."); return 0; }
    const int n = sizeof(GOLDEN) / sizeof(GOLDEN[0]);

    // 1. FP64 values, on the GPU and on the CPU
    std::vector<SchwarzschildOrbit> gpu(n);
    GoldenRow* d_rows; SchwarzschildOrbit* d_out;
    BH_CUDA_CHECK(cudaMalloc(&d_rows, sizeof(GOLDEN)));
    BH_CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(SchwarzschildOrbit)));
    BH_CUDA_CHECK(cudaMemcpy(d_rows, GOLDEN, sizeof(GOLDEN), cudaMemcpyHostToDevice));
    orbitKernel<<<1, 256>>>(d_rows, d_out, n);
    BH_CUDA_CHECK(cudaDeviceSynchronize());
    BH_CUDA_CHECK(cudaMemcpy(gpu.data(), d_out, n * sizeof(SchwarzschildOrbit), cudaMemcpyDeviceToHost));
    BH_CUDA_CHECK(cudaFree(d_rows));
    BH_CUDA_CHECK(cudaFree(d_out));
    for (int side = 0; side < 2; ++side) {
        double angle = 0, radius = 0; int wrong = 0;
        for (int i = 0; i < n; ++i) {
            const GoldenRow& g = GOLDEN[i];
            const SchwarzschildOrbit o = side ? schwarzschild_orbit(g.M, g.b) : gpu[i];
            wrong += o.status != (g.escapes ? RayStatus::Escaped : RayStatus::Captured);
            wrong += std::isnan(o.alpha) != !g.escapes;
            angle = std::fmax(angle, std::isnan(o.dphi) ? INFINITY : std::fabs(o.dphi - g.dphi));
            if (g.escapes) angle = std::fmax(angle, std::isnan(o.alpha) ? INFINITY : std::fabs(o.alpha - g.alpha));
            radius = std::fmax(radius, std::isfinite(o.r_min) ? std::fabs(o.r_min / g.r_min - 1.0) : INFINITY);
        }
        char line[200];
        std::snprintf(line, sizeof line, "%s FP64, %d proven rows: %d wrong fates, angle error %.1e rad (max %.0e), r_min error %.1e (max %.0e)",
                      side ? "CPU" : "GPU", n, wrong, angle, ANGLE_TOL, radius, RADIUS_TOL);
        verdict(!wrong && angle <= ANGLE_TOL && radius <= RADIUS_TOL, line);
    }

    // 2. What the table actually stores
    int64_t worst = 0; int wrong = 0;
    for (int i = 0; i < n; ++i) {
        const GoldenRow& g = GOLDEN[i];
        const Table t = run_kernel(g.M, {g.b});
        wrong += t.status[0] != !g.escapes;
        for (int64_t s : {steps(t.dphi[0], (float)g.dphi), steps(t.alpha[0], (float)g.alpha), steps(t.r_min[0], (float)g.r_min)})
            worst = s > worst ? s : worst;
    }
    char line[200];
    std::snprintf(line, sizeof line, "stored table, same rows: %d wrong fates, at most %lld float step(s) off (max %d)", wrong, (long long)worst, FLOAT_TOL);
    verdict(!wrong && worst <= FLOAT_TOL, line);

    // 3. The 4,000 floats nearest b_crit at eight masses, against integer arithmetic
    int undecided = 0, total = 0;
    wrong = 0;
    for (float M : {0.001f, 0.03f, 0.1f, 1.0f, 3.0f, 10.0f, 100.0f, 1e6f}) {
        const int32_t c = bits((float)(std::sqrt(27.0) * M));
        std::vector<float> b;
        for (int k = -2000; k < 2000; ++k) b.push_back(from_bits(c + k));
        const Table t = run_kernel(M, b);
        for (size_t i = 0; i < b.size(); ++i, ++total) {
            undecided += t.status[i] > 1;
            wrong += t.status[i] <= 1 && t.status[i] != true_status(M, b[i]);
        }
    }
    std::snprintf(line, sizeof line, "%d floats nearest b_crit: %d wrong, %d undecided", total, wrong, undecided);
    verdict(!wrong && !undecided, line);

    // 4. Changing the unit of length by a power of two is exact in floating point, so no angle bit may move
    std::vector<float> b;
    for (int i = 0; i <= 20000; ++i) b.push_back((float)(std::sqrt(27.0) * 0.3 * std::pow(20 / 0.3, i / 20000.0)));
    const Table one = run_kernel(1.0f, b);
    int moved = 0;
    for (int k : {-40, -20, -3, 1, 7, 40}) {
        const float s = std::ldexp(1.0f, k);
        std::vector<float> scaled(b);
        for (float& x : scaled) x *= s;
        const Table t = run_kernel(s, scaled);
        for (size_t i = 0; i < b.size(); ++i)
            moved += t.status[i] != one.status[i] || bits(t.dphi[i]) != bits(one.dphi[i]) || t.r_min[i] != one.r_min[i] * s ||
                     (t.status[i] == 0 && bits(t.alpha[i]) != bits(one.alpha[i]));
    }
    std::snprintf(line, sizeof line, "%d rays at M = 2^-40 ... 2^40: %d differ from M = 1", (int)b.size() * 6, moved);
    verdict(!moved, line);

    // 5. Weak bending can be smaller than one double step at pi, so test alpha
    // directly. References from 80-digit quadrature with M=1, u=u_turn sin(t):
    // alpha = 2 integral_0^(pi/2) [(1-2 u_turn (sin(t)+1/(1+sin(t))))^-1/2 - 1] dt.
    const struct { float b; double alpha; } weak[] = {
        {10000.0f, 0.0004001178524081922}, {0x1p26f, 5.960464739129214e-8},
        {0x1p40f, 3.637978807101458e-12}, {0x1p56f, 5.551115123125783e-17},
        {0x1p118f, 1.2037062152420224e-35}
    };
    wrong = 0;
    for (const auto& ray : weak) {
        const auto orbit = schwarzschild_orbit(1.0, ray.b);
        const Table stored = run_kernel(1.0f, {ray.b});
        if (!(std::fabs(orbit.alpha / ray.alpha - 1.0) <= 1e-15) ||
            steps(stored.alpha[0], (float)ray.alpha) > FLOAT_TOL) {
            std::printf("  b/M=%.9g, expected alpha=%.17g, CPU=%.17g, table=%.9g\n",
                        ray.b, ray.alpha, orbit.alpha, stored.alpha[0]);
            ++wrong;
        }
    }
    verdict(wrong == 0, "weak bending at b/M up to 2^118 on CPU and in the GPU table");

    check_arrivals();
    std::puts(failed ? "[FAIL] schwarzschild_exact_test" : "[pass] schwarzschild_exact_test");
    return failed ? 1 : 0;
}
