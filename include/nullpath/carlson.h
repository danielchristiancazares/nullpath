#pragma once

#include <cuda_runtime.h>
#include <cmath>

// Real symmetric integrals. Equations refer to B. C. Carlson (1995),
// Numerical computation of real or complex elliptic integrals,
// https://arxiv.org/pdf/math/9409227.

/**
 * @brief Carlson's symmetric elliptic integral R_F(x, y, z) by duplication.
 *
 * Each pass brings the arguments four times closer together. The loop stops once
 * the fifth-order tail is good to FP64, which needs a factor of at least
 * (3 * 2^-53)^(-1/6) = 380; 500 leaves a margin.
 *
 * @see Carlson (1995), Numerical computation of real or complex elliptic integrals.
 */
__host__ __device__ inline double bh_carlson_rf(double x, double y, double z) {
    if (!(x >= 0 && y >= 0 && z >= 0 && x + y > 0 && x + z > 0 && y + z > 0)) return NAN;
    const double x0 = x, y0 = y, A0 = (x + y + z) / 3.0;
    const double spread = 500.0 * fmax(fabs(A0 - x), fmax(fabs(A0 - y), fabs(A0 - z)));
    double A = A0, scale = 1.0;
    for (int i = 0; i < 40 && spread * scale >= A; ++i) {
        const double sx = sqrt(x), sy = sqrt(y), sz = sqrt(z);
        const double lam = sx * (sy + sz) + sy * sz;
        x = 0.25 * (x + lam);
        y = 0.25 * (y + lam);
        z = 0.25 * (z + lam);
        A = 0.25 * (A + lam);
        scale *= 0.25;
    }
    const double X = (A0 - x0) * scale / A, Y = (A0 - y0) * scale / A, Z = -(X + Y);
    const double E2 = X * Y - Z * Z, E3 = X * Y * Z;
    return (1.0 + E2 * (-1.0 / 10.0 + E2 / 24.0 - 3.0 * E3 / 44.0) + E3 / 14.0) / sqrt(A);
}

// RC is RF with two equal arguments. For negative y take the real
// principal value using (21), including the limiting value at x = 0.
__host__ __device__ inline double bh_carlson_rc(double x, double y) {
    if (y < 0) return asinh(sqrt(x / -y)) / sqrt(x - y);
    return bh_carlson_rf(x, y, y);
}

namespace carlson {

// Duplication, (22). The last argument occurs twice in the mean.
// For RD, p = z at every iteration and the RC factor is exactly one.
template <bool repeated>
__host__ __device__ inline double positive_rj(double x, double y, double z, double p) {
    const double mean = (x + y + z + 2 * p) / 5;
    const double dx = mean - x, dy = mean - y, dz = mean - z;
    const double spread = fmax(fmax(fabs(dx), fabs(dy)), fmax(fabs(dz), fabs(mean - p)));
    double sum = 0, scale = 1, center = mean;
    for (int i = 0; scale * spread > center / 1024; ++i) {
        if (i == 64) return NAN;
        const double a = sqrt(x), b = sqrt(y), c = sqrt(z);
        const double shift = a * (b + c) + b * c;
        if constexpr (repeated) {
            sum += 3 * scale / (c * (z + shift));
        } else {
            const double r = sqrt(p);
            const double product = (r + a) * (r + b) * (r + c);
            // Expand the sum of the two products in (28). This gives
            // 1 + e without subtracting nearly equal terms for tiny p.
            const double argument = 2 * r * (p + shift) / product;
            sum += 6 * scale * bh_carlson_rc(1, argument) / product;
        }
        x = (x + shift) / 4;
        y = (y + shift) / 4;
        z = (z + shift) / 4;
        p = (p + shift) / 4;
        center = (center + shift) / 4;
        scale *= 0.25;
    }
    // The deviations from the mean shrink by exactly 1/4 each time.
    // Equation (32) through degree five, with truncation below 4/1024^6.
    const double factor = scale / center;
    const double X = dx * factor, Y = dy * factor, Z = dz * factor;
    const double P = -(X + Y + Z) / 2;
    const double xyz = X * Y * Z, pp = P * P;
    const double e2 = X * Y + (X + Y) * Z - 3 * pp;
    const double e3 = xyz + 2 * P * (e2 + 2 * pp);
    const double e4 = P * (2 * xyz + P * (e2 + 3 * pp));
    const double e5 = xyz * pp;
    const double tail = 1 + e2 * (-3.0/14 + 9.0/88 * e2 - 9.0/52 * e3)
                          + e3 / 6 - 3.0/22 * e4 + 3.0/26 * e5;
    return sum + factor * tail / sqrt(center);
}

} // namespace carlson

__host__ __device__ inline double bh_carlson_rd(double x, double y, double z) {
    if (!(x >= 0 && y >= 0 && x + y > 0 && z > 0)) return NAN;
    return carlson::positive_rj<true>(x, y, z, z);
}

__host__ __device__ inline double bh_carlson_rj(double x, double y, double z, double p) {
    if (!(x >= 0 && y >= 0 && z >= 0 && x + y > 0 && x + z > 0 && y + z > 0 && p != 0)) return NAN;
    if (p > 0) return carlson::positive_rj<false>(x, y, z, p);

    // Principal value, (33). Choose the middle argument without
    // subtracting a large maximum from a sum of disparate numbers.
    const double lo = fmin(x, fmin(y, z)), hi = fmax(x, fmax(y, z));
    const double mid = fmax(fmin(x, y), fmin(fmax(x, y), z));
    const double shift = (hi - mid) * ((mid - lo) / (mid - p));
    const double pole = mid + shift;
    const double regular = sqrt(mid) * bh_carlson_rc(lo * hi, p * pole);
    return (shift * carlson::positive_rj<false>(lo, mid, hi, pole)
            + 3 * (regular - bh_carlson_rf(lo, mid, hi))) / (mid - p);
}
