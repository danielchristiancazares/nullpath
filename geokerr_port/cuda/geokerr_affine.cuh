#pragma once

#include "geokerr_motion.cuh"

namespace geokerr_motion {

// The affine validator compares trajectories to a few ulps of each
// coordinate, including very small azimuths. Keep the rounding residual
// of each operation until the final conversion back to binary64.
struct Wide {
    double high, low;

    __device__ Wide(double value) : high(value), low(0.0) {}

    __device__ static Wide sum(double a, double b) {
        Wide result(a + b);
        const double b_part = result.high - a;
        result.low = (a - (result.high - b_part)) + (b - b_part);
        return result;
    }

    __device__ Wide operator-() const {
        Wide result(-high);
        result.low = -low;
        return result;
    }
};

__device__ inline bool operator==(Wide x, double y) {
    return x.high == y && x.low == 0.0;
}

__device__ inline Wide operator+(Wide x, Wide y) {
    const Wide main = Wide::sum(x.high, y.high);
    return Wide::sum(main.high, main.low + (x.low + y.low));
}

__device__ inline Wide operator-(Wide x, Wide y) {
    return x + (-y);
}

__device__ inline Wide operator*(Wide x, Wide y) {
    const double product = x.high * y.high;
    const double error = fma(x.high, y.high, -product);
    return Wide::sum(product, error + (x.high * y.low + x.low * y.high));
}

__device__ inline Wide operator/(Wide x, Wide y) {
    const double quotient = x.high / y.high;
    return Wide::sum(quotient, (x - y * quotient).high / y.high);
}

__device__ inline Wide positive_root(Wide x) {
    if (x == 0.0) return x;
    const double root = sqrt(x.high);
    return Wide::sum(root, (x - Wide(root) * root).high / (2.0 * root));
}

using Sample = State<Wide>;

// A smoothed modified midpoint estimate has an error series in even
// powers of 1/n. Extrapolate n = 2,4,6,8,10,12 to 1/n = 0.
// The integer weights are the Lagrange coefficients with a common
// denominator. Keep the sum in extended precision to avoid cancellation.
__device__ inline Sample extrapolate(const Photon<Wide>& photon, const Sample& start, Wide interval) {
    constexpr int weights[] = {-66, 168960, -9743085, 92274688, -244140625, 181398528};
    constexpr int denominator = 19958400;
    const Sample initial_rate = photon.derivative(start);
    Sample sum{0, 0, 0, 0, 0, 0};
    for (int i = 0; i < 6; ++i) {
        const int n = 2 * (i + 1);
        const Wide h = interval / n;
        Sample previous = start;
        Sample current = start.advance(h, initial_rate);
        for (int j = 1; j < n; ++j) {
            const Sample next = previous.advance(2.0 * h, photon.derivative(current));
            previous = current;
            current = next;
        }
        const Sample endpoint = previous.advance(h, photon.derivative(current));
        sum = sum.advance(weights[i], current.advance(1.0, endpoint));
    }
    const Sample zero{0, 0, 0, 0, 0, 0};
    return zero.advance(Wide(0.5) / denominator, sum);
}

__device__ inline Sample affine_sample(Wide u, Wide mu, Wide a, Wide L, Wide Q,
                                       Wide remaining, Directions direction) {
    const Sample invalid{NAN, NAN, NAN, NAN, NAN, NAN};
    const Wide C = Q + L*L - a*a, K = Q + (L - a)*(L - a);
    const Photon<Wide> photon{a, 1.0, L, Q, C, K};
    const Wide v2 = 1.0 - u*u*(C - 2.0*K*u + a*a*Q*u*u);
    const Wide w2 = Q - mu*mu*(C + a*a*mu*mu);
    const double noise = 32*DBL_EPSILON*(fabs(Q.high) + (mu*mu*(L*L + a*a)).high);
    if (!(v2.high >= 0.0 && w2.high >= -noise)) return invalid;
    // The input constants are binary64, but w2 was evaluated in Wide.
    // Small positive values resolve physical motion near a latitude turn.
    Sample s{1.0/u, mu, -direction.inverse_radius * positive_root(v2),
             w2.high > 0.0 ? direction.latitude * positive_root(w2) : Wide(0.0), 0, 0};

    const double horizon = 1.0 + sqrt(1.0 - a.high*a.high);
    const double frequency = sqrt(fabs(C.high) + 2.0*a.high*a.high);
    for (int i = 0; i < 100000; ++i) {
        if (remaining == 0.0) return s;
        const double r = s.r.high, v = s.v.high;
        if (!(r > horizon && fabs(s.mu.high) <= 1.0)) return invalid;

        // Resolve changes in radius, polar phase and the two coordinate
        // singularities, including a nearly axial ray with nonzero L.
        // The sixth extrapolation level reduces the error that grows
        // during repeated orbits. Use the same step budget per unit of
        // phase as the five levels (42 versus 30 midpoint substeps).
        constexpr double fraction = 0.014;
        double limit = fraction * r;
        if (v < 0.0) limit = fmin(limit, -fraction * (r - horizon) / v);
        if (frequency > 0.0) {
            const double sine = L == 0.0 ? 1.0 : sqrt((1.0 - s.mu*s.mu).high);
            limit = fmin(limit, fraction * sine * r*r / frequency);
        }
        if (!(limit > 0.0)) return invalid;
        const Wide h = remaining.high <= limit ? remaining : Wide(limit);
        Sample next = extrapolate(photon, s, h);
        // With L = 0 the continuous azimuth rate contains only frame
        // dragging. Passing through a pole also changes the meridian by pi.
        // A vortical orbit has a second, nonaxial latitude extremum.
        if (L == 0 && s.w.high*next.w.high < 0 &&
            (Q.high >= 0 || 2*next.mu.high*next.mu.high > 1-Q.high/(a.high*a.high))) {
            next.phi = next.phi + Wide::sum(3.141592653589793, 1.2246467991473532e-16);
        }
        if (remaining.high <= limit) return next;
        s = next;
        remaining = remaining - h;
    }
    return invalid;
}

} // namespace geokerr_motion
