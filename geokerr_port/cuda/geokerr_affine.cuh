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

    // Here the second term is a rounding correction, |lo| <= |hi|.
    // Addition of arbitrary coordinates still needs the general sum.
    __device__ static Wide corrected(double hi, double lo) {
        Wide result(hi + lo);
        result.low = lo - (result.high - hi);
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
    return Wide::corrected(product, error + fma(x.high, y.low, x.low * y.high));
}

__device__ inline Wide operator/(Wide x, Wide y) {
    const double quotient = x.high / y.high;
    const double residual = fma(-quotient, y.high, x.high) + fma(-quotient, y.low, x.low);
    return Wide::corrected(quotient, residual / y.high);
}

__device__ inline Wide positive_root(Wide x) {
    if (x == 0.0) return x;
    const double root = sqrt(x.high);
    return Wide::corrected(root, (fma(-root, root, x.high) + x.low) / (2.0 * root));
}

// A value at the radial minimum can be only 1e-16 of the terms
// that form it. Even the rounding of a two-word coefficient can
// then affect the binary64 answer. Accumulate the residual of Horner
// evaluation itself in two words, using the original binary64 constants.
struct Compensated {
    double main;
    Wide residual;

    __device__ Compensated operator+(Compensated other) const {
        const Wide sum = Wide::sum(main, other.main);
        return {sum.high, (residual + other.residual) + sum.low};
    }

    __device__ Compensated operator*(double x) const {
        const double p = main * x;
        return {p, fma(main, x, -p) + residual * x};
    }
};

__device__ inline Wide critical_potential(double a, double L, double Q, double u) {
    const Compensated spin{a, 0}, axial{L, 0}, q{Q, 0};
    const auto c = spin * a + axial * (-L) + q * (-1);
    const auto d = (spin * a + axial * L + spin * (-2 * L) + q) * 2;
    const auto e = spin * a * (-Q);
    const auto result = (c + (d + e * u) * u) * u * u + Compensated{1, 0};
    return result.main + result.residual;
}

// Near the axis both 1-mu^2 and Q+a^2 mu^2 can be small.
__device__ inline Wide polar_potential(Wide mu2, Wide a2, Wide L, Wide Q) {
    return (1 - mu2) * (Q + a2 * mu2) - L * L * mu2;
}

// For x'^2 = f(x) = q + c x^2 + d x^3 + e x^4 use the
// Biermann-Weierstrass formula (Cieslik et al., 2023, eq. 28).
// The scaled functions W=h^2 wp(h) and D=-h^3 wp'(h)/2 tend to one.
struct EllipticStep {
    Wide w, derivative;
};

struct Invariants {
    Wide g2, g3;

    __device__ EllipticStep at(Wide h2) const {
        // Expand W from wp''=6 wp^2-g2/2. A term of degree n in W
        // has factor 1-n/2 in D. Keep the first four terms in Wide
        // and accumulate from h^12 on in binary64.
        const Wide h4 = h2 * h2;
        const Wide t4 = g2 * h4 / 20;
        const Wide t6 = g3 * h4 * h2 / 28;
        const Wide t8 = t4 * t4 / 3;
        const Wide t10 = 3 * t4 * t6 / 11;
        const double t12 = (2 * t4.high * t8.high + t6.high * t6.high) / 13;
        const double t14 = (t4.high * t10.high + t6.high * t8.high) / 10;
        const double t16 = (2 * t4.high * t12 + 2 * t6.high * t10.high + t8.high * t8.high) * (3.0 / 85);
        const double t18 = (t4.high * t14 + t6.high * t12 + t8.high * t10.high) / 19;
        const double t20 =
            (2 * t4.high * t16 + 2 * t6.high * t14 + 2 * t8.high * t12 + t10.high * t10.high) / 49;
        const double tail = t12 + t14 + t16 + t18 + t20;
        const double derivative_tail = 5 * t12 + 6 * t14 + 7 * t16 + 8 * t18 + 9 * t20;
        return {1 + (t4 + (t6 + (t8 + (t10 + tail)))),
                1 - (t4 + (2 * t6 + (3 * t8 + (4 * t10 + derivative_tail))))};
    }
};

struct Motion {
    Wide x, velocity;
};

struct LocalOrbit {
    Motion start;
    // f'/4, f''/24, f f'''/48 and f f''''/96 at the start.
    Wide slope, curvature, cubic, quartic;

    __device__ LocalOrbit(Motion initial, Wide c, Wide d, Wide e)
        : start(initial), slope(start.x * (0.5 * c + start.x * (0.75 * d + e * start.x))),
          curvature(c / 12 + start.x * (0.25 * d + 0.5 * e * start.x)),
          cubic(0.5 * start.velocity * start.velocity * (0.25 * d + e * start.x)),
          quartic(0.25 * start.velocity * start.velocity * e) {}

    struct Secant {
        Wide rate, shifted, denominator;
    };

    // The secant gives (x(h)-x(0))/h, regular even at h=0.
    __device__ Secant evaluate(Wide h, Wide h2, EllipticStep step) const {
        const Wide r = step.w - h2 * curvature;
        const Wide numerator = start.velocity * step.derivative + h * (slope * r + h2 * cubic);
        const Wide denominator = r * r - h2 * h2 * quartic;
        return {numerator / denominator, r, denominator};
    }

    __device__ Wide displacement(Wide h, Wide h2, Invariants invariants) const {
        return h * evaluate(h, h2, invariants.at(h2)).rate;
    }

    __device__ Motion advance(Wide h, Wide h2, Invariants invariants) const {
        const auto step = invariants.at(h2);
        const auto secant = evaluate(h, h2, step);
        // Differentiate the displacement. This keeps the correct sign
        // of the velocity on either side of a turning point.
        const Wide v = (start.velocity * (0.25 * invariants.g2 * h2 * h2 - 3 * step.w * step.w) +
                        2 * step.derivative * (2 * secant.shifted * secant.rate - h * slope)) /
                       secant.denominator;
        return {start.x + h * secant.rate, v};
    }
};

struct GaussNode {
    double x, dx, weight, dw;
};

// Twelve point Gauss-Legendre on [0,1]. Keep the rounding residuals
// of the nodes and weights until the sample is rounded for the caller.
__constant__ GaussNode affine_nodes[] = {
    {0.0092196828766403748, -9.7649540711823432e-20, 0.023587668193255914, -2.8148394876298772e-19},
    {0.047941371814762573, -1.7059967645323292e-18, 0.053469662997659213, 2.1585833007798396e-18},
    {0.11504866290284765, 2.7486901741564354e-18, 0.080039164271673111, 2.6272977474371032e-18},
    {0.20634102285669129, -9.939659738614129e-18, 0.10158371336153296, -1.5080506951505525e-18},
    {0.31608425050090988, 2.2946507016314921e-17, 0.1167462682691774, 1.5261496777693983e-18},
    {0.43738329574426554, -1.0950847637140778e-18, 0.12457352290670139, 5.8858447737880421e-18},
    {0.56261670425573451, -5.4416066467543751e-17, 0.12457352290670139, 5.8858447737880421e-18},
    {0.68391574949909006, 3.2564644214942903e-17, 0.1167462682691774, 1.5261496777693983e-18},
    {0.79365897714330869, 3.7695235354243046e-17, 0.10158371336153296, -1.5080506951505525e-18},
    {0.88495133709715235, -2.7486901741564354e-18, 0.080039164271673111, 2.6272977474371032e-18},
    {0.95205862818523745, -2.6049578851096584e-17, 0.053469662997659213, 2.1585833007798396e-18},
    {0.99078031712335968, -5.1944054738592391e-17, 0.023587668193255914, -2.8148394876298772e-19},
};

// Four adjacent lanes advance one trajectory. Each evaluates three
// nodes. All lanes in the group use the same addition order so that
// every lane starts the next step at the same point.
constexpr int lanes_per_sample = 4;
static_assert((lanes_per_sample & (lanes_per_sample - 1)) == 0 && lanes_per_sample <= 32);

__device__ inline Wide sum_nodes(Wide part) {
    const unsigned lane = threadIdx.x % warpSize;
    const unsigned mask = ((1u << lanes_per_sample) - 1) << (lane - lane % lanes_per_sample);
#pragma unroll
    for (int stride = lanes_per_sample / 2; stride > 0; stride /= 2) {
        Wide peer(__shfl_xor_sync(mask, part.high, stride));
        peer.low = __shfl_xor_sync(mask, part.low, stride);
        part = (lane & stride) ? peer + part : part + peer;
    }
    return part;
}

struct Sample {
    Wide u, mu, t, phi;
};

__device__ inline Sample affine_sample(Wide u, Wide mu, Wide a, Wide L, Wide Q, Wide target,
                                       Directions direction) {
    const Sample invalid{NAN, NAN, NAN, NAN};
    const Wide a2 = a * a, c = a2 - L * L - Q, d = 2 * (Q + (L - a) * (L - a)), e = -a2 * Q;
    Wide v2 = 1 + u * u * (c + u * (d + u * e));
    if (fabs(v2.high) < 1e-8) v2 = critical_potential(a.high, L.high, Q.high, u.high);
    const Wide w2 = polar_potential(mu * mu, a2, L, Q);
    const double noise = 32 * DBL_EPSILON * (fabs(Q.high) + (mu * mu * (L * L + a2)).high);
    if (!(v2.high >= 0 && w2.high >= -noise)) return invalid;
    Motion radial{u, direction.inverse_radius * positive_root(v2)};
    Motion polar{mu, w2.high > 0 ? direction.latitude * positive_root(w2) : Wide(0)};
    const Invariants polar_invariants{e + c * c / 12, c * (e / 6 - c * c / 216)};
    const Invariants radial_invariants{polar_invariants.g2, polar_invariants.g3 - d * d / 16};
    const Wide horizon = 1 / (1 + positive_root(1 - a2));
    // Bound |U'| up to the horizon to recognize an unreachable sample
    // before the steps shrink to zero on a plunge.
    const double edge = horizon.high;
    const double slope_bound = edge * (2 * fabs(c.high) + edge * (3 * d.high + 4 * edge * fabs(e.high)));
    const double frequency = sqrt(1 + fabs(c.high) + 2 * a2.high);
    // |d theta/d tau| <= sqrt(Q+L^2+a^2). A ray confined to a
    // narrow cone can stay near the axis without sweeping it rapidly.
    const double polar_rate2 = (Q + L * L + a2).high;
    Wide remaining = target, phi = 0, delay = 0;
    for (int i = 0; i < 100000; ++i) {
        u = radial.x;
        mu = polar.x;
        const Wide gap = horizon - u;
        if (!(u.high > 0 && gap.high > 0 && fabs(mu.high) <= 1)) return invalid;
        if (remaining == 0 || fabs(remaining.high) < 1e-29 * fmin(1.0, target.high))
            return {u, mu, target + delay, phi};
        // On approach to a spherical orbit, radial velocity errors
        // grow exponentially. Project onto the conserved potential
        // while retaining the sign across both sides of the turn.
        constexpr double small_speed = 0x1p-13; // U < sqrt(binary64 epsilon)
        if (fabs(radial.velocity.high) < small_speed) {
            const Wide slope = u * (2 * c + u * (3 * d + 4 * e * u));
            if (slope.high * radial.velocity.high < 0 && fabs(slope.high) < 8 * small_speed * frequency) {
                const double curvature = c.high + u.high * (3 * d.high + 6 * e.high * u.high);
                const Wide norm = critical_potential(a.high, L.high, Q.high, u.high) +
                                  u.low * (slope - Wide(u.low) * curvature);
                if (norm.high > 0) radial.velocity = copysign(1.0, radial.velocity.high) * positive_root(norm);
            }
        }
        const LocalOrbit radial_arc(radial, c, d, e), polar_arc(polar, c, 0, -a2);

        // Reconstruct sin^2 theta from the signed velocity near the
        // axis so tiny nonzero angular momenta retain their azimuth.
        Wide sine2 = 1 - mu * mu;
        if (!(L == 0) && sine2.high < 1e-6)
            sine2 = (polar.velocity * polar.velocity + L * L) / (Q + L * L + a2 * mu * mu);
        const double angular_step =
            L == 0 ? 1 / frequency : fmin(1 / frequency, sqrt(sine2.high / polar_rate2));
        const double speed = fabs(radial.velocity.high);
        if (radial.velocity.high > 0 && speed * speed > 2 * slope_bound * gap.high &&
            remaining.high * speed > 2 * gap.high * (1 / (u.high * u.high) + a2.high))
            return invalid;
        const double horizon_rate = sqrt(speed * speed + 2 * fabs(radial_arc.slope.high) * gap.high);
        // Limit the step in phase and in fractional distance from
        // the two radial poles. The same bound controls the series for W.
        const double limit =
            0.11 * fmin(angular_step, fmin(u.high / fmax(1.0, speed), gap.high / horizon_rate));
        if (!(limit > 0)) return invalid;

        // Newton in Mino time, limited by the local radial and polar
        // scales. A final signed step removes the affine time residual.
        const Wide estimate = remaining / (1 / (u * u) + a2 * mu * mu);
        const Wide h = fabs(estimate.high) <= limit ? estimate : Wide(copysign(limit, estimate.high));
        const Wide h2 = h * h;
        Wide affine_step = 0, delay_step = 0, phi_step = 0;
        constexpr int node_count = sizeof(affine_nodes) / sizeof(GaussNode);
        static_assert(node_count % lanes_per_sample == 0);
#pragma unroll 1
        for (int j = threadIdx.x % lanes_per_sample; j < node_count; j += lanes_per_sample) {
            const auto node = affine_nodes[j];
            const Wide s = h * Wide::corrected(node.x, node.dx);
            const Wide s2 = s * s, weight = Wide::corrected(node.weight, node.dw);
            const Wide x = u + radial_arc.displacement(s, s2, radial_invariants);
            const Wide change = polar_arc.displacement(s, s2, polar_invariants);
            const Wide y = mu + change;
            const Wide x2 = x * x;
            const Wide denom = (1 - x) * (1 - x) - (1 - a2) * x2;
            const Wide drag = a * x * (2 - a * L * x) / denom;
            const Wide orbital = L == 0 ? Wide(0) : L / (sine2 - change * (mu + y));
            affine_step = affine_step + weight * (1 / x2 + a2 * y * y);
            delay_step = delay_step + weight * (2 * (1 + a * (a - L) * x2) / (x * denom));
            phi_step = phi_step + weight * (orbital + drag);
        }
        remaining = remaining - h * sum_nodes(affine_step);
        delay = delay + h * sum_nodes(delay_step);
        phi = phi + h * sum_nodes(phi_step);
        const Motion next = polar_arc.advance(h, h2, polar_invariants);
        if (L == 0 && polar.velocity.high * next.velocity.high < 0 &&
            (Q.high >= 0 || 2 * next.x.high * next.x.high > 1 - Q.high / a2.high)) {
            phi = phi + copysign(1.0, h.high) * Wide::sum(3.141592653589793, 1.2246467991473532e-16);
        }
        polar = next;
        radial = radial_arc.advance(h, h2, radial_invariants);
    }
    return invalid;
}

} // namespace geokerr_motion
