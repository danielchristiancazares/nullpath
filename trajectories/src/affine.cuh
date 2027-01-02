#pragma once

#include "motion.cuh"

namespace nullpath::motion {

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

    __device__ Compensated operator*(Compensated other) const {
        const auto product = *this * other.main;
        return {product.main, product.residual + (main + residual) * other.residual};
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
        const double t22 = (t4.high * t18 + t6.high * t16 + t8.high * t14 + t10.high * t12) * (3.0 / 92);
        const double t24 =
            (2 * (t4.high * t20 + t6.high * t18 + t8.high * t16 + t10.high * t14) + t12 * t12) / 75;
        const double tail = t12 + t14 + t16 + t18 + t20 + t22 + t24;
        const double derivative_tail = 5 * t12 + 6 * t14 + 7 * t16 + 8 * t18 + 9 * t20 + 10 * t22 + 11 * t24;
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

// Gauss-Legendre on [0,1]. Store both rules consecutively so all lanes
// can use the same loop. Each node and weight includes its rounding error.
__constant__ GaussNode affine_nodes[] = {
    // Eight points for short corrections.
    {0.019855071751231884, -1.1322220207511075e-20, 0.05061426814518813, 2.431871133231763e-19},
    {0.10166676129318664, -5.812859914874862e-18, 0.11119051722668724, -5.753650714613641e-18},
    {0.2372337950418355, 2.4999537888879484e-18, 0.15685332293894363, 9.134300218895555e-18},
    {0.4082826787521751, -1.2429403704321504e-17, 0.181341891689181, -3.62383661760509e-18},
    {0.591717321247825, -4.308174752693632e-17, 0.181341891689181, -3.62383661760509e-18},
    {0.7627662049581645, -2.4999537888879484e-18, 0.15685332293894363, 9.134300218895555e-18},
    {0.8983332387068134, 5.812859914874862e-18, 0.11119051722668724, -5.753650714613641e-18},
    {0.9801449282487681, 2.7766897835836425e-17, 0.05061426814518813, 2.431871133231763e-19},
    // Sixteen points for full steps.
    {0.005299532504175033, 3.549625692697504e-19, 0.013576229705877048, -7.8077335135818e-19},
    {0.02771248846338371, 1.6866932153615707e-18, 0.031126761969323947, -3.845132261302852e-19},
    {0.06718439880608412, 5.6578389899249184e-18, 0.04757925584124639, -4.391501798543696e-19},
    {0.12229779582249849, -3.742755139400722e-18, 0.06231448562776694, -2.4207649011602476e-18},
    {0.19106187779867811, 1.1061760986731832e-17, 0.07479799440828837, -1.9438099418708503e-18},
    {0.2709916111713863, -8.331202085479629e-18, 0.08457825969750127, 1.1616496647822395e-18},
    {0.35919822461037054, 1.0979395626296066e-18, 0.09130170752246179, 2.5451132554526036e-18},
    {0.4524937450811813, -6.775096516135573e-18, 0.09472530522753425, -2.941921747791332e-18},
    {0.5475062549188188, -4.8736054715122254e-17, 0.09472530522753425, -2.941921747791332e-18},
    {0.6408017753896295, -1.0979395626296066e-18, 0.09130170752246179, 2.5451132554526036e-18},
    {0.7290083888286137, -4.7179949145778197e-17, 0.08457825969750127, 1.1616496647822395e-18},
    {0.8089381222013219, -1.1061760986731832e-17, 0.07479799440828837, -1.9438099418708503e-18},
    {0.8777022041775016, -3.789060828404265e-17, 0.06231448562776694, -2.4207649011602476e-18},
    {0.9328156011939158, 4.985331224133291e-17, 0.04757925584124639, -4.391501798543696e-19},
    {0.9722875115366163, -1.2095034071222413e-17, 0.031126761969323947, -3.845132261302852e-19},
    {0.994700467495825, -2.957047783234961e-18, 0.013576229705877048, -7.8077335135818e-19},
};

// Eight neighboring lanes share each sample. Every lane must accumulate
// the same sum in the same order before advancing to the next step.
constexpr int lanes_per_sample = 8;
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
        const double speed = fabs(radial.velocity.high);
        if (radial.velocity.high > 0 && speed * speed > 2 * slope_bound * gap.high &&
            remaining.high * speed > 2 * gap.high * (1 / (u.high * u.high) + a2.high))
            return invalid;
        const double horizon_rate = sqrt(speed * speed + 2 * fabs(radial_arc.slope.high) * gap.high);
        // Bound the nearest poles behind and ahead in Mino time.
        // Far from the hole the u=0 pole can recede much faster than
        // the other poles approach. The same asymmetry occurs in
        // reverse at a horizon. Include both signs for angular motion.
        const double angular = L == 0 ? frequency : fmax(frequency, sqrt(polar_rate2 / sine2.high));
        const double infinity = speed / u.high, horizon_pole = horizon_rate / gap.high;
        const double retreat = fmax(angular, radial.velocity.high > 0 ? infinity : horizon_pole);
        const double approach = fmax(angular, radial.velocity.high > 0 ? horizon_pole : infinity);
        // Equalize the two endpoint ratios after mapping the step.
        // (1+h*retreat)/(1-h*approach) <= 2. Each transformed
        // linear factor then changes by a ratio of at most sqrt(2).
        const double limit = 1 / (retreat + 2 * approach);
        if (!(limit > 0)) return invalid;

        // Freeze the polar term in u^2 d(lambda)/ds and approximate
        // u(s) by u+s*v. Invert the resulting rational interval to
        // predict the step, then correct against the full quadrature.
        const Wide radial_time = remaining * u;
        const Wide numerator = radial_time * u;
        const Wide denominator = 1 + a2 * u * u * mu * mu - radial_time * radial.velocity;
        Wide h = copysign(limit, remaining.high);
        if (denominator.high > 0 && fabs(numerator.high) < limit * denominator.high)
            h = numerator / denominator;

        // On short corrections neither pole moves by more than 1/40
        // of its distance. Eight ordinary nodes suffice. Otherwise
        // map s/h = t / (1 + shift*(1-t)) on asymmetric forward steps.
        constexpr int short_order = 8, full_order = 16;
        static_assert(short_order % lanes_per_sample == 0 && full_order % lanes_per_sample == 0);
        static_assert(short_order + full_order == sizeof(affine_nodes) / sizeof(GaussNode));
        const int order = fabs(h.high) * fmax(approach, retreat) < 0.025 ? short_order : full_order;
        const int offset = order == short_order ? 0 : short_order;
        const double shift = order == full_order && h.high > 0 && retreat != approach
            ? sqrt((1 + h.high * retreat) * (1 - h.high * approach)) - 1 : 0;
        const Wide h2 = h * h;
        Wide affine_step = 0, delay_step = 0, phi_step = 0;
#pragma unroll 1
        for (int j = threadIdx.x % lanes_per_sample; j < order; j += lanes_per_sample) {
            const auto node = affine_nodes[offset + j];
            const Wide t = Wide::corrected(node.x, node.dx);
            const Wide inverse = 1 / (1 + shift * (1 - t));
            const Wide s = h * t * inverse;
            const Wide s2 = s * s;
            const Wide weight = Wide::corrected(node.weight, node.dw) * Wide::sum(1, shift) * inverse * inverse;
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

} // namespace nullpath::motion
