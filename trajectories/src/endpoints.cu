// Kerr geodesics, M = E = 1. See Dexter & Agol (2009) for the
// separation in Mino time and the eight radial cases.
#include "nullpath.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <type_traits>
#include "affine.cuh"

namespace {
using nullpath::Branch;
using nullpath::Endpoint;
using nullpath::Orbit;
using nullpath::Ray;
using nullpath::Crossing;
using nullpath::LatitudeRay;
using nullpath::motion::Wide;

// At a prescribed latitude the polar integral fixes the elapsed time.
// Invert the radial integral on a single monotone leg of the orbit.
struct AtRadius {};
struct AtTime {
    Wide elapsed;
    Wide& u;
};

struct RadialPath {
    Orbit orbit;
    Wide mino_time, drag;
    double delay;
    Wide affine;
    int turns;
};

__device__ RadialPath rejected(Orbit reason) {
    return {reason, NAN, NAN, NAN, NAN, 0};
}

struct Abscissa {
    double point, projection, weight;
};

// Positive roots of P15 on [-1,1], with w*P14(x) and the Gauss weight
// w = 2 / ((1-x^2) P15'(x)^2). The midpoint cancels after centering.
__constant__ Abscissa gauss_legendre[] = {
    {0.20119409399743451, 0.041139239407456535, 0.19843148532711158},
    {0.3941513470775634, -0.03738566628635299, 0.1861610000155622},
    {0.5709721726085388, 0.031561426725077814, 0.16626920581699392},
    {0.7244177313601701, -0.024281063693226232, 0.13957067792615432},
    {0.8482065834104272, 0.01634708181341634, 0.10715922046717194},
    {0.937273392400706, -0.008718196921991741, 0.07036604748810812},
    {0.9879925180204854, 0.002554480172921486, 0.03075324199611727},
};

struct Moments {
    double time, drag, delay, affine;

    __device__ void add(double weight, Moments r) {
        time = fma(weight, r.time, time);
        drag = fma(weight, r.drag, drag);
        delay = fma(weight, r.delay, delay);
        affine = fma(weight, r.affine, affine);
    }

    __device__ void subtract(Moments center) {
        time -= center.time;
        drag -= center.drag;
        delay -= center.delay;
        affine -= center.affine;
    }

    // The rule integrates degree 29 exactly. The highest even Legendre
    // moment on these nodes vanishes through degree 13 and estimates
    // how rapidly the smooth remainder varies across this panel.
    __device__ double excess(Moments projection, Moments center) const {
        auto component = [](double integral, double mode, double middle) {
            return fabs(mode) - 3e-9 * fmax(1.0, fabs(integral + 2 * middle));
        };
        return fmax(
            fmax(component(time, projection.time, center.time), component(drag, projection.drag, center.drag)),
            fmax(component(delay, projection.delay, center.delay), component(affine, projection.affine, center.affine)));
    }
};

struct Integral {
    Wide time, drag;
    double delay;
    Wide affine;
};

// Subdivide only the unresolved subintervals. The dyadic index records
// the route back to the next unvisited interval without a per-ray stack.
template <class Integrand>
__device__ Integral integrate(double start, double length, Integrand sample, int initial_divisions = 1) {
    if (length == 0) return {0, 0, 0, 0};
    Wide time = 0, drag = 0, delay = 0, affine = 0;
    // In a logarithmic interval the nonconstant part decays on a
    // scale of one from the far endpoint. Grow the panel width
    // towards the stationary point. Check each panel independently.
    const double end = start + length;
    double width = fmin(0.875, length);
    int index = 0, divisions = initial_divisions;
    for (int i = 0; i < 511; ++i) {
        const double half = width / (2 * divisions);
        const double center = fma(double(2 * index + 1), half, start);
        // Integrate the midpoint as a constant for every coordinate.
        // The quadrature then needs only the deviations on each side.
        const Moments middle = sample(center);
        Moments projection{}, integral{};
#pragma unroll 1
        for (const auto& node : gauss_legendre) {
            const double dx = half * node.point;
            Moments pair = sample(center - dx);
            Moments right = sample(center + dx);
            pair.subtract(middle);
            right.subtract(middle);
            pair.add(1.0, right);
            projection.add(node.projection, pair);
            integral.add(node.weight, pair);
        }
        if (integral.excess(projection, middle) > 0) {
            if (divisions == (1 << 20)) break;
            index *= 2;
            divisions *= 2;
            continue;
        }
        time = time + half * Wide::sum(2 * middle.time, integral.time);
        drag = drag + half * fma(2.0, middle.drag, integral.drag);
        delay = delay + half * fma(2.0, middle.delay, integral.delay);
        affine = affine + half * fma(2.0, middle.affine, integral.affine);
        if (++index == divisions) {
            if (start + width >= end || length < 0) return {time, drag, delay.high, affine};
            start += width;
            width = fmin(2.25 * width, end - start);
            index = 0;
            divisions = 1;
            continue;
        }
        while ((index & 1) == 0) {
            index /= 2;
            divisions /= 2;
        }
    }
    return {NAN, NAN, NAN, NAN};
}

struct Node {
    double u, gap, w, rate, residual;
};

// Divide the potential by a solvable local model: a linear zero,
// a pair of nearby zeros, a positive quadratic minimum, or unity.
// The normalized Mino rate is (1+p)^(-1/2). Compute its deviation
// from one with a Newton correction using p before 1+p is rounded.
__device__ Node normalized(double u, double gap, double model_speed, double scale, double p) {
    const double r = rsqrt(1 + p);
    const double error = fma(p, r * r, fma(r, r, -1.0));
    const double residual = fma(-0.5 * r, error, r - 1.0);
    // The map gives sqrt(U_model) analytically. The same reciprocal
    // root supplies both the Mino rate and the physical radial speed.
    return {u, gap, model_speed * fma(r, p, r), fma(scale, residual, scale), scale * residual};
}

template <class Map> __device__ double duration(double start, double end, Map map) {
    return integrate(start, end - start, [&](double y) { return Moments{map(y).rate, 0, 0, 0}; }).time.high;
}

// Invert in the regular coordinate, where the derivative is finite.
template <class Map> __device__ double invert_time(double start, double end, double target, Map map) {
    if (target == 0.0) return start;
    const double total = duration(start, end, map);
    if (!(target > 0.0 && target <= total)) return NAN;
    if (target == total) return end;
    double lo = start, hi = end;
    double previous = start;
    Wide elapsed = 0;
    double y = fma(target / total, end - start, start);
    for (int i = 0; i < 64; ++i) {
        // Integrate just the displacement since the last estimate.
        elapsed = elapsed + duration(previous, y, map);
        previous = y;
        const double residual = (elapsed - target).high;
        if (!isfinite(residual)) return NAN;
        const double next = y - residual / map(y).rate;
        if (next == y || fabs(residual) <= 2 * DBL_EPSILON * target) return y;
        if (residual < 0)
            lo = y;
        else
            hi = y;
        y = lo < next && next < hi ? next : (lo + hi) * 0.5;
        if (y == lo || y == hi) return y;
    }
    return NAN;
}

// Outside the horizon D=(1-r+ u)(1-r- u). Computing the first factor
// from a rounded r+ loses all relative precision at the last few ulps.
struct Horizons {
    Wide gap2;
    __device__ Horizons(double a) : gap2(1 - Wide(a) * a) {}

    struct Integrals {
        Wide rotation;
        double delay;
    };

    // Integrals of 1/D and 2/(u D) from lower to upper.
    __device__ Integrals between(Wide lower, Wide upper) const {
        const Wide span = upper - lower;
        const Wide x = 1 - upper;
        const Wide delta = x * x - gap2 * upper * upper;
        const Wide g = nullpath::motion::positive_root(gap2);
        const double outer = delta.high / fma(g.high, upper.high, x.high);
        const double inner = fma(g.high, lower.high, (1 - lower).high);
        // When the interval approaches the pole, keep the low part
        // of the log argument through the azimuth cancellation.
        Wide pole = 0;
        if (span.high <= 0.5 * outer) {
            pole = log1p(2 * g.high * span.high / (outer * inner)) / (2 * g.high);
        } else {
            const Wide ratio = (2 * g * span * (x + g * upper)) / (delta * (1 - lower + g * lower));
            pole = Wide::sum(log1p(ratio.high), ratio.low / (1 + ratio.high)) / (2 * g);
        }
        if (lower == 0) return {pole, INFINITY};
        // Combine both horizon logs as log(D(lower)/D(upper)).
        const double change = ((1 - lower).high + x.high + gap2.high * (lower.high + upper.high)) * span.high;
        return {pole, 2 * log1p(span.high / lower.high) + log1p(change / delta.high) + 2 * pole.high};
    }
};

// When a quadratic dominates, put p = z + sqrt(z^2 + h) and
// measure y = log(p_far / p) towards the minimum. Retain the low
// part of a long interval and use log1p for close endpoints.
struct LogInterval {
    double far;
    Wide length;

    __device__ LogInterval(Wide first, Wide last, Wide root0, Wide root1) : length(0) {
        const Wide p0 = first + root0, p1 = last + root1;
        far = p1.high;
        if (far < 1.25 * p0.high) {
            const double diff = (last - first).high;
            length = log1p(diff * (1 + (last.high + first.high) / (root0.high + root1.high)) / p0.high);
            return;
        }
        length = log_ratio(p1, p0);
    }

    __device__ static Wide log_ratio(Wide numerator, Wide denominator) {
        const Wide ratio = numerator / denominator;
        int exponent;
        double mantissa = frexp(ratio.high, &exponent);
        if (mantissa < 0.7071067811865476) {
            mantissa *= 2;
            --exponent;
        }
        const Wide ln2 = Wide::sum(0.6931471805599453, 2.3190468138462996e-17);
        return exponent * ln2 + Wide::sum(log(mantissa), ratio.low / ratio.high);
    }
};

struct TurnMap {
    Wide turn, rate, gap;
    double side, slope, quadratic, cubic, quartic;

    __device__ Node at(double x, double model_speed) const {
        const double u = fma(side, x, turn.high);
        const double rest = fma(x, quartic, cubic);
        const double p =
            gap == 0 ? x * fma(x, rest, quadratic) / slope : x * x * rest / fma(x, quadratic, slope);
        return normalized(u, fma(-side, x, (1 - turn).high), model_speed, rate.high, p);
    }

    // With z=x/A and X=1/z, X'^2 = X^3+B X^2+AC X+A^2 e.
    // Start at the turning point, where z is even and analytic.
    // Tangent duplication on the cubic evaluates z(2t) from z(t)
    // without a search or any additional radial quadratures.
    __device__ Wide position(double time) const {
        const double p = quadratic, q = slope * cubic, r = slope * slope * quartic;
        double t = time;
        int count = 0;
        for (; count < 64; ++count) {
            const double t2 = t * t;
            if (fabs(p) * t2 <= 1e-3 && fabs(q) * t2 * t2 <= 1e-6 && fabs(r) * t2 * t2 * t2 <= 1e-9) break;
            t *= 0.5;
        }
        const double h = 0.25 * t * t;
        double z =
            h *
            (1 + h * (p / 3 + h * (2 * p * p / 45 + q / 5 + h * (p * p * p / 315 + 3 * p * q / 35 + r / 7))));
        const double fourth = fma(-4 * p, r, q * q);
        while (count-- > 0) {
            const double num = fma(z, fma(z, fma(z, r, q), p), 1.0);
            const double den = fma(z * z, fma(z, fma(z, fourth, -8 * r), -2 * q), 1.0);
            z = 4 * z * num / den;
        }
        return turn + side * slope * z;
    }
};

struct RadialPotential {
    // U(u) = (du/dtau)^2 = 1 + c u^2 + d u^3 + e u^4, u = 1/r.
    Wide c, d, e;

    __device__ RadialPotential(Wide a, Wide l, Wide q)
        : c(a * a - q - l * l), d(2.0 * ((a - l) * (a - l) + q)), e(-a * a * q) {}

    __device__ double operator()(double u) const {
        return fma(u * u, fma(u, fma(u, e.high, d.high), c.high), 1.0);
    }

    // Close to a double root, rounding a coefficient to binary64 before
    // evaluating U changes both the time near the minimum and the root gap.
    __device__ Wide value(Wide u) const { return 1.0 + u * u * (c + u * (d + u * e)); }

    __device__ Wide refine(double estimate) const {
        // Revert the local Taylor series once the bracketed solve has
        // converged in binary64. Only the linear correction needs both
        // words. The curvature term avoids a second evaluation of U.
        const Wide u = estimate;
        const Wide slope = u * (2 * c + u * (3 * d + 4 * e * u));
        const Wide step = value(u) / slope;
        const double curvature = fma(estimate, fma(estimate, 6 * e.high, 3 * d.high), c.high);
        return u - (step + step.high * step.high * curvature / slope.high);
    }

    // Near a double root the rounded polynomial can have the wrong
    // sign throughout the interval separating two simple roots.
    __device__ double bracket_value(double u) const {
        const double estimate = (*this)(u);
        const double scale = 1 + u * u * (fabs(c.high) + fabs(u) * (d.high + fabs(u * e.high)));
        return fabs(estimate) > 8 * DBL_EPSILON * scale ? estimate : value(u).high;
    }

    __device__ Wide minimum_height(const Ray& ray, Wide stationary) const {
        const double b = stationary.high;
        if (b <= 0.9) {
            const double k = b * fma(4 * e.high, b, 1.5 * d.high);
            return nullpath::motion::critical_potential(ray.a, ray.L, ray.Q, b) -
                   k * stationary.low * stationary.low;
        }
        // At high spin the terms of U(b) can be O(1) while its
        // minimum is O(1e-34). Evaluate H^2 - K b^2 D in x = 1-b.
        // Both H and D are small before we form the difference.
        using nullpath::motion::Compensated;
        const double a = ray.a, L = ray.L, Q = ray.Q, x = 1 - b;
        const Compensated spin{a, 0}, axial{L, 0}, one{1, 0}, gap{x, 0};
        const auto gamma = one + spin * (-a);
        const auto offset = gamma + (spin * 2 + axial * (-1)) * a;
        const auto h = gap + gap * b + offset * b * b;
        const auto delta = gap * x + gamma * (-b) * b;
        const auto K = spin * a + axial * L + spin * (-2 * L) + Compensated{Q, 0};
        const auto norm = h * h + K * delta * (-b) * b;
        // P = U'/u is quadratic. P(1)-P(stationary) factors out
        // 1-stationary. Recover this distance before forming the
        // cubic correction for the rounding of b.
        const Wide at_one = 4 * ((2 * Wide(a) - L) * (Wide(a) - L) + (1 - Wide(a) * a) * Q);
        const Wide distance = at_one / (3 * d + 4 * e * (1 + stationary));
        const Wide shift = x - distance;
        const Wide curvature = stationary * (1.5 * d + 4 * e * stationary);
        const Wide cubic = d + 4 * e * stationary;
        return (norm.main + norm.residual) - shift * shift * (curvature - shift * cubic);
    }

    // Use bracketed Halley steps to find the one reachable zero. Near capture
    // the quadratic at the minimum gives both a seed and a length scale.
    __device__ TurnMap turning_point(Wide stationary, Wide height, double side, double horizon) const {
        // Near a double zero the distance from the minimum is much
        // better conditioned than the radius. Solve for this distance
        // using U(b+x)=U(b)+x^2 (k+j x+e x^2).
        if (-height.high < 1e-6) {
            const Wide k = stationary * (1.5 * d + 4 * e * stationary);
            const Wide j = d + 4 * e * stationary;
            Wide x = side * nullpath::motion::positive_root(-height / k);
            for (int i = 0; i < 3; ++i) {
                const Wide f = height + x * x * (k + x * (j + x * e));
                const Wide df = x * (2 * k + x * (3 * j + 4 * x * e));
                x = x - f / df;
            }
            const Wide v = stationary + x;
            // Differentiating in x avoids losing the root separation
            // when v and the stationary point round to the same value.
            if (v.high > 0 && v.high <= horizon && side * x.high > 0 &&
                fabs(value(v).high) < 64 * DBL_EPSILON * DBL_EPSILON)
                return turn_map(v, side, side * x * (2 * k + x * (3 * j + 4 * x * e)));
        }
        const double b = stationary.high, barrier = height.high;
        const double k = b * fma(4 * e.high, b, 1.5 * d.high);
        double lo = side < 0 ? 0 : b, hi = side < 0 ? b : horizon;
        double u = b + side * sqrt(-barrier / k);
        if (side < 0) u = fmax(u, 1 / sqrt(-c.high));
        if (!(lo < u && u < hi)) u = 0.5 * (lo + hi);
        for (int i = 0; i < 64; ++i) {
            const double f = bracket_value(u);
            if (f == 0) break;
            if (side * f < 0)
                lo = u;
            else
                hi = u;
            const double slope = u * fma(u, fma(u, 4 * e.high, 3 * d.high), 2 * c.high);
            const double curvature = fma(u, fma(u, 6 * e.high, 3 * d.high), c.high);
            const double next = u - f * slope / (slope * slope - f * curvature);
            if (next == u || fabs(next - u) <= 4 * DBL_EPSILON * u) break;
            u = lo < next && next < hi ? next : (lo + hi) * 0.5;
            if (u == lo || u == hi) break;
        }
        const Wide v = refine(u);
        return turn_map(v, side, side * v * (2 * c + v * (3 * d + 4 * e * v)));
    }

    // U(v+s x) = x(A + B x + C x^2 + e x^3). Match the first two
    // terms with x(x+g), g=A/B. In the log coordinate the first order
    // variation of d tau/dy vanishes. For a well separated root use
    // x=y^2 instead, eliminating the hyperbolic functions entirely.
    __device__ TurnMap turn_map(Wide v, double side, Wide A) const {
        const Wide B = c + v * (3 * d + 6 * e * v);
        const double C = side * (d + 4 * e * v).high;
        const Wide g = B.high * v.high > A.high ? A / B : Wide(0);
        const Wide rate = g == 0 ? 2 / nullpath::motion::positive_root(A) : 1 / nullpath::motion::positive_root(B);
        return {v, rate, g, side, A.high, B.high, C, e.high};
    }

    // H^2-U = K u^2 D, where K=d/2, H=1+a(a-L)u^2 and D=1-2u+a^2 u^2.
    // A single evaluation of H-sign(H)*sqrt(U), rationalized, supplies
    // all three residuals. For J = K/(H + sign(H) W), the regular
    // part of the affine rate is D J - a(a-L) = (1 - sign(H) W)/u^2.
    template <class Map>
    __device__ __forceinline__ RadialPath segment(Orbit orbit, const Ray& ray, Wide lower, Wide upper,
                                                 Wide start, Wide length, Wide rate, double bend, Map map) const {
        const double lo = lower.high, hi = upper.high;
        if ((upper - lower) == 0) return {orbit, 0, 0, 0, 0, 0};
        const double gap2 = (1 - ray.a) * (1 + ray.a);
        const double radial_shift = ray.a * (ray.a - ray.L);
        // Only the outer region reaches u=0. On the inner branch a
        // large radial velocity would make the subtracted pole much
        // larger than the entire affine distance. Subtract 1/hi^2 there.
        enum class AffineRule { RemovePole, RemoveConstant };
        const auto rule = orbit == Orbit::InnerCubic || orbit == Orbit::InnerQuartic
                              ? AffineRule::RemoveConstant
                              : AffineRule::RemovePole;
        // For nearly maximal spin H can be very small. Carry 1-u
        // from the local coordinate instead of subtracting a rounded u.
        const double a = ray.a, offset = (1 + Wide(a) * (Wide(a) - ray.L)).high;
        const double sign = copysign(1.0, fma(offset, lo * lo, (1 - lower).high * (1 + lo)));
        auto sample = [&](double y) {
            const double left = y - start.high, right = length.high - left;
            const Node p = map(fma(bend * left, right, y));
            const double jacobian = fma(bend, right - left, 1.0);
            const double dt = p.rate * jacobian;
            const double u = p.u;
            const double h = fma(offset, u * u, p.gap * (1 + u));
            const double j = 0.5 * d.high / (h + sign * p.w);
            const double delta = fma(-gap2, u * u, p.gap * p.gap);
            const double drag = hi < 0.125 ? u * fma(-a * ray.L, u, 2.0) / delta : fma(u * u, j, -1.0);
            const double affine = rule == AffineRule::RemoveConstant
                                      ? (hi - u) * (hi + u) / (u * u)
                                      : fma(delta, j, -radial_shift);
            return Moments{p.residual * jacobian, dt * drag, lo == 0 ? 0.0 : 2 * u * j * dt,
                           lo == 0 ? 0.0 : affine * dt};
        };
        // On broad direct arcs |c| du^2 estimates the first change in
        // U from infinity. Begin with two panels when it is substantial.
        const int divisions = bend < 0 && fabs(c.high) * length.high * length.high > 0.65 ? 2 : 1;
        auto moments = integrate(start.high, length.high, sample, divisions);
        moments.time = rate * length.high + moments.time;
        // Retain both limits when converting a long hyperbolic interval
        // to a polar phase. Products of two low parts are negligible.
        if (start.low != 0 || length.low != 0) {
            const double right = map(start.high + length.high).rate;
            const double left = map(start.high).rate;
            moments.time = moments.time + fma(length.low, right, start.low * (right - left));
        }
        if (lo == 0 && hi < 0.125) return {orbit, moments.time, a * moments.drag, INFINITY, 0, 0};
        const auto poles = Horizons(a).between(lower, upper);
        const Wide drag = a * (moments.drag + (hi < 0.125 ? Wide(0) : sign * poles.rotation));
        if (lo == 0) return {orbit, moments.time, drag, INFINITY, 0, 0};
        const Wide affine = rule == AffineRule::RemoveConstant
                                ? (moments.time + moments.affine) / (Wide(hi) * hi)
                                : sign * (upper - lower) / (upper * lower) + moments.affine;
        const double delay = sign * poles.delay + moments.delay;
        return {orbit, moments.time, drag, delay, affine, 0};
    }

    template <class Target>
    __device__ __forceinline__ RadialPath monotone(Orbit orbit, const Ray& ray, Wide b, Wide height,
                                                   double horizon, Target target) const {
        if (height.high >= 0.1) {
            const double limit = ray.su > 0 ? nextafter(horizon, 0.0) : 0;
            const double far = std::is_same_v<Target, AtTime> ? limit : ray.uf;
            const double inner = fmax(ray.u0, far);
            // Even without a minimum outside the horizon, U may become
            // very small. In t = -log(1-u), evaluate U/(1-u)^2 directly.
            // Factor (1+u)^2 - 4u^2 = (1-u)(1+3u) first for K near 4.
            if (inner > 0.75 && (*this)(inner) < 0.125) {
                const Wide a = ray.a, K = 0.5 * d;
                const Wide offset = 1 + a * (a - ray.L);
                const double edge = (offset * offset + K * (1 - a * a)).high;
                auto map = [&](double t) {
                    const double x = exp(-t), u = t < 0.5 ? -expm1(-t) : 1 - x;
                    const double z = u / x;
                    const double tail = fma(z * z, edge, 2 * (1 + u) * (offset.high / x));
                    const double norm = fma(u * u, (4 - K).high + tail, x * (1 + 3 * u));
                    const double rate = rsqrt(norm);
                    return Node{u, x, x * (norm * rate), rate, rate - 1};
                };
                double end = ray.uf;
                if constexpr (std::is_same_v<Target, AtTime>) {
                    const double y = invert_time(-ray.su * log1p(-ray.u0), -ray.su * log1p(-limit),
                                                 target.elapsed.high, [&](double t) { return map(ray.su * t); });
                    if (!isfinite(y)) return rejected(Orbit::BeyondExterior);
                    target.u = end = -expm1(-ray.su * y);
                }
                const double lo = fmin(ray.u0, end), hi = fmax(ray.u0, end);
                const Wide length = LogInterval::log_ratio(1 - Wide(lo), 1 - Wide(hi));
                return segment(orbit, ray, lo, hi, -log1p(-lo), length, 1, 0, map);
            }
            double end = ray.uf;
            auto map = [&](double u) {
                const double p = u * u * fma(u, fma(u, e.high, d.high), c.high);
                return normalized(u, 1 - u, 1, 1, p);
            };
            if constexpr (std::is_same_v<Target, AtTime>) {
                const double y = invert_time(ray.su * ray.u0, ray.su * limit, target.elapsed.high,
                                             [&](double t) { return map(ray.su * t); });
                if (!isfinite(y)) return rejected(Orbit::BeyondExterior);
                target.u = end = ray.su * y;
            }
            const double lo = fmin(ray.u0, end), hi = fmax(ray.u0, end);
            // On a broad direct interval tilt the nodes toward the
            // exterior where the quartic first changes appreciably.
            // The Jacobian stays in [1/2, 3/2] because hi-lo <= 1.
            const double bend = -(hi - lo) * 0.5;
            return segment(orbit, ray, lo, hi, lo, Wide(hi) - lo, 1, bend, map);
        }

        // U(b+x) = height + x^2 (k + j x + e x^2). Factor out the
        // actual conjugate pair so the logarithmic map leaves just a
        // quadratic under the radical, even for tiny positive minima.
        // Solve (z-k)(z^2-4e*height) = j^2*height on z >= k. Here
        // e <= 0, so the cubic increases and is convex on this branch.
        const Wide k = b * (4 * e * b + 1.5 * d);
        const Wide j = 4 * e * b + d;
        const Wide f = 4 * e * height;
        const Wide rhs = j * j * height;
        // The tangent at k and the cube root both bound z-k above.
        // Avoid the ill-conditioned tangent when k is tiny.
        double z0 = k.high;
        if (rhs.high > k.high * (k.high * k.high - f.high)) z0 += cbrt(rhs.high);
        for (int i = 0; i < 8; ++i) {
            const double d0 = fma(z0, z0, -f.high), shift = z0 - k.high;
            const double dz = fma(shift, d0, -rhs.high) / fma(2 * z0, shift, d0);
            z0 -= dz;
            if (fabs(dz) <= 1e-12 * z0) break;
        }
        const Wide z = z0 - ((z0 - k) * (Wide(z0) * z0 - f) - rhs) / (3 * z0 * z0 - 2 * k.high * z0 - f.high);
        // U = (x^2 - 2*shift*x + product) (constant + B*x + e*x^2).
        // Recenter both factors at the midpoint of the conjugate pair.
        const Wide difference = nullpath::motion::positive_root(z * z - f);
        const Wide constant = 0.5 * (z + difference);
        const Wide product = height / constant;
        const Wide shift = 0.5 * j * product / difference;
        const Wide width2 = product - shift * shift;
        b = b + shift;
        const Wide model = constant + shift * (j + 3 * e * shift);
        const Wide rate = 1 / nullpath::motion::positive_root(model);
        const double linear = ((j + 4 * e * shift) / model).high;
        const double quadratic = e.high / model.high;
        Wide end = ray.uf;
        auto at = [&](double x, double model_speed) {
            return normalized(b.high + x, (1 - b).high - x, model_speed, rate.high,
                              x * fma(x, quadratic, linear));
        };
        if constexpr (std::is_same_v<Target, AtTime>) {
            const double limit = ray.su > 0 ? nextafter(horizon, 0.0) : 0;
            const double width = sqrt(width2.high);
            const double y =
                invert_time(asinh(ray.su * (ray.u0 - b).high / width), asinh(ray.su * (limit - b).high / width),
                            target.elapsed.high, [&](double t) {
                                return at(ray.su * width * sinh(t), width * cosh(t) / rate.high);
                            });
            if (!isfinite(y)) return rejected(Orbit::BeyondExterior);
            end = b + ray.su * width * sinh(y);
            target.u = end;
        }
        auto leg = [&](Wide near, Wide far, double side) {
            if ((near - far) == 0) return RadialPath{orbit, 0, 0, 0, 0, 0};
            const Wide x = side * (near - b), z = side * (far - b);
            const LogInterval log(x, z, nullpath::motion::positive_root(x * x + width2),
                                  nullpath::motion::positive_root(z * z + width2));
            auto map = [&](double t) {
                const double p = log.far * exp(-t);
                const double x = 0.5 * (p - width2.high / p);
                return at(side * x, (p - x) * (model.high * rate.high));
            };
            return segment(orbit, ray, side < 0 ? far : near, side < 0 ? near : far, 0, log.length, rate, 0, map);
        };
        const Wide lo = ray.su > 0 ? Wide(ray.u0) : end;
        const Wide hi = ray.su > 0 ? end : Wide(ray.u0);
        if ((hi - b).high <= 0) return leg(hi, lo, -1);
        if ((lo - b).high >= 0) return leg(lo, hi, 1);
        const auto left = leg(b, lo, -1);
        const auto right = leg(b, hi, 1);
        return {orbit,
                left.mino_time + right.mino_time,
                left.drag + right.drag,
                left.delay + right.delay,
                left.affine + right.affine,
                0};
    }

    template <class Target>
    __device__ __forceinline__ RadialPath trace(const Ray& ray, double horizon, Target target) const {
        const double u0 = ray.u0;
        const double uf = ray.uf;
        const double distance = ray.su * (uf - u0);
        const Branch branch =
            ray.branch == Branch::First ? (distance < 0.0 ? Branch::AfterTurn : Branch::Direct) : ray.branch;
        const double c2 = c.high, c3 = d.high, c4 = e.high;
        const Orbit missed = uf == 0.0 && ray.su > 0 ? Orbit::Captured : Orbit::MissingTurn;
        if (branch == Branch::Direct && distance < 0.0) return rejected(Orbit::MissingTurn);
        if (e == 0.0 && d == 0.0) {
            if (branch == Branch::AfterTurn) return rejected(missed);
            // The constant radial potential needs no quadrature.
            // These rays have constant latitude, so a crossing query
            // has already excluded them.
            const Wide lo = fmin(u0, uf), hi = fmax(u0, uf);
            if (lo == hi.high) return {Orbit::Radial, 0, 0, 0, 0, 0};
            const Wide time = hi - lo;
            const auto poles = Horizons(ray.a).between(lo, hi);
            const Wide affine = lo == 0 ? Wide(0) : time / (hi * lo);
            return {Orbit::Radial, time, ray.a * (poles.rotation - time.high), poles.delay, affine, 0};
        }

        // U' = u (2c + 3du + 4eu^2). For Q > 0 the smaller positive
        // stationary point is the only possible minimum outside the horizon.
        // Use the conjugate formula, which works for e = 0 (cubic) as well.
        const double disc = 9.0 * c3 * c3 - 32.0 * c2 * c4;
        const double minimum = c2 < 0.0 && disc > 0.0 ? -4.0 * c2 / (3.0 * c3 + sqrt(disc)) : INFINITY;
        Wide stationary = minimum;
        if (minimum < horizon && fabs((*this)(minimum)) < 0.1)
            stationary = -4 * c / (3 * d + nullpath::motion::positive_root(9 * d * d - 32 * c * e));
        Wide height = minimum < horizon ? value(stationary) : Wide(1);
        if (fabs(height.high) < 1e-8) {
            // The linear term vanishes at the stationary point. Move
            // the compensated value at its high word to the true minimum.
            height = minimum_height(ray, stationary);
        }
        const double barrier = height.high;
        // Only the cubic rounding remainder is unresolved after the
        // stationary point correction. Near maximal spin even a change
        // of one ulp in Q can move the minimum by less than epsilon^2.
        constexpr double noise = 64 * DBL_EPSILON * DBL_EPSILON * DBL_EPSILON;
        if (minimum < horizon && fabs(barrier) <= noise * (1 - c2 * minimum * minimum))
            return rejected(Orbit::Critical);

        if (barrier > 0.0) {
            if (branch == Branch::AfterTurn) return rejected(missed);
            Orbit orbit = e == 0.0 ? Orbit::ComplexCubic : Orbit::MixedQuartic;
            if (c4 > 0.0) {
                // Q < 0. The two real roots, if present, are negative.
                if (disc <= 0.0 || (*this)((-3.0 * c3 - sqrt(disc)) / (8.0 * c4)) > 0.0)
                    orbit = Orbit::ComplexQuartic;
            }
            return monotone(orbit, ray, stationary, height, horizon, target);
        }

        // The minimum separates the two allowed intervals. Only the
        // root on the launch side can be visited by this photon.
        const double side = u0 < minimum ? -1.0 : 1.0;
        const TurnMap map = turning_point(stationary, height, side, horizon);
        const Wide turn = map.turn;
        if (!(turn.high > 0 && map.slope > 0)) return rejected(Orbit::Critical);
        if (side * (u0 - turn.high) < 0) return rejected(Orbit::Forbidden);
        if (side * (uf - turn.high) < 0) return rejected(uf == 0 ? Orbit::Captured : Orbit::Forbidden);
        const Orbit orbit = side < 0 ? (e == 0.0 ? Orbit::OuterCubic : Orbit::OuterQuartic)
                                     : (e == 0.0 ? Orbit::InnerCubic : Orbit::InnerQuartic);

        auto leg = [&](Wide near, Wide far) {
            // Use the same unrounded turn in the analytic terms and the
            // quadrature. An ulp in the span can dominate a short return.
            if ((near - far) == 0) return RadialPath{orbit, 0, 0, 0, 0, 0};
            const Wide lo = side < 0 ? far : near;
            const Wide hi = side < 0 ? near : far;
            const Wide x = side * (near - turn), z = side * (far - turn);
            Wide start = 0, length = 0;
            double anchor = 0;
            if (map.gap == 0) {
                start = nullpath::motion::positive_root(x);
                length = (hi - lo) / (start + nullpath::motion::positive_root(z));
            } else {
                const Wide half = 0.5 * map.gap;
                const LogInterval log(x + half, z + half, nullpath::motion::positive_root(x * (x + map.gap)),
                                      nullpath::motion::positive_root(z * (z + map.gap)));
                length = log.length;
                anchor = log.far;
            }
            // For an outer turn the second radical varies fastest near
            // the far end. Move some nodes there while preserving both
            // ends and the exact integral of the constant rate. On a
            // full outer leg the largest Jacobian is twice the smallest.
            const double bend = map.gap == 0 && side < 0 ? 1 / (3 * sqrt(turn.high)) : 0;
            auto sample = [&](double t) {
                if (map.gap == 0) return map.at(t * t, t * (0.5 * map.slope * map.rate.high));
                const double p = anchor * exp(-t);
                const double delta = p - 0.5 * map.gap.high;
                const double x = 0.5 * delta * delta / p;
                return map.at(x, (delta - x) * (map.quadratic * map.rate.high));
            };
            return segment(orbit, ray, lo, hi, start, length, map.rate, bend, sample);
        };
        const Wide launch = u0 == turn.high ? turn : Wide(u0);
        Wide end = uf == turn.high ? turn : Wide(uf);
        if constexpr (std::is_same_v<Target, AtTime>) {
            // Near infinity subtracting a displacement from the turning
            // radius loses a short advance. Expand at the launch point
            // through the cubic term where |t|/u_turn is small.
            const double t = target.elapsed.high;
            if (u0 < 0.5 * turn.high && t < 1e-4 * turn.high) {
                const double v = ray.su * sqrt((*this)(u0));
                const double acc = u0 * (c2 + u0 * (1.5 * c3 + 2 * c4 * u0));
                const double jerk = v * (c2 + u0 * (3 * c3 + 6 * c4 * u0));
                end = launch + target.elapsed * fma(t, fma(t, jerk / 6, 0.5 * acc), v);
                if (end.high < 0) return rejected(Orbit::BeyondExterior);
            } else {
                const auto approach = leg(turn, launch);
                const Wide start = side * ray.su * approach.mino_time;
                const double finish = (start + target.elapsed).high;
                end = map.position(finish);
                if (!isfinite(end.high) || side * (end - turn).high < 0) return rejected(Orbit::BeyondExterior);
                if (end.high < 0) end = 0;
                if (end.high >= horizon) end = nextafter(horizon, 0.0);
                if (start.high < 0 && finish > 0) {
                    const auto departure = leg(turn, end);
                    target.u = end;
                    return {orbit,
                            approach.mino_time + departure.mino_time,
                            approach.drag + departure.drag,
                            approach.delay + departure.delay,
                            approach.affine + departure.affine,
                            1};
                }
                if (ray.su * (end - launch).high < 0) end = launch;
            }
            target.u = end;
        }
        const double order = side * (end - launch).high;
        const Wide near = order < 0 ? end : launch;
        const Wide far = order < 0 ? launch : end;
        if (branch == Branch::Direct) return leg(near, far);
        if (ray.su * (turn.high - u0) < 0) return rejected(Orbit::MissingTurn);

        // Fold the return onto the incoming leg. Only the common interval
        // from the turn to the nearer endpoint is visited twice.
        const auto common = leg(turn, near);
        const auto tail = leg(near, far);
        return {orbit,
                2 * common.mino_time + tail.mino_time,
                2 * common.drag + tail.drag,
                2 * common.delay + tail.delay,
                2 * common.affine + tail.affine,
                1};
    }
};

constexpr double pi = 3.14159265358979323846;

struct PolarPath {
    double mu;
    Wide azimuth;
    double mu2_integral;
    int turns;
};

// The phase increases even through a polar turn. Points on the phase
// circle avoid subtracting almost equal absolute angles on a short arc.
struct Angle {
    double c, s;

    __device__ Angle rotate(Angle by) const { return {fma(c, by.c, -s * by.s), fma(s, by.c, c * by.s)}; }

    __device__ Angle opposite() const { return {-c, -s}; }

    // The side immediately after a zero assigns turns to (start,end].
    __device__ int half_cycle() const { return s == 0 ? int(c < 0) : int(s < 0); }
};

struct PolarArc {
    Wide angle;
    Angle rotation, end;

    // Count zeros of sin(theta) in (start,end]. A vortical orbit
    // also turns at zeros of cos(theta), but only a zero of sin(theta)
    // can represent a change of meridian at the axis.
    __device__ int extrema(Angle first, Angle last, int half) const {
        const int side = last.half_cycle() ^ (half & 1);
        if (first.half_cycle() == side) return half;
        const double sine = (half & 1) ? -rotation.s : rotation.s;
        return half + (sine < 0 ? -1 : 1);
    }
};

struct PolarIntegrals {
    double correction, precession, latitude;
};

// The polar recurrence needs 1/(2j) in every lane.
__constant__ double reciprocal_even[] = {
    0.5/1, 0.5/2, 0.5/3, 0.5/4, 0.5/5, 0.5/6, 0.5/7, 0.5/8,
    0.5/9, 0.5/10, 0.5/11, 0.5/12, 0.5/13, 0.5/14, 0.5/15, 0.5/16,
    0.5/17, 0.5/18, 0.5/19, 0.5/20, 0.5/21, 0.5/22, 0.5/23, 0.5/24,
    0.5/25, 0.5/26, 0.5/27, 0.5/28, 0.5/29, 0.5/30, 0.5/31, 0.5/32,
    0.5/33, 0.5/34, 0.5/35, 0.5/36, 0.5/37, 0.5/38, 0.5/39, 0.5/40,
    0.5/41, 0.5/42, 0.5/43, 0.5/44, 0.5/45, 0.5/46, 0.5/47, 0.5/48,
};

// Write mu^2 = bottom + span cos^2(theta) and
// g = (1-mu^2)/(1-bottom) = sin^2(theta) + beta^2 cos^2(theta).
// Then theta' = scale sqrt(1-k g). The pole in dphi/dtheta is the
// argument of an ellipse. Subtract it analytically, leaving three
// smooth integrals over the same arc, including for very small L.
struct Oscillation {
    // The series uses the root mean square phase speed as the unit
    // of frequency. The local correction and quadrature use scale.
    enum class Rule { CenteredSeries, Quadrature };
    Wide scale, frequency;
    double bottom, span, beta, k, min_rate2;

    __device__ Oscillation(const Ray& ray, Wide c) : scale(0), frequency(0) {
        const Wide a2 = Wide(ray.a) * ray.a;
        if (ray.Q >= 0) {
            const Wide gap = nullpath::motion::positive_root(c * c + 4 * a2 * ray.Q);
            const Wide top = c.high < 0 ? 2 * ray.Q / (gap - c) : (gap + c) / (2 * a2);
            const Wide scale2 = a2 + 0.5 * (gap - c);
            scale = nullpath::motion::positive_root(scale2);
            frequency = nullpath::motion::positive_root((3 * gap - c) * 0.25);
            bottom = 0;
            span = top.high;
            beta = ray.L / scale.high;
            k = a2.high / scale2.high;
            min_rate2 = ray.Q / (span * scale2.high);
        } else {
            // For a vortical ray near the spin axis solve for the
            // extrema of 1-mu^2. Their separation can be much smaller
            // than the terms in the discriminant of the mu^2 equation.
            const Wide sum = a2 + ray.Q + Wide(ray.L) * ray.L;
            const Wide product = 2 * Wide(ray.a) * ray.L;
            const Wide gap = nullpath::motion::positive_root((sum - product) * (sum + product));
            const Wide top = (gap + c) / (2 * a2);
            frequency = nullpath::motion::positive_root(c * 0.5);
            scale = fabs(ray.a);
            bottom = (-ray.Q / (a2 * top)).high;
            span = (gap / a2).high;
            k = ((sum + gap) / (2 * a2)).high;
            beta = ray.L / (scale.high * k);
            min_rate2 = bottom;
        }
    }

    // Use the polar potential before rounding at either extremum.
    __device__ Angle at(double mu, const Ray& ray) const {
        const Wide m2 = Wide(mu) * mu, a2 = Wide(ray.a) * ray.a;
        const double w2 = fmax(0.0, nullpath::motion::polar_potential(m2, a2, ray.L, ray.Q).high);
        if (ray.Q >= 0) {
            const double s2 = w2 / (ray.Q + a2.high * m2.high * span);
            return {mu / sqrt(span), -ray.sm * sqrt(s2)};
        }
        const double direction = -copysign(1.0, mu) * ray.sm;
        const double x = k < 0.5 ? k - (1 - m2).high : m2.high - bottom;
        if (x > 0.5 * span) {
            const double s2 = fmin(1.0, w2 / (a2.high * span * x));
            return {sqrt(1 - s2), direction * sqrt(s2)};
        }
        const double c2 = fmin(1.0, w2 / (a2.high * span * (span - x)));
        return {sqrt(c2), direction * sqrt(1 - c2)};
    }

    __device__ double amplitude_fraction() const { return bottom == 0 ? span : span / k; }

    __device__ double rate_squared(double cosine) const {
        return fma(k * amplitude_fraction(), cosine * cosine, min_rate2);
    }

    // Near the polar separatrix, k can approach one. Integrate the
    // pole-free rates directly instead of summing a slowly converging
    // series. Form the small minimum rate from Q, never from 1-k.
    __device__ PolarIntegrals quadrature(Angle start, double delta) const {
        const auto values = integrate(0, 1, [&](double t) {
            double s, c;
            sincos(t * delta, &s, &c);
            const Angle point = start.rotate({c, s});
            const double g = fma(beta * beta, point.c * point.c, point.s * point.s);
            const double rate = sqrt(rate_squared(point.c));
            const double dt = delta / rate;
            const double precession = k * dt / (1 + rate);
            return Moments{g * precession, precession, dt * fma(span, point.c * point.c, bottom), 0};
        });
        return {values.time.high, values.drag.high, values.delay};
    }

    __device__ double mean_offset() const { return k * (1 - 0.5 * amplitude_fraction()); }

    // m <= 3/11 bounds both ratios d and r below by zero and above
    // by 3/8. The binomial weight at order 49 is then below 2e-22.
    __device__ Rule rule() const {
        return mean_offset() <= 3.0 / 11 ? Rule::CenteredSeries : Rule::Quadrature;
    }

    __device__ Wide time_scale() const { return rule() == Rule::CenteredSeries ? frequency : scale; }

    // Set z = -cos(2 theta). Then v^2 = (1-m)(1-d z) and
    // k g = (1-m)(r+d z). Integrate powers of z by parts. For the
    // smooth azimuth use the divided difference of (1-y)^(-1/2)
    // at y = d z and -r. No subtraction of two nearly equal rates.
    __device__ PolarIntegrals integrals(Angle start, const PolarArc& arc) const {
        if (rule() == Rule::Quadrature) return quadrature(start, arc.angle.high);
        const Angle end = arc.end;
        const double z0 = fma(start.s, start.s, -start.c * start.c);
        const double z1 = fma(end.s, end.s, -end.c * end.c);
        // Keep the boundary terms as differences even on short arcs.
        const double dz = 2 * arc.rotation.s * fma(start.c, end.s, start.s * end.c);
        double boundary = arc.rotation.s * fma(start.c, end.c, -start.s * end.s);
        double left = start.s * start.c;
        double older = 0, moment = arc.angle.high;
        const double inverse = 1 / (1 - mean_offset());
        const double r = mean_offset() * inverse;
        const double d = 0.5 * k * amplitude_fraction() * inverse;
        double weight = 1, bound = 1, divided = 0;
        PolarIntegrals sum{};
#pragma unroll 1
        for (const double inv : reciprocal_even) {
            const double next = fma(1 - 2 * inv, older, -2 * inv * boundary);
            sum.latitude = fma(weight, fma(0.5 * span, moment - next, bottom * moment), sum.latitude);
            divided = (1 - inv) * fma(-r, divided, weight * moment);
            sum.precession += divided;
            weight *= d * (1 - inv);
            sum.correction = fma(weight, next, sum.correction);
            bound *= r * (1 - inv);
            if (bound < 2e-18) break;
            older = moment;
            moment = next;
            boundary = fma(z1, boundary, dz * left);
            left *= z0;
        }
        const double conversion = scale.high / frequency.high;
        sum.latitude *= conversion;
        sum.precession *= k * inverse * conversion;
        return sum;
    }

    __device__ PolarPath coordinates(Angle start, const PolarArc& arc, const PolarIntegrals& values,
                                     double mu) const {
        const int half = int(nearbyint(arc.angle.high / pi));
        const int parity = (half & 1) ? -1 : 1;
        const int peaks = arc.extrema(start, arc.end, half);
        const int troughs = bottom == 0 ? 0 : arc.extrema({-start.s, start.c}, {-arc.end.s, arc.end.c}, half);
        const double dot = fma(start.s, arc.end.s, beta * beta * start.c * arc.end.c);
        const double angle = atan2(beta * parity * arc.rotation.s, parity * dot);
        const Wide half_turn = Wide::sum(pi, 1.2246467991473532e-16);
        const Wide azimuth = beta == 0 ? peaks * half_turn
                                       : copysign(double(half), beta) * half_turn +
                                             Wide::sum(angle, beta * values.precession);
        return {mu, azimuth, values.latitude / scale.high, peaks + troughs};
    }

    // A latitude fixes the angle before the radial motion is solved.
    // Use the half angle when both points are on the same monotone
    // piece. This distinguishes the next representable latitude from
    // a full oscillation back to the launch point.
    __device__ PolarArc encounter(Angle start, double mu0, double target, Angle end, int index) const {
        const Wide cycle = (bottom == 0 ? 2 : 1) * Wide::sum(pi, 1.2246467991473532e-16);
        auto forward = [&](Angle dest) {
            const double y = start.s + dest.s;
            const double x = bottom == 0 ? (mu0 - target) / sqrt(span)
                                         : (mu0 - target) * (mu0 + target) / (span * (start.c + dest.c));
            Angle rotation = Angle{start.c, -start.s}.rotate(dest);
            double angle = atan2(rotation.s, rotation.c);
            if (start.s * dest.s >= 0 && y != 0 && fabs(x) < fabs(y)) {
                const double tangent = x / y;
                angle = 2 * atan(tangent);
                rotation = {(1 - tangent * tangent) / (1 + tangent * tangent),
                            2 * tangent / (1 + tangent * tangent)};
            }
            if (angle > 0) return PolarArc{angle, rotation, dest};
            if (bottom != 0) return PolarArc{cycle + angle, rotation.opposite(), dest.opposite()};
            return PolarArc{cycle + angle, rotation, dest};
        };
        PolarArc arc = forward(end);
        if (end.s != 0 && (bottom == 0 || end.c != 0)) {
            const PolarArc other = forward({end.c, -end.s});
            if ((other.angle - arc.angle).high < 0) {
                if (index % 2 == 0) arc = other;
            } else if (index % 2 == 1)
                arc = other;
            index /= 2;
        }
        if (bottom != 0 && index % 2) {
            arc.end = arc.end.opposite();
            arc.rotation = arc.rotation.opposite();
        }
        arc.angle = arc.angle + index * cycle;
        return arc;
    }

    // A small signed rotation without another reduction modulo 2*pi.
    // Both Taylor remainders are below 2e-18 for |angle| <= 0.01.
    __device__ static Angle small_rotation(double angle) {
        const double q = angle * angle;
        return {fma(q, fma(q, fma(q, -1.0/720, 1.0/24), -0.5), 1.0),
                angle * fma(q, fma(q, 1.0/120, -1.0/6), 1.0)};
    }

    // Finish a short arc in scaled Mino time s rather than solving for
    // another angular integral. v = dchi/ds obeys v''=2v(A-v^2),
    // A = 1 - k*(1+beta^2)/2. Factor the modulation out of v(s)-v(0)
    // so the latitude moment is well conditioned even at zero spin.
    __device__ PolarPath finish(const Ray& ray, Angle start, PolarArc arc, PolarIntegrals values,
                                double v, double dt, double variation, double mean) const {
        const double c = arc.end.c, s = arc.end.s;
        const double a1 = -c * s;
        const double a2 = -0.5 * v * fma(c, c, -s * s);
        const double a3 = (1 - mean - 3 * v * v) * a1 / 3;
        // Average of b and b^2, where v(t) = v + variation*b(t).
        const double b = dt * (0.5 * a1 + dt * (a2 / 3 + dt * (0.25 * a3)));
        const double b2 = dt * dt * a1 * (a1 / 3 + 0.5 * dt * a2);
        const double step = dt * fma(variation, b, v);
        const Angle rotation = small_rotation(step);
        const PolarArc final{arc.angle + step, arc.rotation.rotate(rotation), arc.end.rotate(rotation)};
        const double mu = bottom == 0
                              ? fma(-sqrt(span) * start.s, final.rotation.s, ray.mu0 * final.rotation.c)
                              : copysign(sqrt(fma(span, final.end.c * final.end.c, bottom)), ray.mu0);
        // mu^2 changes by span*(2vb + variation*b^2). The residual
        // azimuth rate in scaled time is k/(1+v(t)).
        const double latitude = bottom + span * (c * c + 2 * v * b + variation * b2);
        const double inverse = 1 / (1 + v);
        const double r = variation * inverse;
        const double linear = dt * a1;
        const double b3 = 0.25 * linear * linear * linear;
        const double precession = k * inverse * (1 - r * (b - r * (b2 - r * b3)));
        values.latitude = fma(dt, latitude, values.latitude);
        values.precession = fma(dt, precession, values.precession);
        return coordinates(start, final, values, fmax(-1.0, fmin(1.0, mu)));
    }

    // Solve for the correction to uniform motion. Carry the low part
    // of the phase into the final rotation, even after many turns.
    __device__ PolarPath advance(const Ray& ray, Wide elapsed) const {
        const Angle start = at(ray.mu0, ray);
        const Wide total = time_scale() * elapsed;
        if (!(total.high <= 1e9)) return {NAN, NAN, NAN, 0};
        const double mean = mean_offset();
        const double start_rate = sqrt(rate_squared(start.c));
        const double variation = k * amplitude_fraction();
        const double conversion = rule() == Rule::CenteredSeries ? scale.high / frequency.high : 1;
        Wide delta = rule() == Rule::CenteredSeries
                         ? total
                         : total * start_rate /
                               (1 + 0.5 * total.high * fmax(0.0, variation * start.s * start.c / start_rate));
        for (int i = 0; i < 8; ++i) {
            double s, x;
            sincos(delta.high, &s, &x);
            Angle rotation{fma(-delta.low, s, x), fma(delta.low, x, s)};
            if (i == 0 && k < 0.1) {
                // Integrate the first oscillating term of 1/v about
                // its mean. Evaluate the boundary sine as a difference
                // on the circle, including on arcs shorter than one ulp.
                const Angle end = start.rotate(rotation);
                const double change = rotation.s * fma(start.c, end.c, -start.s * end.s);
                const double shift = 0.25 * variation * change / (1 - mean);
                if (fabs(shift) <= 0.01) {
                    delta = delta + shift;
                    rotation = rotation.rotate(small_rotation(shift));
                }
            }
            const PolarArc arc{delta, rotation, start.rotate(rotation)};
            auto values = integrals(start, arc);
            const double residual = ((delta - total).high + values.correction) * conversion;
            const double rate2 = rate_squared(arc.end.c);
            const double rate = sqrt(rate2);
            // The first omitted term in the local integrals scales
            // as dt^5. Scale down again for short requested arcs.
            if (fabs(residual) <= 0.0006 * fmin(1.0, total.high))
                return finish(ray, start, arc, values, rate, -residual, variation, mean);
            const double curvature = variation * arc.end.c * arc.end.s;
            delta = delta - residual * rate2 / (rate - 0.5 * residual * curvature);
        }
        return {NAN, NAN, NAN, 0};
    }
};

__device__ PolarPath polar_endpoint(const Ray& ray, Wide coefficient, Wide elapsed) {
    const double mu = ray.mu0, time = elapsed.high;
    if (ray.Q == 0 && (mu == 0 || (ray.a == 0 && ray.L == 0))) return {mu, ray.L * time, mu * mu * time, 0};
    const Oscillation motion(ray, coefficient);
    if (!(motion.span >= 0 && motion.bottom >= 0)) return {NAN, NAN, NAN, 0};
    if (motion.span == 0) return {mu, ray.L == 0 ? 0.0 : ray.L * time / (1 - mu * mu), mu * mu * time, 0};
    return motion.advance(ray, elapsed);
}

__device__ Endpoint invalid_endpoint(Orbit reason) {
    return {reason, 0, 0, NAN, NAN, NAN, NAN, NAN};
}

__device__ bool physical(const Ray& ray, const RadialPotential& potential, double horizon) {
    const Wide m2 = Wide(ray.mu0) * ray.mu0;
    const double polar_speed2 = nullpath::motion::polar_potential(m2, Wide(ray.a) * ray.a, ray.L, ray.Q).high;
    const double noise = 32 * DBL_EPSILON * (fabs(ray.Q) + m2.high * (ray.L * ray.L + ray.a * ray.a));
    return fabs(ray.a) < 1 && fabs(ray.mu0) <= 1 && polar_speed2 >= -noise && ray.u0 >= 0 && ray.uf >= 0 &&
           ray.u0 < horizon && ray.uf < horizon && isfinite(potential.c.high) && isfinite(potential.d.high) &&
           potential.d.high >= 0 && isfinite(potential.e.high) && (ray.su == 1 || ray.su == -1) &&
           (ray.sm == 1 || ray.sm == -1) &&
           (ray.branch == Branch::First || ray.branch == Branch::Direct || ray.branch == Branch::AfterTurn);
}

__device__ Endpoint coordinates(const Ray& ray, const RadialPath& path, const PolarPath& polar) {
    if (!(fabs(polar.mu) <= 1)) return invalid_endpoint(Orbit::PolarLimit);
    if (path.mino_time == 0) return {path.orbit, path.turns, 0, 0, ray.mu0, 0, 0, 0};

    const Wide lambda = path.affine + ray.a * ray.a * polar.mu2_integral;
    const double affine = ray.u0 == 0 || ray.uf == 0 ? INFINITY : lambda.high;
    const double t = ray.u0 == 0 || ray.uf == 0 ? INFINITY : (lambda + path.delay).high;
    const double phi = (polar.azimuth + path.drag).high;
    if (!isfinite(phi) || !(affine > 0) || isnan(t) ||
        (ray.u0 > 0 && ray.uf > 0 && (!isfinite(affine) || !isfinite(t))))
        return invalid_endpoint(Orbit::IntegrationLimit);
    return {path.orbit, path.turns, polar.turns, path.mino_time.high, polar.mu, phi, t, affine};
}

__device__ __forceinline__ Endpoint solve(const Ray& ray) {
    const double horizon = 1.0 / (1.0 + sqrt((1 - ray.a) * (1 + ray.a)));
    const RadialPotential potential{ray.a, ray.L, ray.Q};
    if (!physical(ray, potential, horizon)) return invalid_endpoint(Orbit::Forbidden);
    const auto path = potential.trace(ray, horizon, AtRadius{});
    if (static_cast<int>(path.orbit) <= 0) return invalid_endpoint(path.orbit);
    if (!isfinite(path.mino_time.high)) return invalid_endpoint(Orbit::IntegrationLimit);
    return coordinates(ray, path, polar_endpoint(ray, potential.c, path.mino_time));
}

__device__ __forceinline__ Crossing solve(const LatitudeRay& query) {
    Ray ray{query.u0, query.u0, query.mu0, query.a, query.L, query.Q, query.su, query.sm, Branch::Direct};
    const double horizon = 1.0 / (1.0 + sqrt((1 - ray.a) * (1 + ray.a)));
    const RadialPotential potential{ray.a, ray.L, ray.Q};
    if (!physical(ray, potential, horizon)) return {NAN, invalid_endpoint(Orbit::Forbidden)};
    if (query.encounter < 1 || !(fabs(query.target) <= 1) || (ray.Q <= 0 && ray.mu0 * query.target <= 0) ||
        (ray.Q == 0 && (ray.a == 0 || potential.c.high <= 0)))
        return {NAN, invalid_endpoint(Orbit::PolarLimit)};
    const Oscillation motion(ray, potential.c);
    if (!(motion.span > 0 && fabs(query.target) >= sqrt(motion.bottom) &&
          fabs(query.target) <= sqrt(motion.bottom + motion.span)))
        return {NAN, invalid_endpoint(Orbit::PolarLimit)};
    const Angle start = motion.at(ray.mu0, ray);
    const Angle end = motion.at(query.target, ray);
    const auto arc = motion.encounter(start, ray.mu0, query.target, end, query.encounter - 1);
    if (arc.angle.high > 1e9) return {NAN, invalid_endpoint(Orbit::BeyondExterior)};
    // A Q=0 photon can approach the equator only asymptotically.
    if (ray.Q == 0 &&
        arc.extrema({-start.s, start.c}, {-arc.end.s, arc.end.c}, int(nearbyint(arc.angle.high / pi))) != 0)
        return {NAN, invalid_endpoint(Orbit::PolarLimit)};
    const auto values = motion.integrals(start, arc);
    const Wide time = (arc.angle + values.correction) / motion.time_scale();
    if (!(time.high > 0 && isfinite(time.high))) return {NAN, invalid_endpoint(Orbit::BeyondExterior)};
    const auto polar = motion.coordinates(start, arc, values, query.target);
    Wide predicted = 0;
    auto path = potential.trace(ray, horizon, AtTime{time, predicted});
    if (static_cast<int>(path.orbit) <= 0) return {NAN, invalid_endpoint(path.orbit)};
    // The radial quadrature independently measures the time of the
    // predicted event. Reject a continuation through infinity or the
    // horizon, then use the residual to refine u as well as the moments.
    const double dtau = (time - path.mino_time).high;
    const double u = predicted.high;
    const double velocity = (path.turns ? -ray.su : ray.su) * sqrt(fmax(0.0, potential.value(predicted).high));
    const double finish = (predicted + dtau * velocity).high;
    if (!(fabs(dtau) <= 1e-9 * fmax(1.0, time.high) && finish >= 0 && finish < horizon))
        return {NAN, invalid_endpoint(Orbit::BeyondExterior)};
    if (u > 0) {
        const Wide gap = 1 - predicted;
        const double delta = (gap * gap - (1 - Wide(ray.a) * ray.a) * predicted * predicted).high;
        const double h = (1 + Wide(ray.a) * (Wide(ray.a) - ray.L) * predicted * predicted).high;
        path.affine = path.affine + dtau / (u * u);
        path.delay += dtau * 2 * h / (u * delta);
        path.drag = path.drag + dtau * ray.a * u * (2 - ray.a * ray.L * u) / delta;
    }
    path.mino_time = time;
    ray.uf = finish;
    return {finish, coordinates(ray, path, polar)};
}

// Leave enough registers for three resident blocks per A100 SM.
constexpr int endpoint_threads = 128;
template<class Input, class Output>
__global__ void __launch_bounds__(endpoint_threads, 3) endpoint_kernel(const Input* rays, Output* results, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) results[i] = solve(rays[i]);
}

} // namespace

namespace nullpath {
template<class Input, class Output>
cudaError_t launch(const Input* rays, Output* results, int count) {
    if (!rays || !results || count <= 0) return cudaErrorInvalidValue;
    // The input and output live for exactly one call. A single allocation
    // keeps concurrent calls independent and avoids a second device allocation.
    static_assert(sizeof(Input) % alignof(Output) == 0);
    const size_t n = static_cast<size_t>(count);
    Input* input;
    cudaError_t status = cudaMalloc(&input, n * (sizeof(Input) + sizeof(Output)));
    if (status != cudaSuccess) return status;
    auto* output = reinterpret_cast<Output*>(input + n);
    status = cudaMemcpy(input, rays, n * sizeof(Input), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) {
        endpoint_kernel<<<1 + (count - 1) / endpoint_threads, endpoint_threads>>>(input, output, count);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaMemcpy(results, output, n * sizeof(Output), cudaMemcpyDeviceToHost);
    const cudaError_t release = cudaFree(input);
    return status == cudaSuccess ? release : status;
}

extern "C" cudaError_t nullpath_trace(const Ray* rays, Endpoint* results, int count) {
    return launch(rays, results, count);
}

extern "C" cudaError_t nullpath_cross(const LatitudeRay* rays, Crossing* results, int count) {
    return launch(rays, results, count);
}
} // namespace nullpath

// The uniform grid uses affine time. The sign of uf - u0 selects
// the launch direction and imposes no bound on the last sample.
namespace {
namespace motion = nullpath::motion;
constexpr int stream_threads = 128;
static_assert(stream_threads % motion::lanes_per_sample == 0);
constexpr int samples_per_block = stream_threads / motion::lanes_per_sample;

__global__ void sample_affine_kernel(double u0, double uf, double mu0, double a, double L, double Q,
                                     double start, double step, int count, double* u, double* mu,
                                     double* t, double* phi, double* affine) {
    const int lane = threadIdx.x % motion::lanes_per_sample;
    const int idx = blockIdx.x * samples_per_block + threadIdx.x / motion::lanes_per_sample;
    if (idx >= count) return;

    const double lam = start + idx * step;
    const motion::Directions direction{uf >= u0 ? 1 : -1, mu0 <= 0.0 ? 1 : -1};
    if (!(fabs(a) < 1.0 && fabs(mu0) <= 1 && isfinite(uf) && uf >= 0.0 && u0 > 0.0 &&
          u0 < 1.0 / (1.0 + sqrt((1 - a) * (1 + a))))) {
        if (lane == 0) u[idx] = mu[idx] = t[idx] = phi[idx] = affine[idx] = NAN;
        return;
    }
    const auto sample = motion::affine_sample(u0, mu0, a, L, Q, lam, direction);
    if (lane != 0) return;
    u[idx] = sample.u.high;
    mu[idx] = sample.mu.high;
    t[idx] = sample.t.high;
    phi[idx] = sample.phi.high;
    affine[idx] = lam;
}
} // namespace

namespace nullpath {
extern "C" int nullpath_sample_affine(double u0, double uf, double mu0, double a, double L, double Q,
                                      double start, double step, int count, double* u, double* mu,
                                      double* t, double* phi, double* affine) {
    if (count <= 0 || !u || !mu || !t || !phi || !affine) return -1;
    const double end = start + (count - 1) * step;
    if (!isfinite(end) || start < 0.0 || (count > 1 && step <= 0.0)) return -1;

    const size_t n = static_cast<size_t>(count);
    double* columns;
    if (cudaMalloc(&columns, 5 * n * sizeof(double)) != cudaSuccess) return -2;
    const int blocks = 1 + (count - 1) / samples_per_block;
    sample_affine_kernel<<<blocks, stream_threads>>>(
        u0, uf, mu0, a, L, Q, start, step, count,
        columns, columns + n, columns + 2*n, columns + 3*n, columns + 4*n);
    cudaError_t status = cudaGetLastError();
    double* outputs[] = {u, mu, t, phi, affine};
    // The first synchronous copy waits for this launch on the same stream.
    for (size_t j = 0; j < 5 && status == cudaSuccess; ++j)
        status = cudaMemcpy(outputs[j], columns + j*n, n * sizeof(double), cudaMemcpyDeviceToHost);
    const cudaError_t release = cudaFree(columns);
    if (status != cudaSuccess || release != cudaSuccess) return -3;
    for (int i = 0; i < count; ++i) {
        if (!(u[i] > 0 && isfinite(u[i]) && fabs(mu[i]) <= 1 &&
              isfinite(t[i]) && isfinite(phi[i]))) return -4;
    }
    return 0;
}
} // namespace nullpath
