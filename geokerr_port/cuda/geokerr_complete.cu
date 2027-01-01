// Kerr geodesics, M = E = 1. See Dexter & Agol (2009) for the
// separation in Mino time and the eight radial cases.
#include "nullpath.h"
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <type_traits>
#include "geokerr_affine.cuh"

namespace {
using nullpath::Branch;
using nullpath::Endpoint;
using nullpath::Orbit;
using nullpath::Ray;
using nullpath::Crossing;
using nullpath::LatitudeRay;
using geokerr_motion::Wide;

// At a prescribed latitude the polar integral fixes the elapsed time.
// Invert the radial integral on a single monotone leg of the orbit.
struct AtRadius {};
struct AtTime {
    Wide elapsed;
    Wide& u;
};

struct RadialPath {
    Orbit orbit;
    Wide mino_time;
    double drag, delay, affine;
    int turns;
};

__device__ RadialPath rejected(Orbit reason) {
    return {reason, NAN, NAN, NAN, NAN, 0};
}

struct Abscissa {
    double point, gauss, kronrod;
};

// Positive Gauss-Kronrod nodes on [-1,1]. Centering the integrands
// handles the midpoint exactly. The 14 and 29 point rules integrate
// polynomials through degrees 27 and 43, respectively.
__constant__ Abscissa gauss_kronrod[] = {
    {0.10805494870734367, 0.21526385346315779, 0.10762642111411866},
    {0.21483591853348491, 0, 0.10573163984176434},
    {0.31911236892788974, 0.2051984637212956, 0.10261662732139978},
    {0.419655897642979, 0, 0.098264926472103734},
    {0.5152486363581541, 0.18553839747793782, 0.092736830017853572},
    {0.60478936594092159, 0, 0.086183762869458141},
    {0.68729290481168548, 0.15720316715819355, 0.078655797249621684},
    {0.76175675256220554, 0, 0.070102979002746979},
    {0.82720131506976502, 0.12151857068790319, 0.060667125866742153},
    {0.88291466325205703, 0, 0.050691543260465377},
    {0.92843488366357352, 0.080158087159760208, 0.04025059487268861},
    {0.96315833827885322, 0, 0.029048701261508506},
    {0.98628380869681231, 0.03511946033175186, 0.017148458909935507},
    {0.99772059375654309, 0, 0.0061395586863781312},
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

    __device__ double discrepancy(Moments other, Moments center) const {
        auto excess = [](double a, double b, double c) {
            return fabs(a - b) - 5e-14 * fmax(1.0, fabs(a + 2 * c));
        };
        return fmax(
            fmax(excess(time, other.time, center.time), excess(drag, other.drag, center.drag)),
            fmax(excess(delay, other.delay, center.delay), excess(affine, other.affine, center.affine)));
    }
};

struct Integral {
    Wide time;
    double drag, delay, affine;
};

// Subdivide only the unresolved subintervals. The dyadic index records
// the route back to the next unvisited interval without a per-ray stack.
template <class Integrand> __device__ Integral integrate(double start, double length, Integrand sample) {
    if (length == 0) return {0, 0, 0, 0};
    Wide time = 0, drag = 0, delay = 0, affine = 0;
    // In a logarithmic interval the nonconstant part decays on a
    // scale of one from the far endpoint. Double the panel width
    // towards the stationary point. Keep the embedded check on each.
    const double end = start + length;
    double width = fmin(1.5, length);
    int index = 0, divisions = 1;
    for (int i = 0; i < 511; ++i) {
        const double half = width / (2 * divisions);
        const double center = fma(double(2 * index + 1), half, start);
        // The Gauss nodes are a subset of the Kronrod nodes.
        // Integrate the midpoint as a constant for every coordinate.
        // The quadrature then needs only the deviations on each side.
        const Moments middle = sample(center);
        Moments coarse{}, fine{};
#pragma unroll 1
        for (const auto& node : gauss_kronrod) {
            const double dx = half * node.point;
            Moments pair = sample(center - dx);
            Moments right = sample(center + dx);
            pair.subtract(middle);
            right.subtract(middle);
            pair.add(1.0, right);
            coarse.add(node.gauss, pair);
            fine.add(node.kronrod, pair);
        }
        if (fine.discrepancy(coarse, middle) > 0) {
            if (divisions == (1 << 20)) break;
            index *= 2;
            divisions *= 2;
            continue;
        }
        time = time + half * Wide::sum(2 * middle.time, fine.time);
        drag = drag + half * fma(2.0, middle.drag, fine.drag);
        delay = delay + half * fma(2.0, middle.delay, fine.delay);
        affine = affine + half * fma(2.0, middle.affine, fine.affine);
        if (++index == divisions) {
            if (start + width >= end || length < 0) return {time, drag.high, delay.high, affine.high};
            start += width;
            width = fmin(2 * width, end - start);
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
__device__ Node normalized(double u, double gap, double w, double scale, double p) {
    const double r = rsqrt(1 + p);
    const double error = fma(p, r * r, fma(r, r, -1.0));
    const double residual = fma(-0.5 * r, error, r - 1.0);
    return {u, gap, w, fma(scale, residual, scale), scale * residual};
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
    double gap, outer, inner;
    Wide gap2;

    __device__ Horizons(double a)
        : gap(sqrt((1 - a) * (1 + a))), outer(1 + gap), inner(a * a / outer), gap2(1 - Wide(a) * a) {}

    __device__ double inner_distance(Wide u) const { return fma(gap, u.high, (1 - u).high); }

    __device__ double outer_distance(Wide u) const {
        const Wide x = 1 - u;
        return (x * x - gap2 * u * u).high / inner_distance(u);
    }

    struct Integrals {
        double rotation, delay;
    };

    // Integrals of 1/D and 2/(u D) from lower to upper.
    __device__ Integrals between(Wide lower, Wide upper) const {
        const double span = (upper - lower).high;
        const double distance = outer_distance(upper);
        const double pole = log1p(2 * gap * span / (distance * inner_distance(lower))) / (2 * gap);
        if (lower == 0) return {pole, INFINITY};
        return {pole, 2 * log1p(span / lower.high) + log1p(outer * span / distance) +
                          log1p(inner * span / inner_distance(upper)) + 2 * pole};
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
        const Wide ratio = p1 / p0;
        int exponent;
        double mantissa = frexp(ratio.high, &exponent);
        if (mantissa < 0.7071067811865476) {
            mantissa *= 2;
            --exponent;
        }
        const Wide ln2 = Wide::sum(0.6931471805599453, 2.3190468138462996e-17);
        length = exponent * ln2 + Wide::sum(log(mantissa), ratio.low / ratio.high);
    }
};

struct TurnMap {
    Wide turn, rate, gap;
    double side, slope, quadratic, cubic, quartic;

    __device__ Node at(double x) const {
        const double u = fma(side, x, turn.high);
        const double rest = fma(x, quartic, cubic);
        const double factor = fma(x, fma(x, rest, quadratic), slope);
        const double p =
            gap == 0 ? x * fma(x, rest, quadratic) / slope : x * x * rest / fma(x, quadratic, slope);
        return normalized(u, fma(-side, x, (1 - turn).high), sqrt(x * factor), rate.high, p);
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
        Wide u = estimate;
        for (int i = 0; i < 2; ++i) {
            const Wide slope = u * (2.0 * c + u * (3.0 * d + 4.0 * e * u));
            u = u - value(u) / slope;
        }
        return u;
    }

    // Near a double root the rounded polynomial can have the wrong
    // sign throughout the interval separating two simple roots.
    __device__ double bracket_value(double u) const {
        const double estimate = (*this)(u);
        const double scale = 1 + u * u * (fabs(c.high) + fabs(u) * (d.high + fabs(u * e.high)));
        return fabs(estimate) > 8 * DBL_EPSILON * scale ? estimate : value(u).high;
    }

    // Use bracketed Halley steps to find the one reachable zero. Near capture
    // the quadratic at the minimum gives both a seed and a length scale.
    __device__ Wide turning_point(Wide stationary, Wide height, double side, double horizon) const {
        // Near a double zero the distance from the minimum is much
        // better conditioned than the radius. Solve for this distance
        // using U(b+x)=U(b)+x^2 (k+j x+e x^2).
        if (-height.high < 1e-6) {
            const Wide k = stationary * (1.5 * d + 4 * e * stationary);
            const Wide j = d + 4 * e * stationary;
            Wide x = side * geokerr_motion::positive_root(-height / k);
            for (int i = 0; i < 3; ++i) {
                const Wide f = height + x * x * (k + x * (j + x * e));
                const Wide df = x * (2 * k + x * (3 * j + 4 * x * e));
                x = x - f / df;
            }
            const Wide v = stationary + x;
            if (v.high > 0 && v.high <= horizon && side * x.high > 0 &&
                fabs(value(v).high) < 64 * DBL_EPSILON * DBL_EPSILON)
                return v;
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
        return refine(u);
    }

    // U(v+s x) = x(A + B x + C x^2 + e x^3). Match the first two
    // terms with x(x+g), g=A/B. In the log coordinate the first order
    // variation of d tau/dy vanishes. For a well separated root use
    // x=y^2 instead, eliminating the hyperbolic functions entirely.
    __device__ TurnMap turn_map(Wide v, double side) const {
        const Wide A = side * v * (2 * c + v * (3 * d + 4 * e * v));
        const Wide B = c + v * (3 * d + 6 * e * v);
        const double C = side * (d + 4 * e * v).high;
        const Wide g = B.high * v.high > A.high ? A / B : Wide(0);
        const Wide rate = g == 0 ? 2 / geokerr_motion::positive_root(A) : 1 / geokerr_motion::positive_root(B);
        return {v, rate, g, side, A.high, B.high, C, e.high};
    }

    // H^2-U = K u^2 D, where K=d/2, H=1+a(a-L)u^2 and D=1-2u+a^2 u^2.
    // A single evaluation of H-sign(H)*sqrt(U), rationalized, supplies
    // both pole-free residuals. Integrate all moments on the same nodes.
    template <class Map>
    __device__ RadialPath segment(Orbit orbit, const Ray& ray, Wide lower, Wide upper, Wide start, Wide length,
                                  Wide rate, Map map) const {
        const double lo = lower.high, hi = upper.high;
        if ((upper - lower) == 0) return {orbit, 0, 0, 0, 0, 0};
        // On short legs away from infinity integrate (hi/u)^2-1.
        // This keeps the error estimate dimensionless. At small u,
        // use the analytic pole rather than subtracting nearby radii.
        enum class AffineRule { SubtractPole, SubtractConstant };
        const auto rule =
            hi >= 0.125 && lo > 0.75 * hi ? AffineRule::SubtractConstant : AffineRule::SubtractPole;
        // For nearly maximal spin H can be very small. Carry 1-u
        // from the local coordinate instead of subtracting a rounded u.
        const double a = ray.a, offset = (1 + Wide(a) * (Wide(a) - ray.L)).high;
        const double sign = copysign(1.0, fma(offset, lo * lo, (1 - lower).high * (1 + lo)));
        auto sample = [&](double y) {
            const Node p = map(y);
            const double u = p.u;
            const double h = fma(offset, u * u, p.gap * (1 + u));
            const double j = 0.5 * d.high * u / (h + sign * p.w);
            const double drag =
                hi < 0.125 ? u * fma(-a * ray.L, u, 2.0) / fma(u, fma(a * a, u, -2.0), 1.0) : fma(u, j, -1.0);
            const double affine = rule == AffineRule::SubtractConstant
                                      ? (hi - u) * (hi + u) / (u * u)
                                      : -fma(u, fma(u, e.high, d.high), c.high) / (1 + p.w);
            return Moments{p.residual, p.rate * drag, lo == 0 ? 0.0 : 2 * j * p.rate,
                           lo == 0 ? 0.0 : affine * p.rate};
        };
        auto moments = integrate(start.high, length.high, sample);
        moments.time = rate * length.high + moments.time;
        // Retain both limits when converting a long hyperbolic interval
        // to a polar phase. Products of two low parts are negligible.
        if (start.low != 0 || length.low != 0) {
            const double right = map(start.high + length.high).rate;
            const double left = map(start.high).rate;
            moments.time = moments.time + fma(length.low, right, start.low * (right - left));
        }
        const auto poles = Horizons(a).between(lower, upper);
        const double drag = a * (moments.drag + (hi < 0.125 ? 0.0 : sign * poles.rotation));
        if (lo == 0) return {orbit, moments.time, drag, INFINITY, INFINITY, 0};
        const double affine = rule == AffineRule::SubtractConstant
                                  ? ((moments.time + moments.affine) / (Wide(hi) * hi)).high
                                  : ((upper - lower) / (upper * lower) + moments.affine).high;
        const double delay = sign * poles.delay + moments.delay;
        return {orbit, moments.time, drag, delay, affine, 0};
    }

    template <class Target>
    __device__ __forceinline__ RadialPath monotone(Orbit orbit, const Ray& ray, Wide b, Wide height,
                                                   double horizon, Target target) const {
        // U(b+x) = U(b) + x^2 (k + j x + e x^2) at its minimum b.
        if (height.high >= 0.1) {
            double end = ray.uf;
            auto map = [&](double u) {
                const double p = u * u * fma(u, fma(u, e.high, d.high), c.high);
                const double r = rsqrt(1 + p);
                return normalized(u, 1 - u, fma(r, p, r), 1, p);
            };
            if constexpr (std::is_same_v<Target, AtTime>) {
                const double limit = ray.su > 0 ? nextafter(horizon, 0.0) : 0;
                const double y = invert_time(ray.su * ray.u0, ray.su * limit, target.elapsed.high,
                                             [&](double t) { return map(ray.su * t); });
                if (!isfinite(y)) return rejected(Orbit::BeyondExterior);
                target.u = end = ray.su * y;
            }
            const double lo = fmin(ray.u0, end), hi = fmax(ray.u0, end);
            return segment(orbit, ray, lo, hi, lo, Wide(hi) - lo, 1, map);
        }

        const Wide k = b * (4 * e * b + 1.5 * d);
        const Wide width2 = height / k;
        const Wide rate = 1 / geokerr_motion::positive_root(k);
        const double j = (4 * e * b + d).high;
        Wide end = ray.uf;
        auto at = [&](double x) {
            const double rest = fma(x, e.high, j);
            const double w = sqrt(fma(x * x, fma(x, rest, k.high), height.high));
            return normalized(b.high + x, (1 - b).high - x, w, rate.high,
                              x * x * x * rest / fma(x * x, k.high, height.high));
        };
        if constexpr (std::is_same_v<Target, AtTime>) {
            const double limit = ray.su > 0 ? nextafter(horizon, 0.0) : 0;
            const double width = sqrt(width2.high);
            const double y =
                invert_time(asinh(ray.su * (ray.u0 - b).high / width), asinh(ray.su * (limit - b).high / width),
                            target.elapsed.high, [&](double t) { return at(ray.su * width * sinh(t)); });
            if (!isfinite(y)) return rejected(Orbit::BeyondExterior);
            end = b + ray.su * width * sinh(y);
            target.u = end;
        }
        auto leg = [&](Wide near, Wide far, double side) {
            if ((near - far) == 0) return RadialPath{orbit, 0, 0, 0, 0, 0};
            const Wide x = side * (near - b), z = side * (far - b);
            const LogInterval log(x, z, geokerr_motion::positive_root(x * x + width2),
                                  geokerr_motion::positive_root(z * z + width2));
            auto map = [&](double t) {
                const double p = log.far * exp(-t);
                return at(0.5 * side * (p - width2.high / p));
            };
            return segment(orbit, ray, side < 0 ? far : near, side < 0 ? near : far, 0, log.length, rate, map);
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
            const double affine = lo == 0 ? INFINITY : (time / (hi * lo)).high;
            return {Orbit::Radial, time, ray.a * (poles.rotation - time.high), poles.delay, affine, 0};
        }

        // U' = u (2c + 3du + 4eu^2). For Q > 0 the smaller positive
        // stationary point is the only possible minimum outside the horizon.
        // Use the conjugate formula, which works for e = 0 (cubic) as well.
        const double disc = 9.0 * c3 * c3 - 32.0 * c2 * c4;
        const double minimum = c2 < 0.0 && disc > 0.0 ? -4.0 * c2 / (3.0 * c3 + sqrt(disc)) : INFINITY;
        Wide stationary = minimum;
        if (minimum < horizon && fabs((*this)(minimum)) < 0.1)
            stationary = -4 * c / (3 * d + geokerr_motion::positive_root(9 * d * d - 32 * c * e));
        Wide height = minimum < horizon ? value(stationary) : Wide(1);
        if (fabs(height.high) < 1e-8) {
            // The linear term vanishes at the stationary point. Move
            // the compensated value at its high word to the true minimum.
            const double b = stationary.high;
            const double k = b * fma(4 * c4, b, 1.5 * c3);
            height = geokerr_motion::critical_potential(ray.a, ray.L, ray.Q, b) -
                     k * stationary.low * stationary.low;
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
        const Wide turn = turning_point(stationary, height, side, horizon);
        const TurnMap map = turn_map(turn, side);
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
                start = geokerr_motion::positive_root(x);
                length = (hi - lo) / (start + geokerr_motion::positive_root(z));
            } else {
                const Wide half = 0.5 * map.gap;
                const LogInterval log(x + half, z + half, geokerr_motion::positive_root(x * (x + map.gap)),
                                      geokerr_motion::positive_root(z * (z + map.gap)));
                length = log.length;
                anchor = log.far;
            }
            auto sample = [&](double t) {
                if (map.gap == 0) return map.at(t * t);
                const double p = anchor * exp(-t);
                const double delta = p - 0.5 * map.gap.high;
                return map.at(0.5 * delta * delta / p);
            };
            return segment(orbit, ray, lo, hi, start, length, map.rate, sample);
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
    double mu, azimuth, mu2_integral;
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

// Write mu^2 = bottom + span cos^2(theta) and
// g = (1-mu^2)/(1-bottom) = sin^2(theta) + beta^2 cos^2(theta).
// Then theta' = scale sqrt(1-k g). The pole in dphi/dtheta is the
// argument of an ellipse. Subtract it analytically, leaving three
// smooth integrals over the same arc, including for very small L.
struct Oscillation {
    // The worst omitted weight at this cutoff after 48 terms is
    // below 2e-22. Larger k uses direct quadrature.
    static constexpr double series_limit = 0.375;
    Wide scale;
    double bottom, span, beta, k, min_rate2;

    __device__ Oscillation(const Ray& ray, Wide c) : scale(0) {
        const Wide a2 = Wide(ray.a) * ray.a;
        if (ray.Q >= 0) {
            const Wide gap = geokerr_motion::positive_root(c * c + 4 * a2 * ray.Q);
            const Wide top = c.high < 0 ? 2 * ray.Q / (gap - c) : (gap + c) / (2 * a2);
            const Wide frequency2 = a2 + 0.5 * (gap - c);
            scale = geokerr_motion::positive_root(frequency2);
            bottom = 0;
            span = top.high;
            beta = ray.L / scale.high;
            k = a2.high / frequency2.high;
            min_rate2 = ray.Q / (span * frequency2.high);
        } else {
            // For a vortical ray near the spin axis solve for the
            // extrema of 1-mu^2. Their separation can be much smaller
            // than the terms in the discriminant of the mu^2 equation.
            const Wide sum = a2 + ray.Q + Wide(ray.L) * ray.L;
            const Wide product = 2 * Wide(ray.a) * ray.L;
            const Wide gap = geokerr_motion::positive_root((sum - product) * (sum + product));
            const Wide top = (gap + c) / (2 * a2);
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
        const double w2 = fmax(0.0, geokerr_motion::polar_potential(m2, a2, ray.L, ray.Q).high);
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
        return {values.time.high, values.drag, values.delay};
    }

    // I_j = integral g^j dtheta. Integration by parts gives each I_j
    // from the preceding two and a boundary term. Accumulate the
    // binomial series for time, azimuth and integral mu^2 simultaneously.
    __device__ PolarIntegrals integrals(Angle start, const PolarArc& arc) const {
        if (k > series_limit) return quadrature(start, arc.angle.high);
        const double b = beta * beta, h = amplitude_fraction();
        const Angle end = arc.end;
        const double g0 = fma(b, start.c * start.c, start.s * start.s);
        const double g1 = fma(b, end.c * end.c, end.s * end.s);
        // sin(t1)cos(t1)-sin(t0)cos(t0) = sin(t1-t0)cos(t1+t0).
        // Use differences throughout so short arcs keep their length.
        const double change = h * arc.rotation.s;
        const double dg = change * fma(start.c, end.s, start.s * end.c);
        double boundary = change * fma(start.c, end.c, -start.s * end.s);
        double left = h * start.s * start.c;
        double older = 0, moment = arc.angle.high;
        double weight = 1;
        PolarIntegrals sum{};
#pragma unroll 1
        for (int j = 1; j <= 48; ++j) {
            const double inv = 0.5 / j;
            const double next =
                fma((1 - inv) * (1 + b), moment, fma(-(1 - 2 * inv) * b, older, -inv * boundary));
            sum.latitude = fma(weight, fma(bottom - 1, next, moment), sum.latitude);
            weight *= k * (1 - inv);
            sum.correction = fma(weight, next, sum.correction);
            sum.precession = fma(weight, moment, sum.precession);
            if (weight < 2e-18) break;
            older = moment;
            moment = next;
            boundary = fma(g1, boundary, dg * left);
            left *= g0;
        }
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
        const double azimuth =
            beta == 0 ? peaks * pi : fma(copysign(double(half), beta), pi, fma(beta, values.precession, angle));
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

    // Solve for the correction to uniform motion. Carry the low part
    // of the phase into the final rotation, even after many turns.
    __device__ PolarPath advance(const Ray& ray, Wide elapsed) const {
        const Angle start = at(ray.mu0, ray);
        const Wide total = scale * elapsed;
        if (!(total.high <= 1e9)) return {NAN, NAN, NAN, 0};
        const double mean = 0.5 * k * (1 + beta * beta);
        const double start_rate = sqrt(rate_squared(start.c));
        const double variation = k * amplitude_fraction();
        Wide delta = k <= series_limit
                         ? total - total.high * mean / (1 + sqrt(1 - mean))
                         : total * start_rate /
                               (1 + 0.5 * total.high * fmax(0.0, variation * start.s * start.c / start_rate));
        for (int i = 0; i < 8; ++i) {
            double s, x;
            sincos(delta.high, &s, &x);
            const Angle rotation{fma(-delta.low, s, x), fma(delta.low, x, s)};
            const PolarArc arc{delta, rotation, start.rotate(rotation)};
            auto values = integrals(start, arc);
            const double residual = (delta - total).high + values.correction;
            const double rate2 = rate_squared(arc.end.c);
            const double rate = sqrt(rate2);
            if (fabs(residual) <= 1e-9 * fmin(1.0, total.high)) {
                // Correct the final substep in angle and in both
                // primitives. The omitted terms are quadratic in step.
                const double step = -residual * rate;
                const Angle small{1, step};
                const PolarArc final{delta + step, rotation.rotate(small), arc.end.rotate(small)};
                const double mu = bottom == 0
                                      ? fma(-sqrt(span) * start.s, final.rotation.s, ray.mu0 * final.rotation.c)
                                      : copysign(sqrt(fma(span, final.end.c * final.end.c, bottom)), ray.mu0);
                values.latitude = fma(-residual, mu * mu, values.latitude);
                values.precession = fma(-residual, k / (1 + rate), values.precession);
                return coordinates(start, final, values, fmax(-1.0, fmin(1.0, mu)));
            }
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
    const double polar_speed2 = geokerr_motion::polar_potential(m2, Wide(ray.a) * ray.a, ray.L, ray.Q).high;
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

    const double affine = path.affine + ray.a * ray.a * polar.mu2_integral;
    const double t = affine + path.delay;
    const double phi = path.drag + polar.azimuth;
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
    const Wide time = (arc.angle + values.correction) / motion.scale;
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
        path.affine += dtau / (u * u);
        path.delay += dtau * 2 * h / (u * delta);
        path.drag += dtau * ray.a * u * (2 - ray.a * ray.L * u) / delta;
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
    Input* input = nullptr;
    Output* output = nullptr;
    const size_t n = static_cast<size_t>(count);
    cudaError_t status = cudaMalloc(&input, n*sizeof(Input));
    if (status == cudaSuccess) status = cudaMalloc(&output, n*sizeof(Output));
    if (status == cudaSuccess) status = cudaMemcpy(input, rays, n*sizeof(Input), cudaMemcpyHostToDevice);
    if (status == cudaSuccess) {
        endpoint_kernel<<<1+(count-1)/endpoint_threads, endpoint_threads>>>(input, output, count);
        status = cudaGetLastError();
    }
    if (status == cudaSuccess) status = cudaMemcpy(results, output, n*sizeof(Output), cudaMemcpyDeviceToHost);
    cudaFree(input);
    cudaFree(output);
    return status;
}

extern "C" cudaError_t nullpath_trace(const Ray* rays, Endpoint* results, int count) {
    return launch(rays, results, count);
}

extern "C" cudaError_t nullpath_cross(const LatitudeRay* rays, Crossing* results, int count) {
    return launch(rays, results, count);
}
} // namespace nullpath

/*
 * CUDA kernel for complete GEOKERR batch processing
 */
__global__ void geokerr_complete_kernel(
    const double* u0_array, const double* uf_array,
    const double* mu0_array, const double* a_array,
    const double* l_array, const double* q2_array,
    const int* su_array, const int* sm_array,
    double* lambda_results, double* muf_results, 
    int* ncase_results, char* valid_results,
    int n_cases
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cases) return;
    
    const auto result = solve({u0_array[idx], uf_array[idx], mu0_array[idx], a_array[idx],
                               l_array[idx], q2_array[idx], su_array[idx], sm_array[idx], Branch::First});
    // Store results
    lambda_results[idx] = result.mino_time;
    muf_results[idx] = result.mu;
    const int ncase = static_cast<int>(result.orbit);
    ncase_results[idx] = ncase > 0 ? ncase : 0;
    valid_results[idx] = ncase > 0 ? 1 : 0;
}

/*
 * Host function for complete GEOKERR computation
 */
extern "C" void compute_geokerr_complete_cuda(
    const double* h_u0, const double* h_uf, const double* h_mu0,
    const double* h_a, const double* h_l, const double* h_q2,
    const int* h_su, const int* h_sm,
    double* h_lambda_results, double* h_muf_results, 
    int* h_ncase_results, char* h_valid_results,
    int n_cases
) {
    if (n_cases <= 0 || !h_lambda_results || !h_muf_results || !h_ncase_results || !h_valid_results) return;
    const size_t n = static_cast<size_t>(n_cases);

    // Each input or output column occupies n contiguous entries. Group by
    // type so a partial allocation needs at most three releases.
    double* values = nullptr;
    int* integers = nullptr;
    char* valid = nullptr;
    auto solve = [&]() -> cudaError_t {
        cudaError_t err = cudaMalloc(&values, 8*n*sizeof(double));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&integers, 3*n*sizeof(int));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&valid, n*sizeof(char));
        if (err != cudaSuccess) return err;

        const double* inputs[] = {h_u0, h_uf, h_mu0, h_a, h_l, h_q2};
        for (int i = 0; i < 6; ++i) {
            err = cudaMemcpy(values + i*n, inputs[i], n*sizeof(double), cudaMemcpyHostToDevice);
            if (err != cudaSuccess) return err;
        }
        err = cudaMemcpy(integers, h_su, n*sizeof(int), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(integers + n, h_sm, n*sizeof(int), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;

        geokerr_complete_kernel<<<(n + 255) / 256, 256>>>(
            values, values + n, values + 2*n, values + 3*n, values + 4*n, values + 5*n,
            integers, integers + n, values + 6*n, values + 7*n, integers + 2*n, valid, n_cases);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        err = cudaMemcpy(h_lambda_results, values + 6*n, n*sizeof(double), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(h_muf_results, values + 7*n, n*sizeof(double), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(h_ncase_results, integers + 2*n, n*sizeof(int), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return err;
        return cudaMemcpy(h_valid_results, valid, n*sizeof(char), cudaMemcpyDeviceToHost);
    };

    const cudaError_t err = solve();
    cudaFree(values);
    cudaFree(integers);
    cudaFree(valid);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA endpoint calculation failed: %s\n", cudaGetErrorString(err));
        for (int i = 0; i < n_cases; ++i) {
            h_lambda_results[i] = h_muf_results[i] = NAN;
            h_ncase_results[i] = 0;
            h_valid_results[i] = 0;
        }
    }
}

// A uniform stream samples affine time, not Mino time. The value
// uf selects the initial direction. It does not set the time of
// the final sample. One group of lanes solves for each requested time.
constexpr int stream_threads = 128;
static_assert(stream_threads % geokerr_motion::lanes_per_sample == 0);
constexpr int samples_per_block = stream_threads / geokerr_motion::lanes_per_sample;
__global__ void geokerr_complete_stream_kernel(double u0, double uf, double mu0, double a, double L, double Q2,
                                               double lam0, double dlam, int S, double* u, double* mu,
                                               double* tt, double* phi, double* affine) {
    const int lane = threadIdx.x % geokerr_motion::lanes_per_sample;
    const int idx = blockIdx.x * samples_per_block + threadIdx.x / geokerr_motion::lanes_per_sample;
    if (idx >= S) return;

    const double lam = lam0 + (double)idx * dlam;
    const geokerr_motion::Directions direction{uf >= u0 ? 1 : -1, mu0 <= 0.0 ? 1 : -1};
    if (!(fabs(a) < 1.0 && fabs(mu0) <= 1 && isfinite(uf) && uf >= 0.0 && u0 > 0.0 &&
          u0 < 1.0 / (1.0 + sqrt((1 - a) * (1 + a))))) {
        if (lane == 0) u[idx] = mu[idx] = tt[idx] = phi[idx] = affine[idx] = NAN;
        return;
    }
    const auto sample = geokerr_motion::affine_sample(u0, mu0, a, L, Q2, lam, direction);
    if (lane != 0) return;
    u[idx] = sample.u.high;
    mu[idx] = sample.mu.high;
    tt[idx] = sample.t.high;
    phi[idx] = sample.phi.high;
    affine[idx] = lam;
}
extern "C" int geokerr_complete_stream_cuda(double u0, double uf, double mu0, double a, double L, double Q2,
                                            double lam0, double dlam, int S, double* h_u, double* h_mu,
                                            double* h_t, double* h_phi, double* h_affine) {
    if (S <= 0 || !h_u || !h_mu || !h_t || !h_phi || !h_affine) {
        return -1;
    }
    const double end = lam0 + (S - 1)*dlam;
    if (!isfinite(end) || lam0 < 0.0 || (S > 1 && dlam <= 0.0)) return -1;

    // Device memory for arrays
    double *d_u, *d_mu, *d_t, *d_phi, *d_aff;
    size_t bytes = (size_t)S * sizeof(double);
    cudaError_t err;
    if ((err = cudaMalloc(&d_u, bytes)) != cudaSuccess) return -2;
    if ((err = cudaMalloc(&d_mu, bytes)) != cudaSuccess) { cudaFree(d_u); return -2; }
    if ((err = cudaMalloc(&d_t, bytes)) != cudaSuccess) { cudaFree(d_u); cudaFree(d_mu); return -2; }
    if ((err = cudaMalloc(&d_phi, bytes)) != cudaSuccess) { cudaFree(d_u); cudaFree(d_mu); cudaFree(d_t); return -2; }
    if ((err = cudaMalloc(&d_aff, bytes)) != cudaSuccess) { cudaFree(d_u); cudaFree(d_mu); cudaFree(d_t); cudaFree(d_phi); return -2; }

    const int num_blocks = 1 + (S - 1) / samples_per_block;
    geokerr_complete_stream_kernel<<<num_blocks, stream_threads>>>(
        u0, uf, mu0, a, L, Q2, lam0, dlam, S,
        d_u, d_mu, d_t, d_phi, d_aff
    );
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA kernel launch failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_u); cudaFree(d_mu); cudaFree(d_t); cudaFree(d_phi); cudaFree(d_aff);
        return -3;
    }

    // Copy back
    err = cudaMemcpy(h_u, d_u, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(h_mu, d_mu, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(h_t, d_t, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(h_phi, d_phi, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(h_affine, d_aff, bytes, cudaMemcpyDeviceToHost);

    // Cleanup
    cudaFree(d_u); cudaFree(d_mu); cudaFree(d_t); cudaFree(d_phi); cudaFree(d_aff);
    if (err != cudaSuccess) return -3;
    for (int i = 0; i < S; ++i) {
        if (!(h_u[i] > 0 && isfinite(h_u[i]) && fabs(h_mu[i]) <= 1 &&
              isfinite(h_t[i]) && isfinite(h_phi[i]))) return -4;
    }
    return 0;
}
