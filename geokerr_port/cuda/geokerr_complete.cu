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

extern __device__ double carlson_rf(double x, double y, double z);
extern __device__ double carlson_rd(double x, double y, double z);
extern __device__ double carlson_rj(double x, double y, double z, double p);

namespace {
using nullpath::Branch;
using nullpath::Endpoint;
using nullpath::Orbit;
using nullpath::Ray;
using nullpath::Crossing;
using nullpath::LatitudeRay;

// At a prescribed latitude the polar integral fixes the elapsed time.
// Invert the radial integral on a single monotone leg of the orbit.
struct AtRadius {};
struct AtTime {
    double elapsed;
    double& u;
};

using geokerr_motion::Wide;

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

// Gauss-Kronrod nodes and weights on [0,1] for the interval [-1,1]. Both rules
// integrate polynomials through degrees 23 and 37, respectively.
__constant__ Abscissa quadrature[] = {
    {0, 0, 0.12555689390547434},
    {0.12523340851146891, 0.24914704581340277, 0.12458416453615608},
    {0.24850574832046929, 0, 0.12162630352394839},
    {0.36783149899818018, 0.23349253653835481, 0.11671205350175683},
    {0.48133945047815707, 0, 0.11002260497764407},
    {0.58731795428661748, 0.20316742672306592, 0.10164973227906028},
    {0.68405989547005586, 0, 0.091549468295049216},
    {0.76990267419430469, 0.16007832854334622, 0.079920275333601701},
    {0.84355812416115328, 0, 0.067250907050839928},
    {0.90411725637047491, 0.10693932599531843, 0.053697017607756248},
    {0.95053779594312127, 0, 0.038915230469299476},
    {0.98156063424671924, 0.047175336386511828, 0.023036084038982232},
    {0.99693392252959545, 0, 0.0082577114331683962},
};

struct Moments {
    double time, drag, delay, affine;

    __device__ void add(double weight, Moments r) {
        time = fma(weight, r.time, time);
        drag = fma(weight, r.drag, drag);
        delay = fma(weight, r.delay, delay);
        affine = fma(weight, r.affine, affine);
    }

    __device__ double discrepancy(Moments other) const {
        auto error = [](double a, double b) { return fabs(a-b)/fmax(1.0, fabs(a)); };
        return fmax(fmax(error(time,other.time), error(drag,other.drag)),
                    fmax(error(delay,other.delay), error(affine,other.affine)));
    }
};

struct Integral {
    Wide time;
    double drag, delay, affine;
};

// Subdivide only the unresolved subintervals. The dyadic index records
// the route back to the next unvisited interval without a per-ray stack.
template<class Integrand>
__device__ Integral integrate(double start, double length, Integrand sample) {
    if (length == 0) return {0,0,0,0};
    Wide time = 0, drag = 0, delay = 0, affine = 0;
    int index = 0, divisions = 1;
    for (int i = 0; i < 511; ++i) {
        const double half = length/(2*divisions);
        const double center = fma(double(2*index+1), half, start);
        // The 12 Gauss nodes are a subset of the 25 Kronrod nodes.
        // Use the midpoint as a constant control variate for Mino time.
        // The rate is nearly constant throughout a close approach.
        const Moments middle = sample(center);
        Moments coarse{}, fine{};
        fine.add(quadrature[0].kronrod, middle);
        fine.time = 0;
        #pragma unroll 1
        for (int j = 1; j <= 12; ++j) {
            const auto node = quadrature[j];
            const double dx = half*node.point;
            Moments pair = sample(center-dx);
            pair.add(1.0, sample(center+dx));
            pair.time -= 2*middle.time;
            coarse.add(node.gauss, pair);
            fine.add(node.kronrod, pair);
        }
        coarse.time += 2*middle.time;
        fine.time += 2*middle.time;
        if (fine.discrepancy(coarse) > 5e-14) {
            if (divisions == (1 << 20)) break;
            index *= 2;
            divisions *= 2;
            continue;
        }
        time = time + Wide(half)*fine.time;
        drag = drag + half*fine.drag;
        delay = delay + half*fine.delay;
        affine = affine + half*fine.affine;
        if (++index == divisions) return {time, drag.high, delay.high, affine.high};
        while ((index & 1) == 0) {
            index /= 2;
            divisions /= 2;
        }
    }
    return {NAN,NAN,NAN,NAN};
}

struct Node {
    double u, w, rate; // inverse radius, sqrt(U), |d tau/dy|
};

template<class Map>
__device__ double duration(double start, double end, Map map) {
    return integrate(start, end-start, [&](double y) {
        return Moments{map(y).rate, 0, 0, 0};
    }).time.high;
}

// Invert in the regular coordinate, where the derivative is finite.
template<class Map>
__device__ double invert_time(double start, double end, double target, Map map) {
    if (target == 0.0) return start;
    const double total = duration(start, end, map);
    if (!(target > 0.0 && target <= total)) return NAN;
    if (target == total) return end;
    double lo = start, hi = end;
    double previous = start;
    Wide elapsed = 0;
    double y = fma(target/total, end-start, start);
    for (int i = 0; i < 64; ++i) {
        // Integrate just the displacement since the last estimate.
        elapsed = elapsed + duration(previous, y, map);
        previous = y;
        const double residual = (elapsed-target).high;
        if (!isfinite(residual)) return NAN;
        const double next = y - residual/map(y).rate;
        if (next == y || fabs(residual) <= 2*DBL_EPSILON*target) return y;
        if (residual < 0) lo = y;
        else hi = y;
        y = lo < next && next < hi ? next : (lo+hi)*0.5;
        if (y == lo || y == hi) return y;
    }
    return NAN;
}

// Outside the horizon D=(1-r+ u)(1-r- u). Computing the first factor
// from a rounded r+ loses all relative precision at the last few ulps.
struct Horizons {
    double gap, outer, inner;
    Wide spin2;

    __device__ Horizons(double a) : gap(sqrt((1-a)*(1+a))), outer(1+gap),
        inner(a*a/outer), spin2(Wide(a)*a) {}

    __device__ double outer_distance(Wide u) const {
        return (1.0 - 2.0*u + spin2*u*u).high/(1.0-inner*u).high;
    }
};

// Preserve the part of a long hyperbolic interval below one ulp.
// asinh(x) = log(2x) + log1p((sqrt(1+x^-2)-1)/2) for x positive.
__device__ Wide hyperbolic_angle(double x) {
    if (fabs(x) < 2.0) return asinh(x);
    int exponent;
    const double mantissa = frexp(fabs(x), &exponent);
    const double inverse2 = 1/(x*x);
    const Wide ln2 = Wide::sum(0.6931471805599453, 2.3190468138462996e-17);
    return copysign(1.0,x)*(exponent*ln2 + log(2*mantissa)
        + log1p(0.5*inverse2/(1+sqrt(1+inverse2))));
}

struct TurnMap {
    Wide turn;
    double side, scale, slope, quadratic, cubic, quartic;

    __device__ double distance(double u) const {
        return u == turn.high ? 0.0 : side*(u-turn).high;
    }

    __device__ Wide coordinate(double u) const {
        return hyperbolic_angle(sqrt(distance(u)/scale));
    }

    // Difference of two asinh values, rationalized before rounding.
    __device__ Wide length(double left, double right) const {
        const double x0 = distance(left), x1 = distance(right);
        if (x0 == 0 || x1 == 0) return hyperbolic_angle(sqrt(fmax(x0,x1)/scale));
        return hyperbolic_angle(fabs(left-right)/(sqrt(x1*(x0+scale)) + sqrt(x0*(x1+scale))));
    }

    __device__ Node operator()(double y) const {
        const double sh = sinh(y), x = scale*sh*sh;
        const double u = fma(side, x, turn.high);
        const double factor = fma(x, fma(x, fma(x, quartic, cubic), quadratic), slope);
        return {u, sqrt(x*factor), 2*sqrt((scale+x)/factor)};
    }
};

struct RadialPotential {
    // U(u) = (du/dtau)^2 = 1 + c u^2 + d u^3 + e u^4, u = 1/r.
    Wide c, d, e;

    __device__ RadialPotential(Wide a, Wide l, Wide q)
        : c(a*a - q - l*l), d(2.0 * ((a-l)*(a-l) + q)), e(-a*a*q) {}

    __device__ double operator()(double u) const {
        return fma(u * u, fma(u, fma(u, e.high, d.high), c.high), 1.0);
    }

    // Close to a double root, rounding a coefficient to binary64 before
    // evaluating U changes both the time near the minimum and the root gap.
    __device__ Wide value(Wide u) const {
        return 1.0 + u*u*(c + u*(d + u*e));
    }

    __device__ Wide refine(double estimate) const {
        Wide u = estimate;
        for (int i = 0; i < 2; ++i) {
            const Wide slope = u*(2.0*c + u*(3.0*d + 4.0*e*u));
            u = u - value(u)/slope;
        }
        return u;
    }

    // Near a double root the rounded polynomial can have the wrong
    // sign throughout the interval separating two simple roots.
    __device__ double bracket_value(double u) const {
        const double estimate = (*this)(u);
        const double scale = 1+u*u*(fabs(c.high)+fabs(u)*(d.high+fabs(u*e.high)));
        return fabs(estimate) > 8*DBL_EPSILON*scale ? estimate : value(u).high;
    }

    // Use bracketed Halley steps to find the one reachable zero. Near capture
    // the quadratic at the minimum gives both a seed and a length scale.
    __device__ Wide turning_point(double b, double barrier, double side, double horizon) const {
        const double k = b*fma(4*e.high, b, 1.5*d.high);
        double lo = side < 0 ? 0 : b, hi = side < 0 ? b : horizon;
        double u = b + side*sqrt(-barrier/k);
        if (side < 0) u = fmax(u, 1/sqrt(-c.high));
        if (!(lo < u && u < hi)) u = 0.5*(lo+hi);
        for (int i = 0; i < 64; ++i) {
            const double f = bracket_value(u);
            if (f == 0) break;
            if (side*f < 0) lo = u;
            else hi = u;
            const double slope = u*fma(u, fma(u, 4*e.high, 3*d.high), 2*c.high);
            const double curvature = fma(u, fma(u, 6*e.high, 3*d.high), c.high);
            const double next = u - f*slope/(slope*slope - f*curvature);
            if (next == u || fabs(next-u) <= 4*DBL_EPSILON*u) break;
            u = lo < next && next < hi ? next : (lo+hi)*0.5;
            if (u == lo || u == hi) break;
        }
        return refine(u);
    }

    // U(v+s x) = x(A + B x + C x^2 + e x^3). Match the first two
    // terms with x(x+g), g=A/B. After x=g sinh^2(y), the first order
    // variation of d tau/dy vanishes. When B is small or negative the
    // simple zero dominates and a scale of v suffices.
    __device__ TurnMap turn_map(Wide v, double side) const {
        const double A = (side*v*(2*c + v*(3*d + 4*e*v))).high;
        const double B = (c + v*(3*d + 6*e*v)).high;
        const double C = side*(d+4*e*v).high;
        return {v, side, A/fmax(B,A/v.high), A, B, C, e.high};
    }

    // H^2-U = K u^2 D, where K=d/2, H=1+a(a-L)u^2 and D=1-2u+a^2 u^2.
    // A single evaluation of H-sign(H)*sqrt(U), rationalized, supplies
    // both pole-free residuals. Integrate all moments on the same nodes.
    template<class Map>
    __device__ RadialPath segment(Orbit orbit, const Ray& ray, Wide lower, Wide upper,
                                  Wide start, Wide length, Map map) const {
        const double lo = lower.high, hi = upper.high;
        if (lo == hi) return {orbit, 0, 0, 0, 0, 0};
        const double a = ray.a, offset = a*(a-ray.L);
        const double sign = copysign(1.0, fma(offset, lo*lo, 1.0));
        auto sample = [&](double y) {
            const Node p = map(y);
            const double u = p.u;
            const double h = fma(offset, u*u, 1.0);
            const double j = 0.5*d.high*u/(h + sign*p.w);
            const double drag = hi < 0.125
                ? u*fma(-a*ray.L,u,2.0)/fma(u,fma(a*a,u,-2.0),1.0)
                : fma(u,j,-1.0);
            const double affine = -fma(u,fma(u,e.high,d.high),c.high)/(1+p.w);
            return Moments{p.rate, p.rate*drag, lo == 0 ? 0.0 : 2*j*p.rate,
                           lo == 0 ? 0.0 : affine*p.rate};
        };
        auto moments = integrate(start.high, length.high, sample);
        // Retain both limits when converting a long hyperbolic interval
        // to a polar phase. Products of two low parts are negligible.
        if (start.low != 0 || length.low != 0) {
            const double right = map(start.high + length.high).rate;
            const double left = map(start.high).rate;
            moments.time = moments.time + fma(length.low, right, start.low*(right-left));
        }
        const Horizons r(a);
        const double span = (upper-lower).high, outer = r.outer_distance(upper);
        const double pole = sign*log1p(2*r.gap*span/(outer*fma(-r.inner,lo,1.0)))/(2*r.gap);
        const double drag = a*(moments.drag + (hi < 0.125 ? 0.0 : pole));
        if (lo == 0) return {orbit, moments.time, drag, INFINITY, INFINITY, 0};
        const double affine = span/hi/lo + moments.affine;
        const double delay = sign*(2*log1p(span/lo) + log1p(r.outer*span/outer)
                          + log1p(r.inner*span/fma(-r.inner,hi,1.0))) + 2*pole + moments.delay;
        return {orbit, moments.time, drag, delay, affine, 0};
    }

    template<class Target>
    __device__ RadialPath monotone(Orbit orbit, const Ray& ray, double b, double barrier,
                                   double horizon, Target target) const {
        // U(b+x) = U(b) + x^2 (k + j x + e x^2) at its minimum b.
        // A positive minimum admits the corresponding sinh coordinate.
        const double k = b*fma(4*e.high,b,1.5*d.high);
        const double j = fma(4*e.high,b,d.high);
        const double width = barrier < 0.1 ? sqrt(barrier/k) : 0;
        auto map = [&](double y) {
            if (width == 0) {
                const double w = sqrt((*this)(y));
                return Node{y, w, 1/w};
            }
            const double x = width*sinh(y);
            const double w = sqrt(fma(x*x, fma(x, fma(x,e.high,j),k),barrier));
            return Node{b+x, w, sqrt(fma(x,x,width*width))/w};
        };
        auto coordinate = [&](double u) { return width == 0 ? Wide(u) : hyperbolic_angle((u-b)/width); };
        double end = ray.uf;
        if constexpr (std::is_same_v<Target, AtTime>) {
            const double boundary = ray.su > 0 ? nextafter(horizon, 0.0) : 0.0;
            const double y = invert_time(ray.su*coordinate(ray.u0).high, ray.su*coordinate(boundary).high,
                                         target.elapsed, [&](double t) { return map(ray.su*t); });
            if (!isfinite(y)) return rejected(Orbit::BeyondExterior);
            target.u = end = fmax(0.0, map(ray.su*y).u);
        }
        const double lo = fmin(ray.u0,end), hi = fmax(ray.u0,end);
        const Wide left = coordinate(lo);
        Wide length = coordinate(hi)-left;
        if (width > 0 && (lo-b)*(hi-b) > 0) {
            const double x0 = lo-b, x1 = hi-b;
            length = hyperbolic_angle((hi-lo)*(x0+x1) /
                (x0*sqrt(x1*x1+width*width) + x1*sqrt(x0*x0+width*width)));
        }
        return segment(orbit, ray, lo, hi, left, length, map);
    }

    template<class Target>
    __device__ RadialPath trace(const Ray& ray, double horizon, Target target) const {
        const double u0 = ray.u0;
        double uf = ray.uf;
        const double distance = ray.su * (uf - u0);
        Branch branch = ray.branch == Branch::First
            ? (distance < 0.0 ? Branch::AfterTurn : Branch::Direct) : ray.branch;
        const double c2 = c.high, c3 = d.high, c4 = e.high;
        const Orbit missed = uf == 0.0 && ray.su > 0 ? Orbit::Captured : Orbit::MissingTurn;
        if (branch == Branch::Direct && distance < 0.0) return rejected(Orbit::MissingTurn);
        if (e == 0.0 && d == 0.0) {
            if (branch == Branch::AfterTurn) return rejected(missed);
            return monotone(Orbit::Radial, ray, 0, 1, horizon, target);
        }

        // U' = u (2c + 3du + 4eu^2). For Q > 0 the smaller positive
        // stationary point is the only possible minimum outside the horizon.
        // Use the conjugate formula, which works for e = 0 (cubic) as well.
        const double disc = 9.0*c3*c3 - 32.0*c2*c4;
        const double minimum = c2 < 0.0 && disc > 0.0 ? -4.0*c2 / (3.0*c3 + sqrt(disc)) : INFINITY;
        Wide stationary = minimum;
        if (minimum < horizon && fabs((*this)(minimum)) < 0.1)
            stationary = stationary - (2*c+stationary*(3*d+4*e*stationary))/(3*d+8*e*stationary);
        const double barrier = minimum < horizon ? value(stationary).high : 1.0;
        // The error from rounding a stationary point is quadratic.
        // Keep the small residual of U so a one-ulp change in Q is visible.
        if (minimum < horizon && fabs(barrier) <= 64*DBL_EPSILON*DBL_EPSILON*(1-c2*minimum*minimum))
            return rejected(Orbit::Critical);

        if (barrier > 0.0) {
            if (branch == Branch::AfterTurn) return rejected(missed);
            Orbit orbit = e == 0.0 ? Orbit::ComplexCubic : Orbit::MixedQuartic;
            if (c4 > 0.0) {
                // Q < 0. The two real roots, if present, are negative.
                if (disc <= 0.0 || (*this)((-3.0*c3 - sqrt(disc)) / (8.0*c4)) > 0.0)
                    orbit = Orbit::ComplexQuartic;
            }
            return monotone(orbit, ray, stationary.high, barrier, horizon, target);
        }

        // The minimum separates the two allowed intervals. Only the
        // root on the launch side can be visited by this photon.
        const double side = u0 < minimum ? -1.0 : 1.0;
        const Wide turn = turning_point(minimum, barrier, side, horizon);
        const TurnMap map = turn_map(turn, side);
        if (!(turn.high > 0 && map.slope > 0)) return rejected(Orbit::Critical);
        if (side*(u0-turn.high) < 0) return rejected(Orbit::Forbidden);
        if (side*(uf-turn.high) < 0)
            return rejected(uf == 0 ? Orbit::Captured : Orbit::Forbidden);
        const Orbit orbit = side < 0
            ? (e == 0.0 ? Orbit::OuterCubic : Orbit::OuterQuartic)
            : (e == 0.0 ? Orbit::InnerCubic : Orbit::InnerQuartic);

        if constexpr (std::is_same_v<Target, AtTime>) {
            const double start = side*ray.su*duration(0, map.coordinate(u0).high, map);
            const double finish = start + target.elapsed;
            branch = start < 0 && finish > 0 ? Branch::AfterTurn : Branch::Direct;
            const double boundary = side < 0 ? 0.0 : nextafter(horizon, 0.0);
            const double y = invert_time(0, map.coordinate(boundary).high, fabs(finish), map);
            if (!isfinite(y)) return rejected(Orbit::BeyondExterior);
            target.u = uf = fmax(0.0, map(y).u);
        }
        auto leg = [&](double near, double far) {
            // Use the same unrounded turn in the analytic terms and the
            // quadrature. An ulp in the span can dominate a short return.
            const Wide start = near == turn.high ? turn : Wide(near);
            return segment(orbit, ray, side < 0 ? Wide(far) : start,
                           side < 0 ? start : Wide(far), map.coordinate(near),
                           map.length(near,far), map);
        };
        const double near = side < 0 ? fmax(u0,uf) : fmin(u0,uf);
        const double far = side < 0 ? fmin(u0,uf) : fmax(u0,uf);
        if (branch == Branch::Direct) return leg(near, far);
        if (ray.su * (turn.high - u0) < 0.0) return rejected(Orbit::MissingTurn);

        // Fold the return onto the incoming leg. Only the common interval
        // from the turn to the nearer endpoint is visited twice.
        const auto common = leg(turn.high, near);
        const auto tail = leg(near, far);
        return {orbit, 2*common.mino_time + tail.mino_time, 2*common.drag + tail.drag,
                2*common.delay + tail.delay, 2*common.affine + tail.affine, 1};

    }
};

constexpr double pi = 3.14159265358979323846;

struct Amplitude {
    double local;
    int periods; // multiples of pi
};

// Keep the residual phase separate from the number of half oscillations.
// Rounding a large argument before the AGM descent loses the small angle
// left over after a long stay near a spherical photon orbit.
__device__ Amplitude jacobi_amplitude(Wide v, Wide complement) {
    using geokerr_motion::positive_root;
    double ratios[16];
    Wide a = 1.0, b = positive_root(complement);
    int count = 0;
    while (fabs((a-b).high) > 4*DBL_EPSILON*a.high) {
        if (count == 16) return {NAN, 0};
        ratios[count++] = (a-b).high / (a+b).high;
        const Wide mean = 0.5*(a+b);
        b = positive_root(a*b);
        a = mean;
    }
    const Wide phase = v*(0.5*(a+b));
    if (!(fabs(phase.high) <= 1e9)) return {NAN, 0};
    const int periods = int(nearbyint(phase.high/pi));
    const Wide local = phase - periods*Wide::sum(pi, 1.2246467991473532e-16);
    double angle = ldexp(local.high, count);
    while (count > 0) angle = 0.5 * (angle + asin(ratios[--count] * sin(angle)));
    return {angle, periods};
}

struct PolarPath {
    double mu, azimuth, mu2_integral;
    int turns;
};

// Integrate from the minimum of mu^2. This makes the characteristic of
// Pi positive. Express 1-n through L^2 so that it survives near the axis.
// For x = angle - pi/2, mu^2 = bottom + span*sin^2(x). Both remainders
// reduce to integrals of sin^2(x), with period pi.
struct PolarPrimitive {
    double complement, pole;

    __device__ double remainder(double sine, double cos2, double n) const {
        const double sin2 = sine*sine;
        const double y = cos2 + sin2/complement;
        const double integral = n == 0.0 ? carlson_rd(cos2, y, 1.0)
            : carlson_rj(cos2, y, 1.0, cos2 + pole*sin2);
        return sine*sin2*integral / (3*sqrt(complement));
    }

    __device__ double between(double first, Amplitude last, double n) const {
        const int end = last.periods - int(last.local < 0);
        auto local = [&](double angle) {
            const double s = sin(angle);
            return remainder(-cos(angle), s*s, n);
        };
        double integral = (last.local < 0 ? -1 : 1)*local(last.local) - local(first);
        if (end != 0) integral += 2*end*remainder(1, 0, n);
        return integral;
    }
};

// Count extrema in (first,last], including motion in the negative direction.
__device__ int crossings(double first, Amplitude last, int extrema, double direction) {
    const double period = pi/extrema;
    return int(direction*last.periods*extrema + floor(direction*last.local/period) - floor(direction*first/period));
}

struct PolarPhase {
    double top, bottom, gap;
    Wide complement, speed;
    double initial, first;
};

__device__ PolarPhase polar_phase(double a, double q, double mu0, Wide coefficient) {
    const PolarPhase invalid{NAN, NAN, NAN, NAN, NAN, NAN, NAN};
    const double a2 = a*a, c = coefficient.high;
    if (q < 0.0 && (a2 == 0.0 || c <= 0.0)) return invalid;
    const Wide separation = geokerr_motion::positive_root(coefficient*coefficient + 4.0*Wide(a)*a*q);
    const double gap = separation.high;
    if (!isfinite(gap)) return invalid;
    const Wide upper = c < 0 ? 2*q/(separation-coefficient) : (separation+coefficient)/(2*Wide(a)*a);
    const double top = upper.high;
    const double bottom = q > 0.0 ? 0.0 : -q / (a2 * top);
    const double start = mu0*mu0;
    if (!(bottom <= top && start >= bottom - 32.0 * DBL_EPSILON && start <= top + 32.0 * DBL_EPSILON))
        return invalid;
    if (top == bottom) return {top, bottom, gap, 1, 0, 0, 0};
    // Evaluate the distance to the nearer turn through the factored
    // polar potential. Subtracting two rounded latitudes here loses
    // the initial phase when the squared momentum is only a few ulps.
    const Wide m2 = Wide(mu0)*mu0;
    const double w2 = fmax(0.0, (q + m2*(coefficient - Wide(a)*a*m2)).high);
    double cos2, sin2;
    if (start - bottom > top - start) {
        const double scale = q > 0.0 ? q + a2*top*start : a2*(top - bottom)*(start - bottom);
        sin2 = fmin(1.0, w2 / scale);
        cos2 = 1.0 - sin2;
    } else {
        cos2 = q > 0.0 ? start / top : fmin(1.0, w2 / (a2*(top-bottom)*(top-start)));
        sin2 = 1.0 - cos2;
    }
    const Wide complement = q > 0.0 ? q/(upper*separation) : -q/(Wide(a)*a*upper*upper);
    const Wide speed = geokerr_motion::positive_root(q > 0.0 ? separation : Wide(a)*a*upper);
    const double initial = sqrt(sin2) * carlson_rf(cos2, cos2 + complement.high*sin2, 1.0);
    const double first = atan2(sqrt(sin2), sqrt(cos2));
    return {top, bottom, gap, complement, speed, initial, first};
}

__device__ PolarPath polar_endpoint(const Ray& ray, Wide coefficient, Wide elapsed) {
    const double time = elapsed.high;
    const double a = ray.a, L = ray.L, q = ray.Q, mu0 = ray.mu0;
    const int sm = ray.sm;
    const double a2 = a*a, c = coefficient.high;
    const double sign = copysign(1.0, mu0);
    const double direction = -sign * sm;
    const PolarPath invalid{NAN, NAN, NAN, 0};
    if (q == 0.0) {
        if (mu0 == 0.0 || (a2 == 0.0 && c == 0.0)) return {mu0, L*time, mu0*mu0*time, 0};
        if (a2 == 0.0 || c <= 0.0) return invalid;
        const double peak = sqrt(c/a2);
        if (fabs(mu0) > peak) return invalid;
        const double first = acosh(peak/fabs(mu0));
        const double last = first + direction*sqrt(c)*time;
        const int turns = first > 0 && last <= 0 ? 1 : 0;
        const double mu2 = direction*peak*peak*(tanh(last)-tanh(first))/sqrt(c);
        const double azimuth = L == 0.0 ? turns*pi : L*time + direction*copysign(1.0,L)
            * (atan(sqrt(c)*tanh(last)/fabs(L)) - atan(sqrt(c)*tanh(first)/fabs(L)));
        return {sign*peak/cosh(last), azimuth, mu2, turns};
    }
    // Subtracting two elliptic primitives discards the polar advance
    // for nearby radii. On a short arc, expand mu to third order and
    // integrate both rates with Simpson's rule. Bound the change in
    // 1-mu^2 as well, so the pole never enters this approximation.
    const double sine2 = fma(-mu0,mu0,1.0);
    const double scale = sqrt(fabs(q)+fabs(c)+2*a2);
    if (time*scale < 5e-5*sine2) {
        const Wide z2 = Wide(mu0)*mu0;
        const double velocity = sm*sqrt(fmax(0.0, (q + z2*(coefficient-Wide(a)*a*z2)).high));
        const double acceleration = mu0*(c-2*a2*mu0*mu0);
        const double jerk = velocity*(c-6*a2*mu0*mu0);
        auto position = [&](double t) {
            return fma(t, fma(t, fma(t, jerk/6, 0.5*acceleration), velocity), mu0);
        };
        const double mid = position(time/2), mu = position(time);
        const double azimuth = L*time/6*(1/sine2 + 4/fma(-mid,mid,1.0) + 1/fma(-mu,mu,1.0));
        const double mu2 = time/6*(mu0*mu0 + 4*mid*mid + mu*mu);
        const double final_speed = fma(time, fma(time,0.5*jerk,acceleration), velocity);
        return {mu, azimuth, mu2, int(velocity != 0 && sm*final_speed <= 0)};
    }

    const auto phase = polar_phase(a, q, mu0, coefficient);
    const double top = phase.top, bottom = phase.bottom, gap = phase.gap;
    const double speed = phase.speed.high, complement = phase.complement.high;
    const double initial = phase.initial, first = phase.first;
    if (!(speed >= 0.0)) return invalid;
    if (speed == 0) return {mu0, L == 0 ? 0.0 : L*time/(1-mu0*mu0), mu0*mu0*time, 0};
    const auto last = jacobi_amplitude(initial + direction*phase.speed*elapsed, phase.complement);
    if (!isfinite(last.local)) return invalid;
    const double cn = (last.periods % 2 ? -1 : 1)*cos(last.local), span = top - bottom;
    const double mu = sign * (q > 0.0 ? sqrt(top)*cn : sqrt(bottom + span*cn*cn));
    const int turns = crossings(first, last, q > 0.0 ? 1 : 2, direction);
    const double pole = L*L / ((a2 + 0.5*(gap-c))*(1-bottom));
    const double n = span/(1-bottom);
    const PolarPrimitive primitive{complement, pole};
    const double mu2 = bottom*time + direction*span/speed*primitive.between(first, last, 0);
    const double azimuth = L == 0.0 ? pi*crossings(first, last, 1, direction)
        : L/(1-bottom) * (time + direction*n/speed*primitive.between(first, last, n));
    return {mu, azimuth, mu2, turns};
}

__device__ Endpoint invalid_endpoint(Orbit reason) {
    return {reason, 0, 0, NAN, NAN, NAN, NAN, NAN};
}

__device__ bool physical(const Ray& ray, const RadialPotential& potential, double horizon) {
    const Wide m2 = Wide(ray.mu0)*ray.mu0;
    const double polar_speed2 = (ray.Q + m2*(potential.c - Wide(ray.a)*ray.a*m2)).high;
    const double noise = 32*DBL_EPSILON*(fabs(ray.Q)+m2.high*(ray.L*ray.L+ray.a*ray.a));
    return fabs(ray.a) < 1 && fabs(ray.mu0) <= 1 && polar_speed2 >= -noise &&
           ray.u0 >= 0 && ray.uf >= 0 && ray.u0 < horizon && ray.uf < horizon &&
           isfinite(potential.c.high) && isfinite(potential.d.high) &&
           potential.d.high >= 0 && isfinite(potential.e.high) &&
           (ray.su == 1 || ray.su == -1) && (ray.sm == 1 || ray.sm == -1) &&
           (ray.branch == Branch::First || ray.branch == Branch::Direct || ray.branch == Branch::AfterTurn);
}

__device__ Endpoint coordinates(const Ray& ray, const RadialPotential& potential, const RadialPath& path) {
    if (static_cast<int>(path.orbit) <= 0) return invalid_endpoint(path.orbit);
    if (!isfinite(path.mino_time.high)) return invalid_endpoint(Orbit::IntegrationLimit);
    const auto polar = polar_endpoint(ray, potential.c, path.mino_time);
    if (!(fabs(polar.mu) <= 1)) return invalid_endpoint(Orbit::PolarLimit);
    if (path.mino_time == 0) return {path.orbit, path.turns, 0, 0, ray.mu0, 0, 0, 0};

    const double affine = path.affine + ray.a*ray.a*polar.mu2_integral;
    const double t = affine + path.delay;
    const double phi = path.drag + polar.azimuth;
    if (!isfinite(phi) || !(affine > 0) || isnan(t) ||
        (ray.u0 > 0 && ray.uf > 0 && (!isfinite(affine) || !isfinite(t))))
        return invalid_endpoint(Orbit::IntegrationLimit);
    return {path.orbit, path.turns, polar.turns, path.mino_time.high, polar.mu, phi, t, affine};
}

__device__ Endpoint solve(const Ray& ray) {
    const double horizon = 1.0 / (1.0 + sqrt((1-ray.a)*(1+ray.a)));
    const RadialPotential potential{ray.a, ray.L, ray.Q};
    if (!physical(ray, potential, horizon)) return invalid_endpoint(Orbit::Forbidden);
    return coordinates(ray, potential, potential.trace(ray, horizon, AtRadius{}));
}

// For one period there are two values of the phase at a given latitude,
// except at an extremum. Count encounters strictly after the initial event.
__device__ double latitude_time(const LatitudeRay& ray, Wide coefficient) {
    const double q = ray.Q, a = ray.a, mu0 = ray.mu0, target = ray.target;
    const double direction = -copysign(1.0, mu0)*ray.sm;
    if (ray.encounter < 1 || !(fabs(target) <= 1)) return NAN;
    if (q <= 0 && mu0*target <= 0) return NAN;
    if (q == 0) {
        if (a == 0 || coefficient.high <= 0) return NAN;
        const double speed = sqrt(coefficient.high), peak = speed/fabs(a);
        if (fabs(target) > peak || fabs(mu0) > peak) return NAN;
        const double start = direction*acosh(peak/fabs(mu0)), end = acosh(peak/fabs(target));
        if (-end > start && ray.encounter == 1) return (-end-start)/speed;
        if (end > start && ray.encounter == 1 + int(-end > start && end > 0)) return (end-start)/speed;
        return NAN;
    }
    const auto first = polar_phase(a, q, mu0, coefficient);
    const auto last = polar_phase(a, q, target, coefficient);
    if (!(first.speed.high > 0 && last.speed.high > 0)) return NAN;
    const double quarter = carlson_rf(0, first.complement.high, 1);
    const double period = (q > 0 ? 4 : 2)*quarter;
    const double phase = q > 0 && copysign(1.0, mu0)*target < 0 ? 2*quarter - last.initial : last.initial;
    const double start = direction*first.initial;
    auto forward = [&](double destination) {
        const double offset = destination-start;
        return offset > 0 ? offset : offset + period;
    };
    const double first_hit = forward(phase), other_hit = forward(-phase);
    const int index = ray.encounter-1;
    if (phase == 0 || phase == period/2)
        return (first_hit + index*period)/first.speed.high;
    const double within = index%2 ? fmax(first_hit,other_hit) : fmin(first_hit,other_hit);
    return (within + (index/2)*period)/first.speed.high;
}

__device__ Crossing solve(const LatitudeRay& query) {
    Ray ray{query.u0, query.u0, query.mu0, query.a, query.L, query.Q, query.su, query.sm, Branch::Direct};
    const double horizon = 1.0 / (1.0 + sqrt((1-ray.a)*(1+ray.a)));
    const RadialPotential potential{ray.a, ray.L, ray.Q};
    if (!physical(ray, potential, horizon)) return {NAN, invalid_endpoint(Orbit::Forbidden)};
    const double time = latitude_time(query, potential.c);
    if (!(time > 0 && isfinite(time))) return {NAN, invalid_endpoint(Orbit::PolarLimit)};
    double u = NAN;
    auto path = potential.trace(ray, horizon, AtTime{time, u});
    if (static_cast<int>(path.orbit) <= 0) return {NAN, invalid_endpoint(path.orbit)};
    // Rounding u near a radial turn changes the integral's upper limit
    // in Mino time. Add the unresolved fraction of the last leg at its
    // local rates, and use the requested polar phase for all coordinates.
    const double dtau = (time - path.mino_time).high;
    if (u > 0) {
        const double delta = (1.0 - 2.0*Wide(u) + Wide(ray.a)*ray.a*u*u).high;
        path.affine += dtau/(u*u);
        path.delay += dtau*2*(1+ray.a*(ray.a-ray.L)*u*u)/(u*delta);
        path.drag += dtau*ray.a*u*(2-ray.a*ray.L*u)/delta;
    }
    path.mino_time = time;
    ray.uf = u;
    return {u, coordinates(ray, potential, path)};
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
// the final sample. Each thread follows its own ray to the requested time.
__global__ void geokerr_complete_stream_kernel(
    double u0, double uf, double mu0, double a, double L, double Q2,
    double lam0, double dlam, int S,
    double* u, double* mu, double* tt, double* phi, double* affine)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;

    const double lam = lam0 + (double)idx * dlam;
    const geokerr_motion::Directions direction{uf >= u0 ? 1 : -1, mu0 <= 0.0 ? 1 : -1};
    if (!(fabs(a) < 1.0 && fabs(mu0) <= 1 && isfinite(uf) && uf >= 0.0 &&
          u0 > 0.0 && u0 < 1.0/(1.0 + sqrt((1-a)*(1+a))))) {
        u[idx] = mu[idx] = tt[idx] = phi[idx] = affine[idx] = NAN;
        return;
    }
    const auto sample = geokerr_motion::affine_sample(u0, mu0, a, L, Q2, lam, direction);
    u[idx] = (1.0/sample.r).high;
    mu[idx] = sample.mu.high;
    tt[idx] = sample.t.high;
    phi[idx] = sample.phi.high;
    affine[idx] = lam;
}
extern "C" int geokerr_complete_stream_cuda(
    double u0, double uf, double mu0, double a, double L, double Q2,
    double lam0, double dlam, int S,
    double* h_u, double* h_mu, double* h_t, double* h_phi, double* h_affine)
{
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

    int block_size = 256;
    int num_blocks = 1 + (S - 1) / block_size;
    geokerr_complete_stream_kernel<<<num_blocks, block_size>>>(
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
