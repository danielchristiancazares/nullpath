// Independent CPU solution. Expand Hamilton's equations in affine time
// using canonical p_r and p_mu, with mu = cos(theta). No radial roots,
// elliptic functions or resampling of a trajectory enter this calculation.
#define _GNU_SOURCE
#include "hamiltonian.h"
#include <math.h>

typedef __float128 Real;
enum { ORDER = 20 };
typedef Real Series[ORDER + 1];

typedef struct {
    Real r, mu, pr, pm, t, phi;
} Event;

typedef struct {
    Real a, angular, horizon, frequency;
} Geometry;

static Real product(const Series x, const Series y, int n) {
    Real value = 0;
    for (int i = 0; i <= n; ++i) value += x[i]*y[n-i];
    return value;
}

static Real quotient(Real numerator, const Series denominator, const Series result, int n) {
    for (int i = 1; i <= n; ++i) numerator -= denominator[i]*result[n-i];
    return numerator/denominator[0];
}

// If Sigma * dx/dlambda = f then the n-th coefficient of f determines
// the (n+1)-st coefficient of x, using only earlier coefficients.
static void advance(Series x, const Series sigma, Real f, int n) {
    for (int i = 1; i <= n; ++i) f -= sigma[i]*(n+1-i)*x[n+1-i];
    x[n+1] = f / ((n+1)*sigma[0]);
}

static Real evaluate(const Series x, Real step) {
    Real value = x[ORDER];
    for (int n = ORDER; n > 0; --n) value = x[n-1] + step*value;
    return value;
}

static Event taylor_step(Geometry g, Event start, Real step) {
    const Real a = g.a, L = g.angular;
    Series r = {start.r}, m = {start.mu}, pr = {start.pr}, pm = {start.pm};
    Series t = {start.t}, phi = {start.phi};
    Series delta, sine2, sigma, radius2, offset, p, orbital, radial_force, polar_force;
    for (int n = 0; n < ORDER; ++n) {
        const Real one = n == 0 ? 1 : 0;
        const Real rr = product(r, r, n), mm = product(m, m, n);
        radius2[n] = rr + a*a*one;
        offset[n] = r[n] - one;
        delta[n] = radius2[n] - 2*r[n];
        sine2[n] = one - mm;
        sigma[n] = rr + a*a*mm;
        p[n] = quotient(radius2[n] - a*L*one, delta, p, n);
        orbital[n] = quotient(L*one, sine2, orbital, n);
        radial_force[n] = product(pr, pr, n) + product(p, p, n);
        polar_force[n] = product(pm, pm, n) + a*a*one - product(orbital, orbital, n);
        advance(r, sigma, product(delta, pr, n), n);
        advance(m, sigma, product(sine2, pm, n), n);
        advance(pr, sigma, 2*product(r, p, n) - product(offset, radial_force, n), n);
        advance(pm, sigma, product(m, polar_force, n), n);
        advance(t, sigma, product(radius2, p, n) + a*(L*one - a*sine2[n]), n);
        advance(phi, sigma, a*p[n] + orbital[n] - a*one, n);
    }
    return (Event){evaluate(r, step), evaluate(m, step), evaluate(pr, step),
                   evaluate(pm, step), evaluate(t, step), evaluate(phi, step)};
}

static enum trajectory_status initialize(Geometry* g, Event* event, Real u, Real mu, Real uf,
                                         Real a, Real L, Real q, Real t) {
    if (!(u > 0 && fabsf128(a) < 1 && fabsf128(mu) < 1 && uf >= 0)) return INVALID_INITIAL_EVENT;
    const Real r = 1/u, horizon = 1 + sqrtf128(1-a*a);
    if (!(r > horizon)) return INVALID_INITIAL_EVENT;
    const Real delta = r*r - 2*r + a*a, sine2 = 1 - mu*mu;
    const Real p = r*r + a*(a-L);
    const Real radial = p*p - delta*(q+(L-a)*(L-a));
    const Real polar = (q - mu*mu*(L*L/sine2 - a*a))/sine2;
    if (!(radial >= 0 && polar >= 0)) return INVALID_INITIAL_EVENT;
    *g = (Geometry){a, L, horizon, sqrtf128(fabsf128(q) + L*L + a*a)};
    *event = (Event){r, mu, (uf >= u ? -1 : 1)*sqrtf128(radial)/delta,
                     (mu <= 0 ? 1 : -1)*sqrtf128(polar), t, 0};
    return TRAJECTORY_COMPLETE;
}

// Keep each Taylor interval short compared with the distance to either
// coordinate singularity. The final step lands on the supplied binary64 time.
static Real step_limit(Geometry g, Event e) {
    if (!(e.r > g.horizon && fabsf128(e.mu) < 1)) return 0;
    const Real radial = (e.r-g.horizon)/(1+fabsf128(g.a*(g.a-g.angular))/(e.r*e.r));
    const Real polar = e.r*e.r*sqrtf128(1-e.mu*e.mu)/(1+g.frequency);
    return fminf128(radial, polar)/50;
}

enum trajectory_status hamiltonian_grid(
    double u0, double mu0, double uf, double a, double angular, double q, double t0,
    double start, double step, int count,
    double* u, double* mu, double* t, double* phi, double* affine,
    int* polar_turn, int* radial_turn) {
    Geometry geometry;
    Event e;
    if (count < 1 || !(start >= 0) || (count > 1 && !(step > 0))) return INVALID_INITIAL_EVENT;
    enum trajectory_status status = initialize(&geometry, &e, u0, mu0, uf, a, angular, q, t0);
    if (status != TRAJECTORY_COMPLETE) return status;
    *polar_turn = *radial_turn = -1;
    Real current = 0;
    for (int i = 0; i < count; ++i) {
        affine[i] = start + i*step;
        if (!isfinite(affine[i])) return OUTSIDE_CHART;
        const Real target = affine[i];
        for (int step_index = 0; current < target; ++step_index) {
            if (step_index == 100000) return STEP_LIMIT;
            const Real h = fminf128(target-current, step_limit(geometry, e));
            if (!(h > 0 && current+h > current)) return OUTSIDE_CHART;
            const Event next = taylor_step(geometry, e, h);
            if (*polar_turn < 0 && next.pm*e.pm < 0) *polar_turn = i;
            if (*radial_turn < 0 && next.pr*e.pr < 0) *radial_turn = i;
            current += h;
            e = next;
        }
        u[i] = 1/e.r;
        mu[i] = e.mu;
        t[i] = e.t;
        phi[i] = e.phi;
        if (!(isfinite(u[i]) && isfinite(mu[i]) && isfinite(t[i]) && isfinite(phi[i])))
            return OUTSIDE_CHART;
    }
    return TRAJECTORY_COMPLETE;
}

// An exterior photon can have only one radial turn. Measure an angular
// period between successive extrema during the encounter. Preserve the
// unit interval when the ray leaves without completing a half oscillation.
double hamiltonian_period(double u0, double mu0, double a, double angular, double q) {
    Geometry g;
    Event e;
    if (q == 0 || initialize(&g, &e, u0, mu0, u0, a, angular, q, 0) != TRAJECTORY_COMPLETE)
        return 1;
    Real first = -1, elapsed = 0;
    for (int i = 0; i < 4096 && e.r <= 1/(Real)u0; ++i) {
        const Real h = step_limit(g, e);
        if (!(h > 0 && elapsed+h > elapsed)) break;
        const Event next = taylor_step(g, e, h);
        if (e.pm*next.pm < 0) {
            const Real crossing = elapsed + h*e.pm/(e.pm-next.pm);
            if (first >= 0) return 2*(crossing-first);
            first = crossing;
        }
        elapsed += h;
        e = next;
    }
    return 1;
}
