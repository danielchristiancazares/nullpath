#pragma once

#include <cfloat>
#include <cmath>

// The batch interfaces take no direction flags. They trace initially
// inward rays with dmu/dlambda >= 0, as in geokerr_validation.cu.
namespace geokerr_motion {

enum class Method { RungeKutta3, RungeKutta4 };

struct Directions {
    int inverse_radius, latitude;
};

template<class Real>
struct State {
    Real r, mu, v, w, phi, t;

    __device__ State advance(Real h, const State& d) const {
        return {r + h*d.r, mu + h*d.mu, v + h*d.v, w + h*d.w, phi + h*d.phi, t + h*d.t};
    }
};

// M = 1. For u = 1/r and Mino time dτ = dλ / Σ, the signed velocities
// v = -du/dτ and w = dμ/dτ obey
//   v² = E² - C u² + 2 K u³ - a² Q u⁴
//   w² = Q  - C μ² - (a E)² μ⁴.
// Differentiate these once so both velocities can pass through zero.
// Re-taking a square root at each step loses the direction at a turn.
template<class Real>
struct Photon {
    using Point = State<Real>;
    Real a, E, L, Q, C, K;

    __device__ Point derivative(const Point& s) const {
        const Real u = 1.0/s.r, r2 = s.r*s.r, mu2 = s.mu*s.mu;
        const Real inverse_sigma = 1.0/(r2 + a*a*mu2);
        const Real delta = r2 - 2.0*s.r + a*a;
        const Real dv = u * (C - 3.0*K*u + 2.0*a*a*Q*u*u);
        const Real dw = -s.mu * (C + 2.0*a*a*E*E*mu2);
        const Real orbital = L == 0.0 ? Real(0.0) : L/(1.0 - mu2);
        const Real dphi = orbital + a*(2.0*s.r*E - a*L)/delta;
        const Real dt = 2.0*s.r*((r2 + a*a)*E - a*L)/delta;
        return {s.v*r2*inverse_sigma, s.w*inverse_sigma, dv*inverse_sigma, dw*inverse_sigma, dphi*inverse_sigma, E + dt*inverse_sigma};
    }

    template<Method method>
    __device__ Point step(const Point& s, double h) const {
        const Point k1 = derivative(s);
        const Point k2 = derivative(s.advance(0.5*h, k1));
        if constexpr (method == Method::RungeKutta3) {
            const Point k3 = derivative(s.advance(-h, k1).advance(2*h, k2));
            return s.advance(h/6, k1).advance(2*h/3, k2).advance(h/6, k3);
        } else {
            const Point k3 = derivative(s.advance(0.5*h, k2));
            const Point k4 = derivative(s.advance(h, k3));
            return s.advance(h/6, k1).advance(h/3, k2).advance(h/3, k3).advance(h/6, k4);
        }
    }
};

template<Method method>
__device__ State<double> trace(double r, double mu, double a, double E, double L, double Q,
                       double target, int steps, Directions direction) {
    const State<double> invalid = {NAN, NAN, NAN, NAN, NAN, NAN};
    const double horizon = 1.0 + sqrt(1.0 - a*a);
    if (!(r > horizon && fabs(mu) <= 1.0 && target >= 0.0 && steps > 0)) return invalid;
    const double A = a*E, C = Q + L*L - A*A, K = Q + (L - A)*(L - A);
    const Photon<double> photon{a, E, L, Q, C, K};
    const double u = 1.0/r;
    const double v2 = E*E - u*u*(C - 2.0*K*u + a*a*Q*u*u);
    const double w2 = Q - mu*mu*(C + A*A*mu*mu);
    // At a polar turning point Q is reconstructed from the initial angle.
    // Remove roundoff in the cancellation, including small positive noise.
    const double wTolerance = 32*DBL_EPSILON*(fabs(Q) + mu*mu*(L*L + A*A));
    if (!(v2 >= 0.0 && w2 >= -wTolerance)) return invalid;
    State<double> s{r, mu, -direction.inverse_radius*sqrt(v2),
            w2 > wTolerance ? direction.latitude*sqrt(w2) : 0.0, 0.0, 0.0};

    const double frequency = sqrt(fabs(C) + 2.0*A*A);
    constexpr double angle = method == Method::RungeKutta3 ? 0.005 : 0.02;
    constexpr double fractional_step = 0.02;
    double remaining = target;
    for (int i = 0; i < steps && remaining > 0.0; ++i) {
        // Far from the hole take large affine steps. Resolve the turn
        // locally, and keep the intermediate stages outside the horizon.
        const double gap = s.r - horizon;
        if (gap < 1e-8) return s;
        double h = remaining / (steps - i);
        if (frequency > 0.0) h = fmin(h, angle*s.r*s.r/frequency);
        if (s.v != 0.0) h = fmin(h, fractional_step*s.r/fabs(s.v));
        if (s.v < 0.0) h = fmin(h, -0.125*gap/s.v);
        s = photon.step<method>(s, h);
        remaining -= h;
    }
    // A partial trajectory cannot serve as an endpoint at the target.
    return remaining > 0.0 ? invalid : s;
}

} // namespace geokerr_motion
