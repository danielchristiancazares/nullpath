// First arrivals from a point on the past horizon to future null infinity.
// OpenAI, Vacuum gravitational collapse VI (2026), section 18.9.
// These rays belong to the auxiliary stationary geometry in that calculation.
#ifndef BH_FIRST_ARRIVAL_H
#define BH_FIRST_ARRIVAL_H

#include "bh_common.h"

struct SchwarzschildArrival {
    double impact_over_M;     // beta = b/M
    double delay_over_M;      // retarded time relative to the radial ray
    double sweep_derivative;  // dPhi/d(beta)
};

// The shortest great-circle path sweeps separation radians in [0, pi].
// Its impact is below the capture threshold, even at the antipode.
__host__ __device__ inline SchwarzschildArrival schwarzschild_first_arrival(double separation) {
    // Phi is increasing and convex. Both 2*separation and the published
    // upper bound on the antipodal impact start Newton above the root.
    double beta = fmin(2 * separation, 4.458);
    for (int step = 0; ; ++step) {
        // Expand Phi/beta in powers of beta^2. Weighting each term c_n
        // by 2n+1 gives Phi'. Integrate beta*Phi' from zero for the delay.
        // The ratios even for Phi' are below beta^2/27 < 0.737, so the
        // tail after 128 terms is below 3e-17 for all three sums.
        BhKleinSum<double> sweep, derivative, delay;
        const double square = beta * beta;
        double term = 0.5;
        for (int n = 0; n < 128; ++n) {
            const double power = 2*n + 1;
            const double weighted = power * term;
            sweep.add(term);
            derivative.add(weighted);
            delay.add(weighted / (power + 1));
            if (weighted < 1e-18) break;
            term *= square * power * power / (12 * (3*n + 4) * (3*n + 2));
        }
        const double slope = derivative.result();
        const double correction = (beta * sweep.result() - separation) / slope;
        if (fabs(correction) <= 4e-16 * beta || step == 8)
            return {beta, square * delay.result(), slope};
        beta -= correction;
    }
}

struct KerrArrivalArc {
    double length;                    // radians on the sphere at infinity
    double max_gradient_jump_over_M;   // jump in the angular gradient of arrival time
    double integrated_jump_over_M;     // integral of the jump magnitude along the arc
};

// Leading terms as |spin| = |a/M| tends to zero, for |cos(theta)| <= 1/2.
// theta is the source colatitude in radians. On the open arc two distinct
// rays tie for earliest arrival. At zero spin the arc degenerates to a point.
__host__ __device__ inline KerrArrivalArc kerr_first_arrival_arc(double spin, double theta) {
    const auto antipode = schwarzschild_first_arrival(BH_PI_D);
    const double b = antipode.impact_over_M, slope = antipode.sweep_derivative;
    // Eliminate the radial moments in the second variation using Phi(b) = pi.
    const double twice_b2_D = (b*b - 27)*slope + 12 - b*b/4 + 15*BH_PI_D/(2*b) - 1/slope;
    const double projected_spin = spin * sin(theta);
    const double scale = twice_b2_D * projected_spin * projected_spin;
    return {2*scale/b, 2*b, BH_PI_D*scale};
}

#endif // BH_FIRST_ARRIVAL_H
