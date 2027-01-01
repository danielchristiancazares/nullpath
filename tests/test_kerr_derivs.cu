// Numerical self-test for analytic Kerr contravariant metric derivatives.
// Compares kerr_blocks_contra_derivs_d (analytic) vs. 5-point finite differences
// of kerr_blocks_contra_d across random (r, theta) samples for spins a/M in
// {0, 0.5, 0.9}.
//
// Note: we use double precision for the finite-difference reference to avoid
// float-precision cancellation dominating theta-derivative checks.

#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <algorithm>
#include <random>
#include <vector>

#include "../include/bh_common.h"
#include "../include/bh_kerr.h"

struct RelErrStats {
    double max_rel_gtt_r = 0, max_rel_gtphi_r = 0, max_rel_gphiphi_r = 0, max_rel_grr_r = 0, max_rel_gthth_r = 0;
    double max_rel_gtt_th = 0, max_rel_gtphi_th = 0, max_rel_gphiphi_th = 0, max_rel_grr_th = 0, max_rel_gthth_th = 0;
    int fails = 0;
};

static inline double rel_err(double a, double b) {
    double den = std::max(1e-20, std::max(std::abs(a), std::abs(b)));
    return std::abs(a - b) / den;
}

static void fd_derivs(double M, double a, double r, double th, double hr, double hth,
                      double &gtt_r, double &gtphi_r, double &gphiphi_r, double &grr_r, double &gthth_r,
                      double &gtt_th, double &gtphi_th, double &gphiphi_th, double &grr_th, double &gthth_th) {
    // 5-point stencil: f'(x) ≈ (-f(x+2h) + 8f(x+h) - 8f(x-h) + f(x-2h)) / (12h)
    auto eval = [&](double rr, double tt, double &gtt, double &gtphi, double &gphiphi, double &grr, double &gthth){
        kerr_blocks_contra_d(M, a, rr, tt, gtt, gtphi, gphiphi, grr, gthth);
    };
    double gtt_p2, gtphi_p2, gphiphi_p2, grr_p2, gthth_p2;
    double gtt_p1, gtphi_p1, gphiphi_p1, grr_p1, gthth_p1;
    double gtt_m1, gtphi_m1, gphiphi_m1, grr_m1, gthth_m1;
    double gtt_m2, gtphi_m2, gphiphi_m2, grr_m2, gthth_m2;

    // r-derivatives
    eval(r+2*hr, th, gtt_p2, gtphi_p2, gphiphi_p2, grr_p2, gthth_p2);
    eval(r+1*hr, th, gtt_p1, gtphi_p1, gphiphi_p1, grr_p1, gthth_p1);
    eval(r-1*hr, th, gtt_m1, gtphi_m1, gphiphi_m1, grr_m1, gthth_m1);
    eval(r-2*hr, th, gtt_m2, gtphi_m2, gphiphi_m2, grr_m2, gthth_m2);

    auto fd5 = [](double f_p2, double f_p1, double f_m1, double f_m2, double h){
        return (-f_p2 + 8.0*f_p1 - 8.0*f_m1 + f_m2) / (12.0*h);
    };
    gtt_r     = fd5(gtt_p2,    gtt_p1,    gtt_m1,    gtt_m2, hr);
    gtphi_r   = fd5(gtphi_p2,  gtphi_p1,  gtphi_m1,  gtphi_m2, hr);
    gphiphi_r = fd5(gphiphi_p2,gphiphi_p1,gphiphi_m1,gphiphi_m2, hr);
    grr_r     = fd5(grr_p2,    grr_p1,    grr_m1,    grr_m2, hr);
    gthth_r   = fd5(gthth_p2,  gthth_p1,  gthth_m1,  gthth_m2, hr);

    // theta-derivatives
    eval(r, th+2*hth, gtt_p2, gtphi_p2, gphiphi_p2, grr_p2, gthth_p2);
    eval(r, th+1*hth, gtt_p1, gtphi_p1, gphiphi_p1, grr_p1, gthth_p1);
    eval(r, th-1*hth, gtt_m1, gtphi_m1, gphiphi_m1, grr_m1, gthth_m1);
    eval(r, th-2*hth, gtt_m2, gtphi_m2, gphiphi_m2, grr_m2, gthth_m2);

    gtt_th     = fd5(gtt_p2,    gtt_p1,    gtt_m1,    gtt_m2, hth);
    gtphi_th   = fd5(gtphi_p2,  gtphi_p1,  gtphi_m1,  gtphi_m2, hth);
    gphiphi_th = fd5(gphiphi_p2,gphiphi_p1,gphiphi_m1,gphiphi_m2, hth);
    grr_th     = fd5(grr_p2,    grr_p1,    grr_m1,    grr_m2, hth);
    gthth_th   = fd5(gthth_p2,  gthth_p1,  gthth_m1,  gthth_m2, hth);
}

static RelErrStats run_suite(double M, double a, int samples, double tol, double abs_tol, unsigned seed) {
    std::mt19937 rng(seed);
    RelErrStats st;
    // Domain: r \in [r_plus + margin, 50 M], theta \in [0.05\pi, 0.95\pi]
    double disc = std::max(0.0, M*M - a*a);
    double r_plus = M + std::sqrt(disc);
    std::uniform_real_distribution<double> ur(0.0, 1.0);

    for (int i = 0; i < samples; ++i) {
        double t = ur(rng);
        // Mix log-like distribution near horizon and linear far out
        double rmin = r_plus + 1e-3 * std::max(1.0, M);
        double rmax = 50.0 * std::max(1.0, M);
        // Use a simple power interpolation to bias near rmin
        double r = rmin * std::pow(rmax / rmin, t);

        double th = (0.05 + 0.90 * ur(rng)) * BH_PI;
        // Steps: scale with magnitude to reduce subtractive cancellation
        double hr = std::max(1e-4 * std::max(1.0, r), 1e-6);
        double hth = std::max(1e-4, 1e-6);
        // Clamp theta steps to stay within (0, pi)
        if (th + 2*hth >= BH_PI) th = BH_PI - 2.5*hth;
        if (th - 2*hth <= 0.0)   th = 2.5*hth;

        // Analytic
        double gtt_r_a, gtphi_r_a, gphiphi_r_a, grr_r_a, gthth_r_a;
        double gtt_th_a, gtphi_th_a, gphiphi_th_a, grr_th_a, gthth_th_a;
        kerr_blocks_contra_derivs_d(M, a, r, th,
                                    gtt_r_a, gtphi_r_a, gphiphi_r_a, grr_r_a, gthth_r_a,
                                    gtt_th_a, gtphi_th_a, gphiphi_th_a, grr_th_a, gthth_th_a);

        // Finite difference
        double gtt_r_f, gtphi_r_f, gphiphi_r_f, grr_r_f, gthth_r_f;
        double gtt_th_f, gtphi_th_f, gphiphi_th_f, grr_th_f, gthth_th_f;
        fd_derivs(M, a, r, th, hr, hth,
                  gtt_r_f, gtphi_r_f, gphiphi_r_f, grr_r_f, gthth_r_f,
                  gtt_th_f, gtphi_th_f, gphiphi_th_f, grr_th_f, gthth_th_f);

        // Track max rel errors
        st.max_rel_gtt_r     = std::max(st.max_rel_gtt_r,     rel_err(gtt_r_a,     gtt_r_f));
        st.max_rel_gtphi_r   = std::max(st.max_rel_gtphi_r,   rel_err(gtphi_r_a,   gtphi_r_f));
        st.max_rel_gphiphi_r = std::max(st.max_rel_gphiphi_r, rel_err(gphiphi_r_a, gphiphi_r_f));
        st.max_rel_grr_r     = std::max(st.max_rel_grr_r,     rel_err(grr_r_a,     grr_r_f));
        st.max_rel_gthth_r   = std::max(st.max_rel_gthth_r,   rel_err(gthth_r_a,   gthth_r_f));

        st.max_rel_gtt_th     = std::max(st.max_rel_gtt_th,     rel_err(gtt_th_a,     gtt_th_f));
        st.max_rel_gtphi_th   = std::max(st.max_rel_gtphi_th,   rel_err(gtphi_th_a,   gtphi_th_f));
        st.max_rel_gphiphi_th = std::max(st.max_rel_gphiphi_th, rel_err(gphiphi_th_a, gphiphi_th_f));
        st.max_rel_grr_th     = std::max(st.max_rel_grr_th,     rel_err(grr_th_a,     grr_th_f));
        st.max_rel_gthth_th   = std::max(st.max_rel_gthth_th,   rel_err(gthth_th_a,   gthth_th_f));

        // Count failures with mixed rel/abs tolerance
        auto ok = [&](double a1, double a2){
            double ra = std::abs(a1), rb = std::abs(a2);
            if (std::max(ra, rb) < 1e-7) {
                return std::abs(a1 - a2) <= abs_tol; // near-zero derivatives: use absolute tol
            } else {
                return rel_err(a1, a2) <= tol;
            }
        };
        int local_fails = 0;
        local_fails += !ok(gtt_r_a,     gtt_r_f);
        local_fails += !ok(gtphi_r_a,   gtphi_r_f);
        local_fails += !ok(gphiphi_r_a, gphiphi_r_f);
        local_fails += !ok(grr_r_a,     grr_r_f);
        local_fails += !ok(gthth_r_a,   gthth_r_f);
        local_fails += !ok(gtt_th_a,     gtt_th_f);
        local_fails += !ok(gtphi_th_a,   gtphi_th_f);
        local_fails += !ok(gphiphi_th_a, gphiphi_th_f);
        local_fails += !ok(grr_th_a,     grr_th_f);
        local_fails += !ok(gthth_th_a,   gthth_th_f);
        st.fails += (local_fails > 0);
    }
    return st;
}

// Integrate the angular metric in mu = cos(theta) at r_+. The uncharged
// Kerr-Newman Penrose equality and its area bound select the outer horizon.
static int check_horizon_area() {
    constexpr int samples = 256;
    const double fastest = std::nextafter(1.0f, 0.0f);
    int cases = 0, errors = 0;
    for (double mass : {1e-3, 1.0, 10.0, 1e6}) {
        for (double spin : {-fastest, -0.998, -0.9, -0.5, -0.01, 0., 0.01, 0.5, 0.9, 0.998, fastest}) {
            const double a = mass * spin, J = mass * a;
            const double horizon = mass + std::sqrt(mass*mass - a*a);
            double sum = 0;
            for (int i = 0; i < samples; ++i) {
                const double theta = std::acos((2.0*i+1)/samples - 1);
                double tt, tp, pp, rr, thth;
                kerr_blocks_cov_d(mass, a, horizon, theta, tt, tp, pp, rr, thth);
                sum += std::sqrt(thth*pp) / std::sin(theta);
            }
            const double area = 4*BH_PI_D*sum / samples;
            const double mass2 = area/(16*BH_PI_D) + 4*BH_PI_D*J*J/area;
            errors += !(area > 8*BH_PI_D*std::abs(J) && std::abs(mass2/(mass*mass) - 1) < 1e-13);
            ++cases;
        }
    }
    std::printf("[area-test] %d Kerr horizons, %d outside tolerance\n", cases, errors);
    return errors;
}

int main(int argc, char** argv) {
    // Config via env or defaults
    int samples = 1000;
    double tol = 5e-3;     // float-precision target (adjust via BH_DERIV_TOL)
    double abs_tol = 5e-4; // absolute tol for near-zero derivatives
    unsigned seed = 12345u;
    double M = 1.0;      // use M=1 geometric units

    if (const char* s = std::getenv("BH_SAMPLES"))      samples = std::max(10, std::atoi(s));
    if (const char* s = std::getenv("BH_DERIV_TOL"))    tol = std::max(1e-9, std::atof(s));
    if (const char* s = std::getenv("BH_DERIV_ABS_TOL")) abs_tol = std::max(1e-12, std::atof(s));
    if (const char* s = std::getenv("BH_SEED"))         seed = (unsigned)std::strtoul(s, nullptr, 10);

    std::printf("[deriv-test] samples=%d tol=%.3e abs_tol=%.3e seed=%u M=%.3f\n", samples, tol, abs_tol, seed, M);
    std::vector<double> spins = {0.0, 0.5, 0.9};
    int failures = check_horizon_area();
    for (double a_over_M : spins) {
        double a = a_over_M * M;
        RelErrStats st = run_suite(M, a, samples, tol, abs_tol, seed ^ (unsigned)std::llround(1000*a_over_M));
        std::printf("[spin a/M=%.2f] max |rel err| (r-derivs): gtt=%.2e gtphi=%.2e gphiphi=%.2e grr=%.2e gthth=%.2e\n",
                    a_over_M, st.max_rel_gtt_r, st.max_rel_gtphi_r, st.max_rel_gphiphi_r, st.max_rel_grr_r, st.max_rel_gthth_r);
        std::printf("[spin a/M=%.2f] max |rel err| (th-derivs): gtt=%.2e gtphi=%.2e gphiphi=%.2e grr=%.2e gthth=%.2e\n",
                    a_over_M, st.max_rel_gtt_th, st.max_rel_gtphi_th, st.max_rel_gphiphi_th, st.max_rel_grr_th, st.max_rel_gthth_th);
        std::printf("[spin a/M=%.2f] samples exceeding tol: %d / %d\n", a_over_M, st.fails, samples);
        failures += st.fails;
    }

    if (failures == 0) {
        std::puts("[pass] Kerr metric derivatives and horizon areas within tolerance.");
        return 0;
    } else {
        std::printf("[fail] %d Kerr metric checks exceeded tolerance.\n", failures);
        return 1;
    }
}
