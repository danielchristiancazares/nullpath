/**
 * Compares geokerr_complete.cu with the original GeoKerr.
 *
 * geodesic_reference.dat holds photons and GeoKerr's answers; reference/geodesic_batch.f explains the columns. The solver
 * finds only the latitude a photon came from, not its azimuth, and cannot tell that a photon came from the hole. So this
 * looks at the photons from the sky, and at mu = cos(theta) far away from the hole.
 *
 * Also check all eight orbit classes, Mino times, and impossible paths.
 * Test the affine sampler independently of the Fortran wrapper’s resampling.
 */

#include <cmath>
#include <cstdio>
#include <vector>

extern "C" void compute_geokerr_complete_cuda(
    const double* h_u0, const double* h_uf, const double* h_mu0,
    const double* h_a, const double* h_l, const double* h_q2,
    const int* h_su, const int* h_sm,
    double* h_lambda_results, double* h_muf_results,
    int* h_ncase_results, char* h_valid_results,
    int n_cases
);

extern "C" int geokerr_complete_stream_cuda(
    double u0, double uf, double mu0, double spin, double L, double Q,
    double start, double step, int n, double* u, double* mu, double* t, double* phi, double* affine
);

// Independent endpoint values from 66-digit quadrature of du/sqrt(U),
// substituting u = u_turn +/- x^2 on each leg. Taylor integration of
// mu'' = (a^2-L^2-Q) mu - 2 a^2 mu^3 gives the corresponding latitude.
static int check_orbits() {
    struct Path {
        int ncase;
        double a, L, Q, mu0, u0, uf;
        int su, sm;
        double time, mu;
    };
    const Path paths[] = {
        {1, 0, 3, 27, .1, .1, 0, 1, -1, 0.7042409966740535, 0.7134528549217812},
        {2, 0, 3, 27, .25, .44, .46, -1, 1, 0.22412165564151458, 0.8640952808181922},
        {3, 0, 1, 1, -.4, .01, .3, 1, -1, 0.2951465141260885, -0.6020365577354785},
        {4, .5, .5, 0, 0, .01, .1, 1, 1, .09, 0},
        {5, .5, 1, 5, .2, .01, .4, 1, -1, 0.4248067419833663, -0.6695660903439557},
        {5, .5, 0, -.01, .7, .01, .4, 1, -1, 0.3858188555919046, 0.6093405700129367},
        {6, .5, 0, -.2, .96, .01, .4, 1, 1, 0.3850043668288237, 0.9776003427270362},
        {7, .5, 2, 36, -.8, .01, .1, 1, 1, 0.09672056988872937, -0.3613312339919334},
        {7, .5, 2, 36, -.8, .1, 0, 1, 1, 0.5874880930239626, 0.39119082747937593},
        {7, .5, 6.5, 1e-18, 0, .01, 0, 1, 1, 0.6225007703915761, -1.2016398895793537e-10},
        {8, .5, 2, 36, .2, .51, .52, -1, -1, 0.1554856688031222, -0.6613779998047734},
        // Both sides of the unstable orbit at r=3. Treat the input
        // doubles as exact when doing the independent quadrature.
        {3, 0, 2, 22.999, .25, .035, .48, 1, -1, 2.314576341590327, .6710232555201909},
        {3, 0, 2, 22.9999999, .25, .035, .48, 1, -1, 4.0870794287837775, -.790468788497619},
        {5, .9, -1.8, 26.9999999, .25, .035, .48, 1, -1, 4.209878674410024, .7927626164915026},
        {5, .9, -1.8, 26.99999999999, .25, .035, .48, 1, -1, 6.067977931259981, -.912881008063947},
        {1, 0, 2, 23.0000001, .25, .06, .035, 1, -1, 4.301078518233431, .07708438468716855},
        {7, .9, -1.8, 27.00000000001, .25, .06, .035, 1, -1, 6.274828277024921, -.15295813387384202},
        {3, 0, 3, 3.0000000000000004, .5, .02, .45, 1, -1, .5125428945429568, -.10163884706711272},
        {0, .5, 2, 36, 0, .3, 0, -1, 1, NAN, NAN},   // U(u0) < 0
        {0, .5, 2, 36, 0, .51, 0, -1, 1, NAN, NAN},  // endpoints on disconnected branches
        {0, .5, 1, 5, .2, .1, 0, 1, 1, NAN, NAN},    // no turn before horizon
        {0, .5, -1, 27, 0, .1, 0, 1, 1, NAN, NAN},   // double root at u = 1/3
        {0, .5, 2, 4, .8, .01, .1, 1, 1, NAN, NAN}   // forbidden latitude
    };
    int wrong = 0;
    for (const Path& p : paths) {
        double time = NAN, mu = NAN;
        int orbit = -1;
        char valid = 0;
        compute_geokerr_complete_cuda(&p.u0, &p.uf, &p.mu0, &p.a, &p.L, &p.Q, &p.su, &p.sm,
                                      &time, &mu, &orbit, &valid, 1);
        if (p.ncase == 0) {
            wrong += valid || orbit != 0 || !std::isnan(time) || !std::isnan(mu);
        } else if (!valid || orbit != p.ncase || !(fabs(time - p.time) < 1e-12 && fabs(mu - p.mu) < 1e-12)) {
            std::printf("[fail] expected orbit %d, time %.16g, mu %.16g, got %d, %.16g, %.16g\n",
                        p.ncase, p.time, p.mu, orbit, time, mu);
            ++wrong;
        }
    }
    double u[2], mu[2], t[2], phi[2], affine[2];
    const int direct = geokerr_complete_stream_cuda(.01, .1, -.8, .5, 2, 36, 0, .001, 2, u, mu, t, phi, affine);
    wrong += direct != 0 || u[0] != .01 || mu[0] != -.8;
    const int forbidden = geokerr_complete_stream_cuda(.3, 0, 0, .5, 2, 36, 0, .001, 2, u, mu, t, phi, affine);
    wrong += forbidden == 0 || !std::isnan(u[0]) || !std::isnan(mu[1]);
    std::printf("Eight orbit classes and unreachable paths: %d wrong\n", wrong);
    return wrong;
}

static bool within_two_ulps(double actual, double expected) {
    const double lo = std::nextafter(std::nextafter(expected, -INFINITY), -INFINITY);
    const double hi = std::nextafter(std::nextafter(expected, INFINITY), INFINITY);
    return actual >= lo && actual <= hi;
}

static int check_stream() {
    double u[3], mu[3], t[3], phi[3], affine[3];
    // A radial Schwarzschild photon has r = r0 - lambda. The requested
    // grid starts after emission and ends before the supplied uf.
    if (geokerr_complete_stream_cuda(.01, .1, 0, 0, 0, 0, 1, 2, 3, u, mu, t, phi, affine)) return 1;
    for (int i = 0; i < 3; ++i) {
        const double dt = 1 + 2*i, r = 100 - dt;
        const double expected = dt + 2*log(98/(r - 2));
        if (!(affine[i] == dt && fabs(u[i] - 1/r) < 1e-15 && mu[i] == 0 && phi[i] == 0 &&
              fabs(t[i] - expected) < 1e-12)) return 1;
    }
    // The same radial ray can stay at a latitude away from the equator.
    if (geokerr_complete_stream_cuda(.01, .1, -.6, 0, 0, 0, 1, 2, 3, u, mu, t, phi, affine)) return 1;
    for (int i = 0; i < 3; ++i) {
        if (mu[i] != -.6 || phi[i] != 0.0 || fabs(u[i] - 1/(99.0 - 2*i)) > 1e-15) return 1;
    }
    // Integrating the Hamiltonian in (r, mu, p_r, p_mu) at 52 decimal
    // digits gives these rounded values independently of either sampler.
    // Test the first small azimuth and the neighborhood of the turn.
    const double reference[][5] = {
        {3*(6.0/4095), .010000438714959366, -.799998578497388, .004485302163680194, 2.4465257813175323e-6},
        {101.505, .20108511811425442, .858006161253054, 111.03526046035961, 1.1113878699973927}
    };
    for (const auto& point : reference) {
        if (geokerr_complete_stream_cuda(.01, .1, -.8, .5, 2, 36, point[0], 0, 1, u, mu, t, phi, affine)) return 1;
        const double actual[] = {affine[0], u[0], mu[0], t[0], phi[0]};
        for (int i = 0; i < 5; ++i)
            if (!within_two_ulps(actual[i], point[i])) return 1;
    }
    // Q is one binary64 step above the value for a latitude turn.
    // Rounding the small but positive squared momentum to zero changes
    // the latitude by more than 1e-9 at affine time 40.
    if (geokerr_complete_stream_cuda(.02, .45, .5, 0, 3, 3.0000000000000004, 40, 0, 1,
                                     u, mu, t, phi, affine)) return 1;
    if (!within_two_ulps(mu[0], .48205323678812864) ||
        !within_two_ulps(phi[0], .30789286187525996)) return 1;
    // An error in the initial approach grows while the photon orbits
    // near r=3. Compare after it has escaped the unstable orbit.
    if (geokerr_complete_stream_cuda(.035, .06, .25, .9, -1.8, 27.00000000001,
                                     99.56553055308983, 0, 1, u, mu, t, phi, affine)) return 1;
    if (!within_two_ulps(u[0], .06007025293860364) ||
        !within_two_ulps(mu[0], -.1533361938670245) ||
        !within_two_ulps(t[0], 213.8554541966417) ||
        !within_two_ulps(phi[0], -24.59509756201557)) return 1;
    // Compare both sides of a radial turn against Hamilton's equations in
    // (r, theta, p_r, p_theta) integrated independently with DOP853.
    if (geokerr_complete_stream_cuda(.01, .1, -.8, .5, 2, 36, 90, 10, 3, u, mu, t, phi, affine)) return 1;
    const double samples[][4] = {
        {.0868869541618279, -.445599640527420, 94.8222196366213, .297766815948785},
        {.194903372733171,   .649659557991391, 108.585941809509, .793130857800019},
        {.111262650358789,   .517623760137052, 123.505168004206, 3.51754020662629}
    };
    for (int i = 0; i < 3; ++i) {
        if (!(affine[i] == 90 + i*10 && fabs(u[i]-samples[i][0]) < 1e-11 &&
              fabs(mu[i]-samples[i][1]) < 1e-10 && fabs(t[i]-samples[i][2]) < 1e-9 &&
              fabs(phi[i]-samples[i][3]) < 1e-10)) {
            std::printf("[fail] affine sample %g: u %.16g, mu %.16g, t %.16g, phi %.16g\n",
                        affine[i], u[i], mu[i], t[i], phi[i]);
            return 1;
        }
    }
    std::puts("[pass] affine samples before and after the radial turn");
    return 0;
}

int main() {
    const int orbit_errors = check_orbits();
    const int stream_errors = check_stream();
    if (stream_errors) std::puts("[fail] affine sampling");
    const char* path = "../validation/test_data/geodesic_reference.dat";
    std::FILE* file = std::fopen(path, "r");
    int rows = 0;
    if (!file || std::fscanf(file, "%d", &rows) != 1) {
        std::printf("[fail] cannot read %s from here\n", path);
        return 1;
    }
    std::vector<double> u0, mu0, a, L, Q2, mu_ref;
    std::vector<int> su, sm;
    for (int i = 0; i < rows; i++) {
        double spin, radius, theta, lambda, p_theta, mu, phi;
        int sign, from_sky;
        if (std::fscanf(file, "%lf %lf %lf %lf %lf %d %d %lf %lf", &spin, &radius, &theta, &lambda, &p_theta, &sign, &from_sky, &mu, &phi) != 9) {
            std::printf("[fail] photon %d is not what geodesic_batch writes\n", i + 1);
            return 1;
        }
        if (!from_sky) continue;
        const double c = fabs(cos(theta)) < 1e-15 ? 0.0 : cos(theta);
        u0.push_back(1.0 / radius); mu0.push_back(c); a.push_back(spin); L.push_back(lambda);
        Q2.push_back(p_theta * p_theta + c * c * (lambda * lambda / (sin(theta) * sin(theta)) - spin * spin));
        su.push_back(sign); sm.push_back(p_theta < 0.0 ? -1 : 1); mu_ref.push_back(mu);
    }
    std::fclose(file);

    const int n = (int)u0.size();
    std::vector<double> uf(n, 0.0), mino_time(n), mu(n);
    std::vector<int> ncase(n);
    std::vector<char> valid(n);
    compute_geokerr_complete_cuda(u0.data(), uf.data(), mu0.data(), a.data(), L.data(), Q2.data(), su.data(), sm.data(),
                                  mino_time.data(), mu.data(), ncase.data(), valid.data(), n);

    int lost = 0, wrong = 0;
    double worst = 0.0;
    for (int i = 0; i < n; i++) {
        if (!valid[i] || !std::isfinite(mu[i])) lost++;
        else {
            const double error = fabs(mu[i] - mu_ref[i]);
            if (error > worst) worst = error;
            if (!(error < 1e-3)) wrong++;
        }
    }
    std::printf("%d photons from the sky: no number for %d, mu at least 1e-3 off for %d, max error %.3e\n",
                n, lost, wrong, worst);
    if (n == 0 || lost + wrong + orbit_errors + stream_errors != 0) {
        std::puts("[fail] endpoint comparison");
        return 1;
    }
    std::puts("[pass] endpoint latitudes agree with GeoKerr");
    return 0;
}
