/**
 * Compares a CUDA geodesic solver with the original GeoKerr.
 *
 * geodesic_reference.dat holds photons and GeoKerr's answers; reference/geodesic_batch.f explains the columns. A photon from
 * the hole has to end at the horizon, one from the sky far away in the direction GeoKerr found. The solvers cannot be told
 * which way a photon starts, so select inward paths with nonnegative initial dmu/dlambda.
 *
 * Built twice: geokerr_validation tests geokerr_cuda.cu, geokerr_final_validation tests geokerr_improved.cu.
 * NullPath does not use them; tests/test_geokerr.cu checks its own functions with all the photons.
 */

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#ifndef SOLVER
#define SOLVER geokerr_cuda_batch
#endif

extern "C" void SOLVER(
    const double* a_vals, const double* r0_vals, const double* mu0_vals,
    const double* E_vals, const double* L_vals, const double* Q2_vals,
    double* r_final, double* mu_final, double* phi_final, double* t_final,
    int n_geodesics, int n_steps, double lambda_max
);

// On the equator with Q = 0 and L = a E, the radial equation reduces to
// dr/dlambda = -E. Check a finite interval before the horizon, independent
// of any criterion for deciding that a photon has been captured.
static int check_inward_motion() {
    const double spin[] = {0.0, 0.0, 0.75}, E[] = {1.0, 2.0, 1.0};
    const double r0[] = {10.0, 10.0, 10.0}, zeros[] = {0.0, 0.0, 0.0};
    double r[3] = {}, mu[3] = {}, phi[3] = {}, t[3] = {};
    SOLVER(spin, r0, zeros, E, spin, zeros, r, mu, phi, t, 3, 128, 3.0);
    int wrong = 0;
    for (int i = 0; i < 3; ++i) {
        const double expected = r0[i] - 3.0*E[i];
        if (!(fabs(r[i] - expected) < 1e-12 && mu[i] == 0.0)) {
            std::printf("[fail] inward ray %d reached r=%.16g, mu=%.16g, expected r=%g, mu=0\n", i, r[i], mu[i], expected);
            ++wrong;
        }
    }
    // One step is insufficient to reach the requested point under the
    // bound on the fractional change of radius. Never return a partial ray.
    SOLVER(spin, r0, zeros, E, spin, zeros, r, mu, phi, t, 3, 1, 3.0);
    for (int i = 0; i < 3; ++i) {
        if (!(std::isnan(r[i]) && std::isnan(mu[i]) && std::isnan(phi[i]) && std::isnan(t[i]))) ++wrong;
    }
    return wrong;
}

int main(int argc, char** argv) {
    enum class Check { Direction, Sky };
    Check check = Check::Sky;
    if (argc == 2 && std::strcmp(argv[1], "--direction") == 0) {
        check = Check::Direction;
    } else if (argc != 1) {
        std::printf("Usage: %s [--direction]\n", argv[0]);
        return 1;
    }
    const int inward_errors = check_inward_motion();
    const char* path = "../validation/test_data/geodesic_reference.dat";
    std::FILE* file = std::fopen(path, "r");
    int rows = 0;
    if (!file || std::fscanf(file, "%d", &rows) != 1) {
        std::printf("[fail] cannot read %s from here\n", path);
        return 1;
    }
    std::vector<double> a, r0, mu0, L, Q2, mu_ref, phi_ref;
    std::vector<int> from_sky;
    for (int i = 0; i < rows; i++) {
        double spin, radius, theta, lambda, p_theta, mu, phi;
        int sign, fate;
        if (std::fscanf(file, "%lf %lf %lf %lf %lf %d %d %lf %lf", &spin, &radius, &theta, &lambda, &p_theta, &sign, &fate, &mu, &phi) != 9) {
            std::printf("[fail] photon %d is not what geodesic_batch writes\n", i + 1);
            return 1;
        }
        if (p_theta < 0.0 || sign < 0) continue;
        const double c = fabs(cos(theta)) < 1e-15 ? 0.0 : cos(theta);
        a.push_back(spin); r0.push_back(radius); mu0.push_back(c); L.push_back(lambda);
        Q2.push_back(p_theta * p_theta + c * c * (lambda * lambda / (sin(theta) * sin(theta)) - spin * spin));
        from_sky.push_back(fate); mu_ref.push_back(mu); phi_ref.push_back(phi);
    }
    std::fclose(file);

    const int n = (int)a.size();
    std::vector<double> E(n, 1.0), r(n), mu(n), phi(n), t(n);
    // At r ~ 9000 the widest rays still have ~0.008 rad to travel.
    // Follow them farther before comparing angles with GeoKerr at infinity.
    const double target = check == Check::Direction ? 1e4 : 1e7;
    SOLVER(a.data(), r0.data(), mu0.data(), E.data(), L.data(), Q2.data(), r.data(), mu.data(), phi.data(), t.data(), n, 20000, target);

    int lost = 0, wrong_fate = 0, wrong_point = 0, captures = 0;
    for (int i = 0; i < n; i++) {
        if (!from_sky[i]) ++captures;
        if (!std::isfinite(r[i]) || !std::isfinite(mu[i]) || !std::isfinite(phi[i])) {
            lost++;
            continue;
        }
        const double horizon = 1.0 + sqrt(1.0 - a[i] * a[i]);
        if (from_sky[i] ? r[i] <= r0[i] : fabs(r[i] - horizon) > 1e-6) {
            wrong_fate++;
        } else if (from_sky[i] && check == Check::Sky) {
            // The solvers follow a photon forward, which turns it the other way around the axis than its past
            const double cosine = mu[i] * mu_ref[i] + sqrt((1.0 - mu[i] * mu[i]) * (1.0 - mu_ref[i] * mu_ref[i])) * cos(phi[i] + phi_ref[i]);
            if (!(cosine > cos(1e-3))) wrong_point++;
        }
    }
    std::printf("%d photons (%d capture, %d turn): no number for %d, wrong fate for %d\n",
                n, captures, n - captures, lost, wrong_fate);
    if (check == Check::Sky) std::printf("Sky direction at least 1e-3 rad off for %d\n", wrong_point);
    if (captures == 0 || captures == n || inward_errors + lost + wrong_fate + wrong_point != 0) {
        std::puts("[fail] geodesic comparison");
        return 1;
    }
    std::puts(check == Check::Sky ? "[pass] fates and sky directions agree with GeoKerr" : "[pass] inward motion and radial turns");
    return 0;
}
