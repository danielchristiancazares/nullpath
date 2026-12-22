/**
 * Compares a CUDA geodesic solver with the original GeoKerr.
 *
 * geodesic_reference.dat holds photons and GeoKerr's answers; reference/geodesic_batch.f explains the columns. A photon from
 * the hole has to end at the horizon, one from the sky far away in the direction GeoKerr found. The solvers cannot be told
 * which way a photon starts, so only those count that start inward without moving up or down.
 *
 * Built twice: geokerr_validation tests geokerr_cuda.cu, geokerr_final_validation tests geokerr_improved.cu. Both solvers are
 * unfinished and fail. NullPath does not use them; tests/test_geokerr.cu checks its own functions with all the photons.
 */

#include <cmath>
#include <cstdio>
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

int main() {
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
        if (p_theta != 0.0 || sign < 0) continue;
        a.push_back(spin); r0.push_back(radius); mu0.push_back(cos(theta)); L.push_back(lambda);
        Q2.push_back(cos(theta) * cos(theta) * (lambda * lambda / (sin(theta) * sin(theta)) - spin * spin));
        from_sky.push_back(fate); mu_ref.push_back(mu); phi_ref.push_back(phi);
    }
    std::fclose(file);

    const int n = (int)a.size();
    std::vector<double> E(n, 1.0), r(n), mu(n), phi(n), t(n);
    SOLVER(a.data(), r0.data(), mu0.data(), E.data(), L.data(), Q2.data(), r.data(), mu.data(), phi.data(), t.data(), n, 20000, 1e4);

    int lost = 0, wrong_fate = 0, wrong_point = 0;
    for (int i = 0; i < n; i++) {
        if (!std::isfinite(r[i]) || !std::isfinite(mu[i]) || !std::isfinite(phi[i])) {
            lost++;
            continue;
        }
        const bool fell = r[i] < 1.2 * (1.0 + sqrt(1.0 - a[i] * a[i])); // the solvers stop a little outside the horizon
        if (fell == (from_sky[i] == 1)) {
            wrong_fate++;
        } else if (from_sky[i]) {
            // The solvers follow a photon forward, which turns it the other way around the axis than its past
            const double cosine = mu[i] * mu_ref[i] + sqrt((1.0 - mu[i] * mu[i]) * (1.0 - mu_ref[i] * mu_ref[i])) * cos(phi[i] + phi_ref[i]);
            if (!(cosine > cos(1e-3))) wrong_point++;
        }
    }
    const bool ok = n > 0 && lost + wrong_fate + wrong_point == 0;
    std::printf("%d photons: no number for %d, the wrong fate for %d, more than 1e-3 rad off for %d\n", n, lost, wrong_fate, wrong_point);
    std::puts(ok ? "[pass] the solver agrees with GeoKerr" : "[fail] the solver does not agree with GeoKerr");
    return !ok;
}
