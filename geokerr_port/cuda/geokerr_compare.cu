/**
 * Compares geokerr_complete.cu with the original GeoKerr.
 *
 * geodesic_reference.dat holds photons and GeoKerr's answers; reference/geodesic_batch.f explains the columns. The solver
 * finds only the latitude a photon came from, not its azimuth, and cannot tell that a photon came from the hole. So this
 * looks at the photons from the sky, and at mu = cos(theta) far away from the hole.
 *
 * The solver is unfinished and fails. NullPath does not use it.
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

int main() {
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
    for (int i = 0; i < n; i++) {
        if (!valid[i] || !std::isfinite(mu[i])) lost++;
        else if (!(fabs(mu[i] - mu_ref[i]) < 1e-3)) wrong++;
    }
    const bool ok = n > 0 && lost + wrong == 0;
    std::printf("%d photons from the sky: no number for %d, mu more than 1e-3 off for %d\n", n, lost, wrong);
    std::puts(ok ? "[pass] the solver agrees with GeoKerr" : "[fail] the solver does not agree with GeoKerr");
    return !ok;
}
