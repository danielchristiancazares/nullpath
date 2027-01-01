// Check the renderer against independent FLINT quadrature and elliptic
// integrals on the same camera grid as the CUDA trajectory solver.
#include <cmath>
#include <cstdio>

#include "../include/bh_common.h"
#include "../include/bh_kerr.h"

int main() {
    const char* path = "geokerr_port/validation/test_data/geodesic_reference.dat";
    std::FILE* file = std::fopen(path, "r");
    int photons = 0, from_hole = 0, wrong = 0;
    if (!file || std::fscanf(file, "%d", &photons) != 1 || photons != 384) {
        std::printf("[fail] Kerr camera grid: cannot read %s from here.\n", path);
        return 1;
    }
    double worst[2] = {}; // off the equator, on it
    for (int i = 0; i < photons; ++i) {
        double a, r, theta, lambda, ptheta, mu, phi;
        int sign, from_sky;
        if (std::fscanf(file, "%lf %lf %lf %lf %lf %d %d %lf %lf", &a, &r, &theta, &lambda, &ptheta, &sign, &from_sky, &mu, &phi) != 9) {
            std::printf("[fail] Kerr camera grid: photon %d has malformed coordinates.\n", i + 1);
            return 1;
        }
        // Recover p_r from the null condition and the supplied sign.
        const double s = std::sin(theta), k = a * s - lambda / s, K = ptheta * ptheta + k * k;
        const double delta = r * r - 2.0 * r + a * a, p = r * r + a * a - a * lambda;
        GeodesicStateD at = {};
        at.r = r; at.theta = theta;
        at.pt = -1.0; at.pr = sign * std::sqrt(p * p - delta * K) / delta; at.ptheta = ptheta; at.pphi = lambda;

        const bool captured = sign > 0 && kerr_photon_captured(1.0, a, r, theta, at.pt, ptheta, lambda);
        bool ok = captured == !from_sky;
        if (ok && from_sky) {
            const bool equator = ptheta == 0.0 && std::fabs(std::cos(theta)) < 1e-15;
            const double rho = std::sqrt(1.0 - mu * mu);
            double sky[3] = {};
            ok = kerr_photon_origin(1.0, a, at, sky);
            const double error = std::hypot(sky[0] - rho * std::cos(phi), sky[1] - rho * std::sin(phi), sky[2] - mu);
            ok = ok && error <= 1e-9;
            worst[equator] = std::fmax(worst[equator], error);
        }
        from_hole += captured;
        if (!ok) {
            ++wrong;
            std::printf("  photon %d is wrong: a %g, r %g, theta %g, lambda %.10g, p_theta %.10g\n", i + 1, a, r, theta, lambda, ptheta);
        }
    }
    std::fclose(file);
    if (from_hole != 96) ++wrong;
    std::printf("[geokerr-test] %d photons, %d of them from the hole, %d wrong, largest difference on the equator %.1e rad, off it %.1e rad\n",
                photons, from_hole, wrong, worst[1], worst[0]);
    std::puts(wrong == 0 ? "[pass] Kerr camera grid." : "[fail] Kerr camera grid.");
    return wrong != 0;
}
