// Compares kerr_photon_captured and kerr_photon_origin with the original GeoKerr of Dexter & Agol (2009), host-only.
//
// Each row of geodesic_reference.dat is a photon and GeoKerr's answer: geokerr_port/reference/geodesic_batch.f explains the
// columns and wrote them. docs/PLAN.md asks for the same fate for every photon, and for the same point of the sky to 1e-6 rad
// on the equator and to 1e-5 rad off it.

#include <cmath>
#include <cstdio>

#include "../include/bh_common.h"
#include "../include/bh_kerr.h"

int main() {
    const char* path = "geokerr_port/validation/test_data/geodesic_reference.dat";
    std::FILE* file = std::fopen(path, "r");
    int photons = 0, from_hole = 0, wrong = 0;
    if (!file || std::fscanf(file, "%d", &photons) != 1 || photons < 1) {
        std::printf("[fail] GeoKerr test: cannot read %s from here.\n", path);
        return 1;
    }
    double worst[2] = {}; // off the equator, on it
    for (int i = 0; i < photons; ++i) {
        double a, r, theta, lambda, ptheta, mu, phi;
        int sign, from_sky;
        if (std::fscanf(file, "%lf %lf %lf %lf %lf %d %d %lf %lf", &a, &r, &theta, &lambda, &ptheta, &sign, &from_sky, &mu, &phi) != 9) {
            std::printf("[fail] GeoKerr test: photon %d is not what geodesic_batch writes.\n", i + 1);
            return 1;
        }
        // GeoKerr needs only the sign of p_r. Its size follows from the photon having no mass.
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
            ok = ok && error <= (equator ? 1e-6 : 1e-5);
            worst[equator] = std::fmax(worst[equator], error);
        }
        from_hole += captured;
        if (!ok) {
            ++wrong;
            std::printf("  photon %d is wrong: a %g, r %g, theta %g, lambda %.10g, p_theta %.10g\n", i + 1, a, r, theta, lambda, ptheta);
        }
    }
    std::fclose(file);
    std::printf("[geokerr-test] %d photons, %d of them from the hole, %d wrong, largest difference on the equator %.1e rad, off it %.1e rad\n",
                photons, from_hole, wrong, worst[1], worst[0]);
    std::puts(wrong == 0 ? "[pass] GeoKerr test." : "[fail] GeoKerr test.");
    return wrong != 0;
}
