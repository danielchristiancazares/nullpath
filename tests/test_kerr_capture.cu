// Self-test for kerr_photon_captured, the closed form that decides the shadow in render.cu (host-only).
//
// The border between falling in and escaping is made of the spherical photon orbits, whose constants of motion are
// published (Teo, arXiv:2007.04022). For an orbit of radius r, in units of M:
//
//   L/E   = -(r^3 - 3 r^2 + a^2 r + a^2) / (a (r - 1))
//   Q/E^2 = r^3 (4 a^2 - r (r - 3)^2) / (a^2 (r - 1)^2)
//
// A photon whose K = Q + (L - a E)^2 is a trillionth smaller must fall in, and one a trillionth larger must escape.
// Without spin the border is b^2 = 27 M^2.

#include <cmath>
#include <cstdio>

#include "../include/bh_common.h"
#include "../include/bh_kerr.h"

static int checks = 0, wrong = 0;

// An ingoing photon at radius r with lambda = L/E and K/E^2, all in units of M
static void expect(bool captured, double M, double a, double r, double theta, double lambda, double K) {
    const double E = 0.7, s = std::sin(theta), k = a * s - lambda / s, ptheta2 = K - k * k;
    if (ptheta2 < 0.0) return; // this photon never gets to this theta
    ++checks;
    wrong += kerr_photon_captured(M, a * M, r * M, theta, -E, E * M * std::sqrt(ptheta2), E * M * lambda) != captured;
}

int main() {
    const double eps = 1e-12;
    for (double M : {1e-3, 1.0, 10.0, 1e6}) {
        for (double theta : {0.3, 1.0, 1.5, 2.9}) {
            for (double a : {-0.998, -0.9, -0.1, 0.1, 0.5, 0.9, 0.998}) {
                for (double r = 1.05; r < 4.0; r += 0.01) {
                    const double lambda = -(r * r * r - 3.0 * r * r + a * a * r + a * a) / (a * (r - 1.0));
                    const double Q = r * r * r * (4.0 * a * a - r * (r - 3.0) * (r - 3.0)) / (a * a * (r - 1.0) * (r - 1.0));
                    if (Q < 0.0) continue; // no spherical orbit at this radius
                    const double K = Q + (lambda - a) * (lambda - a);
                    expect(true, M, a, 1000.0, theta, lambda, K * (1.0 - eps));
                    expect(false, M, a, 1000.0, theta, lambda, K * (1.0 + eps));
                    expect(false, M, a, r * 1.001, theta, lambda, K * (1.0 + eps));
                    expect(true, M, a, r * 0.999, theta, lambda, K * (1.0 + eps)); // starts inside the orbit
                }
            }
            for (double psi = 0.0; psi < 3.2; psi += 0.01) {
                const double lambda = std::sqrt(27.0) * std::sin(theta) * std::cos(psi);
                expect(true, M, 0.0, 1000.0, theta, lambda, 27.0 * (1.0 - eps));
                expect(false, M, 0.0, 1000.0, theta, lambda, 27.0 * (1.0 + eps));
            }
        }
    }
    std::printf("[capture-test] %d photons beside the edge of the shadow, %d misjudged\n", checks, wrong);
    const bool pass = checks > 10000 && wrong == 0;
    std::puts(pass ? "[pass] Kerr photon capture test." : "[fail] Kerr photon capture test.");
    return pass ? 0 : 1;
}
