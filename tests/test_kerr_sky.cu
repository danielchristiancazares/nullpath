// Self-test for kerr_photon_origin, which finds the point of the sky behind a pixel of render.cu (host-only).
//
// Each row of kerr_golden.h is a photon and the point of the sky it came from, proven with elliptic integrals in ball
// arithmetic. Every photon is also followed around holes of other masses, with other energies and from another azimuth:
// that may only turn the answer about the axis.
//
// The sky is stretched without limit toward the edge of the shadow. There, the error that a change of 1e-9 in the photon's
// constants of motion would make is allowed; elsewhere the point must be right to 1e-9 rad (0.0002 arcseconds).

#include <cmath>
#include <cstdio>

#include "../include/bh_common.h"
#include "../include/bh_kerr.h"

struct GoldenRow { double a, r, theta, pr, ptheta, pphi, sky[3], gap; };
#include "kerr_golden.h"

int main() {
    double worst = 0.0;
    int checks = 0, wrong = 0;
    for (const GoldenRow& g : GOLDEN) {
        for (double M : {1e-3, 1.0, 1e6}) {
            for (double E : {0.1, 1.0, 30.0}) {
                GeodesicStateD at = {};
                at.r = M * g.r; at.theta = g.theta; at.phi = M == 1.0 ? 0.0 : 2.5;
                at.pt = -E; at.pr = E * g.pr; at.ptheta = E * M * g.ptheta; at.pphi = E * M * g.pphi;
                const double c = std::cos(at.phi), s = std::sin(at.phi);
                const double want[3] = {c * g.sky[0] - s * g.sky[1], s * g.sky[0] + c * g.sky[1], g.sky[2]};
                double sky[3] = {};
                const bool found = kerr_photon_origin(M, M * g.a, at, sky);
                const double error = std::hypot(sky[0] - want[0], sky[1] - want[1], sky[2] - want[2]);
                ++checks;
                wrong += !found || !(error * g.gap < 1e-9);
                if (g.gap == 1.0) worst = std::fmax(worst, error);
            }
        }
    }
    std::printf("[sky-test] %d photons, %d wrong, largest error away from the shadow %.1e rad\n", checks, wrong, worst);
    std::puts(wrong == 0 ? "[pass] Kerr sky test." : "[fail] Kerr sky test.");
    return wrong != 0;
}
