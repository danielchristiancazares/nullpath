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
    // At zero angular momentum the backward ray either goes straight
    // to the observer's sky direction or enters the horizon.
    GeodesicStateD radial{};
    radial.r = 4.0;
    radial.theta = BH_PI_D / 2;
    radial.phi = BH_PI_D / 2;
    radial.pt = -1.0;
    radial.pr = -2.0;
    double sky[3]{};
    wrong += !kerr_photon_origin(1.0, 0, radial, sky) ||
             !(std::hypot(sky[0], sky[1] - 1, sky[2]) < 1e-14);
    radial.pr = 2.0;
    wrong += kerr_photon_origin(1.0, 0, radial, sky);
    radial.r = 2.0;
    radial.pr = -2.0;
    wrong += kerr_photon_origin(1.0, 0, radial, sky);
    checks += 3;

    // A camera this far away sees the flat space direction to machine
    // precision. Its radial turn is at u of order 1e-25, far from the
    // scale of the stationary point that brackets the turn.
    for (double right : {0.25, 1e8}) {
        const double up = 2*right;
        const double norm = 1 / std::hypot(1.0, right, up);
        const auto far = init_ray_from_camera_general_d(1, 0.6, 1e25, BH_PI_D/2, 0,
                                                       norm, up*norm, -right*norm);
        wrong += !kerr_photon_origin(1, 0.6, far, sky) ||
                 !(std::hypot(sky[0]+norm, sky[1]-right*norm, sky[2]-up*norm) < 1e-12);
        ++checks;
    }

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
