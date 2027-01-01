// Check the independent CPU trajectory at prescribed affine times.
#include "hamiltonian.h"
#include <math.h>
#include <stdio.h>

int main(void) {
    double u[2], mu[2], t[2], phi[2], affine[2];
    int polar_turn, radial_turn, info;
    info = hamiltonian_grid(.01, -.8, .1, .5, 2, 36, 7, 0, 0, 1,
                        u, mu, t, phi, affine, &polar_turn, &radial_turn);
    if (info || affine[0] != 0 || u[0] != .01 || mu[0] != -.8 || t[0] != 7 || phi[0] != 0) {
        puts("[fail] The reference must start at the supplied event.");
        return 1;
    }

    // Independent Hamiltonian integration with DOP853 at affine time 6.
    info = hamiltonian_grid(.01, -.8, .1, .5, 2, 36, 7, 6, 1, 2,
                        u, mu, t, phi, affine, &polar_turn, &radial_turn);
    if (info || !(affine[0] == 6 && affine[1] == 7 &&
                  fabs(u[0] - .01063687802032365) < 1e-13 &&
                  fabs(mu[0] + .7979296413357793) < 1e-13 &&
                  fabs(t[0] - 13.1263337834831) < 1e-12 &&
                  fabs(phi[0] - .00353608203614779) < 1e-13)) {
        puts("[fail] The reference shifted the requested affine grid.");
        return 1;
    }
    // An outgoing orbit can have a radial root behind the camera.
    // With no turn the inverse radius must decrease. Compare with
    // Hamilton's equations at 54 decimal digits of working precision.
    info = hamiltonian_grid(.12, -.15, .025, .9, 2.5, 9, 0, 6, 0, 1,
                        u, mu, t, phi, affine, &polar_turn, &radial_turn);
    if (info || !(fabs(u[0] - .07139846856753606) < 1e-14 &&
                  fabs(mu[0] - .004068845438016247) < 1e-14 &&
                  fabs(t[0] - 7.327133226754893) < 1e-13 &&
                  fabs(phi[0] - .13989755694965043) < 1e-14)) {
        puts("[fail] An outward photon must advance in affine time.");
        return 1;
    }

    // A purely radial Schwarzschild photon stays at its initial latitude.
    info = hamiltonian_grid(.05, -.6, .48, 0, 0, 0, 0, 6, 0, 1,
                        u, mu, t, phi, affine, &polar_turn, &radial_turn);
    if (info || !(mu[0] == -.6 && phi[0] == 0 && fabs(u[0] - 1./14) < 1e-15 &&
                  fabs(t[0] - (6 + 2*log(1.5))) < 1e-14)) {
        puts("[fail] The radial solution must retain the starting latitude.");
        return 1;
    }
    puts("[pass] Hamiltonian reference at the camera, on a delayed grid and on outward and radial paths");
    return 0;
}
