#pragma once

// Canonical Hamiltonian integration with p_t = -1. The input direction
// follows the stream API. Turn indices denote the first sample after a turn.
enum trajectory_status { TRAJECTORY_COMPLETE, INVALID_INITIAL_EVENT, OUTSIDE_CHART, STEP_LIMIT };

enum trajectory_status hamiltonian_grid(
    double u0, double mu0, double uf, double a, double angular, double q, double t0,
    double start, double step, int count,
    double* u, double* mu, double* t, double* phi, double* affine,
    int* polar_turn, int* radial_turn);

double hamiltonian_period(double u0, double mu0, double a, double angular, double q);
