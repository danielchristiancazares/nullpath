// Exercise both adapters using the CPU sampler and a synthetic CUDA stream.
#include "gkval_adapters.h"
#include "../cuda/nullpath.h"
#include <stdio.h>
#include <math.h>
#include <stdlib.h>

// Echo the sample coordinates, with elapsed coordinate time twice the
// affine parameter. The adapter supplies the initial coordinate time.
int nullpath_sample_affine(double u0, double uf, double mu0, double a,
                                 double L, double Q, double start, double step, int n,
                                 double* u, double* mu, double* t, double* phi, double* affine) {
    (void)u0; (void)uf; (void)mu0; (void)a; (void)L; (void)Q;
    (void)u; (void)mu; (void)phi;
    for (int i = 0; i < n; ++i) {
        affine[i] = start + i * step;
        t[i] = 2.0 * affine[i];
    }
    return 0;
}

static void check_grid(gkval_grid_t grid, double first_step, double second_step, double period_tolerance) {
    gkval_solver_t* ref = gkval_create_reference_solver(&grid);
    gkval_solver_t* gpu = gkval_create_cuda_solver(0, &grid);
    if (!ref || !gpu) exit(1);
    for (int k = 0; k < 2; ++k) {
        // On the photon sphere at r = 3 the polar angular frequency
        // in affine time is sqrt(Q + L^2)/r^2 = 1/sqrt(3).
        const gkval_inputs_t ray = k == 0
            ? (gkval_inputs_t){.u0=.01, .uf=.1, .mu0=-.8, .a=.5, .lam=2, .q2=36, .t0=7}
            : (gkval_inputs_t){.u0=1./3, .uf=1./3, .mu0=0, .a=0, .lam=2, .q2=23, .t0=-5};
        const double expected = k == 0 ? first_step : second_step;
        double start, step, time[5], affine[5];
        if (ref->init_case(ref, &ray) != GKVAL_SUCCESS ||
            gpu->init_case(gpu, &ray) != GKVAL_SUCCESS ||
            gkval_reference_get_grid_info(ref, &start, &step) != GKVAL_SUCCESS ||
            gpu->read_field(gpu, GKVAL_FIELD_T, 0, grid.S, time) != GKVAL_SUCCESS ||
            gpu->read_field(gpu, GKVAL_FIELD_AFFINE, 0, grid.S, affine) != GKVAL_SUCCESS) {
            fprintf(stderr, "Could not sample %s\n", grid.type);
            exit(1);
        }
        for (uint64_t i = 0; i < grid.S; ++i) {
            // Period estimation interpolates between two integration
            // steps. Both adapters must then use precisely the same grid.
            const double tolerance = k == 0 ? 0 : period_tolerance;
            if (start != 0.0 || !(fabs(step-expected) <= tolerance) || affine[i] != i*step ||
                time[i] != ray.t0 + 2.0*i*step) {
                fprintf(stderr, "%s sample %zu, reference (%g, %g), CUDA (%g, %g)\n",
                        grid.type, (size_t)i, start, step, affine[i], time[i]);
                exit(1);
            }
        }
        if (gpu->read_field(gpu, (gkval_field_t)5, 0, 1, time) != GKVAL_ERROR_INVALID_ARG ||
            gpu->read_field(gpu, GKVAL_FIELD_T, UINT64_MAX, 1, time) != GKVAL_ERROR_INVALID_ARG ||
            ref->read_field(ref, GKVAL_FIELD_MU, UINT64_MAX, 2, time) != GKVAL_ERROR_INVALID_ARG)
            exit(1);
        ref->cleanup_case(ref);
        gpu->cleanup_case(gpu);
    }
    ref->cleanup(ref);
    gpu->cleanup(gpu);
}

int main(void) {
    double* samples;
    if (gkval_generate_uniform_lambda_grid(NULL, 2, 0, &samples) != GKVAL_ERROR_INVALID_ARG ||
        gkval_generate_uniform_affine_grid(NULL, 5, -0.2, &samples) != GKVAL_ERROR_INVALID_ARG ||
        gkval_generate_uniform_affine_grid(NULL, UINT64_MAX, 0.2, &samples) != GKVAL_ERROR_INVALID_ARG)
        return 1;
    check_grid((gkval_grid_t){"uniform_lambda", 5, .25}, .25, .25, 0);
    check_grid((gkval_grid_t){"uniform_affine", 5, .125}, .125, .125, 0);
    check_grid((gkval_grid_t){"adaptive_lambda", 5, .5}, 1.5, 3*acos(-1.0)*sqrt(3.0), 2e-6);
    check_grid((gkval_grid_t){"adaptive_lambda", 1, .5}, 0, 0, 0);
    check_grid((gkval_grid_t){"uniform_affine", 1, .125}, 0, 0, 0);
    puts("PASS: solver grids and coordinate time offsets");
    return 0;
}
