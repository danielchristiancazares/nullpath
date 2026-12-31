// Exercise both adapters without a GPU or the Fortran library.
#include "gkval_adapters.h"
#include <stdio.h>
#include <stdlib.h>

// Two different periods let us check that a new case recomputes adaptive
// spacing without changing the spacing of either uniform grid.
void geokerr_estimate_periods(double u0, double mu0, double a, double L, double Q,
                              double* radial, double* polar, int* info) {
    (void)u0; (void)mu0; (void)a; (void)Q;
    *radial = L;
    *polar = 1.0;
    *info = 0;
}

double geokerr_phi_omega(double u0, double mu0, double a, double L, double Q) {
    (void)u0; (void)mu0; (void)a; (void)L; (void)Q;
    abort();  // No circular orbits here.
}

// Only the reference grid accessor is needed, so no samples are cached.
void geokerr_eval_lambda(double u0, double mu0, double uf, double a, double L,
                         double Q, double t0, double start, double step, int n,
                         double* u, double* mu, double* t, double* phi, double* affine,
                         int* tpmi, int* tpri, int* info) {
    (void)u0; (void)mu0; (void)uf; (void)a; (void)L; (void)Q; (void)t0;
    (void)start; (void)step; (void)n; (void)u; (void)mu; (void)t; (void)phi;
    (void)affine; (void)tpmi; (void)tpri; (void)info;
    abort();
}

// Echo the sample coordinates, with elapsed coordinate time twice the
// affine parameter. The adapter supplies the initial coordinate time.
int geokerr_complete_stream_cuda(double u0, double uf, double mu0, double a,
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

static void check_grid(gkval_grid_t grid, double first_step, double second_step) {
    gkval_solver_t* ref = gkval_create_geokerr_solver("", "", &grid);
    gkval_solver_t* gpu = gkval_create_cuda_solver(0, &grid);
    if (!ref || !gpu) exit(1);
    for (int k = 0; k < 2; ++k) {
        const gkval_inputs_t ray = {
            .u0 = .01, .uf = .1, .mu0 = -.8, .a = .5, .lam = 2 + k, .q2 = 36, .t0 = 7 - 12*k
        };
        const double expected = k == 0 ? first_step : second_step;
        double start, step, time[5], affine[5];
        if (ref->init_case(ref, &ray) != GKVAL_SUCCESS ||
            gpu->init_case(gpu, &ray) != GKVAL_SUCCESS ||
            gkval_geokerr_get_grid_info(ref, &start, &step) != GKVAL_SUCCESS ||
            gpu->read_field(gpu, GKVAL_FIELD_T, 0, grid.S, time) != GKVAL_SUCCESS ||
            gpu->read_field(gpu, GKVAL_FIELD_AFFINE, 0, grid.S, affine) != GKVAL_SUCCESS) {
            fprintf(stderr, "Could not sample %s\n", grid.type);
            exit(1);
        }
        for (uint64_t i = 0; i < grid.S; ++i) {
            if (start != 0.0 || step != expected || affine[i] != i * expected ||
                time[i] != ray.t0 + 2.0 * i * expected) {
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
    check_grid((gkval_grid_t){"uniform_lambda", 5, .25}, .25, .25);
    check_grid((gkval_grid_t){"uniform_affine", 5, .125}, .125, .125);
    check_grid((gkval_grid_t){"adaptive_lambda", 5, .5}, 3, 4.5);
    check_grid((gkval_grid_t){"adaptive_lambda", 1, .5}, 0, 0);
    check_grid((gkval_grid_t){"uniform_affine", 1, .125}, 0, 0);
    puts("PASS: solver grids and coordinate time offsets");
    return 0;
}
