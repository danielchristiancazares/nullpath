/*
 * GEOKERR AND CUDA PORT SOLVER ADAPTERS IMPLEMENTATION
 * 
 * Provides streaming interfaces to both the FORTRAN reference
 * and CUDA port implementations.
 */

#include "gkval_adapters.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
// Define M_PI if not provided by math.h
#ifndef M_PI
#define M_PI 3.141592653589793238462643383279502884
#endif
#include <limits.h>

// ISO_C_BINDING FORTRAN shared-lib entry points
extern void geokerr_eval_lambda(
    double u0, double mu0, double uf, double a, double Lz, double Q2, double t0,
    double lam0, double dlam, int S,
    double* u, double* mu, double* t, double* phi, double* affine,
    int* tpmi, int* tpri, int* info);

extern void geokerr_estimate_periods(
    double u0, double mu0, double a, double Lz, double Q2,
    double* Tr, double* Ttheta, int* info);

extern double geokerr_phi_omega(
    double u0, double mu0, double a, double Lz, double Q2);

// =============================================================================
// GRID GENERATION
// =============================================================================

int gkval_generate_uniform_lambda_grid(const gkval_inputs_t* inputs,
                                      uint64_t S, double delta,
                                      double** grid_points) {
    (void)inputs;
    if (!grid_points || S == 0 || S > INT_MAX || S > SIZE_MAX/sizeof(double) ||
        !isfinite(delta) || (S > 1 && (delta <= 0 || !isfinite((S-1)*delta)))) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    *grid_points = malloc(S * sizeof(double));
    if (!*grid_points) return GKVAL_ERROR_MEMORY;
    for (uint64_t i = 0; i < S; i++) {
        (*grid_points)[i] = i * delta;
    }
    return GKVAL_SUCCESS;
}

int gkval_generate_uniform_affine_grid(const gkval_inputs_t* inputs,
                                      uint64_t S, double delta,
                                      double** grid_points) {
    return gkval_generate_uniform_lambda_grid(inputs, S, delta, grid_points);
}

int gkval_generate_adaptive_lambda_grid(const gkval_inputs_t* inputs,
                                       uint64_t S, double K,
                                       double** grid_points,
                                       double* out_dlam) {
    if (!inputs || !grid_points || S == 0 || S > INT_MAX || !isfinite(K) || K <= 0 || !out_dlam) return GKVAL_ERROR_INVALID_ARG;

    if (S == 1) {
        *out_dlam = 0.0;
        return gkval_generate_uniform_lambda_grid(inputs, S, 0.0, grid_points);
    }

    double Tr = -1.0, Tth = -1.0;
    int info = 0;
    geokerr_estimate_periods(inputs->u0, inputs->mu0, inputs->a, inputs->lam, inputs->q2,
                             &Tr, &Tth, &info);
    if (info != 0) {
        // Fallback: simple default
        Tr = 1.0; Tth = 1.0;
    }

    // Degeneracy rules
    const double eps = 1e-14;
    double Tchar;
    if (fabs(inputs->q2) < eps && Tr > 0) {
        Tchar = Tr; // equatorial
    } else if (fabs(inputs->uf - inputs->u0) < eps && Tth > 0) {
        Tchar = Tth; // circular-ish
    } else if ((fabs(inputs->q2) < eps) && (fabs(inputs->uf - inputs->u0) < eps)) {
        // Circular equatorial: use K*(2π/Ωφ)
        double omega = geokerr_phi_omega(inputs->u0, inputs->mu0, inputs->a, inputs->lam, inputs->q2);
        if (fabs(omega) < eps) omega = 1.0; // guard
        Tchar = (2.0 * M_PI) / fabs(omega);
    } else {
        Tchar = fmax(Tr, Tth);
    }
    if (Tchar <= 0.0) Tchar = 1.0;

    *out_dlam = K * Tchar / (double)(S - 1);
    return gkval_generate_uniform_lambda_grid(inputs, S, *out_dlam, grid_points);
}

// Uniform grids are independent of the photon. Both solvers can reuse
// them across cases, while adaptive grids need the current photon's periods.
static int create_grid(const gkval_grid_t* grid, double** points) {
    if (grid->S == 0 || grid->S > INT_MAX || grid->S > SIZE_MAX/sizeof(double))
        return GKVAL_ERROR_INVALID_ARG;
    if (strcmp(grid->type, "uniform_lambda") == 0)
        return gkval_generate_uniform_lambda_grid(NULL, grid->S, grid->delta, points);
    if (strcmp(grid->type, "uniform_affine") == 0)
        return gkval_generate_uniform_affine_grid(NULL, grid->S, grid->delta, points);
    if (strcmp(grid->type, "adaptive_lambda") == 0) return GKVAL_SUCCESS;
    return GKVAL_ERROR_INVALID_ARG;
}

static int prepare_grid(const char* type, uint64_t size, const gkval_inputs_t* inputs, double** points) {
    if (strcmp(type, "adaptive_lambda") != 0) return GKVAL_SUCCESS;
    double* samples;
    double spacing;
    int status = gkval_generate_adaptive_lambda_grid(inputs, size, 6.0, &samples, &spacing);
    if (status != GKVAL_SUCCESS) return status;
    free(*points);
    *points = samples;
    return GKVAL_SUCCESS;
}

// =============================================================================
// GEOKERR FORTRAN ADAPTER
// =============================================================================

gkval_solver_t* gkval_create_geokerr_solver(const char* executable_path,
                                           const char* work_dir,
                                           const gkval_grid_t* grid) {
    if (!executable_path || !work_dir || !grid || grid->S == 0) {
        return NULL;
    }
    
    gkval_solver_t* solver = malloc(sizeof(gkval_solver_t));
    if (!solver) return NULL;
    
    gkval_geokerr_ctx_t* ctx = malloc(sizeof(gkval_geokerr_ctx_t));
    if (!ctx) {
        free(solver);
        return NULL;
    }
    
    memset(ctx, 0, sizeof(*ctx));
    strncpy(ctx->executable_path, executable_path, sizeof(ctx->executable_path) - 1);
    strncpy(ctx->work_dir, work_dir, sizeof(ctx->work_dir) - 1);
    if (create_grid(grid, &ctx->grid_points) != GKVAL_SUCCESS) {
        free(ctx);
        free(solver);
        return NULL;
    }
    ctx->grid_size = grid->S;
    strcpy(ctx->grid_type, grid->type);
    ctx->grid_delta = grid->delta;

    // Allocate field data arrays
    for (int i = 0; i <= GKVAL_FIELD_AFFINE; i++) {
        ctx->field_data[i] = malloc(grid->S * sizeof(double));
        if (!ctx->field_data[i]) {
            // Cleanup on failure
            for (int j = 0; j < i; j++) {
                free(ctx->field_data[j]);
            }
            free(ctx->grid_points);
            free(ctx);
            free(solver);
            return NULL;
        }
    }
    
    // Set up solver interface
    solver->ctx = ctx;
    solver->init_case = gkval_geokerr_init_case;
    solver->read_field = gkval_geokerr_read_field;
    solver->cleanup_case = gkval_geokerr_cleanup_case;
    solver->cleanup = gkval_geokerr_cleanup;
    
    return solver;
}

int gkval_geokerr_init_case(gkval_solver_t* solver, const gkval_inputs_t* inputs) {
    if (!solver || !solver->ctx || !inputs) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    gkval_geokerr_ctx_t* ctx = (gkval_geokerr_ctx_t*)solver->ctx;
    
    ctx->state = GKVAL_NO_RAY;
    int status = prepare_grid(ctx->grid_type, ctx->grid_size, inputs, &ctx->grid_points);
    if (status != GKVAL_SUCCESS) return status;
    ctx->lam0 = ctx->grid_points[0];
    ctx->dlam = ctx->grid_size > 1 ? ctx->grid_points[1] - ctx->lam0 : 0.0;
    ctx->current_inputs = *inputs;
    ctx->state = GKVAL_GRID_READY;
    return GKVAL_SUCCESS;
}

int gkval_geokerr_read_field(gkval_solver_t* solver, gkval_field_t field,
                            uint64_t start, uint64_t n, double* output) {
    if (!solver || !solver->ctx || !output) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    gkval_geokerr_ctx_t* ctx = (gkval_geokerr_ctx_t*)solver->ctx;
    
    if (ctx->state == GKVAL_NO_RAY || (unsigned)field > GKVAL_FIELD_AFFINE) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    if (start > ctx->grid_size || n > ctx->grid_size - start) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    // Compute field data if not already done
    if (ctx->state == GKVAL_GRID_READY) {
        int tpmi = -1, tpri = -1;
        int ret = gkval_execute_geokerr_fortran(ctx->executable_path, ctx->work_dir,
                                               &ctx->current_inputs, ctx->grid_points,
                                               ctx->grid_size, ctx->lam0, ctx->dlam,
                                               &tpmi, &tpri,
                                               ctx->field_data);
        if (ret != GKVAL_SUCCESS) {
            return ret;
        }
        ctx->tpmi = tpmi;
        ctx->tpri = tpri;
        
        ctx->state = GKVAL_SAMPLES_READY;
    }
    
    // Copy requested segment
    memcpy(output, ctx->field_data[field] + start, n * sizeof(double));
    
    return GKVAL_SUCCESS;
}

void gkval_geokerr_cleanup_case(gkval_solver_t* solver) {
    if (!solver || !solver->ctx) return;
    
    gkval_geokerr_ctx_t* ctx = (gkval_geokerr_ctx_t*)solver->ctx;
    ctx->state = GKVAL_NO_RAY;
    
}

void gkval_geokerr_cleanup(gkval_solver_t* solver) {
    if (!solver || !solver->ctx) return;
    
    gkval_geokerr_ctx_t* ctx = (gkval_geokerr_ctx_t*)solver->ctx;
    
    // Free field data arrays
    for (int i = 0; i <= GKVAL_FIELD_AFFINE; i++) {
        free(ctx->field_data[i]);
    }
    free(ctx->grid_points);
    free(ctx);
    free(solver);
}

int gkval_geokerr_get_grid_info(const gkval_solver_t* solver, double* lam0, double* dlam) {
    if (!solver || !solver->ctx || !lam0 || !dlam) return GKVAL_ERROR_INVALID_ARG;
    const gkval_geokerr_ctx_t* ctx = (const gkval_geokerr_ctx_t*)solver->ctx;
    *lam0 = ctx->lam0;
    *dlam = ctx->dlam;
    return GKVAL_SUCCESS;
}

int gkval_geokerr_get_tp_indices(const gkval_solver_t* solver, int* tpmi, int* tpri) {
    if (!solver || !solver->ctx || !tpmi || !tpri) return GKVAL_ERROR_INVALID_ARG;
    const gkval_geokerr_ctx_t* ctx = (const gkval_geokerr_ctx_t*)solver->ctx;
    *tpmi = ctx->tpmi;
    *tpri = ctx->tpri;
    return GKVAL_SUCCESS;
}

// =============================================================================
// CUDA PORT ADAPTER
// =============================================================================

gkval_solver_t* gkval_create_cuda_solver(int device_id, const gkval_grid_t* grid) {
    if (!grid || grid->S == 0) return NULL;
    
    gkval_solver_t* solver = malloc(sizeof(gkval_solver_t));
    if (!solver) return NULL;
    
    gkval_cuda_ctx_t* ctx = malloc(sizeof(gkval_cuda_ctx_t));
    if (!ctx) {
        free(solver);
        return NULL;
    }
    
    memset(ctx, 0, sizeof(*ctx));
    ctx->device_id = device_id;
    if (create_grid(grid, &ctx->grid_points) != GKVAL_SUCCESS) {
        free(ctx);
        free(solver);
        return NULL;
    }
    ctx->grid_size = grid->S;
    strcpy(ctx->grid_type, grid->type);
    ctx->max_segments_per_kernel = 1024;

    // Allocate host field data arrays
    for (int i = 0; i <= GKVAL_FIELD_AFFINE; i++) {
        ctx->h_field_data[i] = malloc(grid->S * sizeof(double));
        if (!ctx->h_field_data[i]) {
            // Cleanup on failure
            for (int j = 0; j < i; j++) {
                free(ctx->h_field_data[j]);
            }
            free(ctx->grid_points);
            free(ctx);
            free(solver);
            return NULL;
        }
    }
    
    // Set up solver interface
    solver->ctx = ctx;
    solver->init_case = gkval_cuda_init_case;
    solver->read_field = gkval_cuda_read_field;
    solver->cleanup_case = gkval_cuda_cleanup_case;
    solver->cleanup = gkval_cuda_cleanup;
    
    return solver;
}

int gkval_cuda_init_case(gkval_solver_t* solver, const gkval_inputs_t* inputs) {
    if (!solver || !solver->ctx || !inputs) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    gkval_cuda_ctx_t* ctx = (gkval_cuda_ctx_t*)solver->ctx;
    
    ctx->state = GKVAL_NO_RAY;
    int status = prepare_grid(ctx->grid_type, ctx->grid_size, inputs, &ctx->grid_points);
    if (status != GKVAL_SUCCESS) return status;
    ctx->current_inputs = *inputs;
    ctx->state = GKVAL_GRID_READY;
    return GKVAL_SUCCESS;
}

int gkval_cuda_read_field(gkval_solver_t* solver, gkval_field_t field,
                         uint64_t start, uint64_t n, double* output) {
    if (!solver || !solver->ctx || !output) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    gkval_cuda_ctx_t* ctx = (gkval_cuda_ctx_t*)solver->ctx;
    
    if (ctx->state == GKVAL_NO_RAY || (unsigned)field > GKVAL_FIELD_AFFINE) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    if (start > ctx->grid_size || n > ctx->grid_size - start) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    // Compute field data if not already done
    if (ctx->state == GKVAL_GRID_READY) {
        int ret = gkval_launch_cuda_integration(ctx, &ctx->current_inputs,
                                               ctx->grid_points, ctx->grid_size);
        if (ret != GKVAL_SUCCESS) {
            return ret;
        }
        
        ctx->state = GKVAL_SAMPLES_READY;
    }
    
    // Copy requested segment
    memcpy(output, ctx->h_field_data[field] + start, n * sizeof(double));
    
    return GKVAL_SUCCESS;
}

void gkval_cuda_cleanup_case(gkval_solver_t* solver) {
    if (!solver || !solver->ctx) return;
    
    gkval_cuda_ctx_t* ctx = (gkval_cuda_ctx_t*)solver->ctx;
    ctx->state = GKVAL_NO_RAY;
    
}

void gkval_cuda_cleanup(gkval_solver_t* solver) {
    if (!solver || !solver->ctx) return;
    
    gkval_cuda_ctx_t* ctx = (gkval_cuda_ctx_t*)solver->ctx;
    
    // Free host field data arrays
    for (int i = 0; i <= GKVAL_FIELD_AFFINE; i++) {
        free(ctx->h_field_data[i]);
    }
    
    free(ctx->grid_points);
    free(ctx);
    free(solver);
}

// =============================================================================
// REFERENCE AND CUDA SAMPLING
// =============================================================================

int gkval_execute_geokerr_fortran(const char* executable, const char* work_dir,
                                 const gkval_inputs_t* inputs, const double* grid,
                                 uint64_t grid_size, double lam0, double dlam,
                                 int* out_tpmi, int* out_tpri,
                                 double* field_data[GKVAL_MAX_FIELDS]) {
    (void)executable;
    (void)work_dir;
    if (!inputs || !grid || !field_data || grid_size == 0 || grid_size > INT_MAX)
        return GKVAL_ERROR_INVALID_ARG;
    for (int f = 0; f <= GKVAL_FIELD_AFFINE; ++f) {
        if (!field_data[f]) return GKVAL_ERROR_INVALID_ARG;
    }

    // Recompute the reference for each new case. An earlier run on disk
    // may have used a different precision or interpolation method.
    int tpmi, tpri, info;
    geokerr_eval_lambda(
        inputs->u0, inputs->mu0, inputs->uf, inputs->a, inputs->lam, inputs->q2, inputs->t0,
        lam0, dlam, (int)grid_size, field_data[GKVAL_FIELD_U], field_data[GKVAL_FIELD_MU],
        field_data[GKVAL_FIELD_T], field_data[GKVAL_FIELD_PHI], field_data[GKVAL_FIELD_AFFINE],
        &tpmi, &tpri, &info);
    if (info != 0) return GKVAL_ERROR_IO;
    if (out_tpmi) *out_tpmi = tpmi;
    if (out_tpri) *out_tpri = tpri;
    return GKVAL_SUCCESS;
}

// External CUDA functions
extern int geokerr_complete_stream_cuda(
    double u0, double uf, double mu0, double a, double L, double Q2,
    double lam0, double dlam, int S,
    double* h_u, double* h_mu, double* h_t, double* h_phi, double* h_affine);

int gkval_launch_cuda_integration(gkval_cuda_ctx_t* ctx, const gkval_inputs_t* inputs,
                                 const double* grid, uint64_t grid_size) {
    if (!ctx || !inputs || !grid || !grid_size || grid_size > INT_MAX || grid_size > ctx->grid_size) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    const double lam0 = grid[0];
    const double dlam = (grid_size > 1) ? (grid[1] - grid[0]) : 0.0;

    int rc = geokerr_complete_stream_cuda(
        inputs->u0, inputs->uf, inputs->mu0, inputs->a, inputs->lam, inputs->q2,
        lam0, dlam, (int)grid_size,
        ctx->h_field_data[GKVAL_FIELD_U],
        ctx->h_field_data[GKVAL_FIELD_MU],
        ctx->h_field_data[GKVAL_FIELD_T],
        ctx->h_field_data[GKVAL_FIELD_PHI],
        ctx->h_field_data[GKVAL_FIELD_AFFINE]);
    if (rc != 0) {
        // Fill with NaN on failure
        for (uint64_t i = 0; i < grid_size; i++) {
            ctx->h_field_data[GKVAL_FIELD_U][i] = NAN;
            ctx->h_field_data[GKVAL_FIELD_MU][i] = NAN;
            ctx->h_field_data[GKVAL_FIELD_T][i] = NAN;
            ctx->h_field_data[GKVAL_FIELD_PHI][i] = NAN;
            ctx->h_field_data[GKVAL_FIELD_AFFINE][i] = NAN;
        }
        return GKVAL_ERROR_IO;
    }
    // CUDA returns elapsed time, whereas GeoKerr includes the initial time.
    for (uint64_t i = 0; i < grid_size; ++i) {
        ctx->h_field_data[GKVAL_FIELD_T][i] += inputs->t0;
    }
    return GKVAL_SUCCESS;
}

// =============================================================================
// UTILITY FUNCTIONS (PLACEHOLDERS)
// =============================================================================

int gkval_resample_field_data(const double* src_grid, const double* src_data, size_t src_n,
                             const double* dst_grid, double* dst_data, size_t dst_n) {
    // TODO: Implement monotone cubic Hermite interpolation
    return GKVAL_ERROR_INVALID_ARG;
}

int gkval_transform_coordinates(gkval_field_t from_system, gkval_field_t to_system,
                               const double* input, double* output, size_t n,
                               const gkval_inputs_t* params) {
    // TODO: Implement coordinate transformations
    return GKVAL_ERROR_INVALID_ARG;
}