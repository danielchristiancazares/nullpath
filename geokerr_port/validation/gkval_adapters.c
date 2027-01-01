// Both solvers evaluate the same binary64 affine grid.
#include "hamiltonian.h"
#include "gkval_adapters.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>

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

    const double period = hamiltonian_period(inputs->u0, inputs->mu0, inputs->a, inputs->lam, inputs->q2);
    *out_dlam = K * period / (double)(S - 1);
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
// HAMILTONIAN ADAPTER
// =============================================================================

gkval_solver_t* gkval_create_reference_solver(const gkval_grid_t* grid) {
    if (!grid || grid->S == 0) return NULL;
    gkval_solver_t* solver = malloc(sizeof(gkval_solver_t));
    if (!solver) return NULL;
    
    gkval_reference_ctx_t* ctx = malloc(sizeof(gkval_reference_ctx_t));
    if (!ctx) {
        free(solver);
        return NULL;
    }
    
    memset(ctx, 0, sizeof(*ctx));
    if (create_grid(grid, &ctx->grid_points) != GKVAL_SUCCESS) {
        free(ctx);
        free(solver);
        return NULL;
    }
    ctx->grid_size = grid->S;
    strcpy(ctx->grid_type, grid->type);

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
    solver->init_case = gkval_reference_init_case;
    solver->read_field = gkval_reference_read_field;
    solver->cleanup_case = gkval_reference_cleanup_case;
    solver->cleanup = gkval_reference_cleanup;
    
    return solver;
}

int gkval_reference_init_case(gkval_solver_t* solver, const gkval_inputs_t* inputs) {
    if (!solver || !solver->ctx || !inputs) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    gkval_reference_ctx_t* ctx = (gkval_reference_ctx_t*)solver->ctx;
    
    ctx->state = GKVAL_NO_RAY;
    int status = prepare_grid(ctx->grid_type, ctx->grid_size, inputs, &ctx->grid_points);
    if (status != GKVAL_SUCCESS) return status;
    ctx->lam0 = ctx->grid_points[0];
    ctx->dlam = ctx->grid_size > 1 ? ctx->grid_points[1] - ctx->lam0 : 0.0;
    ctx->current_inputs = *inputs;
    ctx->state = GKVAL_GRID_READY;
    return GKVAL_SUCCESS;
}

int gkval_reference_read_field(gkval_solver_t* solver, gkval_field_t field,
                            uint64_t start, uint64_t n, double* output) {
    if (!solver || !solver->ctx || !output) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    gkval_reference_ctx_t* ctx = (gkval_reference_ctx_t*)solver->ctx;
    
    if (ctx->state == GKVAL_NO_RAY || (unsigned)field > GKVAL_FIELD_AFFINE) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    if (start > ctx->grid_size || n > ctx->grid_size - start) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    // Compute field data if not already done
    if (ctx->state == GKVAL_GRID_READY) {
        const gkval_inputs_t* input = &ctx->current_inputs;
        const enum trajectory_status status = hamiltonian_grid(
            input->u0, input->mu0, input->uf, input->a, input->lam, input->q2, input->t0,
            ctx->lam0, ctx->dlam, (int)ctx->grid_size,
            ctx->field_data[GKVAL_FIELD_U], ctx->field_data[GKVAL_FIELD_MU],
            ctx->field_data[GKVAL_FIELD_T], ctx->field_data[GKVAL_FIELD_PHI],
            ctx->field_data[GKVAL_FIELD_AFFINE], &ctx->tpmi, &ctx->tpri);
        if (status != TRAJECTORY_COMPLETE) return GKVAL_ERROR_IO;
        ctx->state = GKVAL_SAMPLES_READY;
    }
    
    // Copy requested segment
    memcpy(output, ctx->field_data[field] + start, n * sizeof(double));
    
    return GKVAL_SUCCESS;
}

void gkval_reference_cleanup_case(gkval_solver_t* solver) {
    if (!solver || !solver->ctx) return;
    
    gkval_reference_ctx_t* ctx = (gkval_reference_ctx_t*)solver->ctx;
    ctx->state = GKVAL_NO_RAY;
    
}

void gkval_reference_cleanup(gkval_solver_t* solver) {
    if (!solver || !solver->ctx) return;
    
    gkval_reference_ctx_t* ctx = (gkval_reference_ctx_t*)solver->ctx;
    
    // Free field data arrays
    for (int i = 0; i <= GKVAL_FIELD_AFFINE; i++) {
        free(ctx->field_data[i]);
    }
    free(ctx->grid_points);
    free(ctx);
    free(solver);
}

int gkval_reference_get_grid_info(const gkval_solver_t* solver, double* lam0, double* dlam) {
    if (!solver || !solver->ctx || !lam0 || !dlam) return GKVAL_ERROR_INVALID_ARG;
    const gkval_reference_ctx_t* ctx = (const gkval_reference_ctx_t*)solver->ctx;
    *lam0 = ctx->lam0;
    *dlam = ctx->dlam;
    return GKVAL_SUCCESS;
}

int gkval_reference_get_tp_indices(const gkval_solver_t* solver, int* tpmi, int* tpri) {
    if (!solver || !solver->ctx || !tpmi || !tpri) return GKVAL_ERROR_INVALID_ARG;
    const gkval_reference_ctx_t* ctx = (const gkval_reference_ctx_t*)solver->ctx;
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
    // CUDA returns elapsed time, whereas the CPU solver includes the initial time.
    for (uint64_t i = 0; i < grid_size; ++i) {
        ctx->h_field_data[GKVAL_FIELD_T][i] += inputs->t0;
    }
    return GKVAL_SUCCESS;
}
