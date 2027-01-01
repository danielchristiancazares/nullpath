// Stream Hamiltonian and CUDA trajectories on an identical grid.
#ifndef GKVAL_ADAPTERS_H
#define GKVAL_ADAPTERS_H

#include "gkval_validator.h"

#ifdef __cplusplus
extern "C" {
#endif

// =============================================================================
// HAMILTONIAN ADAPTER
// =============================================================================

// Each solver computes all fields in one call for the current ray.
typedef enum { GKVAL_NO_RAY, GKVAL_GRID_READY, GKVAL_SAMPLES_READY } gkval_ray_state_t;

typedef struct {
    // Current case state
    gkval_inputs_t current_inputs;
    gkval_ray_state_t state;
    
    // Grid parameters
    uint64_t grid_size;
    double* grid_points;
    char grid_type[64];
    // Per-case grid info
    double lam0;
    double dlam;
    int tpmi;
    int tpri;
    
    // Cached field data
    double* field_data[GKVAL_MAX_FIELDS];
    
} gkval_reference_ctx_t;

gkval_solver_t* gkval_create_reference_solver(const gkval_grid_t* grid);

// =============================================================================
// CUDA PORT ADAPTER  
// =============================================================================

typedef struct {
    // CUDA context and stream
    void* cuda_context;
    void* cuda_stream;
    
    // Current case state
    gkval_inputs_t current_inputs;
    gkval_ray_state_t state;
    
    // Grid parameters
    uint64_t grid_size;
    double* grid_points;
    char grid_type[64];
    
    // Device memory buffers
    double* d_field_data[GKVAL_MAX_FIELDS];
    double* h_field_data[GKVAL_MAX_FIELDS];
    
    // CUDA solver configuration
    int device_id;
    size_t max_segments_per_kernel;
    
} gkval_cuda_ctx_t;

// Create CUDA port solver
gkval_solver_t* gkval_create_cuda_solver(int device_id,
                                        const gkval_grid_t* grid);

// =============================================================================
// GRID MANAGEMENT
// =============================================================================

// Generate uniform grid in lambda (affine parameter)
int gkval_generate_uniform_lambda_grid(const gkval_inputs_t* inputs,
                                      uint64_t S, double delta,
                                      double** grid_points);

// Generate uniform grid in affine parameter
int gkval_generate_uniform_affine_grid(const gkval_inputs_t* inputs,
                                      uint64_t S, double delta,
                                      double** grid_points);

// Generate adaptive grid in lambda over K estimated polar periods
int gkval_generate_adaptive_lambda_grid(const gkval_inputs_t* inputs,
                                       uint64_t S, double K,
                                       double** grid_points,
                                       double* out_dlam);

// =============================================================================
// SOLVER INTERFACE IMPLEMENTATIONS
// =============================================================================

// Hamiltonian solver functions
int gkval_reference_init_case(gkval_solver_t* solver, const gkval_inputs_t* inputs);
int gkval_reference_read_field(gkval_solver_t* solver, gkval_field_t field,
                            uint64_t start, uint64_t n, double* output);
void gkval_reference_cleanup_case(gkval_solver_t* solver);
void gkval_reference_cleanup(gkval_solver_t* solver);

// Accessors for grid and turning points (reference solver)
int gkval_reference_get_grid_info(const gkval_solver_t* solver, double* lam0, double* dlam);
int gkval_reference_get_tp_indices(const gkval_solver_t* solver, int* tpmi, int* tpri);

// CUDA port solver functions  
int gkval_cuda_init_case(gkval_solver_t* solver, const gkval_inputs_t* inputs);
int gkval_cuda_read_field(gkval_solver_t* solver, gkval_field_t field,
                         uint64_t start, uint64_t n, double* output);
void gkval_cuda_cleanup_case(gkval_solver_t* solver);
void gkval_cuda_cleanup(gkval_solver_t* solver);

// =============================================================================
// UTILITIES
// =============================================================================

// Launch CUDA kernel for geodesic integration
int gkval_launch_cuda_integration(gkval_cuda_ctx_t* ctx, const gkval_inputs_t* inputs,
                                 const double* grid, uint64_t grid_size);

#ifdef __cplusplus
}
#endif

#endif // GKVAL_ADAPTERS_H