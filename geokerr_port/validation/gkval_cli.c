/*
 * GEOKERR VALIDATION CLI TOOL
 * 
 * Command-line interface for the comprehensive validation framework.
 * Supports init, validate, audit, and diff operations.
 */

#include "gkval_options.h"
#include "gkval_validator.h" 
#include "gkval_adapters.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <getopt.h>
#include <time.h>

// =============================================================================
// COMMAND STRUCTURES
// =============================================================================

typedef struct {
    char run_id[64];
    char grid_type[64];
    uint64_t grid_size;
    double grid_delta;
    double atol, rtol;
    uint64_t max_ulps;
    uint8_t quant_lsb;
    enum { NUMERICAL, BITEXACT } profile;
} gkval_init_args_t;

typedef struct {
    char run_id[64];
    char geokerr_exe[512];
    char work_dir[512];
    int cuda_device;
} gkval_validate_args_t;

typedef struct {
    char run_id[64];
    bool verbose;
} gkval_audit_args_t;

typedef struct {
    char run_id[64];
    uint64_t case_id;
    char field[32];
    bool verbose;
} gkval_diff_args_t;

// =============================================================================
// COMMAND IMPLEMENTATIONS
// =============================================================================

int cmd_init(const gkval_init_args_t* args) {
    printf("GEOKERR VALIDATION INIT\n");
    printf("=====================\n");
    printf("Run ID: %s\n", args->run_id);
    printf("Grid: %s, S=%lu, delta=%.6e\n", args->grid_type, args->grid_size, args->grid_delta);
    printf("Tolerances: atol=%.2e, rtol=%.2e, max_ulps=%lu\n", 
           args->atol, args->rtol, args->max_ulps);
    printf("Quantization: quant_lsb=%u\n", args->quant_lsb);
    if (args->profile == BITEXACT) {
        printf("Profile: bitexact (overrides tolerances and quantization)\n");
    }
    
    // Create run directory
    char run_dir[1024];
    snprintf(run_dir, sizeof(run_dir), "runs/%s", args->run_id);
    
    int ret = gkval_create_run_structure(run_dir);
    if (ret != GKVAL_SUCCESS) {
        fprintf(stderr, "Error creating run directory: %s\n", gkval_strerror(ret));
        return 1;
    }
    
    // Create manifest
    gkval_manifest_t manifest;
    memset(&manifest, 0, sizeof(manifest));
    
    strcpy(manifest.run_id, args->run_id);
    strncpy(manifest.geokerr_commit, "unknown", sizeof(manifest.geokerr_commit) - 1);
    strncpy(manifest.port_commit, "unknown", sizeof(manifest.port_commit) - 1);
    
    // Grid setup
    strcpy(manifest.grid.type, args->grid_type);
    manifest.grid.S = args->grid_size;
    manifest.grid.delta = args->grid_delta;
    
    // Tolerances (apply profile overrides if requested)
    if (args->profile == BITEXACT) {
        manifest.tolerances.atol = 0.0;
        manifest.tolerances.rtol = 0.0;
        manifest.tolerances.max_ulps = 0;
        manifest.quant_lsb = 0;
    } else {
        manifest.tolerances.atol = args->atol;
        manifest.tolerances.rtol = args->rtol;
        manifest.tolerances.max_ulps = args->max_ulps;
        manifest.quant_lsb = args->quant_lsb;
    }
    
    // Default field set
    const char* default_fields[] = {"u", "mu", "t", "phi", "affine"};
    manifest.num_fields = 5;
    for (size_t i = 0; i < manifest.num_fields; i++) {
        strncpy(manifest.fields[i], default_fields[i], GKVAL_MAX_FIELD_NAME - 1);
    }
    
    // Save manifest
    ret = gkval_save_manifest(run_dir, &manifest);
    if (ret != GKVAL_SUCCESS) {
        fprintf(stderr, "Error saving manifest: %s\n", gkval_strerror(ret));
        return 1;
    }
    
    printf("\n✅ Run initialized successfully in %s\n", run_dir);
    return 0;
}

extern int geokerr_precision(void);

int cmd_validate(const gkval_validate_args_t* args) {
    printf("GEOKERR VALIDATION RUN\n");
    printf("====================\n");
    printf("Run ID: %s\n", args->run_id);
    printf("Reference: GeoKerr with %d-bit reals\n", geokerr_precision());
    printf("CUDA device: %d\n", args->cuda_device);

    char run_dir[1024];
    snprintf(run_dir, sizeof(run_dir), "runs/%s", args->run_id);
    
    // Load manifest
    gkval_manifest_t manifest;
    int ret = gkval_load_manifest(run_dir, &manifest);
    if (ret == GKVAL_SUCCESS && strcmp(manifest.run_id, args->run_id)) ret = GKVAL_ERROR_JSON;
    if (ret != GKVAL_SUCCESS) {
        fprintf(stderr, "Error loading manifest: %s\n", gkval_strerror(ret));
        return 1;
    }
    
    // Create solvers (GeoKerr reference vs CUDA port)
    gkval_solver_t* geokerr_solver = gkval_create_geokerr_solver(
        args->geokerr_exe, args->work_dir, &manifest.grid);
    if (!geokerr_solver) {
        fprintf(stderr, "Error creating GeoKerr solver (NULL)\n");
        return 1;
    }
    gkval_solver_t* cuda_solver = gkval_create_cuda_solver(
        args->cuda_device, &manifest.grid);
    if (!cuda_solver) {
        fprintf(stderr, "Error creating second solver (NULL).\n");
        geokerr_solver->cleanup(geokerr_solver);
        return 1;
    }
    
    // Validate FP environment (set round-to-nearest, disable FTZ/DAZ)
    if (gkval_validate_fp_env(true) != GKVAL_SUCCESS) {
        fprintf(stderr, "Warning: Unable to enforce FP environment (MXCSR)\n");
    }

    // Initialize validation session
    gkval_session_t session;
    ret = gkval_init_session(&session, run_dir, geokerr_solver, cuda_solver);
    if (ret != GKVAL_SUCCESS) {
        fprintf(stderr, "Error initializing session: %s\n", gkval_strerror(ret));
        geokerr_solver->cleanup(geokerr_solver);
        cuda_solver->cleanup(cuda_solver);
        return 1;
    }
    
    session.manifest = manifest;
    
    // The photon starts inward from 100 M, turns at 4.97 M and returns to 10 M.
    // Its initial polar momentum is real, q2 - mu0^2 * (lam^2 / (1 - mu0^2) - a^2) > 0.
    const gkval_inputs_t test_case = {
        .u0 = 0.01, .uf = 0.1, .mu0 = -0.8, .a = 0.5,
        .lam = 2.0, .q2 = 36.0, .t0 = 0.0
    };
    
    printf("\nValidating test case:\n");
    printf("  u0=%.3f, uf=%.3f, mu0=%.3f, a=%.3f\n", 
           test_case.u0, test_case.uf, test_case.mu0, test_case.a);
    printf("  lam=%.3f, q2=%.3f, t0=%.3f\n", 
           test_case.lam, test_case.q2, test_case.t0);
    
    // Validate single case
    gkval_case_result_t result;
    ret = gkval_validate_case(&session, 1, &test_case, &result);
    
    if (ret == GKVAL_SUCCESS) {
        printf("\n📊 Validation Results:\n");
        printf("Case ID: %lu\n", result.case_id);
        printf("Status: %s\n", result.success ? "✅ PASS" : "❌ FAIL");
        
        if (!result.success && result.failure_kind == GKVAL_SAMPLE_MISMATCH) {
            printf("First failure: field %s, index %lu\n",
                   gkval_field_to_string(result.first_fail_field),
                   result.first_fail_index);
            printf("GeoKerr %.17g, CUDA %.17g, absolute error %.3e, ULP distance %lu\n",
                   result.reference_value, result.cuda_value, fabs(result.reference_value - result.cuda_value),
                   gkval_ulp_distance(result.reference_value, result.cuda_value));
        } else if (!result.success) {
            puts("The completed path violated an invariant.");
        } else {
            printf("Field roots:\n");
            for (size_t i = 0; i < manifest.num_fields; i++) {
                char hex_str[2 * GKVAL_HASH_SIZE + 1];
                gkval_hash_to_hex(&result.field_roots[i], hex_str);
                printf("  %s: %s\n", gkval_field_to_string((gkval_field_t)i), hex_str);
            }

            char case_root_hex[2 * GKVAL_HASH_SIZE + 1];
            gkval_hash_to_hex(&result.case_root, case_root_hex);
            printf("Case root: %s\n", case_root_hex);
        }
        
        printf("Invariants:\n");
        printf("  Max lambda drift: %.2e\n", result.invariants.max_lambda_drift);
        printf("  NaN count: %lu\n", result.invariants.nan_count);
        
    } else {
        fprintf(stderr, "Validation error: %s\n", gkval_strerror(ret));
    }
    
    // Print progress
    gkval_print_progress(&session);
    
    // Cleanup
    for (size_t i = 0; i < GKVAL_MAX_FIELDS; ++i) free(result.seg_leaves[i]);
    if (gkval_cleanup_session(&session) != GKVAL_SUCCESS) ret = GKVAL_ERROR_IO;
    geokerr_solver->cleanup(geokerr_solver);
    cuda_solver->cleanup(cuda_solver);
    
    return (ret == GKVAL_SUCCESS && result.success) ? 0 : 1;
}

int cmd_audit(const gkval_audit_args_t* args) {
    fprintf(stderr, "gkval audit is not implemented: nothing in runs/%s was verified\n", args->run_id);
    return 1;
}

int cmd_diff(const gkval_diff_args_t* args) {
    fprintf(stderr, "gkval diff is not implemented: look in runs/%s/fail_windows/%lu\n", args->run_id, args->case_id);
    return 1;
}

// =============================================================================
// ARGUMENT PARSING
// =============================================================================

void print_usage(const char* program) {
    printf("Usage: %s <command> [options]\n\n", program);
    printf("Commands:\n");
    printf("  init     Initialize a new validation run\n");
    printf("  validate Run validation comparing GeoKerr vs CUDA port\n");
    printf("  audit    Verify cryptographic integrity of results (not implemented)\n");
    printf("  diff     Show differences for failed cases (not implemented)\n\n");
    printf("Use '%s <command> --help' for command-specific help\n", program);
}

void print_init_help(const char* program) {
    printf("Usage: %s init [options]\n\n", program);
    printf("Initialize a new validation run\n\n");
    printf("Options:\n");
    printf("  --run-id ID        Run identifier (required)\n");
    printf("  --grid TYPE        adaptive_lambda (default), uniform_lambda, uniform_affine\n");
    printf("  --size S           Grid size (default: 4096)\n");
    printf("  --delta DELTA      Uniform grid spacing (default: 1e-3)\n");
    printf("  --atol TOL         Absolute tolerance (default: 1e-12)\n");
    printf("  --rtol TOL         Relative tolerance (default: 1e-12)\n");
    printf("  --max-ulps N       Maximum ULP distance (default: 2)\n");
    printf("  --quant-lsb N      Quantization LSB bits (default: 8)\n");
    printf("  --profile NAME     Preset profile: bitexact | default (overrides tolerances/quant)\n");
}

// =============================================================================
// MAIN FUNCTION
// =============================================================================

int main(int argc, char* argv[]) {
    if (argc < 2) {
        print_usage(argv[0]);
        return 1;
    }
    
    const char* command = argv[1];
    
    if (!strcmp(command, "--help") || !strcmp(command, "-h")) {
        print_usage(argv[0]);
        return 0;
    }
    if (strcmp(command, "init") == 0) {
        gkval_init_args_t args = {
            .grid_type = "adaptive_lambda",
            .grid_size = 4096,
            .grid_delta = 1e-3,
            .atol = 1e-12,
            .rtol = 1e-12,
            .max_ulps = 2,
            .quant_lsb = GKVAL_DEFAULT_QUANT_LSB
        };
        
        // Parse arguments
        static struct option long_options[] = {
            {"run-id", required_argument, 0, 'r'},
            {"grid", required_argument, 0, 'g'},
            {"size", required_argument, 0, 's'},
            {"delta", required_argument, 0, 'd'},
            {"atol", required_argument, 0, 'a'},
            {"rtol", required_argument, 0, 't'},
            {"max-ulps", required_argument, 0, 'u'},
            {"quant-lsb", required_argument, 0, 'q'},
            {"profile", required_argument, 0, 'p'},
            {"help", no_argument, 0, 'h'},
            {0, 0, 0, 0}
        };
        
        int c;
        while ((c = getopt_long(argc - 1, argv + 1, "r:g:s:d:a:t:u:q:p:h", long_options, NULL)) != -1) {
            int status = GKVAL_SUCCESS;
            switch (c) {
                case 'r':
                    status = check_run_id(optarg);
                    if (status == GKVAL_SUCCESS) strcpy(args.run_id, optarg);
                    break;
                case 'g':
                    if (strlen(optarg) >= sizeof(args.grid_type)) status = GKVAL_ERROR_INVALID_ARG;
                    else strcpy(args.grid_type, optarg);
                    break;
                case 's': status = parse_count(optarg, INT_MAX, &args.grid_size); break;
                case 'd': status = parse_magnitude(optarg, &args.grid_delta); break;
                case 'a': status = parse_magnitude(optarg, &args.atol); break;
                case 't': status = parse_magnitude(optarg, &args.rtol); break;
                case 'u': status = parse_count(optarg, UINT64_MAX, &args.max_ulps); break;
                case 'q': {
                    uint64_t bits;
                    status = parse_count(optarg, 52, &bits);
                    if (status == GKVAL_SUCCESS) args.quant_lsb = (uint8_t)bits;
                    break;
                }
                case 'p':
                    if (!strcmp(optarg, "bitexact")) args.profile = BITEXACT;
                    else if (!strcmp(optarg, "default")) args.profile = NUMERICAL;
                    else status = GKVAL_ERROR_INVALID_ARG;
                    break;
                case 'h': print_init_help(argv[0]); return 0;
                default: print_init_help(argv[0]); return 1;
            }
            if (status != GKVAL_SUCCESS) {
                fprintf(stderr, "Invalid value '%s' for option -%c\n", optarg, c);
                return 1;
            }
        }
        if (optind != argc - 1 || !args.run_id[0]) {
            print_init_help(argv[0]);
            return 1;
        }
        if (check_grid_parameters(args.grid_type, args.grid_size, args.grid_delta) != GKVAL_SUCCESS) {
            fputs("Invalid grid type, size or spacing.\n", stderr);
            return 1;
        }
        return cmd_init(&args);
        
    } else if (strcmp(command, "validate") == 0) {
        gkval_validate_args_t args = {0};
        strcpy(args.work_dir, "/tmp/gkval");
        args.cuda_device = 0;
        
        if (argc == 3 && !strcmp(argv[2], "--help")) {
            printf("Usage: %s validate <run-id>\n", argv[0]);
            return 0;
        }
        if (argc < 3 || argc > 4 || check_run_id(argv[2]) != GKVAL_SUCCESS ||
            (argc == 4 && (argv[3][0] == '-' || strlen(argv[3]) >= sizeof(args.geokerr_exe)))) {
            fprintf(stderr, "Usage: %s validate <run-id> [geokerr-exe]\n", argv[0]);
            return 1;
        }
        strcpy(args.run_id, argv[2]);
        if (argc == 4) strcpy(args.geokerr_exe, argv[3]);

        return cmd_validate(&args);
        
    } else if (strcmp(command, "audit") == 0) {
        gkval_audit_args_t args = {0};
        if (argc >= 3) {
            strncpy(args.run_id, argv[2], sizeof(args.run_id) - 1);
        }
        
        if (strlen(args.run_id) == 0) {
            fprintf(stderr, "Usage: %s audit <run-id>\n", argv[0]);
            return 1;
        }
        
        return cmd_audit(&args);
        
    } else if (strcmp(command, "diff") == 0) {
        gkval_diff_args_t args = {0};
        if (argc >= 3) strncpy(args.run_id, argv[2], sizeof(args.run_id) - 1);
        if (argc >= 4) args.case_id = strtoull(argv[3], NULL, 10);
        if (argc >= 5) strncpy(args.field, argv[4], sizeof(args.field) - 1);
        
        if (strlen(args.run_id) == 0) {
            fprintf(stderr, "Usage: %s diff <run-id> <case-id> [field]\n", argv[0]);
            return 1;
        }
        
        return cmd_diff(&args);
        
    } else {
        fprintf(stderr, "Unknown command: %s\n", command);
        print_usage(argv[0]);
        return 1;
    }
}
