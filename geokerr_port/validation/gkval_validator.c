/*
 * GEOKERR STREAMING VALIDATOR IMPLEMENTATION
 * 
 * Compare complete trajectories and record progress and mismatches.
 */

#define _GNU_SOURCE
#include "gkval_validator.h"
#include "gkval_options.h"
#include "gkval_adapters.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <sys/time.h>
#include <sys/stat.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>

// =============================================================================
// UTILITY FUNCTIONS
// =============================================================================

double gkval_get_timestamp(void) {
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return tv.tv_sec + tv.tv_usec * 1e-6;
}

int gkval_create_run_structure(const char* run_dir) {
    if (gkval_create_run_dir(run_dir) != GKVAL_SUCCESS) {
        return GKVAL_ERROR_IO;
    }
    
    if (gkval_create_fail_window_dir(run_dir) != GKVAL_SUCCESS) {
        return GKVAL_ERROR_IO;
    }
    
    return GKVAL_SUCCESS;
}

int gkval_write_file_atomic(const char* filepath, const char* content) {
    if (!filepath || !content) return GKVAL_ERROR_INVALID_ARG;
    char temp_path[1100];
    int length = snprintf(temp_path, sizeof(temp_path), "%s.XXXXXX", filepath);
    if (length < 0 || (size_t)length >= sizeof(temp_path)) return GKVAL_ERROR_IO;
    int fd = mkstemp(temp_path);
    if (fd < 0) return GKVAL_ERROR_IO;
    FILE* f = fdopen(fd, "w");
    if (!f) {
        close(fd);
        unlink(temp_path);
        return GKVAL_ERROR_IO;
    }
    
    if (fputs(content, f) == EOF) {
        fclose(f);
        unlink(temp_path);
        return GKVAL_ERROR_IO;
    }
    
    if (fflush(f) != 0 || fsync(fileno(f)) != 0) {
        fclose(f);
        unlink(temp_path);
        return GKVAL_ERROR_IO;
    }
    
    if (fclose(f) != 0 || rename(temp_path, filepath) != 0) {
        unlink(temp_path);
        return GKVAL_ERROR_IO;
    }
    
    return GKVAL_SUCCESS;
}

// =============================================================================
// SESSION MANAGEMENT
// =============================================================================

int gkval_init_session(gkval_session_t* session, const char* run_dir,
                      gkval_solver_t* reference_solver, gkval_solver_t* port_solver) {
    if (!session || !run_dir || !reference_solver || !port_solver) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    memset(session, 0, sizeof(*session));
    strncpy(session->run_dir, run_dir, sizeof(session->run_dir) - 1);
    
    session->reference_solver = reference_solver;
    session->port_solver = port_solver;
    session->start_time = gkval_get_timestamp();
    session->last_checkpoint_time = session->start_time;
    
    // Create run directory structure
    int ret = gkval_create_run_structure(run_dir);
    if (ret != GKVAL_SUCCESS) {
        return ret;
    }
    
    // Open ledger file for append
    char ledger_path[1024];
    snprintf(ledger_path, sizeof(ledger_path), "%s/ledger.ndjson", run_dir);
    session->ledger_file = fopen(ledger_path, "a");
    if (!session->ledger_file) {
        return GKVAL_ERROR_IO;
    }
    
    // Initialize cursor
    session->cursor.case_id = 0;
    session->cursor.field = GKVAL_FIELD_U;
    session->cursor.start = 0;
    
    return GKVAL_SUCCESS;
}

int gkval_load_session(gkval_session_t* session, const char* run_dir,
                      gkval_solver_t* reference_solver, gkval_solver_t* port_solver) {
    int ret = gkval_init_session(session, run_dir, reference_solver, port_solver);
    if (ret != GKVAL_SUCCESS) {
        return ret;
    }
    
    // Try to load existing cursor
    gkval_cursor_t cursor;
    if (gkval_load_cursor(run_dir, &cursor) == GKVAL_SUCCESS) {
        session->cursor = cursor;
    }
    
    ret = gkval_load_manifest(run_dir, &session->manifest);
    if (ret != GKVAL_SUCCESS) {
        fclose(session->ledger_file);
        session->ledger_file = NULL;
    }
    return ret;
}

int gkval_cleanup_session(gkval_session_t* session) {
    if (!session) return GKVAL_ERROR_INVALID_ARG;
    
    int status = gkval_save_cursor(session->run_dir, &session->cursor);
    
    // Close files
    if (session->ledger_file) {
        if (fflush(session->ledger_file) || fsync(fileno(session->ledger_file))) status = GKVAL_ERROR_IO;
        if (fclose(session->ledger_file)) status = GKVAL_ERROR_IO;
        session->ledger_file = NULL;
    }
    
    if (session->progress_file) {
        fclose(session->progress_file);
        session->progress_file = NULL;
    }
    return status;
}

// =============================================================================
// INVARIANTS TRACKING
// =============================================================================

void gkval_init_invariants(gkval_invariants_t* inv) {
    if (!inv) return;
    
    memset(inv, 0, sizeof(*inv));
    inv->max_lambda_drift = 0.0;
    inv->max_q2_drift = 0.0;
}

int gkval_update_invariants(gkval_invariants_t* inv, gkval_field_t field,
                           const double* geokerr_data, const double* port_data,
                           uint64_t n) {
    if (!inv || !geokerr_data || !port_data) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    // Check for NaN/Inf
    for (uint64_t i = 0; i < n; i++) {
        if (isnan(geokerr_data[i]) || isinf(geokerr_data[i]) ||
            isnan(port_data[i]) || isinf(port_data[i])) {
            inv->nan_count++;
        }
    }
    
    // Field-specific invariant checking
    switch (field) {
        case GKVAL_FIELD_AFFINE:
            // Check lambda drift (if this is the affine parameter)
            for (uint64_t i = 0; i < n; i++) {
                double drift = fabs(geokerr_data[i] - port_data[i]);
                if (drift > inv->max_lambda_drift) {
                    inv->max_lambda_drift = drift;
                }
            }
            break;
            
        case GKVAL_FIELD_U:
        case GKVAL_FIELD_MU:
            // Could check coordinate bounds, etc.
            break;
            
        default:
            break;
    }
    
    return GKVAL_SUCCESS;
}

bool gkval_check_invariants(const gkval_invariants_t* inv,
                           const gkval_tolerances_t* tol) {
    if (!inv || !tol) return false;
    
    // Fail if any NaN/Inf detected
    if (inv->nan_count > 0) return false;
    
    // Check lambda drift within tolerance
    if (inv->max_lambda_drift > tol->atol + tol->rtol) {
        return false;
    }
    
    return true;
}

// =============================================================================
// VALIDATION CORE FUNCTIONS
// =============================================================================

static int compare_fields(gkval_session_t* session, gkval_case_result_t* result) {
    uint64_t case_id = result->case_id;
    uint64_t S = session->manifest.grid.S;
    uint64_t seg_size = GKVAL_DEFAULT_SEG_SIZE;
    if (!S || S > INT_MAX || !session->manifest.num_fields ||
        session->manifest.num_fields > GKVAL_FIELD_AFFINE + 1)
        return GKVAL_ERROR_INVALID_ARG;
    
    // Process each field
    for (size_t field_idx = 0; field_idx < session->manifest.num_fields; field_idx++) {
        gkval_field_t field = (gkval_field_t)field_idx;
        
        size_t num_segments = 0;
        gkval_segment_leaf_t* segments = malloc((S / seg_size + 1) * sizeof(gkval_segment_leaf_t));
        if (!segments) {
            result->success = false;
            return GKVAL_ERROR_MEMORY;
        }
        
        // Process segments for this field
        for (uint64_t start = 0; start < S; start += seg_size) {
            uint64_t n = (start + seg_size <= S) ? seg_size : (S - start);
            
            // Allocate segment data
            double* geokerr_data = malloc(n * sizeof(double));
            double* port_data = malloc(n * sizeof(double));
            
            if (!geokerr_data || !port_data) {
                free(geokerr_data);
                free(port_data);
                free(segments);
                result->success = false;
                return GKVAL_ERROR_MEMORY;
            }
            
            // Read data from both solvers
            if (session->reference_solver->read_field(session->reference_solver, field, start, n, geokerr_data) != 0 ||
                session->port_solver->read_field(session->port_solver, field, start, n, port_data) != 0) {
                free(geokerr_data);
                free(port_data);
                free(segments);
                result->success = false;
                return GKVAL_ERROR_IO;
            }
            
            // Both solvers supply unwrapped phi. Wrapping within each
            // segment would conceal a missed revolution on a coarse grid.
            size_t first_fail;
            if (gkval_accept_block(geokerr_data, port_data, n, &session->manifest.tolerances, &first_fail) != GKVAL_SUCCESS) {
                // Count the samples actually compared. Keep the cursor at the
                // start of this segment so it cannot skip the mismatch.
                gkval_update_invariants(&result->invariants, field, geokerr_data, port_data, first_fail + 1);
                session->processed_segments++;
                session->processed_samples += first_fail + 1;
                session->cursor = (gkval_cursor_t){case_id, field, start};

                // Create fail window (segment-local buffers; convert to absolute indices in helper).
                int status = gkval_create_fail_window(session, case_id, field, start, first_fail,
                                                      geokerr_data, port_data, n);
                
                result->success = false;
                result->failure_kind = GKVAL_SAMPLE_MISMATCH;
                result->first_fail_field = field;
                result->first_fail_index = start + first_fail;
                result->reference_value = geokerr_data[first_fail];
                result->cuda_value = port_data[first_fail];
                
                free(geokerr_data);
                free(port_data);
                free(segments);
                return status;
            }
            gkval_update_invariants(&result->invariants, field, geokerr_data, port_data, n);
            
            // Quantize and hash the Hamiltonian reference
            size_t quantized_len = n * sizeof(uint64_t);
            uint8_t* quantized = malloc(quantized_len);
            if (!quantized) {
                free(geokerr_data);
                free(port_data);
                free(segments);
                result->success = false;
                return GKVAL_ERROR_MEMORY;
            }
            
            if (gkval_quantize_block(geokerr_data, n, session->manifest.quant_lsb,
                                    quantized, &quantized_len) != GKVAL_SUCCESS) {
                free(geokerr_data);
                free(port_data);
                free(quantized);
                free(segments);
                result->success = false;
                return GKVAL_ERROR_QUANTIZE;
            }
            
            // Create segment leaf hash
            gkval_hash_t leaf_hash = gkval_hash_leaf(session->manifest.run_id, case_id,
                                                    field, start, start + n,
                                                    quantized, quantized_len);
            
            // Store segment
            segments[num_segments].start = start;
            segments[num_segments].end = start + n;
            segments[num_segments].root = leaf_hash;
            num_segments++;
            
            // Update progress
            session->processed_segments++;
            session->processed_samples += n;
            
            free(geokerr_data);
            free(port_data);
            free(quantized);
            int status = gkval_update_cursor(session, case_id, field, start + n);
            if (status != GKVAL_SUCCESS) {
                free(segments);
                return status;
            }
        }
        
        // Compute field root from segments
        result->field_roots[field] = gkval_merkle_from_leaves(segments, num_segments);
        result->seg_leaves[field] = segments;
        result->num_seg_leaves[field] = num_segments;
    }
    
    // Compute case root from field roots
    result->case_root = gkval_merkle_from_hashes(result->field_roots, session->manifest.num_fields);
    
    // Check final invariants
    if (!gkval_check_invariants(&result->invariants, &session->manifest.tolerances)) {
        result->success = false;
        result->failure_kind = GKVAL_INVARIANT_VIOLATION;
    }
    return GKVAL_SUCCESS;
}

static int record_case(gkval_session_t* session, gkval_case_result_t* result) {
    // Capture grid info and turning points from reference solver for ledger
    double lam0 = 0.0, dlam = 0.0;
    int tpmi = -1, tpri = -1;
    if (gkval_reference_get_grid_info(session->reference_solver, &lam0, &dlam) != GKVAL_SUCCESS ||
        gkval_reference_get_tp_indices(session->reference_solver, &tpmi, &tpri) != GKVAL_SUCCESS)
        return GKVAL_ERROR_IO;
    // Store invariants and bit patterns
    result->invariants.tpmi = (uint64_t)(tpmi);
    result->invariants.tpri = (uint64_t)(tpri);
    // Bit-cast doubles
    uint64_t lam0_bits = 0, dlam_bits = 0;
    memcpy(&lam0_bits, &lam0, sizeof(uint64_t));
    memcpy(&dlam_bits, &dlam, sizeof(uint64_t));
    result->lam0_bits = lam0_bits;
    result->dlam_bits = dlam_bits;

    // Append ledger line
    char json_line[2048];
    int status = gkval_case_result_to_json(result, session->manifest.run_id, session->manifest.grid.S,
                                            json_line, sizeof(json_line));
    if (status != GKVAL_SUCCESS) return status;
    return gkval_append_ledger_line(session->run_dir, json_line);
}

int gkval_validate_case(gkval_session_t* session, uint64_t case_id,
                       const gkval_inputs_t* inputs, gkval_case_result_t* result) {
    if (!session || !inputs || !result) return GKVAL_ERROR_INVALID_ARG;

    memset(result, 0, sizeof(*result));
    result->case_id = case_id;
    result->inputs = *inputs;
    gkval_init_invariants(&result->invariants);

    gkval_solver_t* reference = session->reference_solver;
    gkval_solver_t* port = session->port_solver;
    if (reference->init_case(reference, inputs) != GKVAL_SUCCESS) return GKVAL_ERROR_IO;
    if (port->init_case(port, inputs) != GKVAL_SUCCESS) {
        reference->cleanup_case(reference);
        return GKVAL_ERROR_IO;
    }

    // The saved cursor reports progress only. It cannot restore the
    // values or invariants of an interrupted case. Always compare it in full.
    session->cursor = (gkval_cursor_t){case_id, GKVAL_FIELD_U, 0};
    // A mismatch completes the comparison, even when it occurs in the first segment.
    result->success = true;
    int status = compare_fields(session, result);
    if (status == GKVAL_SUCCESS) {
        session->processed_cases++;
        if (!result->success) session->failed_cases++;
        status = record_case(session, result);
    }
    reference->cleanup_case(reference);
    port->cleanup_case(port);
    return status;
}

// =============================================================================
// FAIL WINDOW MANAGEMENT
// =============================================================================

int gkval_create_fail_window(gkval_session_t* session, uint64_t case_id,
                            gkval_field_t field, uint64_t segment_start,
                            uint64_t fail_index_local,
                            const double* geokerr_data, const double* port_data,
                            uint64_t data_len) {
    
    if (!session || !geokerr_data || !port_data || fail_index_local >= data_len) {
        return GKVAL_ERROR_INVALID_ARG;
    }
    
    // Calculate window bounds
    uint64_t window_size = GKVAL_DEFAULT_WINDOW_SIZE;
    uint64_t start_local = (fail_index_local >= window_size/2) ? (fail_index_local - window_size/2) : 0;
    uint64_t end_local = start_local + window_size;
    if (end_local > data_len) {
        end_local = data_len;
        start_local = (end_local >= window_size) ? (end_local - window_size) : 0;
    }
    uint64_t start_abs = segment_start + start_local;
    uint64_t end_abs = segment_start + end_local;
    
    // Create case subdirectory
    char case_dir[1024];
    snprintf(case_dir, sizeof(case_dir), "%s/fail_windows/%lu", session->run_dir, case_id);
    if (mkdir(case_dir, 0755) != 0 && errno != EEXIST) {
        return GKVAL_ERROR_IO;
    }
    
    return gkval_save_fail_window(session->run_dir, case_id, field, start_abs, end_abs,
                                 geokerr_data + start_local, port_data + start_local);
}

// =============================================================================
// PROGRESS AND CHECKPOINTING
// =============================================================================

int gkval_update_cursor(gkval_session_t* session, uint64_t case_id,
                       gkval_field_t field, uint64_t start) {
    if (!session) return GKVAL_ERROR_INVALID_ARG;
    
    session->cursor.case_id = case_id;
    session->cursor.field = field;
    session->cursor.start = start;
    
    return gkval_save_cursor(session->run_dir, &session->cursor);
}

void gkval_print_progress(const gkval_session_t* session) {
    if (!session) return;
    
    double elapsed = gkval_get_timestamp() - session->start_time;
    double samples_per_sec = (elapsed > 0) ? (session->processed_samples / elapsed) : 0;
    
    printf("Progress: %lu cases, %lu segments, %lu samples (%.1f samples/sec)\n",
           session->processed_cases, session->processed_segments, 
           session->processed_samples, samples_per_sec);
    printf("Failures: %lu cases failed\n", session->failed_cases);
    printf("Current: case %lu, field %s, start %lu\n",
           session->cursor.case_id, 
           gkval_field_to_string(session->cursor.field),
           session->cursor.start);
}

// =============================================================================
// PLACEHOLDER IMPLEMENTATIONS
// =============================================================================

int gkval_validate_cases(gkval_session_t* session, const gkval_inputs_t* cases,
                        uint64_t num_cases, uint64_t start_case_id) {
    // TODO: Implement batch case validation
    return GKVAL_ERROR_INVALID_ARG;
}

int gkval_resume_validation(gkval_session_t* session) {
    // TODO: Implement resume from cursor
    return GKVAL_ERROR_INVALID_ARG;
}

int gkval_checkpoint_progress(gkval_session_t* session) {
    if (!session) return GKVAL_ERROR_INVALID_ARG;
    return gkval_save_cursor(session->run_dir, &session->cursor);
}

int gkval_case_result_to_json(const gkval_case_result_t* result,
                             const char* run_id, uint64_t grid_S,
                             char* json_line, size_t max_len) {
    if (!result || !json_line || !run_id) return GKVAL_ERROR_INVALID_ARG;

    // A sample mismatch ends the comparison before a case root can be computed.
    char details[160];
    if (result->success) {
        char case_root_hex[GKVAL_HASH_SIZE * 2 + 1];
        gkval_hash_to_hex(&result->case_root, case_root_hex);
        snprintf(details, sizeof(details), "\"case_root\":\"%s\"", case_root_hex);
    } else if (result->failure_kind == GKVAL_SAMPLE_MISMATCH) {
        snprintf(details, sizeof(details), "\"first_fail_field\":\"%s\",\"first_fail_index\":%llu",
                 gkval_field_to_string(result->first_fail_field),
                 (unsigned long long)result->first_fail_index);
    } else {
        strcpy(details, "\"failure\":\"invariant\"");
    }

    // Serialize minimal required fields
    int tpmi_print = (int)result->invariants.tpmi;
    int tpri_print = (int)result->invariants.tpri;
    int written = snprintf(json_line, max_len,
        "{\"run_id\":\"%s\",\"case_id\":%lu,\"success\":%s,"
        "\"grid\":{\"S\":%lu,\"lam0_bits\":%llu,\"dlam_bits\":%llu},"
        "\"tpmi\":%d,\"tpri\":%d,"
        "%s}"
        , run_id, result->case_id, result->success ? "true" : "false",
        (unsigned long)grid_S,
        (unsigned long long)result->lam0_bits, (unsigned long long)result->dlam_bits,
        tpmi_print, tpri_print,
        details);
    if (written <= 0 || (size_t)written >= max_len) return GKVAL_ERROR_IO;
    return GKVAL_SUCCESS;
}

int gkval_manifest_to_json(const gkval_manifest_t* manifest,
                          char* json_str, size_t max_len) {
    if (!manifest || !json_str || max_len == 0) return GKVAL_ERROR_INVALID_ARG;
    // Serialize a compact JSON representation
    int written = snprintf(json_str, max_len,
        "{\n"
        "  \"version\": \"%s\",\n"
        "  \"run_id\": \"%s\",\n"
        "  \"geokerr_commit\": \"%s\",\n"
        "  \"port_commit\": \"%s\",\n"
        "  \"grid\": { \"type\": \"%s\", \"S\": %lu, \"delta\": %.17g },\n"
        "  \"tolerances\": { \"atol\": %.17g, \"rtol\": %.17g, \"max_ulps\": %lu },\n"
        "  \"quant_lsb\": %u,\n"
        "  \"fields\": [\"%s\", \"%s\", \"%s\", \"%s\", \"%s\"]\n"
        "}\n",
        GKVAL_VERSION,
        manifest->run_id,
        manifest->geokerr_commit,
        manifest->port_commit,
        manifest->grid.type,
        (unsigned long)manifest->grid.S,
        manifest->grid.delta,
        manifest->tolerances.atol,
        manifest->tolerances.rtol,
        (unsigned long)manifest->tolerances.max_ulps,
        manifest->quant_lsb,
        manifest->fields[0], manifest->fields[1], manifest->fields[2], manifest->fields[3], manifest->fields[4]
    );
    return (written > 0 && (size_t)written < max_len) ? GKVAL_SUCCESS : GKVAL_ERROR_IO;
}

int gkval_json_to_manifest(const char* json_str, gkval_manifest_t* manifest) {
    if (!json_str || !manifest) return GKVAL_ERROR_INVALID_ARG;
    memset(manifest, 0, sizeof(*manifest));
    // Read the format emitted above. Keep each number as a token until
    // its sign and range are checked, and require all five fields in order.
    char size[32], delta[64], atol[64], rtol[64], ulps[32], bits[32];
    int consumed = 0;
    int matched = sscanf(json_str,
        " { \"version\" : \"%*[^\"]\" ,"
        " \"run_id\" : \"%63[^\"]\" ,"
        " \"geokerr_commit\" : \"%63[^\"]\" ,"
        " \"port_commit\" : \"%63[^\"]\" ,"
        " \"grid\" : { \"type\" : \"%63[^\"]\" , \"S\" : %31[0-9] , \"delta\" : %63[-+.eE0-9] } ,"
        " \"tolerances\" : { \"atol\" : %63[-+.eE0-9] , \"rtol\" : %63[-+.eE0-9] , \"max_ulps\" : %31[0-9] } ,"
        " \"quant_lsb\" : %31[0-9] ,"
        " \"fields\" : [ \"u\" , \"mu\" , \"t\" , \"phi\" , \"affine\" ] } %n",
        manifest->run_id, manifest->geokerr_commit, manifest->port_commit, manifest->grid.type,
        size, delta, atol, rtol, ulps, bits, &consumed);

    uint64_t quant_lsb;
    if (matched != 10 || !consumed || json_str[consumed] ||
        check_run_id(manifest->run_id) != GKVAL_SUCCESS ||
        parse_count(size, INT_MAX, &manifest->grid.S) != GKVAL_SUCCESS ||
        parse_magnitude(delta, &manifest->grid.delta) != GKVAL_SUCCESS ||
        check_grid_parameters(manifest->grid.type, manifest->grid.S, manifest->grid.delta) != GKVAL_SUCCESS ||
        parse_magnitude(atol, &manifest->tolerances.atol) != GKVAL_SUCCESS ||
        parse_magnitude(rtol, &manifest->tolerances.rtol) != GKVAL_SUCCESS ||
        parse_count(ulps, UINT64_MAX, &manifest->tolerances.max_ulps) != GKVAL_SUCCESS ||
        parse_count(bits, 52, &quant_lsb) != GKVAL_SUCCESS)
        return GKVAL_ERROR_JSON;

    manifest->quant_lsb = (uint8_t)quant_lsb;
    manifest->num_fields = GKVAL_FIELD_AFFINE + 1;
    for (size_t i = 0; i < manifest->num_fields; i++)
        strcpy(manifest->fields[i], gkval_field_to_string((gkval_field_t)i));
    return GKVAL_SUCCESS;
}
