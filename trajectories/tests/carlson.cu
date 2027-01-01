/**
 * CUDA Carlson Elliptic Integral Validator
 * 
 * Tests the CUDA integrals against independent reference values, their
 * scaling laws and the exact values for equal arguments.
 */

#include <cuda_runtime.h>
#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <stdexcept>
#include <cmath>
#include <iomanip>
#include <map>

#include "../../include/bh_carlson.h"

#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "CUDA error in " << __FILE__ << ":" << __LINE__ \
                  << " - " << cudaGetErrorString(err) << std::endl; \
        exit(1); \
    } \
} while(0)

struct TestCase {
    std::string type;
    double x, y, z, p;
    double reference_result;
};

/**
 * CUDA kernel to batch process elliptic integral validation
 */
__global__ void validate_elliptic_kernel(
    const char* test_types, 
    const double* x_vals, const double* y_vals, 
    const double* z_vals, const double* p_vals,
    double* cuda_results, int n_tests
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_tests) return;
    
    // Extract test type (2 characters)
    char type0 = test_types[idx * 2];
    char type1 = test_types[idx * 2 + 1];
    
    double x = x_vals[idx];
    double y = y_vals[idx];
    double z = z_vals[idx];
    double p = p_vals[idx];
    
    if (type0 == 'R' && type1 == 'F') {
        cuda_results[idx] = bh_carlson_rf(x, y, z);
    } else if (type0 == 'R' && type1 == 'C') {
        cuda_results[idx] = bh_carlson_rc(x, y);
    } else if (type0 == 'R' && type1 == 'D') {
        cuda_results[idx] = bh_carlson_rd(x, y, z);
    } else if (type0 == 'R' && type1 == 'J') {
        cuda_results[idx] = bh_carlson_rj(x, y, z, p);
    } else {
        cuda_results[idx] = NAN; // Unknown test type
    }
}

static std::vector<TestCase> load_cases() {
    std::ifstream inputs("../validation/test_data/elliptic_inputs.dat");
    std::ifstream references("../validation/test_data/elliptic_reference.dat");
    int count, reference_count;
    if (!(inputs >> count) || count <= 0 || !(references >> reference_count) || reference_count != count) {
        throw std::runtime_error("Cannot read matching Carlson case counts from ../validation/test_data");
    }

    std::vector<TestCase> cases;
    for (int i = 0; i < count; ++i) {
        TestCase test;
        std::string type;
        double x, y, z, p;
        if (!(inputs >> test.type >> test.x >> test.y >> test.z >> test.p) ||
            !(references >> type >> x >> y >> z >> p >> test.reference_result) ||
            !std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
            !std::isfinite(p) || !std::isfinite(test.reference_result) ||
            (type != "RF" && type != "RC" && type != "RD" && type != "RJ")) {
            throw std::runtime_error("Invalid Carlson case " + std::to_string(i));
        }
        // The reference generator copies the arguments verbatim, even for very small inputs.
        if (type != test.type || x != test.x || y != test.y || z != test.z || p != test.p) {
            throw std::runtime_error("Mismatched Carlson arguments for case " + std::to_string(i));
        }
        cases.push_back(test);
    }
    if (!(inputs >> std::ws).eof() || !(references >> std::ws).eof()) {
        throw std::runtime_error("Unexpected data after the last Carlson case");
    }
    return cases;
}

static void add_scaled_case(std::vector<TestCase>& cases, TestCase test, int n) {
    // Multiplying every argument by 2^(2n) multiplies RF and RC by 2^(-n)
    // and RD and RJ by 2^(-3n). Scale the independent references exactly.
    int power = 1;
    double minimum = 1.5e-38;
    if (test.type == "RD") {
        power = 3;
        minimum = 1e-25;
    } else if (test.type == "RJ") {
        power = 3;
        minimum = 2.5e-13;
    }

    // New fixtures can already be near a bound. Keep all originals and
    // add copies only when each nonzero argument stays in the safe range.
    // RJ sets the smallest upper bound among the four integrals.
    for (double* value : {&test.x, &test.y, &test.z, &test.p}) {
        if (*value == 0.0) continue;
        *value = std::ldexp(*value, 2 * n);
        if (std::abs(*value) < minimum || std::abs(*value) > 9e11) return;
    }
    test.reference_result = std::ldexp(test.reference_result, -power * n);
    cases.push_back(test);
}

static void add_scale_tests(std::vector<TestCase>& cases) {
    const size_t count = cases.size();
    for (size_t i = 0; i < count; ++i) {
        const int small = cases[i].type == "RJ" ? -10 : cases[i].type == "RD" ? -23 : -32;
        add_scaled_case(cases, cases[i], small);
        add_scaled_case(cases, cases[i], 10);
    }

    // For equal positive arguments t the integrals reduce to t^(-1/2) or t^(-3/2).
    cases.push_back({"RF", 1e-20, 1e-20, 1e-20, 0.0, 1e10});
    cases.push_back({"RC", 1e-20, 1e-20, 0.0, 0.0, 1e10});
    cases.push_back({"RD", 1e-12, 1e-12, 1e-12, 0.0, 1e18});
    cases.push_back({"RJ", 1e-6, 1e-6, 1e-6, 1e-6, 1e9});

    // Endpoint at zero and both signs of a simple pole. With x=y=z=1
    // and p=-1, substitute v=sqrt(t+1) and use partial fractions.
    const double half_pi = std::acos(-1.0) / 2;
    cases.push_back({"RF", 1, 0, 1, 0, half_pi});
    cases.push_back({"RC", 0, 1, 0, 0, half_pi});
    cases.push_back({"RC", 0, -1, 0, 0, 0});
    cases.push_back({"RD", 0, 1, 1, 0, 1.5 * half_pi});
    cases.push_back({"RJ", 1, 1, 0, 1, 1.5 * half_pi});
    cases.push_back({"RJ", 1, 1, 1, -1, 1.5 * (std::asinh(1.0) / std::sqrt(2.0) - 1)});
    cases.push_back({"RJ", 0, 1, 1, -1, -1.5 * half_pi});

    // A principal value with a large spread. Partial fractions give
    // RJ(x,x,z,-1) = 3 (RC(z,-1) - RC(z,x)) / (1 + x).
    const double x = std::ldexp(1.0, -39), z = std::ldexp(1.0, 36);
    const double pole = std::asinh(std::sqrt(z)) / std::sqrt(z + 1.0);
    const double regular = std::asinh(std::sqrt((z - x) / x)) / std::sqrt(z - x);
    cases.push_back({"RJ", x, x, z, -1.0, 3.0 * (pole - regular) / (1.0 + x)});
}

/**
 * Analyze validation results and print statistics
 */
static int analyze_results(const std::vector<TestCase>& cases,
                           const std::vector<double>& cuda_results) {
    
    std::cout << "\nVALIDATION ANALYSIS" << std::endl;
    std::cout << "==================" << std::endl;
    
    // Statistics by function type
    std::map<std::string, std::vector<double>> errors_by_type;
    std::map<std::string, int> counts_by_type;
    
    int total_cases = cases.size();
    int passed_cases = 0;
    int failed_cases = 0;
    double max_rel_error = 0.0;
    int worst_case_idx = -1;
    
    const double tolerance = 1e-12; // Target accuracy
    
    for (int i = 0; i < total_cases; i++) {
        double ref = cases[i].reference_result;
        double cuda = cuda_results[i];
        
        if (!std::isfinite(cuda)) {
            failed_cases++;
            std::cout << "FAIL [" << i << "]: " << cases[i].type << " gave no number" << std::endl;
            continue;
        }
        
        double abs_error = fabs(cuda - ref);
        double rel_error = ref == 0.0 ? abs_error : abs_error / fabs(ref);
        
        errors_by_type[cases[i].type].push_back(rel_error);
        counts_by_type[cases[i].type]++;
        
        if (rel_error > max_rel_error) {
            max_rel_error = rel_error;
            worst_case_idx = i;
        }
        
        if (rel_error <= tolerance) {
            passed_cases++;
        } else {
            failed_cases++;
            
            // Print details for significant failures
            if (rel_error > 1e-10) {
                std::cout << "FAIL [" << i << "]: " << cases[i].type 
                          << "(" << cases[i].x << ", " << cases[i].y 
                          << ", " << cases[i].z << ", " << cases[i].p << ")" << std::endl;
                std::cout << "  Reference: " << std::scientific << std::setprecision(12) << ref << std::endl;
                std::cout << "  CUDA:      " << std::scientific << std::setprecision(12) << cuda << std::endl;
                std::cout << "  Rel Error: " << std::scientific << std::setprecision(6) << rel_error << std::endl;
            }
        }
    }
    
    // Overall statistics
    std::cout << "\nOVERALL RESULTS:" << std::endl;
    std::cout << "  Total cases:     " << total_cases << std::endl;
    std::cout << "  Passed:          " << passed_cases << " (" 
              << std::fixed << std::setprecision(2) 
              << 100.0 * passed_cases / total_cases << "%)" << std::endl;
    std::cout << "  Failed:          " << failed_cases << " (" 
              << std::fixed << std::setprecision(2)
              << 100.0 * failed_cases / total_cases << "%)" << std::endl;
    std::cout << "  Max rel error:   " << std::scientific << std::setprecision(6) 
              << max_rel_error << std::endl;
    
    if (worst_case_idx >= 0) {
        std::cout << "\nWORST CASE [" << worst_case_idx << "]:" << std::endl;
        std::cout << "  Function: " << cases[worst_case_idx].type << std::endl;
        std::cout << "  Args: (" << cases[worst_case_idx].x << ", " 
                  << cases[worst_case_idx].y << ", " << cases[worst_case_idx].z 
                  << ", " << cases[worst_case_idx].p << ")" << std::endl;
        std::cout << "  Reference: " << std::setprecision(12) 
                  << cases[worst_case_idx].reference_result << std::endl;
        std::cout << "  CUDA:      " << std::setprecision(12) 
                  << cuda_results[worst_case_idx] << std::endl;
    }
    
    // Per-function statistics
    std::cout << "\nPER-FUNCTION ANALYSIS:" << std::endl;
    for (const auto& pair : errors_by_type) {
        const std::string& func = pair.first;
        const std::vector<double>& errors = pair.second;
        
        if (errors.empty()) continue;
        
        double mean_error = 0.0;
        double max_error = 0.0;
        for (double err : errors) {
            mean_error += err;
            max_error = std::max(max_error, err);
        }
        mean_error /= errors.size();
        
        std::cout << "  " << func << ": " << counts_by_type[func] << " cases, "
                  << "mean=" << std::scientific << std::setprecision(3) << mean_error
                  << ", max=" << std::scientific << std::setprecision(3) << max_error
                  << std::endl;
    }
    return failed_cases;
}

int main() {
    std::cout << "CUDA CARLSON ELLIPTIC INTEGRAL VALIDATOR" << std::endl;
    std::cout << "========================================" << std::endl;
    
    std::vector<TestCase> cases;
    try {
        cases = load_cases();
    } catch (const std::runtime_error& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    std::cout << "Loaded " << cases.size() << " independent references\n";
    add_scale_tests(cases);
    
    int n_cases = cases.size();
    
    // Prepare GPU data
    std::vector<char> types_flat(n_cases * 2);
    std::vector<double> x_vals(n_cases), y_vals(n_cases), z_vals(n_cases), p_vals(n_cases);
    
    for (int i = 0; i < n_cases; i++) {
        types_flat[i*2] = cases[i].type[0];
        types_flat[i*2+1] = cases[i].type[1];
        x_vals[i] = cases[i].x;
        y_vals[i] = cases[i].y;
        z_vals[i] = cases[i].z;
        p_vals[i] = cases[i].p;
    }
    
    // Allocate GPU memory
    char *d_types;
    double *d_x, *d_y, *d_z, *d_p, *d_results;
    
    CUDA_CHECK(cudaMalloc(&d_types, n_cases * 2));
    CUDA_CHECK(cudaMalloc(&d_x, n_cases * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y, n_cases * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_z, n_cases * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_p, n_cases * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_results, n_cases * sizeof(double)));
    
    // Copy data to GPU
    CUDA_CHECK(cudaMemcpy(d_types, types_flat.data(), n_cases * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x_vals.data(), n_cases * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_y, y_vals.data(), n_cases * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, z_vals.data(), n_cases * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p, p_vals.data(), n_cases * sizeof(double), cudaMemcpyHostToDevice));
    
    // Launch kernel
    int block_size = 256;
    int grid_size = (n_cases + block_size - 1) / block_size;
    
    std::cout << "\nRunning CUDA validation on " << n_cases << " cases..." << std::endl;
    std::cout << "Grid size: " << grid_size << ", Block size: " << block_size << std::endl;
    
    // Time the kernel execution
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));
    
    CUDA_CHECK(cudaEventRecord(start));
    validate_elliptic_kernel<<<grid_size, block_size>>>(
        d_types, d_x, d_y, d_z, d_p, d_results, n_cases);
    CUDA_CHECK(cudaEventRecord(stop));
    
    CUDA_CHECK(cudaDeviceSynchronize());
    
    float gpu_time_ms;
    CUDA_CHECK(cudaEventElapsedTime(&gpu_time_ms, start, stop));
    
    std::cout << "GPU computation completed in " << gpu_time_ms << " ms" << std::endl;
    std::cout << "Throughput: " << std::fixed << std::setprecision(0) 
              << n_cases / (gpu_time_ms / 1000.0) << " evaluations/second" << std::endl;
    
    // Copy results back
    std::vector<double> cuda_results(n_cases);
    CUDA_CHECK(cudaMemcpy(cuda_results.data(), d_results, n_cases * sizeof(double), cudaMemcpyDeviceToHost));
    
    // Analyze and report results
    const int failures = analyze_results(cases, cuda_results);
    
    // Cleanup
    cudaFree(d_types);
    cudaFree(d_x);
    cudaFree(d_y);
    cudaFree(d_z);
    cudaFree(d_p);
    cudaFree(d_results);
    
    cudaEventDestroy(start);
    cudaEventDestroy(stop);

    std::cout << (failures ? "\n[fail]" : "\n[pass]") << " Carlson integrals against proven values" << std::endl;
    return failures ? 1 : 0;
}
