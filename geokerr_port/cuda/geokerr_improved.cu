// Inward Kerr photons in affine time, integrated with fourth-order Runge-Kutta.
#include "geokerr_batch.cuh"
#include <iostream>

extern "C" void geokerr_improved_batch(
    const double* a_vals, const double* r0_vals, const double* mu0_vals,
    const double* E_vals, const double* L_vals, const double* Q2_vals,
    double* r_final, double* mu_final, double* phi_final, double* t_final,
    int n_geodesics, int n_steps, double lambda_max
) {
    const geokerr_motion::Batch batch{
        {a_vals, r0_vals, mu0_vals, E_vals, L_vals, Q2_vals},
        {r_final, mu_final, phi_final, t_final}, n_geodesics, n_steps, lambda_max
    };
    batch.solve<geokerr_motion::Method::RungeKutta4>();
}

#ifdef TEST_IMPROVED
extern "C" void test_improved_geokerr() {
    std::cout << "Testing Improved GEOKERR CUDA Solver" << std::endl;
    
    const int n_test = 3;
    double a_vals[] = {0.0, 0.5, 0.9};        // Schwarzschild, moderate, high spin
    double r0_vals[] = {10.0, 10.0, 10.0};    // Start at r=10M
    double mu0_vals[] = {0.0, 0.0, 0.0};      // Equatorial plane
    double E_vals[] = {1.0, 1.0, 1.0};        // Photons
    double L_vals[] = {4.0, 4.0, 4.0};        // Impact parameter
    double Q2_vals[] = {0.0, 0.0, 0.0};       // Equatorial motion
    
    double r_final[n_test], mu_final[n_test], phi_final[n_test], t_final[n_test];
    
    geokerr_improved_batch(a_vals, r0_vals, mu0_vals, E_vals, L_vals, Q2_vals,
                          r_final, mu_final, phi_final, t_final,
                          n_test, 2000, 100.0);
    
    for (int i = 0; i < n_test; i++) {
        std::cout << "Test " << i << " (a=" << a_vals[i] << "):" << std::endl;
        std::cout << "  r_final = " << r_final[i] << std::endl;
        std::cout << "  mu_final = " << mu_final[i] << std::endl;
        std::cout << "  phi_final = " << phi_final[i] << std::endl;
        std::cout << "  t_final = " << t_final[i] << std::endl;
    }
}

int main() {
    test_improved_geokerr();
    return 0;
}
#endif
