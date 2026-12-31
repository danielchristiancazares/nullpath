// Inward Kerr photons in affine time, integrated with third-order Runge-Kutta.
#include "geokerr_batch.cuh"
#include <iostream>

extern "C" void geokerr_cuda_batch(
    const double* a_vals, const double* r0_vals, const double* mu0_vals,
    const double* E_vals, const double* L_vals, const double* Q2_vals,
    double* r_final, double* mu_final, double* phi_final, double* t_final,
    int n_geodesics, int n_steps, double lambda_max
) {
    const geokerr_motion::Batch batch{
        {a_vals, r0_vals, mu0_vals, E_vals, L_vals, Q2_vals},
        {r_final, mu_final, phi_final, t_final}, n_geodesics, n_steps, lambda_max
    };
    batch.solve<geokerr_motion::Method::RungeKutta3>();
}

/**
 * Simple test function
 */
extern "C" void test_geokerr_cuda() {
    std::cout << "GEOKERR CUDA Test" << std::endl;
    
    const int n_test = 1;
    double a_vals[] = {0.0};      // Schwarzschild
    double r0_vals[] = {10.0};    // Start at r=10M
    double mu0_vals[] = {0.0};    // Equatorial plane
    double E_vals[] = {1.0};      // Photon
    double L_vals[] = {4.0};      // Impact parameter
    double Q2_vals[] = {0.0};     // Equatorial motion
    
    double r_final[n_test], mu_final[n_test], phi_final[n_test], t_final[n_test];
    
    geokerr_cuda_batch(a_vals, r0_vals, mu0_vals, E_vals, L_vals, Q2_vals,
                       r_final, mu_final, phi_final, t_final,
                       n_test, 1000, 50.0);
    
    std::cout << "Test geodesic result:" << std::endl;
    std::cout << "  r_final = " << r_final[0] << std::endl;
    std::cout << "  mu_final = " << mu_final[0] << std::endl;
    std::cout << "  phi_final = " << phi_final[0] << std::endl;
    std::cout << "  t_final = " << t_final[0] << std::endl;
}

#ifdef TEST_MAIN
int main() {
    test_geokerr_cuda();
    return 0;
}
#endif
