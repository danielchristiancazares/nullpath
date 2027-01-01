/**
 * @file bh_kerr.h
 * @brief Kerr black hole geodesic integration, camera models, and Doppler calculations.
 *
 * This header provides comprehensive support for null geodesic integration in
 * Kerr spacetime (rotating black holes) using Boyer-Lindquist coordinates.
 *
 * Features:
 * - Covariant and contravariant Kerr metric components
 * - Closed-form analytic derivatives of inverse metric (no finite differences)
 * - Both FP32 and FP64 geodesic integration paths
 * - Fixed-step and adaptive RK4 integrators
 * - Static observer and ZAMO (Zero Angular Momentum Observer) camera models
 * - Doppler g-factor for disk emission with relativistic beaming, and the inner edge of the disk
 * - Ergosphere detection for camera placement validation
 * - Closed-form photon capture test (kerr_photon_captured), with no integration at all
 * - The point of the sky a photon came from (kerr_photon_origin), with no cut-off radius
 *
 * The Kerr metric in Boyer-Lindquist coordinates (t, r, theta, phi) is:
 *
 *   ds^2 = -(1 - 2Mr/Sigma) dt^2 - (4Mar sin^2(theta)/Sigma) dt dphi
 *          + (Sigma/Delta) dr^2 + Sigma dtheta^2
 *          + (A sin^2(theta)/Sigma) dphi^2
 *
 * where:
 *   Sigma = r^2 + a^2 cos^2(theta)
 *   Delta = r^2 - 2Mr + a^2
 *   A = (r^2 + a^2)^2 - a^2 Delta sin^2(theta)
 *   a = J/M (spin parameter, |a| <= M for physical black holes)
 *
 * Key radii:
 *   r_+ = M + sqrt(M^2 - a^2)  (outer event horizon)
 *   r_- = M - sqrt(M^2 - a^2)  (inner Cauchy horizon)
 *   r_ergo = M + sqrt(M^2 - a^2 cos^2(theta))  (ergosphere outer boundary)
 *
 * @note Coordinates: Boyer-Lindquist (t, r, theta, phi).
 * @note Metric signature: (-,+,+,+).
 * @note Units: Geometric units (G = c = 1).
 * @note Spin convention: a > 0 for prograde rotation (black hole spins counterclockwise
 *       when viewed from above the north pole).
 *
 * @see bh_common.h for constants and utilities
 * @see bh_types.h for GeodesicState
 * @see bh_schwarzschild.h for the a=0 limit
 */

#ifndef BH_KERR_H
#define BH_KERR_H

#include "bh_common.h"
#include "bh_types.h"

/* ============================================================================
 * KERR METRIC COMPONENTS (FP32)
 * ============================================================================
 */

/**
 * @brief Compute covariant Kerr metric components in Boyer-Lindquist coordinates.
 *
 * Returns the non-zero covariant metric components g_{mu nu}. The Kerr metric
 * has an off-diagonal g_{t phi} term encoding frame dragging.
 *
 * Components returned:
 *   g_tt = -(1 - 2Mr/Sigma)
 *   g_{t phi} = -2Mar sin^2(theta)/Sigma
 *   g_{phi phi} = A sin^2(theta)/Sigma
 *   g_rr = Sigma/Delta
 *   g_{theta theta} = Sigma
 *
 * @param M Black hole mass.
 * @param a Spin parameter (a = J/M, |a| <= M).
 * @param r Radial coordinate.
 * @param th Polar angle theta in radians.
 * @param[out] g_tt Covariant tt component.
 * @param[out] g_tphi Covariant t-phi component (off-diagonal).
 * @param[out] g_phiphi Covariant phi-phi component.
 * @param[out] g_rr Covariant rr component.
 * @param[out] g_thth Covariant theta-theta component.
 *
 * @note Protected against Delta = 0 (horizon) with BH_EPS floor.
 */
__device__ __host__ inline void kerr_blocks_cov(float M, float a, float r, float th,
                                               float& g_tt, float& g_tphi, float& g_phiphi,
                                               float& g_rr, float& g_thth) {
    float ct = cosf(th);
    float st = sinf(th);
    float st2 = st * st;
    float r2 = r * r;
    float a2 = a * a;
    float Sigma = r2 + a2 * ct * ct;
    float Delta = r2 - 2.0f * M * r + a2;
    float A = (r2 + a2) * (r2 + a2) - a2 * Delta * st2;

    g_tt     = -(1.0f - 2.0f * M * r / Sigma);
    g_tphi   = -2.0f * M * a * r * st2 / Sigma;
    g_phiphi = A * st2 / Sigma;
    g_rr     = Sigma / fmaxf(BH_EPS, Delta);
    g_thth   = Sigma;
}

/**
 * @brief Compute contravariant (inverse) Kerr metric components.
 *
 * Returns the non-zero contravariant metric components g^{mu nu} used in
 * the Hamiltonian formulation for raising indices.
 *
 * Components returned:
 *   g^{tt} = -A / (Sigma * Delta)
 *   g^{t phi} = -2Mar / (Sigma * Delta)
 *   g^{phi phi} = (Delta - a^2 sin^2(theta)) / (Sigma * Delta * sin^2(theta))
 *   g^{rr} = Delta / Sigma
 *   g^{theta theta} = 1 / Sigma
 *
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param r Radial coordinate.
 * @param th Polar angle theta.
 * @param[out] gtt Contravariant tt component.
 * @param[out] gtphi Contravariant t-phi component.
 * @param[out] gphiphi Contravariant phi-phi component.
 * @param[out] grr Contravariant rr component.
 * @param[out] gthth Contravariant theta-theta component.
 *
 * @note Protected against singularities at horizon (Delta=0) and poles (sin(theta)=0).
 */
__device__ __host__ inline void kerr_blocks_contra(float M, float a, float r, float th,
                                                  float& gtt, float& gtphi, float& gphiphi,
                                                  float& grr, float& gthth) {
    float ct = cosf(th);
    float st = sinf(th);
    float st2 = st * st;
    float r2 = r * r;
    float a2 = a * a;
    float Sigma = r2 + a2 * ct * ct;
    float Delta = r2 - 2.0f * M * r + a2;
    float A = (r2 + a2) * (r2 + a2) - a2 * Delta * st2;

    grr     = fmaxf(BH_EPS, Delta) / fmaxf(BH_EPS, Sigma);
    gthth   = 1.0f / fmaxf(BH_EPS, Sigma);
    gtt     = -A / fmaxf(BH_EPS, Sigma * Delta);
    gtphi   = -2.0f * M * a * r / fmaxf(BH_EPS, Sigma * Delta);
    gphiphi = (Delta - a2 * st2) / fmaxf(BH_EPS, Sigma * Delta * st2 + BH_EPS);
}

/* ============================================================================
 * ANALYTIC METRIC DERIVATIVES (FP32)
 * ============================================================================
 */

/**
 * @brief Compute analytic partial derivatives of inverse metric w.r.t. r and theta.
 *
 * Provides closed-form expressions for d(g^{mu nu})/dr and d(g^{mu nu})/d(theta)
 * for all contravariant metric components. These are needed for the momentum
 * evolution equations in the Hamiltonian formulation.
 *
 * Using analytic derivatives (rather than finite differences) eliminates
 * numerical differentiation errors and allows larger integration steps.
 *
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param r Radial coordinate.
 * @param th Polar angle theta.
 * @param[out] gtt_r Derivative d(g^{tt})/dr.
 * @param[out] gtphi_r Derivative d(g^{t phi})/dr.
 * @param[out] gphiphi_r Derivative d(g^{phi phi})/dr.
 * @param[out] grr_r Derivative d(g^{rr})/dr.
 * @param[out] gthth_r Derivative d(g^{theta theta})/dr.
 * @param[out] gtt_th Derivative d(g^{tt})/d(theta).
 * @param[out] gtphi_th Derivative d(g^{t phi})/d(theta).
 * @param[out] gphiphi_th Derivative d(g^{phi phi})/d(theta).
 * @param[out] grr_th Derivative d(g^{rr})/d(theta).
 * @param[out] gthth_th Derivative d(g^{theta theta})/d(theta).
 *
 * @note Protected against division by zero with floor values.
 */
__device__ __host__ inline void kerr_blocks_contra_derivs(float M, float a, float r, float th,
                                                        float& gtt_r, float& gtphi_r, float& gphiphi_r,
                                                        float& grr_r, float& gthth_r,
                                                        float& gtt_th, float& gtphi_th, float& gphiphi_th,
                                                        float& grr_th, float& gthth_th) {
    float s = sinf(th), c = cosf(th);
    float s2 = fmaxf(BH_EPS_SIN, s * s);
    float r2 = r * r;
    float a2 = a * a;
    float B = r2 + a2;
    float Sigma = r2 + a2 * c * c;
    float Delta = r2 - 2.0f * M * r + a2;
    float A = (B * B) - a2 * Delta * s2;
    float D = Sigma * Delta;
    float D2 = fmaxf(1e-24f, D * D);
    float s2_theta = 2.0f * s * c;  // d(sin^2)/d(theta) = 2 sin cos

    // Partial derivatives of intermediate quantities
    float Sigma_r = 2.0f * r;
    float Sigma_th = -2.0f * a2 * s * c;
    float Delta_r = 2.0f * (r - M);
    float A_r = 4.0f * r * B - a2 * Delta_r * s2;
    float A_th = -a2 * Delta * s2_theta;
    float D_r = Sigma_r * Delta + Sigma * Delta_r;
    float D_th = Sigma_th * Delta;  // Delta independent of theta

    // g^{tt} = -A/D  =>  d/dx(-A/D) = -(A_x D - A D_x)/D^2
    gtt_r = -(A_r * D - A * D_r) / D2;
    gtt_th = -(A_th * D - A * D_th) / D2;

    // g^{t phi} = -2aMr/D
    float N_tphi = 2.0f * a * M * r;
    float N_tphi_r = 2.0f * a * M;
    gtphi_r = -(N_tphi_r * D - N_tphi * D_r) / D2;
    gtphi_th = -(0.0f * D - N_tphi * D_th) / D2;  // N_tphi independent of theta

    // g^{rr} = Delta/Sigma
    grr_r = (Delta_r * Sigma - Delta * Sigma_r) / (Sigma * Sigma);
    grr_th = -(Delta * Sigma_th) / (Sigma * Sigma);

    // g^{theta theta} = 1/Sigma
    gthth_r = -Sigma_r / (Sigma * Sigma);
    gthth_th = -Sigma_th / (Sigma * Sigma);

    // g^{phi phi} = (Delta - a^2 sin^2)/(Delta Sigma sin^2)
    float N = Delta - a2 * s2;
    float N_r = Delta_r;
    float N_th = -a2 * s2_theta;
    float Den = Delta * Sigma * s2;
    float Den_r = Delta_r * Sigma * s2 + Delta * Sigma_r * s2;
    float Den_th = Delta * Sigma_th * s2 + Delta * Sigma * s2_theta;
    float Den2 = fmaxf(1e-24f, Den * Den);
    gphiphi_r = (N_r * Den - N * Den_r) / Den2;
    gphiphi_th = (N_th * Den - N * Den_th) / Den2;
}

/* ============================================================================
 * HAMILTONIAN (FP32)
 * ============================================================================
 */

/**
 * @brief Compute the Hamiltonian for a geodesic state in Kerr spacetime.
 *
 * Evaluates H = (1/2) g^{mu nu} p_mu p_nu including the off-diagonal t-phi term:
 *
 *   H = (1/2) [g^{tt} p_t^2 + 2 g^{t phi} p_t p_phi + g^{phi phi} p_phi^2
 *              + g^{rr} p_r^2 + g^{theta theta} p_theta^2]
 *
 * For a null geodesic, H should be zero.
 *
 * @param s Geodesic state with position and covariant momenta.
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @return Hamiltonian value (should be ~0 for null geodesics).
 */
__host__ __device__ inline float hamiltonian_kerr(const GeodesicState& s, float M, float a) {
    float gtt, gtphi, gphiphi, grr, gthth;
    kerr_blocks_contra(M, a, s.r, s.theta, gtt, gtphi, gphiphi, grr, gthth);

    BhKleinSum<float> sum;
    sum.add(gtt * s.pt * s.pt);
    sum.add(2.0f * gtphi * s.pt * s.pphi);
    sum.add(gphiphi * s.pphi * s.pphi);
    sum.add(grr * s.pr * s.pr);
    sum.add(gthth * s.ptheta * s.ptheta);
    float H = 0.5f * sum.result();
    return H;
}

/* ============================================================================
 * GEODESIC DERIVATIVES AND INTEGRATOR (FP32)
 * ============================================================================
 */

/**
 * @brief Compute geodesic derivatives in Kerr spacetime using Hamilton's equations.
 *
 * Position derivatives (velocity):
 *   dt/d(lambda) = g^{tt} p_t + g^{t phi} p_phi
 *   dr/d(lambda) = g^{rr} p_r
 *   d(theta)/d(lambda) = g^{theta theta} p_theta
 *   d(phi)/d(lambda) = g^{t phi} p_t + g^{phi phi} p_phi
 *
 * Momentum derivatives:
 *   dp_t/d(lambda) = 0  (stationarity)
 *   dp_phi/d(lambda) = 0  (axisymmetry)
 *   dp_r/d(lambda) = -(1/2) sum_{ab} (d g^{ab}/dr) p_a p_b
 *   dp_theta/d(lambda) = -(1/2) sum_{ab} (d g^{ab}/d(theta)) p_a p_b
 *
 * @param st Input geodesic state.
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param[out] d Output derivatives.
 *
 * @note Device-only function.
 * @note Returns zero derivatives if r <= r_+ + 1e-3 (near horizon).
 */
__device__ inline void computeGeodesicDerivativesKerr(const GeodesicState& st, float M, float a,
                                                      GeodesicState& d) {
    float r = st.r;
    float th = st.theta;

    // Outer horizon radius r_+ = M + sqrt(M^2 - a^2)
    float disc = fmaxf(0.0f, M * M - a * a);
    float r_plus = M + sqrtf(disc);
    if (r <= r_plus + 1e-3f || r <= 1e-6f) {
        d = GeodesicState();
        return;
    }

    // Get metric and derivatives
    float gtt, gtphi, gphiphi, grr, gthth;
    kerr_blocks_contra(M, a, r, th, gtt, gtphi, gphiphi, grr, gthth);

    float gtt_r, gtphi_r, gphiphi_r, grr_r, gthth_r;
    float gtt_th, gtphi_th, gphiphi_th, grr_th, gthth_th;
    kerr_blocks_contra_derivs(M, a, r, th,
                              gtt_r, gtphi_r, gphiphi_r, grr_r, gthth_r,
                              gtt_th, gtphi_th, gphiphi_th, grr_th, gthth_th);

    // Position derivatives: dx^mu/d(lambda) = g^{mu nu} p_nu
    d.t     = gtt   * st.pt + gtphi   * st.pphi;
    d.r     = grr   * st.pr;
    d.theta = gthth * st.ptheta;
    d.phi   = gtphi * st.pt + gphiphi * st.pphi;

    // Momentum derivatives: dp_mu/d(lambda) = -(1/2) (d g^{ab}/dx^mu) p_a p_b
    d.pt = 0.0f;    // Stationarity (metric independent of t)
    d.pphi = 0.0f;  // Axisymmetry (metric independent of phi)

    BhKleinSum<float> sum_r;
    sum_r.add(gtt_r * st.pt * st.pt);
    sum_r.add(2.0f * gtphi_r * st.pt * st.pphi);
    sum_r.add(gphiphi_r * st.pphi * st.pphi);
    sum_r.add(grr_r * st.pr * st.pr);
    sum_r.add(gthth_r * st.ptheta * st.ptheta);
    float S_r = sum_r.result();

    BhKleinSum<float> sum_th;
    sum_th.add(gtt_th * st.pt * st.pt);
    sum_th.add(2.0f * gtphi_th * st.pt * st.pphi);
    sum_th.add(gphiphi_th * st.pphi * st.pphi);
    sum_th.add(grr_th * st.pr * st.pr);
    sum_th.add(gthth_th * st.ptheta * st.ptheta);
    float S_th = sum_th.result();

    d.pr = -0.5f * S_r;
    d.ptheta = -0.5f * S_th;
}

/**
 * @brief Perform one RK4 step for Kerr geodesic integration (FP32).
 *
 * @param[in,out] st Geodesic state to advance.
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param h Step size in affine parameter.
 * @return true if integration can continue, false if terminated (horizon/pole).
 *
 * @note Device-only function.
 */
__device__ inline bool integrateGeodesicKerr(GeodesicState& st, float M, float a, float h) {
    GeodesicState k1, k2, k3, k4, tmp;

    computeGeodesicDerivativesKerr(st, M, a, k1);

    tmp.t = st.t + 0.5f*h*k1.t; tmp.r = st.r + 0.5f*h*k1.r;
    tmp.theta = st.theta + 0.5f*h*k1.theta; tmp.phi = st.phi + 0.5f*h*k1.phi;
    tmp.pt = st.pt + 0.5f*h*k1.pt; tmp.pr = st.pr + 0.5f*h*k1.pr;
    tmp.ptheta = st.ptheta + 0.5f*h*k1.ptheta; tmp.pphi = st.pphi + 0.5f*h*k1.pphi;

    computeGeodesicDerivativesKerr(tmp, M, a, k2);

    tmp.t = st.t + 0.5f*h*k2.t; tmp.r = st.r + 0.5f*h*k2.r;
    tmp.theta = st.theta + 0.5f*h*k2.theta; tmp.phi = st.phi + 0.5f*h*k2.phi;
    tmp.pt = st.pt + 0.5f*h*k2.pt; tmp.pr = st.pr + 0.5f*h*k2.pr;
    tmp.ptheta = st.ptheta + 0.5f*h*k2.ptheta; tmp.pphi = st.pphi + 0.5f*h*k2.pphi;

    computeGeodesicDerivativesKerr(tmp, M, a, k3);

    tmp.t = st.t + h*k3.t; tmp.r = st.r + h*k3.r;
    tmp.theta = st.theta + h*k3.theta; tmp.phi = st.phi + h*k3.phi;
    tmp.pt = st.pt + h*k3.pt; tmp.pr = st.pr + h*k3.pr;
    tmp.ptheta = st.ptheta + h*k3.ptheta; tmp.pphi = st.pphi + h*k3.pphi;

    computeGeodesicDerivativesKerr(tmp, M, a, k4);

    float h6 = h / 6.0f;
    st.t += h6 * bh_rk4_sum(k1.t, k2.t, k3.t, k4.t);
    st.r += h6 * bh_rk4_sum(k1.r, k2.r, k3.r, k4.r);
    st.theta += h6 * bh_rk4_sum(k1.theta, k2.theta, k3.theta, k4.theta);
    st.phi += h6 * bh_rk4_sum(k1.phi, k2.phi, k3.phi, k4.phi);
    st.pt += h6 * bh_rk4_sum(k1.pt, k2.pt, k3.pt, k4.pt);
    st.pr += h6 * bh_rk4_sum(k1.pr, k2.pr, k3.pr, k4.pr);
    st.ptheta += h6 * bh_rk4_sum(k1.ptheta, k2.ptheta, k3.ptheta, k4.ptheta);
    st.pphi += h6 * bh_rk4_sum(k1.pphi, k2.pphi, k3.pphi, k4.pphi);

    // Termination check
    float disc = fmaxf(0.0f, M*M - a*a);
    float r_plus = M + sqrtf(disc);
    return (st.r > r_plus + 1e-3f && st.theta > 1e-3f && st.theta < (float)BH_PI - 1e-3f);
}

/* ============================================================================
 * DOPPLER FACTOR (FP32)
 * ============================================================================
 */

/**
 * @brief Compute the Doppler g-factor for emission from a Keplerian disk.
 *
 * The g-factor relates observed and emitted specific intensities:
 *   I_obs = g^3 * I_em  (for optically thick emission)
 *   I_obs = g^4 * I_em  (for optically thin emission)
 *
 * This function computes g = E_obs / E_em where:
 * - E_obs is the photon energy the viewer measures
 * - E_em = -k_mu u^mu (photon energy in emitter frame)
 * - u^mu is the 4-velocity of matter on a prograde circular Keplerian orbit
 *
 * @param st Geodesic state at the emission point (must be at theta = pi/2).
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param E_obs Photon energy the viewer measures: 1 for both cameras in this file, -p_t for a viewer at infinity.
 * @return Doppler factor g >= 0.
 *
 * @note Assumes equatorial emission (theta = pi/2).
 * @note Uses prograde Keplerian angular velocity Omega = 1/(a + r^{3/2}/sqrt(M)).
 */
__device__ inline float doppler_g_general(const GeodesicState& st, float M, float a, float E_obs) {
    float r = st.r;
    float th = (float)BH_PI * 0.5f;  // Evaluate at disk plane

    float g_tt, g_tphi, g_phiphi, g_rr, g_thth;
    kerr_blocks_cov(M, a, r, th, g_tt, g_tphi, g_phiphi, g_rr, g_thth);

    // Prograde Keplerian angular velocity in BL coordinates
    float r_over_M = r / fmaxf(BH_EPS, M);
    float Omega = 1.0f / (a / fmaxf(BH_EPS, M) + powf(fmaxf(1.0f, r_over_M), 1.5f)) / fmaxf(BH_EPS, M);

    // Normalization: u_mu u^mu = -1 => u^t = 1/sqrt(-g_tt - 2*g_tphi*Omega - g_phiphi*Omega^2)
    BhKleinSum<float> denom_sum;
    denom_sum.add(g_tt);
    denom_sum.add(2.0f * g_tphi * Omega);
    denom_sum.add(g_phiphi * Omega * Omega);
    float denom = -denom_sum.result();
    float u_t = rsqrtf(fmaxf(BH_EPS, denom));
    float u_phi = Omega * u_t;

    // g = E_obs / E_em = E_obs / (-k_mu u^mu)
    BhKleinSum<float> k_u_sum;
    k_u_sum.add(st.pt * u_t);
    k_u_sum.add(st.pphi * u_phi);
    float k_u = -k_u_sum.result();
    float g = E_obs / fmaxf(1e-9f, k_u);

    return fmaxf(0.0f, g);
}

/* ============================================================================
 * DOUBLE PRECISION (FP64) SECTION
 * ============================================================================
 * The following provides double-precision versions of the geodesic integration
 * routines for high-accuracy work, validation, and rays near critical parameters.
 * ============================================================================
 */

#pragma region FP64_geodesics

/**
 * @brief Double-precision geodesic state.
 *
 * Equivalent to GeodesicState but using double precision for improved
 * accuracy in long integrations or near critical impact parameters.
 */
struct GeodesicStateD {
    double t, r, theta, phi;           ///< Position coordinates
    double pt, pr, ptheta, pphi;       ///< Covariant 4-momentum
};

// Evaluate Delta in the same coordinates for the camera and the initial
// radial velocity. Near extremality both terms can be much smaller than r^2.
__host__ __device__ inline double kerr_delta_d(double M, double a, double r) {
    const double x = r - M;
    return fma(x, x, -(M - a) * (M + a));
}

/**
 * @brief Compute covariant Kerr metric components (double precision).
 *
 * Returns the non-zero covariant metric components g_{mu nu} in double precision.
 *
 * @param M Black hole mass.
 * @param a Spin parameter (a = J/M, |a| <= M).
 * @param r Radial coordinate.
 * @param th Polar angle theta in radians.
 * @param[out] g_tt Covariant tt component.
 * @param[out] g_tphi Covariant t-phi component (off-diagonal).
 * @param[out] g_phiphi Covariant phi-phi component.
 * @param[out] g_rr Covariant rr component.
 * @param[out] g_thth Covariant theta-theta component.
 *
 * @note Protected against Delta = 0 (horizon) with BH_EPS_D floor.
 */
__device__ __host__ inline void kerr_blocks_cov_d(double M, double a, double r, double th,
                                                  double& g_tt, double& g_tphi, double& g_phiphi,
                                                  double& g_rr, double& g_thth) {
    double ct = cos(th);
    double st = sin(th);
    double st2 = st * st;
    double r2 = r * r;
    double a2 = a * a;
    double Sigma = r2 + a2 * ct * ct;
    double Delta = kerr_delta_d(M, a, r);
    double A = (r2 + a2) * (r2 + a2) - a2 * Delta * st2;

    g_tt     = -(1.0 - 2.0 * M * r / fmax(BH_EPS_D, Sigma));
    g_tphi   = -2.0 * M * a * r * st2 / fmax(BH_EPS_D, Sigma);
    g_phiphi = A * st2 / fmax(BH_EPS_D, Sigma);
    g_rr     = Sigma / fmax(BH_EPS_D, Delta);
    g_thth   = Sigma;
}

/**
 * @brief Compute contravariant Kerr metric components (double precision).
 *
 * @see kerr_blocks_contra for parameter documentation.
 * @note Protected against singularities at horizon (Delta=0) and poles (sin(theta)=0).
 */
__device__ __host__ inline void kerr_blocks_contra_d(double M, double a, double r, double th,
                                                    double& gtt, double& gtphi, double& gphiphi,
                                                    double& grr, double& gthth) {
    double ct = cos(th);
    double st = sin(th);
    double st2 = fmax(BH_EPS_SIN_D, st * st);
    double r2 = r*r;
    double a2 = a*a;
    double Sigma = fmax(BH_EPS_D, r2 + a2 * ct*ct);
    double Delta = kerr_delta_d(M, a, r);
    double A = (r2 + a2)*(r2 + a2) - a2 * Delta * st2;

    grr     = fmax(BH_EPS_D, Delta) / Sigma;
    gthth   = 1.0 / Sigma;
    gtt     = -A / fmax(BH_EPS_D, Sigma * Delta);
    gtphi   = -2.0 * M * a * r / fmax(BH_EPS_D, Sigma * Delta);
    gphiphi = (Delta - a2 * st2) / fmax(BH_EPS_D, Sigma * Delta * st2);
}

/**
 * @brief Compute analytic metric derivatives (double precision).
 *
 * @see kerr_blocks_contra_derivs for parameter documentation.
 */
__device__ __host__ inline void kerr_blocks_contra_derivs_d(double M, double a, double r, double th,
                                                           double& gtt_r, double& gtphi_r, double& gphiphi_r,
                                                           double& grr_r, double& gthth_r,
                                                           double& gtt_th, double& gtphi_th, double& gphiphi_th,
                                                           double& grr_th, double& gthth_th) {
    double s = sin(th), c = cos(th);
    double s2 = (s*s > 1e-30 ? s*s : 1e-30);
    double r2 = r*r;
    double a2 = a*a;
    double B = r2 + a2;
    double Sigma = r2 + a2 * c*c;
    double Delta = kerr_delta_d(M, a, r);
    double A = (B*B) - a2 * Delta * s2;
    double D = Sigma * Delta;
    double D2 = D*D + 1e-48;
    double s2_th = 2.0 * s * c;

    double Sigma_r = 2.0 * r;
    double Sigma_th = -2.0 * a2 * s * c;
    double Delta_r = 2.0 * (r - M);
    double A_r = 4.0 * r * B - a2 * Delta_r * s2;
    double A_th = -a2 * Delta * s2_th;
    double D_r = Sigma_r * Delta + Sigma * Delta_r;
    double D_th = Sigma_th * Delta;

    gtt_r = -(A_r * D - A * D_r) / D2;
    gtt_th = -(A_th * D - A * D_th) / D2;

    double Nt = 2.0 * M * a * r;
    double Nt_r = 2.0 * M * a;
    gtphi_r = -(Nt_r * D - Nt * D_r) / D2;
    gtphi_th = -(0.0 * D - Nt * D_th) / D2;

    grr_r = (Delta_r * Sigma - Delta * Sigma_r) / (Sigma * Sigma);
    grr_th = -(Delta * Sigma_th) / (Sigma * Sigma);
    gthth_r = -Sigma_r / (Sigma * Sigma);
    gthth_th = -Sigma_th / (Sigma * Sigma);

    double N = Delta - a2 * s2;
    double N_r = Delta_r;
    double N_th = -a2 * s2_th;
    double Den = Delta * Sigma * s2 + 1e-48;
    double Den_r = Delta_r * Sigma * s2 + Delta * Sigma_r * s2;
    double Den_th = Delta * Sigma_th * s2 + Delta * Sigma * s2_th;
    double Den2 = Den * Den + 1e-48;

    gphiphi_r = (N_r * Den - N * Den_r) / Den2;
    gphiphi_th = (N_th * Den - N * Den_th) / Den2;
}

/**
 * @brief Compute geodesic derivatives (double precision).
 *
 * @see computeGeodesicDerivativesKerr for parameter documentation.
 */
__device__ inline void computeGeodesicDerivativesKerrD(const GeodesicStateD& st, double M, double a,
                                                       GeodesicStateD& d) {
    double r = st.r;
    double th = st.theta;

    double disc = M*M - a*a;
    if (disc < 0.0) disc = 0.0;
    double r_plus = M + sqrt(disc);
    if (r <= r_plus + 1e-12 || r <= 1e-12) {
        d = GeodesicStateD();
        return;
    }

    double gtt, gtphi, gphiphi, grr, gthth;
    kerr_blocks_contra_d(M, a, r, th, gtt, gtphi, gphiphi, grr, gthth);

    double gtt_r, gtphi_r, gphiphi_r, grr_r, gthth_r;
    double gtt_th, gtphi_th, gphiphi_th, grr_th, gthth_th;
    kerr_blocks_contra_derivs_d(M, a, r, th,
                                gtt_r, gtphi_r, gphiphi_r, grr_r, gthth_r,
                                gtt_th, gtphi_th, gphiphi_th, grr_th, gthth_th);

    d.t     = gtt   * st.pt + gtphi   * st.pphi;
    d.r     = grr   * st.pr;
    d.theta = gthth * st.ptheta;
    d.phi   = gtphi * st.pt + gphiphi * st.pphi;

    d.pt = 0.0;
    d.pphi = 0.0;

    BhKleinSum<double> sum_r;
    sum_r.add(gtt_r * st.pt * st.pt);
    sum_r.add(2.0 * gtphi_r * st.pt * st.pphi);
    sum_r.add(gphiphi_r * st.pphi * st.pphi);
    sum_r.add(grr_r * st.pr * st.pr);
    sum_r.add(gthth_r * st.ptheta * st.ptheta);
    double S_r = sum_r.result();

    BhKleinSum<double> sum_th;
    sum_th.add(gtt_th * st.pt * st.pt);
    sum_th.add(2.0 * gtphi_th * st.pt * st.pphi);
    sum_th.add(gphiphi_th * st.pphi * st.pphi);
    sum_th.add(grr_th * st.pr * st.pr);
    sum_th.add(gthth_th * st.ptheta * st.ptheta);
    double S_th = sum_th.result();

    d.pr = -0.5 * S_r;
    d.ptheta = -0.5 * S_th;
}

/**
 * @brief Fixed-step RK4 integrator (double precision).
 *
 * @see integrateGeodesicKerr for parameter documentation.
 */
__device__ inline bool integrateGeodesicKerrD(GeodesicStateD& st, double M, double a, double h) {
    GeodesicStateD k1, k2, k3, k4, tmp;

    computeGeodesicDerivativesKerrD(st, M, a, k1);

    tmp.t = st.t + 0.5*h*k1.t; tmp.r = st.r + 0.5*h*k1.r;
    tmp.theta = st.theta + 0.5*h*k1.theta; tmp.phi = st.phi + 0.5*h*k1.phi;
    tmp.pt = st.pt + 0.5*h*k1.pt; tmp.pr = st.pr + 0.5*h*k1.pr;
    tmp.ptheta = st.ptheta + 0.5*h*k1.ptheta; tmp.pphi = st.pphi + 0.5*h*k1.pphi;

    computeGeodesicDerivativesKerrD(tmp, M, a, k2);

    tmp.t = st.t + 0.5*h*k2.t; tmp.r = st.r + 0.5*h*k2.r;
    tmp.theta = st.theta + 0.5*h*k2.theta; tmp.phi = st.phi + 0.5*h*k2.phi;
    tmp.pt = st.pt + 0.5*h*k2.pt; tmp.pr = st.pr + 0.5*h*k2.pr;
    tmp.ptheta = st.ptheta + 0.5*h*k2.ptheta; tmp.pphi = st.pphi + 0.5*h*k2.pphi;

    computeGeodesicDerivativesKerrD(tmp, M, a, k3);

    tmp.t = st.t + h*k3.t; tmp.r = st.r + h*k3.r;
    tmp.theta = st.theta + h*k3.theta; tmp.phi = st.phi + h*k3.phi;
    tmp.pt = st.pt + h*k3.pt; tmp.pr = st.pr + h*k3.pr;
    tmp.ptheta = st.ptheta + h*k3.ptheta; tmp.pphi = st.pphi + h*k3.pphi;

    computeGeodesicDerivativesKerrD(tmp, M, a, k4);

    double h6 = h / 6.0;
    st.t += h6 * bh_rk4_sum(k1.t, k2.t, k3.t, k4.t);
    st.r += h6 * bh_rk4_sum(k1.r, k2.r, k3.r, k4.r);
    st.theta += h6 * bh_rk4_sum(k1.theta, k2.theta, k3.theta, k4.theta);
    st.phi += h6 * bh_rk4_sum(k1.phi, k2.phi, k3.phi, k4.phi);
    st.pt += h6 * bh_rk4_sum(k1.pt, k2.pt, k3.pt, k4.pt);
    st.pr += h6 * bh_rk4_sum(k1.pr, k2.pr, k3.pr, k4.pr);
    st.ptheta += h6 * bh_rk4_sum(k1.ptheta, k2.ptheta, k3.ptheta, k4.ptheta);
    st.pphi += h6 * bh_rk4_sum(k1.pphi, k2.pphi, k3.pphi, k4.pphi);

    double disc = M*M - a*a;
    if (disc < 0.0) disc = 0.0;
    double r_plus = M + sqrt(disc);
    return (st.r > r_plus + 1e-9 && st.theta > 1e-9 && st.theta < BH_PI_D - 1e-9);
}

// At a pole all meridians meet. Express the full transverse momentum in
// the meridian of this ray so its sky direction survives even though Lz = 0.
__host__ __device__ inline GeodesicStateD kerr_polar_ray(double M, double a, double r,
                                                         double theta, double phi,
                                                         double nr, double nth, double nphi) {
    const double sigma = r*r + a*a;
    const double lapse = sqrt(kerr_delta_d(M, a, r) / sigma);
    const double meridian = phi + atan2(theta == 0.0 ? nphi : -nphi, nth);
    return {0.0, r, theta, meridian, -lapse, nr / lapse, sqrt(sigma) * hypot(nth, nphi), 0.0};
}

/**
 * @brief Initialize a ray from a static observer camera in Kerr spacetime.
 *
 * Constructs the geodesic state of a photon at a camera at (r_cam, theta_cam, phi_cam),
 * travelling in the local direction (n_r, n_theta, n_phi).
 *
 * The static observer has 4-velocity u^mu proportional to the timelike Killing
 * vector (1, 0, 0, 0). This observer is only valid outside the ergosphere
 * where g_{tt} < 0.
 *
 * An orthonormal tetrad is constructed and the local direction components
 * are transformed to covariant 4-momentum.
 *
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param r_cam Camera radial position.
 * @param theta_cam Camera polar angle.
 * @param phi_cam Camera azimuthal angle.
 * @param n_r Local radial direction component (positive for a photon leaving the hole).
 * @param n_theta Local polar direction component, toward +theta.
 * @param n_phi Local azimuthal direction component, toward +phi.
 * @return Initialized GeodesicStateD ready for integration.
 *
 * @warning Only valid outside the ergosphere. Use kerr_static_timelike() to check.
 * @see init_ray_from_camera_zamo_d for ZAMO camera (valid inside ergosphere).
 */
__device__ __host__ inline GeodesicStateD init_ray_from_camera_general_d(double M, double a,
                                                                        double r_cam,
                                                                        double theta_cam,
                                                                        double phi_cam,
                                                                        double n_r, double n_theta, double n_phi) {
    if (theta_cam == 0.0 || theta_cam == BH_PI_D)
        return kerr_polar_ray(M, a, r_cam, theta_cam, phi_cam, n_r, n_theta, n_phi);

    double gtt, gtp, gpp, grr, gthth;
    kerr_blocks_cov_d(M, a, r_cam, theta_cam, gtt, gtp, gpp, grr, gthth);
    // Lower the tetrad analytically. The spatial basis is orthogonal to
    // the static observer, so p_t is independent of the viewing direction.
    const double energy = sqrt(-gtt);
    const double L = gtp / energy + n_phi * sqrt(gpp - gtp * gtp / gtt);
    return {0.0, r_cam, theta_cam, phi_cam, -energy,
            n_r * sqrt(grr), n_theta * sqrt(gthth), L};
}

/**
 * @brief Compute Doppler g-factor (double precision).
 *
 * @see doppler_g_general for parameter documentation.
 */
__device__ inline double doppler_g_general_d(const GeodesicStateD& st, double M, double a, double E_obs) {
    double r = st.r;
    double th = BH_PI_D * 0.5;

    // Use true FP64 metric
    double g_tt, g_tphi, g_phiphi, g_rr, g_thth;
    kerr_blocks_cov_d(M, a, r, th, g_tt, g_tphi, g_phiphi, g_rr, g_thth);

    // Prograde Keplerian angular velocity with consistent floor values
    double M_safe = fmax(BH_EPS_D, M);
    double r_over_M = r / M_safe;
    double Omega = 1.0 / (a / M_safe + pow(fmax(1.0, r_over_M), 1.5)) / M_safe;

    BhKleinSum<double> denom_sum;
    denom_sum.add(g_tt);
    denom_sum.add(2.0 * g_tphi * Omega);
    denom_sum.add(g_phiphi * Omega * Omega);
    double denom = -denom_sum.result();
    double u_t = rsqrt(denom > 1e-24 ? denom : 1e-24);
    double u_phi = Omega * u_t;

    BhKleinSum<double> k_u_sum;
    k_u_sum.add(st.pt * u_t);
    k_u_sum.add(st.pphi * u_phi);
    double k_u = -k_u_sum.result();
    double g = E_obs / (k_u > 1e-18 ? k_u : 1e-18);

    return g > 0.0 ? g : 0.0;
}

/**
 * @brief Radius of the innermost stable circular orbit, where a disk of gas ends.
 *
 * Gas closer in than this falls into the hole. The disk circles toward +phi, so for a > 0 the hole
 * turns with it and lets it come closer: r = 9 M at a = -M, 6 M without spin and M at a = M.
 *
 * @param M Black hole mass.
 * @param a Spin parameter (|a| < M).
 *
 * @see Bardeen, Press, Teukolsky (1972), Rotating black holes, eq. (2.21).
 */
__device__ __host__ inline double kerr_isco(double M, double a) {
    const double x = a / M;
    const double z1 = 1.0 + cbrt(1.0 - x * x) * (cbrt(1.0 + x) + cbrt(1.0 - x));
    const double z2 = sqrt(3.0 * x * x + z1 * z1);
    // Without spin z1 is 3, and rounding may put it just above
    return M * (3.0 + z2 - copysign(sqrt(fmax(0.0, 3.0 - z1) * (3.0 + z1 + 2.0 * z2)), x));
}

/**
 * @brief Check if a static observer is timelike at given position.
 *
 * A static observer (worldline along the timelike Killing vector) exists
 * only where g_{tt} < 0. Inside the ergosphere, g_{tt} >= 0 and static
 * observers cannot exist.
 *
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param r Radial coordinate.
 * @param th Polar angle theta.
 * @return true if a static observer can be normalized outside the ergosphere.
 *
 * @note Use this to validate camera placement before calling
 *       init_ray_from_camera_general_d(). If false, use ZAMO camera instead.
 */
__device__ __host__ inline bool kerr_static_timelike(double M, double a, double r, double th) {
    double g_tt, g_tphi, g_phiphi, g_rr, g_thth;
    kerr_blocks_cov_d(M, a, r, th, g_tt, g_tphi, g_phiphi, g_rr, g_thth);
    // At the static limit the time basis is null. Allow for roundoff in g_tt.
    return g_tt < -BH_EPS_D;
}

/**
 * @brief Initialize ray from ZAMO (Zero Angular Momentum Observer) camera.
 *
 * ZAMOs have zero angular momentum (L = 0) and are dragged along by the
 * black hole's rotation. They exist everywhere outside the horizon, including
 * inside the ergosphere where static observers cannot exist.
 *
 * The ZAMO 4-velocity is:
 *   u^t = 1/alpha
 *   u^phi = omega/alpha
 * where alpha is the lapse and omega is the frame-dragging angular velocity.
 *
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param r_cam Camera radial position.
 * @param theta_cam Camera polar angle.
 * @param phi_cam Camera azimuthal angle.
 * @param n_r Local radial direction component.
 * @param n_theta Local polar direction component.
 * @param n_phi Local azimuthal direction component.
 * @return Initialized GeodesicStateD ready for integration.
 *
 * @note Valid inside and outside the ergosphere.
 */
__device__ __host__ inline GeodesicStateD init_ray_from_camera_zamo_d(double M, double a,
                                                                     double r_cam,
                                                                     double theta_cam,
                                                                     double phi_cam,
                                                                     double n_r, double n_theta, double n_phi) {
    if (theta_cam == 0.0 || theta_cam == BH_PI_D)
        return kerr_polar_ray(M, a, r_cam, theta_cam, phi_cam, n_r, n_theta, n_phi);

    const double c = cos(theta_cam), s = sin(theta_cam);
    const double r2 = r_cam * r_cam, a2 = a * a;
    const double sigma = r2 + a2 * c * c;
    const double delta = kerr_delta_d(M, a, r_cam);
    const double A = (r2 + a2) * (r2 + a2) - a2 * delta * s * s;
    const double lapse = sqrt(delta * sigma / A);
    const double omega = 2.0 * M * a * r_cam / A;

    // In the ZAMO frame the measured energy is (E - omega L) / lapse = 1.
    // Use the covariant basis directly. Sigma/A tends to zero as 1/r^2
    // at large distance and must not be clamped to a fixed epsilon.
    const double L = n_phi * s * sqrt(A / sigma);
    return {0.0, r_cam, theta_cam, phi_cam, -lapse - omega * L,
            n_r * sqrt(sigma / delta), n_theta * sqrt(sigma), L};
}

/* ============================================================================
 * ADAPTIVE RK4 INTEGRATOR (FP64)
 * ============================================================================
 */

/**
 * @brief Perform a single RK4 step (helper for adaptive integration).
 *
 * Takes one RK4 step of size h and returns the result in s_out.
 * Also checks termination conditions.
 *
 * @param s Input state (not modified).
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param h Step size.
 * @param[out] s_out Output state after step.
 * @return true if integration can continue, false if terminated.
 */
__device__ inline bool rk4_step_d(const GeodesicStateD& s, double M, double a, double h, GeodesicStateD& s_out) {
    const double horizon = M + sqrt(M*M - a*a);
    auto in_chart = [=](const GeodesicStateD& point) {
        return point.r > horizon + 1e-12 && point.theta > 1e-9 && point.theta < BH_PI_D - 1e-9;
    };
    if (!in_chart(s)) return false;
    auto deriv = [&](const GeodesicStateD& st, GeodesicStateD& d) {
        computeGeodesicDerivativesKerrD(st, M, a, d);
    };

    GeodesicStateD k1, k2, k3, k4, tmp, st = s;

    deriv(st, k1);

    tmp.t = st.t + 0.5*h*k1.t; tmp.r = st.r + 0.5*h*k1.r;
    tmp.theta = st.theta + 0.5*h*k1.theta; tmp.phi = st.phi + 0.5*h*k1.phi;
    tmp.pt = st.pt + 0.5*h*k1.pt; tmp.pr = st.pr + 0.5*h*k1.pr;
    tmp.ptheta = st.ptheta + 0.5*h*k1.ptheta; tmp.pphi = st.pphi + 0.5*h*k1.pphi;

    if (!in_chart(tmp)) return false;
    deriv(tmp, k2);

    tmp.t = st.t + 0.5*h*k2.t; tmp.r = st.r + 0.5*h*k2.r;
    tmp.theta = st.theta + 0.5*h*k2.theta; tmp.phi = st.phi + 0.5*h*k2.phi;
    tmp.pt = st.pt + 0.5*h*k2.pt; tmp.pr = st.pr + 0.5*h*k2.pr;
    tmp.ptheta = st.ptheta + 0.5*h*k2.ptheta; tmp.pphi = st.pphi + 0.5*h*k2.pphi;

    if (!in_chart(tmp)) return false;
    deriv(tmp, k3);

    tmp.t = st.t + h*k3.t; tmp.r = st.r + h*k3.r;
    tmp.theta = st.theta + h*k3.theta; tmp.phi = st.phi + h*k3.phi;
    tmp.pt = st.pt + h*k3.pt; tmp.pr = st.pr + h*k3.pr;
    tmp.ptheta = st.ptheta + h*k3.ptheta; tmp.pphi = st.pphi + h*k3.pphi;

    if (!in_chart(tmp)) return false;
    deriv(tmp, k4);

    double h6 = h / 6.0;
    s_out = st;
    s_out.t += h6 * bh_rk4_sum(k1.t, k2.t, k3.t, k4.t);
    s_out.r += h6 * bh_rk4_sum(k1.r, k2.r, k3.r, k4.r);
    s_out.theta += h6 * bh_rk4_sum(k1.theta, k2.theta, k3.theta, k4.theta);
    s_out.phi += h6 * bh_rk4_sum(k1.phi, k2.phi, k3.phi, k4.phi);
    s_out.pt += h6 * bh_rk4_sum(k1.pt, k2.pt, k3.pt, k4.pt);
    s_out.pr += h6 * bh_rk4_sum(k1.pr, k2.pr, k3.pr, k4.pr);
    s_out.ptheta += h6 * bh_rk4_sum(k1.ptheta, k2.ptheta, k3.ptheta, k4.ptheta);
    s_out.pphi += h6 * bh_rk4_sum(k1.pphi, k2.pphi, k3.pphi, k4.pphi);

    return in_chart(s_out);
}

/**
 * @brief Perform one adaptive RK4 step using step-doubling error estimation.
 *
 * Estimates the local truncation error by comparing:
 * - One step of size h
 * - Two steps of size h/2
 *
 * If the error is within tolerance, accepts the step and suggests a factor
 * to increase h for the next step. If the error is too large, shrinks h
 * and returns 0 to indicate rejection.
 *
 * Error tolerance: |y_full - y_half| <= abs_tol + rel_tol * max(|y_full|, |y_half|)
 *
 * @param[in,out] s Geodesic state. Updated to the new state if step accepted.
 * @param M Black hole mass.
 * @param a Spin parameter.
 * @param[in,out] h Step size. May be reduced on rejection.
 * @param rel_tol Relative tolerance (default: BH_RK_REL_TOL = 1e-10).
 * @param abs_tol Absolute tolerance (default: BH_RK_ABS_TOL = 1e-12).
 * @return Factor to multiply h for next step (>0 if accepted, 0 if rejected).
 *
 * @note On acceptance, s is updated to the more accurate half-step result.
 * @note On rejection, s is unchanged but h is reduced.
 */
__device__ inline double rk4_adaptive_step_d(GeodesicStateD& s, double M, double a, double& h,
                                             double rel_tol = BH_RK_REL_TOL, double abs_tol = BH_RK_ABS_TOL) {
    // Compute full step and two half-steps
    GeodesicStateD s_full, s_half1, s_half2;
    const double h2 = 0.5 * h;
    // Never evaluate another stage from a rejected point.
    if (!rk4_step_d(s, M, a, h, s_full) ||
        !rk4_step_d(s, M, a, h2, s_half1) ||
        !rk4_step_d(s_half1, M, a, h2, s_half2)) {
        h *= 0.5;
        return 0.0;  // Reject step - state s is unchanged
    }

    // Compute normalized error for each component
    auto err = [](double a, double b, double scale) {
        return fabs(a - b) / fmax(scale, 1e-30);
    };

    double scale_t = abs_tol + rel_tol * fmax(fabs(s_full.t), fabs(s_half2.t));
    double scale_r = abs_tol + rel_tol * fmax(fabs(s_full.r), fabs(s_half2.r));
    double scale_th = abs_tol + rel_tol * fmax(fabs(s_full.theta), fabs(s_half2.theta));
    double scale_ph = abs_tol + rel_tol * fmax(fabs(s_full.phi), fabs(s_half2.phi));
    double scale_pr = abs_tol + rel_tol * fmax(fabs(s_full.pr), fabs(s_half2.pr));
    double scale_pth = abs_tol + rel_tol * fmax(fabs(s_full.ptheta), fabs(s_half2.ptheta));
    double scale_pph = abs_tol + rel_tol * fmax(fabs(s_full.pphi), fabs(s_half2.pphi));

    // Maximum normalized error across all components
    double e = fmax(
        fmax(err(s_full.r, s_half2.r, scale_r), err(s_full.theta, s_half2.theta, scale_th)),
        fmax(
            fmax(err(s_full.phi, s_half2.phi, scale_ph), err(s_full.pr, s_half2.pr, scale_pr)),
            fmax(err(s_full.ptheta, s_half2.ptheta, scale_pth), err(s_full.pphi, s_half2.pphi, scale_pph))
        )
    );

    e = fmax(e, err(s_full.t, s_half2.t, scale_t));
    // Accept step if error within tolerance
    if (e <= 1.0) {
        s = s_half2;  // Use more accurate result
        // Suggest step increase for next iteration (capped at 2x)
        return fmin(2.0, BH_RK_SAFETY * pow(fmax(1e-12, e), -0.2));
    }

    // Reject step - shrink h and signal rejection
    double fac = fmax(0.1, BH_RK_SAFETY * pow(fmax(1e-12, e), -0.25));
    h *= fac;
    return 0.0;
}

/* ============================================================================
 * PHOTON CAPTURE (closed form)
 * ============================================================================
 */

/**
 * @brief Whether an ingoing photon falls into the hole, decided without integrating.
 *
 * With E = -p_t, L = p_phi and Carter's constant
 *
 *   K = p_theta^2 + (a E sin(theta) - L / sin(theta))^2 ,
 *
 * a photon turns back where K reaches ((r^2 + a^2) E - a L)^2 / Delta. On the way in that ratio
 * is smallest at the spherical photon orbit r = M + x, where x is the only positive root of
 *
 *   x^3 + (a^2 + a L/E - 3 M^2) x - 2 M (M^2 - a^2) = 0 ,
 *
 * and its value there is 4 r^2 Delta E^2 / x^2. So the photon is captured if K is below that
 * value, or if it is already inside that orbit. For a = 0 this is b^2 < 27 M^2. A photon with
 * too much L to reach the horizon at all has x^2 < M^2 - a^2, which makes that value negative.
 *
 * The same constants answer the reverse question, whether an outgoing photon came out of the hole.
 *
 * @param M Black hole mass.
 * @param a Spin parameter (|a| < M).
 * @param r Radius of the photon, outside the horizon.
 * @param theta Polar angle of the photon.
 * @param pt, ptheta, pphi Covariant momentum of the photon.
 *
 * @see Bardeen (1973), Timelike and null geodesics in the Kerr metric.
 */
__device__ __host__ inline bool kerr_photon_captured(double M, double a, double r, double theta,
                                                     double pt, double ptheta, double pphi) {
    const double E = -pt;
    if (E <= 0.0) return true; // possible only inside the ergosphere, and such a photon cannot leave it
    const double s = sin(theta);
    const double k = a * E * s - (s != 0.0 ? pphi / s : 0.0);
    const double K = ptheta * ptheta + k * k;

    const double d2 = M * M - a * a;
    const double p = a * a + a * pphi / E - 3.0 * M * M, q = 2.0 * M * d2;
    double x = cbrt(q) + sqrt(fmax(0.0, -p)); // never below the root, so Newton's method descends to it
    for (int i = 0; i < 10; ++i) x -= ((x * x + p) * x - q) / (3.0 * x * x + p);

    const double r_orbit = M + x;
    return r <= r_orbit || K * x * x < 4.0 * r_orbit * r_orbit * (x * x - d2) * E * E;
}

/* ============================================================================
 * WHERE A PHOTON CAME FROM
 * ============================================================================
 */

// Cartesian direction in the frame before adding the azimuth due to
// frame dragging. Both the disk plane (z = 0) and infinity (w = 0) are
// regular in these variables. A ray can pass through either pole.
template<typename Real>
struct MinoState {
    Real x[4]; // w = 1/r, n_x, n_y, n_z
    Real v[4]; // derivatives with respect to backward Mino time
};

template<typename Real>
struct KerrMotion {
    Real M, a, E, L, A, B, K, C;

    __device__ __host__ KerrMotion(double mass, double spin, const GeodesicStateD& at)
        : M(mass), a(spin), E(-at.pt), L(at.pphi), A(a*E), B(a*(A-L)) {
        const double s = sin(at.theta);
        const double k = -spin * at.pt * s - (s == 0.0 ? 0.0 : at.pphi / s);
        K = Real(at.ptheta * at.ptheta + k*k);
        C = K + A*A - 2*B*E;
    }

    __device__ __host__ MinoState<Real> start(const GeodesicStateD& at) const {
        const double s = at.theta == BH_PI_D ? 0.0 : sin(at.theta);
        const double c = at.theta == BH_PI_D/2 ? 0.0 : cos(at.theta);
        const double cp = cos(at.phi), sp = sin(at.phi);
        const double w = 1.0 / at.r, up = -at.ptheta;
        const double along = s == 0.0 ? 0.0 : -at.pphi / s;
        const double dw = kerr_delta_d(M, a, at.r) * w * w * at.pr;
        return {{Real(w), Real(s*cp), Real(s*sp), Real(c)},
                {Real(dw), Real(c*cp*up - sp*along), Real(c*sp*up + cp*along), Real(-s*up)}};
    }

    __device__ __host__ void force(const Real* x, Real* f) const {
        const Real w = x[0], g = C + 2*A*A*x[3]*x[3];
        f[0] = w * (2*B*(E + B*w*w) - K*(1 - 3*M*w + 2*a*a*w*w));
        f[1] = -g * x[1];
        f[2] = -g * x[2];
        f[3] = (A*A - g) * x[3];
    }
};

// Backward rays with positive p_r reach the sky only after a radial
// turn. Solve for that turn using the conserved quantities. Stepping
// through the minimum of the radial potential changes the deflection
// appreciably for rays just outside the capture boundary.
namespace kerr_scattering {

struct RadialState {
    double u, velocity;
};

struct Arc {
    double time;     // M times the Mino interval
    double drag;     // azimuth accumulated by frame dragging
    double approach; // interval from the camera to the radial turn
    double turn, f0, f1, f2, e;

    // Set y = (turn-u)/f0. Then y'^2 = y (1+p y+q y^2+r y^3),
    // where y = 0 at the turn. X = 1/y satisfies the cubic equation
    // X'^2 = X^3+p X^2+q X+r. A tangent to the cubic gives X(2t)
    // from X(t). Write the duplication formula in y so it stays
    // regular at t = 0. Its derivative gives the radial velocity.
    __host__ __device__ RadialState at(double time_from_turn) const {
        const double p = f1, q = f0 * f2, r = f0 * f0 * e;
        double t = time_from_turn;
        int halvings = 0;
        // Keep |p t^2|, |q t^4| and |r t^6| below successive powers
        // of 1e-4, including where one of the coefficients vanishes.
        while (halvings < 50) {
            const double t2 = t * t;
            if (fabs(p) * t2 <= 1e-4 && fabs(q) * t2 * t2 <= 1e-8 && fabs(r) * t2 * t2 * t2 <= 1e-12) break;
            t *= 0.5;
            ++halvings;
        }
        // Even Taylor solution at the turn through t^8.
        const double a = p / 3, b = 2 * p * p / 45 + q / 5, c = p * p * p / 315 + 3 * p * q / 35 + r / 7;
        const double x = t * t / 4;
        double y = x * (1 + x * (a + x * (b + x * c)));
        double dy = t * 0.5 * (1 + x * (2 * a + x * (3 * b + x * 4 * c)));
        const double quartic = q * q - 4 * p * r;
        for (int i = 0; i < halvings; ++i) {
            const double f = 1 + y * (p + y * (q + y * r));
            const double g = 1 + y * y * (-2 * q + y * (-8 * r + y * quartic));
            const double doubled = 4 * y * f / g;
            const double df = 1 + y * (2 * p + y * (3 * q + 4 * r * y));
            const double dg = y * (-4 * q + y * (-24 * r + 4 * y * quartic));
            dy *= (4 * df - doubled * dg) / (2 * g);
            y = doubled;
        }
        return {turn - f0 * y, -f0 * dy};
    }
};

struct Scattering {
    // In this calculation u = M/r, a is spin in units of M.
    double a, E, L, K, B, d2, offset;

    __host__ __device__ explicit Scattering(const KerrMotion<double>& motion)
        : a(motion.a / motion.M), E(motion.E), L(motion.L / motion.M), K(motion.K / (motion.M * motion.M)),
          B(a * (a * E - L)), d2((1 - a) * (1 + a)),
          offset((1 - fabs(a)) * (1 - fabs(a)) * E + fabs(a) * fma(2.0, E, a < 0 ? L : -L)) {}

    // P = E + B u^2 and D = 1 - 2u + a^2 u^2. Keep 1-u separate
    // to resolve the two horizon factors even for nearly maximal spin.
    __host__ __device__ double numerator(double u, double gap) const { return E * gap * (1 + u) + offset * u * u; }

    __host__ __device__ double potential(double u) const {
        const double gap = 1 - u, p = numerator(u, gap);
        return p * p - K * u * u * (gap * gap - d2 * u * u);
    }

    __host__ __device__ Arc integrate(double start, double camera_pr) const {
        const double c = 2 * B * E - K, d = 2 * K, e = B * B - a * a * K;
        const double disc = 9 * d * d - 32 * c * e;
        if (!(c < 0 && disc > 0)) return {NAN, NAN};
        // The first stationary point after zero brackets the outer root.
        double lo = start, hi = -4 * c / (3 * d + sqrt(disc));
        // For distant cameras the root can be many orders of magnitude
        // smaller than the stationary point. Try twice the weak field
        // estimate before bisecting, but always keep the root bracketed.
        const double far = 2 * E / sqrt(-c);
        if (far > lo && far < hi && potential(far) < 0) hi = far;
        if (!(hi > lo && potential(hi) < 0)) return {NAN, NAN};
        for (int i = 0; i < 64; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (mid == lo || mid == hi) break;
            if (potential(mid) > 0)
                lo = mid;
            else
                hi = mid;
        }
        const double b = 0.5 * (lo + hi), gap = 1 - b;
        const double p = numerator(b, gap), delta = gap * gap - d2 * b * b;
        // Write R(b-y) = y (f0 + y (f1 + y (f2 + y e))).
        // u = b - s^2 cancels the integrable singularity at the turn.
        const double f0 = 2 * b * (K * (delta - b * (gap + d2 * b)) - 2 * B * p);
        const double f1 = c + b * (3 * d + 6 * e * b), f2 = -d - 4 * e * b;
        const double horizon_gap = gap - b * sqrt(d2);
        if (!(f0 > 0 && horizon_gap > 0)) return {NAN, NAN};

        // The same integrand covers both legs out to the camera.
        // Integrate the remaining leg just once, up to infinity.
        const double distance = b - start;
        double camera = sqrt(distance);
        if (distance < 1e-4 * b) {
            // At grazing incidence the camera and turn may round to
            // exactly the same u. Use the known inward velocity instead.
            const double h = 1 - start;
            const double speed = camera_pr * (h * h - d2 * start * start);
            camera = speed / sqrt(f0 + distance * (f1 + distance * (f2 + distance * e)));
        }
        // On each panel use the 16 point Gauss-Legendre rule. Begin
        // on the smaller scale set by the neighboring root or the
        // horizon pole in the azimuth, then double the panel endpoint.
        const double end = sqrt(b);
        double edge = sqrt(fmin(horizon_gap, f0 / fmax(f1, f0 / b)));
        if (!(edge > 0)) return {NAN, NAN};
        double time = 0, drag = 0, left = 0, approach = 0;
        while (left < end) {
            const double right = fmin(edge, left < camera ? camera : end);
            const double mid = 0.5 * (left + right), half = 0.5 * (right - left);
            const double factor = left < camera ? 2 * half : half;
            constexpr double nodes[] = {.09501250983763744, .28160355077925891, .45801677765722739,
                                        .61787624440264375, .75540440835500303, .86563120238783174,
                                        .94457502307323258, .98940093499164993};
            constexpr double weights[] = {.18945061045506850, .18260341504492359, .16915651939500254,
                                          .14959598881657673, .12462897125553387, .09515851168249278,
                                          .06225352393864789, .02715245941175409};
            for (int i = 0; i < 8; ++i) {
                for (int sign = -1; sign <= 1; sign += 2) {
                    const double s = mid + sign * half * nodes[i], y = s * s;
                    const double u = b - y, h = gap + y;
                    const double dt = 2 * factor * weights[i] / sqrt(f0 + y * (f1 + y * (f2 + y * e)));
                    time += dt;
                    drag += dt * a * u * (2 * E * h + fma(-a, L, 2 * E) * u) / (h * h - d2 * u * u);
                }
            }
            if (right == camera) approach = 0.5 * time;
            left = right;
            if (left == edge) edge *= 2;
        }
        return {time, drag, approach, b, f0, f1, f2, e};
    }
};

// For a scattering ray put z = cos(theta) = sqrt(top) sin(chi).
// chi' = sqrt(S - A^2 (1-z^2)), and 1-top = L^2/S. The azimuth
// singularity at an axis is an ordinary ellipse in Cartesian coordinates.
struct Latitude {
    double scale, beta, ratio, top, bottom, start, sine, cosine;
    double amplitude, initial;

    __host__ __device__ Latitude(const Scattering& path, const GeodesicStateD& camera, double M) {
        const double A = path.a * path.E, L = path.L;
        const double z = camera.theta == BH_PI_D / 2 ? 0 : cos(camera.theta);
        const double s = camera.theta == BH_PI_D ? 0 : sin(camera.theta);
        const double dz = s * camera.ptheta / M;
        const double q = path.K - (L - A) * (L - A);
        const double b = q + L * L - A * A;
        const double kappa2 = 0.5 * (b + sqrt(b * b + 4 * A * A * q));
        const double S = kappa2 + A * A;
        scale = sqrt(S);
        beta = L / scale;
        ratio = A * A / S;
        const double u = dz / sqrt(kappa2 + A * A * z * z);
        top = z * z + u * u;
        bottom = beta * beta;
        amplitude = sqrt(top);
        start = atan2(z, u);
        sine = amplitude == 0 ? 0 : z / amplitude;
        cosine = amplitude == 0 ? 1 : u / amplitude;
        initial = s == 0 ? 0 : atan2(-beta * z, u);
    }

    // At an equatorial crossing the ellipse is at a major vertex.
    // Its angular speed and the residual precession together give
    // the rate about the spin axis, excluding frame dragging.
    __host__ __device__ MinoState<double> at_crossing(const RadialState& radial, int index) const {
        const double phase_rate = scale * sqrt(1 - ratio);
        const double precession_rate = scale * scale * ratio / (scale + phase_rate);
        const double azimuth_rate = -beta * (phase_rate + precession_rate);
        const double first_sign = (sine == 0 ? cosine : sine) > 0 ? -1 : 1;
        const double dz = ((index % 2) ? -first_sign : first_sign) * amplitude * phase_rate;
        // Rotate the crossing to the x axis.
        return {{radial.u, 1, 0, 0}, {radial.velocity, 0, azimuth_rate, dz}};
    }

    struct Phase {
        double elapsed, precession;
    };

    __host__ __device__ Phase phase(double chi, double s, double c) const {
        // For exterior scattering orbits ratio <= 1/4. Integrate
        // 1/sqrt(1 - ratio*g) by its binomial expansion.
        // g = 1-z^2. Integration by parts gives the moments of g^j.
        // The leading 1/g term in the azimuth is handled by the ellipse.
        const double g0 = 1 - top * sine * sine, g1 = 1 - top * s * s;
        double a = top * sine * cosine, b = top * s * c;
        double older = 0, moment = chi - start;
        double t = moment, precession = 0, coefficient = 1;
        for (int j = 1; j <= 32; ++j) {
            const double inv = 0.5 / j;
            coefficient *= ratio * (1 - inv);
            precession += coefficient * moment;
            const double next = inv * (b - a) + (1 - inv) * (1 + bottom) * moment - (1 - 2 * inv) * bottom * older;
            t += coefficient * next;
            if (coefficient < 2e-17) break;
            older = moment;
            moment = next;
            a *= g0;
            b *= g1;
        }
        return {t, precession};
    }

    __host__ __device__ double first_crossing() const {
        // A camera in the plane does not count as a disk hit.
        if (sine == 0) return half_period();
        return phase(sine > 0 ? BH_PI_D : 0, 0, 1).elapsed / scale;
    }

    __host__ __device__ double half_period() const {
        return phase(start + BH_PI_D, -sine, -cosine).elapsed / scale;
    }
};

__host__ __device__ inline void endpoint(const Latitude& polar, const GeodesicStateD& camera, const Arc& arc,
                                         double sky[3]) {
    const double target = polar.scale * arc.time;
    const double start = polar.start, beta = polar.beta, top = polar.top;
    if (top == 0) {
        const double angle = camera.phi - arc.drag - beta * target;
        sky[0] = cos(angle);
        sky[1] = sin(angle);
        sky[2] = 0;
        return;
    }
    double chi = start + target * sqrt(1 - polar.ratio * (1 - 0.5 * top));
    double cs = 0, sn = 0, precession = 0;
    for (int i = 0; i < 8; ++i) {
        sn = sin(chi);
        cs = cos(chi);
        const auto phase = polar.phase(chi, sn, cs);
        precession = phase.precession;
        const double change = (target - phase.elapsed) * sqrt(1 - polar.ratio * (1 - top * sn * sn));
        if (fabs(change) < 2e-15) break;
        chi += change;
    }
    const double angle = camera.phi - polar.initial - arc.drag - beta * precession;
    const double ct = cos(angle), st = sin(angle);
    sky[0] = ct * cs + st * beta * sn;
    sky[1] = st * cs - ct * beta * sn;
    sky[2] = polar.amplitude * sn;
}
} // namespace kerr_scattering

/**
 * @brief The point of the sky a photon came from, exactly at infinity.
 *
 * Follows the photon back in time. For positive p_r the photon first
 * approaches the hole. Integrate from the turning point on both legs
 * and solve the polar motion over the resulting Mino interval. For
 * light coming directly from infinity, integrate the equations below.
 *
 * Let w = 1/r, let n be the unit vector from the hole to the photon
 * (z is the spin axis), and let K be Carter's constant as in kerr_photon_captured. With E = -p_t,
 * L = p_phi, A = a E, B = a (A - L) and a clock that runs as dlambda = (r^2 + a^2 cos^2(theta)) dtau
 * (Mino time), Carter's equations become two separate motions and a rotation of n about the axis:
 *
 *   w''  = 2 B w (E + B w^2) - K w (1 - 3 M w + 2 a^2 w^2)
 *   n''  = A^2 n_z e_z - (K + A^2 - 2 B E + 2 A^2 n_z^2) n
 *   phi' = a w (2 M E - a L w) / (1 - 2 M w + a^2 w^2)      (the hole drags space around)
 *
 * For a = 0 these are the orbit equation u'' = -u + 3 u^2 and a circle. Nothing is singular at the
 * axis, and w = 0 is only a finite time away, so there is no outer radius to choose.
 *
 * @param M Black hole mass.
 * @param a Spin parameter (|a| < M).
 * @param at The photon anywhere outside the horizon.
 * @param[out] sky Unit vector toward the point it came from; its azimuth is measured like at.phi.
 * @return false if the numerical orbit fell into the hole or did not end. This can happen only to a
 *         photon within rounding of the edge of the shadow, or to one that kerr_photon_captured claims.
 *
 * @see Carter (1968), Global structure of the Kerr family of gravitational fields.
 */
__device__ __host__ inline bool kerr_photon_origin(double M, double a, const GeodesicStateD& at, double sky[3]) {
    if (!(at.pt < 0.0 && at.r > M + sqrt(M*M - a*a))) return false;
    const KerrMotion<double> motion(M, a, at);
    if (at.pr > 0) {
        const kerr_scattering::Scattering path(motion);
        const auto arc = path.integrate(M/at.r, at.pr);
        if (!isfinite(arc.time)) return false;
        kerr_scattering::endpoint(kerr_scattering::Latitude(path, at, M), at, arc, sky);
        return isfinite(sky[0]) && isfinite(sky[1]) && isfinite(sky[2]);
    }
    const double E = motion.E, L = motion.L, A = motion.A, B = motion.B, K = motion.K;
    auto state = motion.start(at);
    auto& x = state.x;
    auto& v = state.v;
    // A Schwarzschild ray without angular momentum stays on its radial
    // line. Its angular frequency vanishes, so it needs no angular step.
    if (a == 0.0 && K == 0.0) {
        if (!(v[0] < 0.0)) return false;
        for (int j = 0; j < 3; ++j) sky[j] = x[j + 1];
        return true;
    }
    double turn = 0.0;
    auto drag = [&](double w) { return a * w * (2.0 * M * E - a * L * w) / (1.0 - 2.0 * M * w + a * a * w * w); };

    // Nystrom's fifth-order formula, 0.02 rad of orbit at a time
    const double h_max = 0.02 / sqrt(K + 3.0 * A * A + 2.0 * fabs(B) * E);
    for (int i = 0; i < 10000; ++i) {
        const bool last = v[0] < 0.0 && x[0] < -v[0] * h_max;
        const double h = last ? -x[0] / v[0] : h_max;
        double f1[4], f2[4], f3[4], f4[4], x2[4], x3[4], x4[4];
        motion.force(x, f1);
        for (int j = 0; j < 4; ++j) x2[j] = x[j] + h / 5.0 * (v[j] + h / 10.0 * f1[j]);
        motion.force(x2, f2);
        for (int j = 0; j < 4; ++j) x3[j] = x[j] + h / 3.0 * (2.0 * v[j] + h / 9.0 * (7.0 * f2[j] - f1[j]));
        motion.force(x3, f3);
        for (int j = 0; j < 4; ++j) x4[j] = x[j] + h * (v[j] + h / 70.0 * (21.0 * f1[j] - 4.0 * f2[j] + 18.0 * f3[j]));
        motion.force(x4, f4);
        turn -= h / 336.0 * (14.0 * drag(x[0]) + 125.0 * drag(x2[0]) + 162.0 * drag(x3[0]) + 35.0 * drag(x4[0]));
        for (int j = 0; j < 4; ++j) {
            x[j] += h * (v[j] + h / 168.0 * (7.0 * f1[j] + 50.0 * f2[j] + 27.0 * f3[j]));
            v[j] += h / 336.0 * (14.0 * f1[j] + 125.0 * f2[j] + 162.0 * f3[j] + 35.0 * f4[j]);
        }
        if (M * x[0] > 1.0) return false; // inside the horizon
        if (last) {
            // Less than a thousandth of a step is left to w = 0, short enough for a straight line
            const double rest = -x[0] / v[0], ct = cos(turn), st = sin(turn);
            for (int j = 1; j < 4; ++j) x[j] += rest * v[j];
            sky[0] = ct * x[1] - st * x[2];
            sky[1] = st * x[1] + ct * x[2];
            sky[2] = x[3];
            return true;
        }
    }
    return false;
}

#pragma endregion

#endif // BH_KERR_H
