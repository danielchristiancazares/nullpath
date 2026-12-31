/*
 * Endpoint latitude and Mino time in Kerr spacetime (M = E = 1).
 * See GEOMU and ELLQUARTICREAL in the original GeoKerr, Dexter & Agol (2009).
 * Stream samples use the signed equations of motion at fixed affine times.
 */
#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include "geokerr_affine.cuh"

extern __device__ double carlson_rf(double x, double y, double z);

namespace {

// Positive values are the NCASE labels in GeoKerr Table 1. Never fall back to
// a guessed orbit when the requested path or a turning point is unresolved.
enum class Orbit : int {
    Forbidden = 0, MissingTurn = -1, Critical = -2, PolarLimit = -3, IntegrationLimit = -4,
    OuterCubic = 1, InnerCubic = 2, ComplexCubic = 3, Radial = 4,
    MixedQuartic = 5, ComplexQuartic = 6, OuterQuartic = 7, InnerQuartic = 8
};

struct RadialPath {
    Orbit orbit;
    double mino_time;
};

using geokerr_motion::Wide;

struct RadialPotential {
    // U(u) = (du/dtau)^2 = 1 + c u^2 + d u^3 + e u^4, u = 1/r.
    Wide c, d, e;

    __device__ RadialPotential(Wide a, Wide l, Wide q)
        : c(a*a - q - l*l), d(2.0 * ((a-l)*(a-l) + q)), e(-a*a*q) {}

    __device__ double operator()(double u) const {
        return fma(u * u, fma(u, fma(u, e.high, d.high), c.high), 1.0);
    }

    // Close to a double root, rounding a coefficient to binary64 before
    // evaluating U changes both the time near the minimum and the root gap.
    __device__ Wide value(Wide u) const {
        return 1.0 + u*u*(c + u*(d + u*e));
    }

    __device__ Wide refine(double estimate) const {
        Wide u = estimate;
        for (int i = 0; i < 2; ++i) {
            const Wide slope = u*(2.0*c + u*(3.0*d + 4.0*e*u));
            u = u - value(u)/slope;
        }
        return u;
    }

    // The caller brackets one simple zero between stationary points.
    __device__ double root(double lo, double hi) const {
        const double left = (*this)(lo);
        for (int i = 0; i < 64; ++i) {
            const double u = 0.5 * (lo + hi);
            const double value = (*this)(u);
            if (value == 0.0 || lo == u || hi == u) return u;
            if (signbit(value) == signbit(left)) lo = u;
            else hi = u;
        }
        return 0.5 * (lo + hi);
    }

    template<class Integrand>
    __device__ static double quadrature(double lo, double hi, Integrand integrand) {
        const double nodes[4] = {0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975362};
        const double weights[4] = {0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763};
        double previous = 0.0;
        for (int panels = 1; panels <= 256; panels *= 2) {
            const double half_width = (hi - lo) / (2 * panels);
            double sum = 0.0;
            for (int i = 0; i < panels; ++i) {
                const double center = lo + (2 * i + 1) * half_width;
                for (int j = 0; j < 4; ++j) {
                    const double dx = nodes[j] * half_width;
                    sum += weights[j] * (integrand(center - dx) + integrand(center + dx));
                }
            }
            const double estimate = half_width * sum;
            if (panels > 1 && fabs(estimate - previous) <= 1e-13 * estimate) return estimate;
            previous = estimate;
        }
        return NAN;
    }

    __device__ double direct_time(double lo, double hi, double minimum, double barrier) const {
        if (barrier >= 0.1) {
            return quadrature(lo, hi, [&](double u) { return rsqrt((*this)(u)); });
        }
        // U(b+x) = U(b) + x^2 (k + j x + e x^2) at its minimum b.
        // x = sqrt(U(b)/k) sinh(y) resolves a narrow peak in 1/sqrt(U)
        // without subtracting nearly equal numbers at every quadrature node.
        const double k = c.high + minimum*(3*d.high + 6*e.high*minimum);
        const double j = d.high + 4*e.high*minimum;
        const double width = sqrt(barrier/k);
        return quadrature(asinh((lo-minimum)/width), asinh((hi-minimum)/width), [&](double y) {
            const double x = width*sinh(y);
            return sqrt((width*width + x*x) / (barrier + x*x*(k + x*(j + e.high*x))));
        });
    }

    __device__ RadialPath trace(double u0, double uf, int su, double horizon) const {
        const double lo = fmin(u0, uf), hi = fmax(u0, uf);
        const double distance = su * (uf - u0);
        const double c2 = c.high, c3 = d.high, c4 = e.high;
        if (e == 0.0 && d == 0.0) {
            if (distance < 0.0) return {Orbit::MissingTurn, NAN};
            return {Orbit::Radial, distance};
        }

        // U' = u (2c + 3du + 4eu^2). For Q > 0 the smaller positive
        // stationary point is the only possible minimum outside the horizon.
        // Use the conjugate formula, which works for e = 0 (cubic) as well.
        const double disc = 9.0*c3*c3 - 32.0*c2*c4;
        const double minimum = c2 < 0.0 && disc > 0.0 ? -4.0*c2 / (3.0*c3 + sqrt(disc)) : INFINITY;
        const double barrier = minimum < horizon ? value(minimum).high : 1.0;
        if (minimum < horizon && fabs(barrier) <= 64.0 * DBL_EPSILON * (1.0 - c2*minimum*minimum))
            return {Orbit::Critical, NAN};

        if (barrier > 0.0) {
            if (distance < 0.0) return {Orbit::MissingTurn, NAN};
            Orbit orbit = e == 0.0 ? Orbit::ComplexCubic : Orbit::MixedQuartic;
            if (c4 > 0.0) {
                // Q < 0. The two real roots, if present, are negative.
                if (disc <= 0.0 || (*this)((-3.0*c3 - sqrt(disc)) / (8.0*c4)) > 0.0)
                    orbit = Orbit::ComplexQuartic;
            }
            return {orbit, direct_time(lo, hi, minimum, barrier)};
        }

        // U(-minimum) <= U(minimum) < 0, U(0) = 1 and U(horizon) >= 0.
        const double u1 = root(-minimum, 0.0);
        const Wide u2 = refine(root(0.0, minimum));
        const Wide u3 = refine(root(minimum, horizon));
        if (!(u1 < 0.0 && 0.0 < u2.high && u2.high < u3.high)) return {Orbit::Critical, NAN};
        const Wide fourth = d + e * (u1 + u2 + u3);
        // The last factor is |e|(u4-u) by Vieta, or just d for a cubic.
        // Keeping this product avoids a divergent fourth root as e tends to 0.
        auto time_to_turn = [&](double u, Wide turn, Wide other) {
            if (u == turn.high) return 0.0;
            const double A = turn.high - u1, B = fabs((turn - other).high), C = (fourth + e * turn).high;
            return 2.0 * sqrt(fabs((u - turn).high)) *
                   carlson_rf((u - u1) * B * C, A * fabs((u - other).high) * C, A * B * (fourth + e * u).high);
        };
        Orbit orbit;
        Wide turn(0), other(0);
        if (hi <= u2.high) {
            orbit = e == 0.0 ? Orbit::OuterCubic : Orbit::OuterQuartic;
            turn = u2;
            other = u3;
        } else if (lo >= u3.high) {
            orbit = e == 0.0 ? Orbit::InnerCubic : Orbit::InnerQuartic;
            turn = u3;
            other = u2;
        } else {
            return {Orbit::Forbidden, NAN};
        }
        const double start = time_to_turn(u0, turn, other);
        const double end = time_to_turn(uf, turn, other);
        // The API supplies initial direction but no turn count. Take the
        // direct path if possible, otherwise the path via the turning point.
        if (distance >= 0.0) return {orbit, fabs(start - end)};
        if (su * (turn.high - u0) < 0.0) return {Orbit::MissingTurn, NAN};
        return {orbit, start + end};
    }
};

// Jacobi cn(v|m) by descending the arithmetic-geometric means.
// The complementary parameter keeps the nearly singular limit accurate.
__device__ double jacobi_cn(double v, double complement) {
    double ratios[16];
    double a = 1.0, b = sqrt(complement);
    int count = 0;
    while (fabs(a - b) > 4.0 * DBL_EPSILON * a) {
        if (count == 16) return NAN;
        ratios[count++] = (a - b) / (a + b);
        const double mean = 0.5 * (a + b);
        b = sqrt(a * b);
        a = mean;
    }
    double angle = ldexp(v * a, count);
    while (count > 0) angle = 0.5 * (angle + asin(ratios[--count] * sin(angle)));
    return cos(angle);
}

// Advance mu = cos(theta) through the radial Mino time. Its potential is
// Q + c mu^2 - a^2 mu^4. Positive Q crosses the equator (cn), negative Q
// oscillates on one side of it (dn), as in GEOMU Eqs. (39) and (42).
__device__ double polar_endpoint(double a, Wide coefficient, double q, double mu0, int sm, double time) {
    const double a2 = a*a, c = coefficient.high;
    if (q == 0.0) {
        if (mu0 == 0.0 || (a2 == 0.0 && c == 0.0)) return mu0;
        if (a2 == 0.0 || c <= 0.0) return NAN;
        const double peak = sqrt(c / a2);
        if (fabs(mu0) > peak) return NAN;
        return copysign(peak, mu0) / cosh(acosh(peak / fabs(mu0)) - copysign(1.0, mu0) * sm * sqrt(c) * time);
    }
    if (q < 0.0 && (a2 == 0.0 || c <= 0.0)) return NAN;
    const double gap = sqrt(c*c + 4.0*a2*q);
    if (!isfinite(gap)) return NAN;
    const double top = c < 0.0 ? 2.0*q / (gap - c) : (gap + c) / (2.0*a2);
    const double bottom = q > 0.0 ? 0.0 : -q / (a2 * top);
    const double start = mu0*mu0;
    if (!(bottom <= top && start >= bottom - 32.0 * DBL_EPSILON && start <= top + 32.0 * DBL_EPSILON))
        return NAN;
    if (top == bottom) return mu0;
    // Evaluate the distance to the nearer turn through the factored
    // polar potential. Subtracting two rounded latitudes here loses
    // the initial phase when the squared momentum is only a few ulps.
    const Wide m2 = Wide(mu0)*mu0;
    const double w2 = fmax(0.0, (q + m2*(coefficient - Wide(a)*a*m2)).high);
    double cos2, sin2;
    if (start - bottom > top - start) {
        const double scale = q > 0.0 ? q + a2*top*start : a2*(top - bottom)*(start - bottom);
        sin2 = fmin(1.0, w2 / scale);
        cos2 = 1.0 - sin2;
    } else {
        cos2 = q > 0.0 ? start / top : fmin(1.0, w2 / (a2*(top-bottom)*(top-start)));
        sin2 = 1.0 - cos2;
    }
    const double complement = q > 0.0 ? q / (top * gap) : bottom / top;
    const double speed = sqrt(q > 0.0 ? gap : a2 * top);
    const double initial = sqrt(sin2) * carlson_rf(cos2, cos2 + complement*sin2, 1.0);
    const double sign = copysign(1.0, mu0);
    const double cn = jacobi_cn(initial - sign * sm * speed * time, complement);
    return sign * (q > 0.0 ? sqrt(top)*cn : sqrt(bottom + (top - bottom)*cn*cn));
}

struct GeokerrEndpoint {
    Orbit orbit;
    double mino_time;
    double mu;
};

__device__ GeokerrEndpoint compute_geokerr_complete(double u0, double uf, double mu0,
                                                    double a, double l, double q2, int su, int sm) {
    const double horizon = 1.0 / (1.0 + sqrt(1.0 - a*a));
    const RadialPotential potential{a, l, q2};
    if (!(fabs(a) < 1.0 && fabs(mu0) <= 1.0 && u0 >= 0.0 && uf >= 0.0 && u0 <= horizon && uf <= horizon &&
          isfinite(potential.c.high) && isfinite(potential.d.high) && potential.d.high >= 0.0 && isfinite(potential.e.high)) ||
        (su != 1 && su != -1) || (sm != 1 && sm != -1))
        return {Orbit::Forbidden, NAN, NAN};

    const RadialPath path = potential.trace(u0, uf, su, horizon);
    if (static_cast<int>(path.orbit) <= 0) return {path.orbit, NAN, NAN};
    if (!isfinite(path.mino_time)) return {Orbit::IntegrationLimit, NAN, NAN};
    const double mu = polar_endpoint(a, potential.c, q2, mu0, sm, path.mino_time);
    if (!(fabs(mu) <= 1.0)) return {Orbit::PolarLimit, NAN, NAN};
    return {path.orbit, path.mino_time, mu};
}

} // namespace

/*
 * CUDA kernel for complete GEOKERR batch processing
 */
__global__ void geokerr_complete_kernel(
    const double* u0_array, const double* uf_array,
    const double* mu0_array, const double* a_array,
    const double* l_array, const double* q2_array,
    const int* su_array, const int* sm_array,
    double* lambda_results, double* muf_results, 
    int* ncase_results, char* valid_results,
    int n_cases
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_cases) return;
    
    // Compute complete geodesic
    const GeokerrEndpoint result = compute_geokerr_complete(
        u0_array[idx], uf_array[idx], mu0_array[idx],
        a_array[idx], l_array[idx], q2_array[idx],
        su_array[idx], sm_array[idx]
    );
    
    // Store results
    lambda_results[idx] = result.mino_time;
    muf_results[idx] = result.mu;
    const int ncase = static_cast<int>(result.orbit);
    ncase_results[idx] = ncase > 0 ? ncase : 0;
    valid_results[idx] = ncase > 0 ? 1 : 0;
}

/*
 * Host function for complete GEOKERR computation
 */
extern "C" void compute_geokerr_complete_cuda(
    const double* h_u0, const double* h_uf, const double* h_mu0,
    const double* h_a, const double* h_l, const double* h_q2,
    const int* h_su, const int* h_sm,
    double* h_lambda_results, double* h_muf_results, 
    int* h_ncase_results, char* h_valid_results,
    int n_cases
) {
    if (n_cases <= 0 || !h_lambda_results || !h_muf_results || !h_ncase_results || !h_valid_results) return;
    const size_t n = static_cast<size_t>(n_cases);

    // Each input or output column occupies n contiguous entries. Group by
    // type so a partial allocation needs at most three releases.
    double* values = nullptr;
    int* integers = nullptr;
    char* valid = nullptr;
    auto solve = [&]() -> cudaError_t {
        cudaError_t err = cudaMalloc(&values, 8*n*sizeof(double));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&integers, 3*n*sizeof(int));
        if (err != cudaSuccess) return err;
        err = cudaMalloc(&valid, n*sizeof(char));
        if (err != cudaSuccess) return err;

        const double* inputs[] = {h_u0, h_uf, h_mu0, h_a, h_l, h_q2};
        for (int i = 0; i < 6; ++i) {
            err = cudaMemcpy(values + i*n, inputs[i], n*sizeof(double), cudaMemcpyHostToDevice);
            if (err != cudaSuccess) return err;
        }
        err = cudaMemcpy(integers, h_su, n*sizeof(int), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(integers + n, h_sm, n*sizeof(int), cudaMemcpyHostToDevice);
        if (err != cudaSuccess) return err;

        geokerr_complete_kernel<<<(n + 255) / 256, 256>>>(
            values, values + n, values + 2*n, values + 3*n, values + 4*n, values + 5*n,
            integers, integers + n, values + 6*n, values + 7*n, integers + 2*n, valid, n_cases);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        err = cudaMemcpy(h_lambda_results, values + 6*n, n*sizeof(double), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(h_muf_results, values + 7*n, n*sizeof(double), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return err;
        err = cudaMemcpy(h_ncase_results, integers + 2*n, n*sizeof(int), cudaMemcpyDeviceToHost);
        if (err != cudaSuccess) return err;
        return cudaMemcpy(h_valid_results, valid, n*sizeof(char), cudaMemcpyDeviceToHost);
    };

    const cudaError_t err = solve();
    cudaFree(values);
    cudaFree(integers);
    cudaFree(valid);
    if (err != cudaSuccess) {
        fprintf(stderr, "CUDA endpoint calculation failed: %s\n", cudaGetErrorString(err));
        for (int i = 0; i < n_cases; ++i) {
            h_lambda_results[i] = h_muf_results[i] = NAN;
            h_ncase_results[i] = 0;
            h_valid_results[i] = 0;
        }
    }
}

// A uniform stream samples affine time, not Mino time. As in the Fortran
// wrapper, uf selects the initial direction. It does not set the time of
// the final sample. Each thread follows its own ray to the requested time.
__global__ void geokerr_complete_stream_kernel(
    double u0, double uf, double mu0, double a, double L, double Q2,
    double lam0, double dlam, int S,
    double* u, double* mu, double* tt, double* phi, double* affine)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= S) return;

    const double lam = lam0 + (double)idx * dlam;
    const geokerr_motion::Directions direction{uf >= u0 ? 1 : -1, mu0 <= 0.0 ? 1 : -1};
    const auto endpoint = compute_geokerr_complete(u0, uf, mu0, a, L, Q2,
                                                   direction.inverse_radius, direction.latitude);
    if (static_cast<int>(endpoint.orbit) <= 0 || !(u0 > 0.0)) {
        u[idx] = mu[idx] = tt[idx] = phi[idx] = affine[idx] = NAN;
        return;
    }
    const auto sample = geokerr_motion::affine_sample(u0, mu0, a, L, Q2, lam, direction);
    u[idx] = (1.0/sample.r).high;
    mu[idx] = sample.mu.high;
    tt[idx] = sample.t.high;
    phi[idx] = sample.phi.high;
    affine[idx] = lam;
}
extern "C" int geokerr_complete_stream_cuda(
    double u0, double uf, double mu0, double a, double L, double Q2,
    double lam0, double dlam, int S,
    double* h_u, double* h_mu, double* h_t, double* h_phi, double* h_affine)
{
    if (S <= 0 || !h_u || !h_mu || !h_t || !h_phi || !h_affine) {
        return -1;
    }
    const double end = lam0 + (S - 1)*dlam;
    if (!isfinite(end) || lam0 < 0.0 || (S > 1 && dlam <= 0.0)) return -1;

    // Device memory for arrays
    double *d_u, *d_mu, *d_t, *d_phi, *d_aff;
    size_t bytes = (size_t)S * sizeof(double);
    cudaError_t err;
    if ((err = cudaMalloc(&d_u, bytes)) != cudaSuccess) return -2;
    if ((err = cudaMalloc(&d_mu, bytes)) != cudaSuccess) { cudaFree(d_u); return -2; }
    if ((err = cudaMalloc(&d_t, bytes)) != cudaSuccess) { cudaFree(d_u); cudaFree(d_mu); return -2; }
    if ((err = cudaMalloc(&d_phi, bytes)) != cudaSuccess) { cudaFree(d_u); cudaFree(d_mu); cudaFree(d_t); return -2; }
    if ((err = cudaMalloc(&d_aff, bytes)) != cudaSuccess) { cudaFree(d_u); cudaFree(d_mu); cudaFree(d_t); cudaFree(d_phi); return -2; }

    int block_size = 256;
    int num_blocks = 1 + (S - 1) / block_size;
    geokerr_complete_stream_kernel<<<num_blocks, block_size>>>(
        u0, uf, mu0, a, L, Q2, lam0, dlam, S,
        d_u, d_mu, d_t, d_phi, d_aff
    );
    err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        printf("CUDA kernel launch failed: %s\n", cudaGetErrorString(err));
        cudaFree(d_u); cudaFree(d_mu); cudaFree(d_t); cudaFree(d_phi); cudaFree(d_aff);
        return -3;
    }

    // Copy back
    err = cudaMemcpy(h_u, d_u, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(h_mu, d_mu, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(h_t, d_t, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(h_phi, d_phi, bytes, cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) err = cudaMemcpy(h_affine, d_aff, bytes, cudaMemcpyDeviceToHost);

    // Cleanup
    cudaFree(d_u); cudaFree(d_mu); cudaFree(d_t); cudaFree(d_phi); cudaFree(d_aff);
    if (err != cudaSuccess) return -3;
    for (int i = 0; i < S; ++i) {
        if (!(h_u[i] > 0 && isfinite(h_u[i]) && fabs(h_mu[i]) <= 1 &&
              isfinite(h_t[i]) && isfinite(h_phi[i]))) return -4;
    }
    return 0;
}
