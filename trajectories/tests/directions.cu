// Check the numerical CUDA integrators on the subset of the FLINT
// grid that starts inward with nonnegative initial polar velocity.
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "../cuda/batch.cuh"

using nullpath::motion::Batch;
using nullpath::motion::Method;
enum class Check { Direction, Sky };

// On the equator with Q = 0 and L = a E, the radial equation reduces to
// dr/dlambda = -E. Check a finite interval before the horizon, independent
// of any criterion for deciding that a photon has been captured.
template <Method method>
static int check_inward_motion() {
    const double spin[] = {0.0, 0.0, 0.75}, E[] = {1.0, 2.0, 1.0};
    const double r0[] = {10.0, 10.0, 10.0}, zeros[] = {0.0, 0.0, 0.0};
    double r[3] = {}, mu[3] = {}, phi[3] = {}, t[3] = {};
    Batch batch{{spin, r0, zeros, E, spin, zeros}, {r, mu, phi, t}, 3, 128, 3.0};
    batch.solve<method>();
    int wrong = 0;
    for (int i = 0; i < 3; ++i) {
        const double expected = r0[i] - 3.0*E[i];
        if (!(fabs(r[i] - expected) < 1e-12 && mu[i] == 0.0)) {
            std::printf("[fail] inward ray %d reached r=%.16g, mu=%.16g, expected r=%g, mu=0\n", i, r[i], mu[i], expected);
            ++wrong;
        }
    }
    // One step is insufficient to reach the requested point under the
    // bound on the fractional change of radius. Never return a partial ray.
    batch.steps = 1;
    batch.solve<method>();
    for (int i = 0; i < 3; ++i) {
        if (!(std::isnan(r[i]) && std::isnan(mu[i]) && std::isnan(phi[i]) && std::isnan(t[i]))) ++wrong;
    }
    return wrong;
}

template <Method method>
static int check_directions(Check check) {
    std::puts(method == Method::RungeKutta3 ? "Third order Runge-Kutta" : "Fourth order Runge-Kutta");
    const int inward_errors = check_inward_motion<method>();
    const char* path = "../validation/test_data/geodesic_reference.dat";
    std::FILE* file = std::fopen(path, "r");
    int rows = 0;
    if (!file || std::fscanf(file, "%d", &rows) != 1) {
        std::printf("[fail] cannot read %s from here\n", path);
        return 1;
    }
    std::vector<double> a, r0, mu0, L, Q2, mu_ref, phi_ref;
    std::vector<int> from_sky;
    for (int i = 0; i < rows; i++) {
        double spin, radius, theta, lambda, p_theta, mu, phi;
        int sign, fate;
        if (std::fscanf(file, "%lf %lf %lf %lf %lf %d %d %lf %lf", &spin, &radius, &theta, &lambda, &p_theta, &sign, &fate, &mu, &phi) != 9) {
            std::printf("[fail] photon %d has malformed coordinates\n", i + 1);
            return 1;
        }
        if (p_theta < 0.0 || sign < 0) continue;
        const double c = fabs(cos(theta)) < 1e-15 ? 0.0 : cos(theta);
        a.push_back(spin); r0.push_back(radius); mu0.push_back(c); L.push_back(lambda);
        Q2.push_back(p_theta * p_theta + c * c * (lambda * lambda / (sin(theta) * sin(theta)) - spin * spin));
        from_sky.push_back(fate); mu_ref.push_back(mu); phi_ref.push_back(phi);
    }
    std::fclose(file);

    const int n = (int)a.size();
    std::vector<double> E(n, 1.0), r(n), mu(n), phi(n), t(n);
    // At r ~ 9000 the widest rays still have ~0.008 rad to travel.
    // Follow them farther before comparing angles with the FLINT values at infinity.
    const double target = check == Check::Direction ? 1e4 : 1e7;
    const Batch batch{{a.data(), r0.data(), mu0.data(), E.data(), L.data(), Q2.data()},
                      {r.data(), mu.data(), phi.data(), t.data()}, n, 20000, target};
    batch.solve<method>();

    int lost = 0, wrong_fate = 0, wrong_point = 0, captures = 0;
    for (int i = 0; i < n; i++) {
        if (!from_sky[i]) ++captures;
        if (!std::isfinite(r[i]) || !std::isfinite(mu[i]) || !std::isfinite(phi[i])) {
            lost++;
            continue;
        }
        const double horizon = 1.0 + sqrt(1.0 - a[i] * a[i]);
        if (from_sky[i] ? r[i] <= r0[i] : fabs(r[i] - horizon) > 1e-6) {
            wrong_fate++;
        } else if (from_sky[i] && check == Check::Sky) {
            // The solvers follow a photon forward, which turns it the other way around the axis than its past
            const double cosine = mu[i] * mu_ref[i] + sqrt((1.0 - mu[i] * mu[i]) * (1.0 - mu_ref[i] * mu_ref[i])) * cos(phi[i] + phi_ref[i]);
            if (!(cosine > cos(1e-3))) wrong_point++;
        }
    }
    std::printf("%d photons (%d capture, %d turn): no number for %d, wrong fate for %d\n",
                n, captures, n - captures, lost, wrong_fate);
    if (check == Check::Sky) std::printf("Sky direction at least 1e-3 rad off for %d\n", wrong_point);
    if (captures == 0 || captures == n || inward_errors + lost + wrong_fate + wrong_point != 0) {
        std::puts("[fail] geodesic comparison");
        return 1;
    }
    std::puts(check == Check::Sky ? "[pass] fates and sky directions agree with FLINT" : "[pass] inward motion and radial turns");
    return 0;
}

int main(int argc, char** argv) {
    Check check = Check::Sky;
    if (argc == 2 && std::strcmp(argv[1], "--direction") == 0) {
        check = Check::Direction;
    } else if (argc != 1) {
        std::printf("Usage: %s [--direction]\n", argv[0]);
        return 1;
    }
    return check_directions<Method::RungeKutta3>(check) + check_directions<Method::RungeKutta4>(check);
}
