// Exercise the public CUDA API against independent FLINT and Hamiltonian
// solutions. Camera azimuth is backward in time, opposite to the endpoint API.
#include "../cuda/nullpath.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using nullpath::nullpath_sample_affine;
using nullpath::Branch;
using nullpath::Endpoint;
using nullpath::Orbit;
using nullpath::Ray;

// Independent endpoint values from 66-digit quadrature of du/sqrt(U),
// substituting u = u_turn +/- x^2 on each leg. Taylor integration of
// mu'' = (a^2-L^2-Q) mu - 2 a^2 mu^3 gives the corresponding latitude.
static int check_orbits() {
    struct Path {
        Orbit orbit;
        double a, L, Q, mu0, u0, uf;
        int su, sm;
        double time, mu;
    };
    const Path paths[] = {
        {Orbit::OuterCubic, 0, 3, 27, .1, .1, 0, 1, -1, 0.7042409966740535, 0.7134528549217812},
        {Orbit::InnerCubic, 0, 3, 27, .25, .44, .46, -1, 1, 0.22412165564151458, 0.8640952808181922},
        {Orbit::ComplexCubic, 0, 1, 1, -.4, .01, .3, 1, -1, 0.2951465141260885, -0.6020365577354785},
        {Orbit::Radial, .5, .5, 0, 0, .01, .1, 1, 1, .09, 0},
        {Orbit::MixedQuartic, .5, 1, 5, .2, .01, .4, 1, -1, 0.4248067419833663, -0.6695660903439557},
        {Orbit::MixedQuartic, .5, 0, -.01, .7, .01, .4, 1, -1, 0.3858188555919046, 0.6093405700129367},
        {Orbit::ComplexQuartic, .5, 0, -.2, .96, .01, .4, 1, 1, 0.3850043668288237, 0.9776003427270362},
        {Orbit::OuterQuartic, .5, 2, 36, -.8, .01, .1, 1, 1, 0.09672056988872937, -0.3613312339919334},
        {Orbit::OuterQuartic, .5, 2, 36, -.8, .1, 0, 1, 1, 0.5874880930239626, 0.39119082747937593},
        {Orbit::OuterQuartic, .5, 6.5, 1e-18, 0, .01, 0, 1, 1, 0.6225007703915761, -1.2016398895793537e-10},
        {Orbit::InnerQuartic, .5, 2, 36, .2, .51, .52, -1, -1, 0.1554856688031222, -0.6613779998047734},
        // Both sides of the unstable orbit at r=3. Treat the input
        // doubles as exact when doing the independent quadrature.
        {Orbit::ComplexCubic, 0, 2, 22.999, .25, .035, .48, 1, -1, 2.314576341590327, .6710232555201909},
        {Orbit::ComplexCubic, 0, 2, 22.9999999, .25, .035, .48, 1, -1, 4.0870794287837775, -.790468788497619},
        {Orbit::MixedQuartic, .9, -1.8, 26.9999999, .25, .035, .48, 1, -1, 4.209878674410024, .7927626164915026},
        {Orbit::MixedQuartic, .9, -1.8, 26.99999999999, .25, .035, .48, 1, -1, 6.067977931259981, -.912881008063947},
        {Orbit::OuterCubic, 0, 2, 23.0000001, .25, .06, .035, 1, -1, 4.301078518233431, .07708438468716855},
        {Orbit::OuterQuartic, .9, -1.8, 27.00000000001, .25, .06, .035, 1, -1, 6.274828277024921, -.15295813387384202},
        {Orbit::ComplexCubic, 0, 3, 3.0000000000000004, .5, .02, .45, 1, -1, .5125428945429568, -.10163884706711272},
        {Orbit::Forbidden, .5, 2, 36, 0, .3, 0, -1, 1, NAN, NAN},   // U(u0) < 0
        {Orbit::Captured, .5, 2, 36, 0, .51, 0, -1, 1, NAN, NAN},  // endpoints on disconnected branches
        {Orbit::Captured, .5, 1, 5, .2, .1, 0, 1, 1, NAN, NAN},    // no turn before horizon
        {Orbit::Critical, .5, -1, 27, 0, .1, 0, 1, 1, NAN, NAN},   // double root at u = 1/3
        {Orbit::Forbidden, .5, 2, 4, .8, .01, .1, 1, 1, NAN, NAN}   // forbidden latitude
    };
    std::vector<Ray> rays;
    for (const Path& p : paths)
        rays.push_back({p.u0, p.uf, p.mu0, p.a, p.L, p.Q, p.su, p.sm, Branch::First});
    std::vector<Endpoint> events(rays.size());
    const auto status = nullpath::nullpath_trace(rays.data(), events.data(), static_cast<int>(rays.size()));
    if (status != cudaSuccess) {
        std::puts(cudaGetErrorString(status));
        return 1;
    }
    int wrong = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        const Path& p = paths[i];
        const Endpoint& event = events[i];
        if (event.orbit == p.orbit) {
            if (int(p.orbit) <= 0) {
                if (std::isnan(event.mino_time) && std::isnan(event.mu) && std::isnan(event.phi) &&
                    std::isnan(event.t) && std::isnan(event.affine)) continue;
            } else if (fabs(event.mino_time - p.time) < 1e-12 && fabs(event.mu - p.mu) < 1e-12) {
                continue;
            }
        }
        std::printf("[fail] expected orbit %d, time %.16g, mu %.16g, got %d, %.16g, %.16g\n",
                    int(p.orbit), p.time, p.mu, int(event.orbit), event.mino_time, event.mu);
        ++wrong;
    }
    double u[2], mu[2], t[2], phi[2], affine[2];
    const int direct = nullpath_sample_affine(.01, .1, -.8, .5, 2, 36, 0, .001, 2, u, mu, t, phi, affine);
    wrong += direct != 0 || u[0] != .01 || mu[0] != -.8;
    const int forbidden = nullpath_sample_affine(.3, 0, 0, .5, 2, 36, 0, .001, 2, u, mu, t, phi, affine);
    wrong += forbidden == 0 || !std::isnan(u[0]) || !std::isnan(mu[1]);
    std::printf("Eight orbit classes and unreachable paths: %d wrong\n", wrong);
    return wrong;
}

static bool within_two_ulps(double actual, double expected) {
    const double lo = std::nextafter(std::nextafter(expected, -INFINITY), -INFINITY);
    const double hi = std::nextafter(std::nextafter(expected, INFINITY), INFINITY);
    return actual >= lo && actual <= hi;
}

static int check_stream() {
    double u[3], mu[3], t[3], phi[3], affine[3];
    // A radial Schwarzschild photon has r = r0 - lambda. The requested
    // grid starts after emission and ends before the supplied uf.
    if (nullpath_sample_affine(.01, .1, 0, 0, 0, 0, 1, 2, 3, u, mu, t, phi, affine)) return 1;
    for (int i = 0; i < 3; ++i) {
        const double dt = 1 + 2*i, r = 100 - dt;
        const double expected = dt + 2*log(98/(r - 2));
        if (!(affine[i] == dt && fabs(u[i] - 1/r) < 1e-15 && mu[i] == 0 && phi[i] == 0 &&
              fabs(t[i] - expected) < 1e-12)) return 1;
    }
    // The same radial ray can stay at a latitude away from the equator.
    if (nullpath_sample_affine(.01, .1, -.6, 0, 0, 0, 1, 2, 3, u, mu, t, phi, affine)) return 1;
    for (int i = 0; i < 3; ++i) {
        if (mu[i] != -.6 || phi[i] != 0.0 || fabs(u[i] - 1/(99.0 - 2*i)) > 1e-15) return 1;
    }
    // Integrating the Hamiltonian in (r, mu, p_r, p_mu) at 52 decimal
    // digits gives these rounded values independently of either sampler.
    // Test the first small azimuth and the neighborhood of the turn.
    const double reference[][5] = {
        {3*(6.0/4095), .010000438714959366, -.799998578497388, .004485302163680194, 2.4465257813175323e-6},
        {101.505, .20108511811425442, .858006161253054, 111.03526046035961, 1.1113878699973927}
    };
    for (const auto& point : reference) {
        if (nullpath_sample_affine(.01, .1, -.8, .5, 2, 36, point[0], 0, 1, u, mu, t, phi, affine)) return 1;
        const double actual[] = {affine[0], u[0], mu[0], t[0], phi[0]};
        for (int i = 0; i < 5; ++i)
            if (!within_two_ulps(actual[i], point[i])) return 1;
    }
    // Q is one binary64 step above the value for a latitude turn.
    // Rounding the small but positive squared momentum to zero changes
    // the latitude by more than 1e-9 at affine time 40.
    if (nullpath_sample_affine(.02, .45, .5, 0, 3, 3.0000000000000004, 40, 0, 1,
                               u, mu, t, phi, affine)) return 1;
    if (!within_two_ulps(mu[0], .48205323678812864) ||
        !within_two_ulps(phi[0], .30789286187525996)) return 1;
    // An error in the initial approach grows while the photon orbits
    // near r=3. Compare after it has escaped the unstable orbit.
    if (nullpath_sample_affine(.035, .06, .25, .9, -1.8, 27.00000000001,
                               99.56553055308983, 0, 1, u, mu, t, phi, affine)) return 1;
    if (!within_two_ulps(u[0], .06007025293860364) ||
        !within_two_ulps(mu[0], -.1533361938670245) ||
        !within_two_ulps(t[0], 213.8554541966417) ||
        !within_two_ulps(phi[0], -24.59509756201557)) return 1;
    // Compare both sides of a radial turn against Hamilton's equations in
    // (r, theta, p_r, p_theta) integrated independently with DOP853.
    if (nullpath_sample_affine(.01, .1, -.8, .5, 2, 36, 90, 10, 3, u, mu, t, phi, affine)) return 1;
    const double samples[][4] = {
        {.0868869541618279, -.445599640527420, 94.8222196366213, .297766815948785},
        {.194903372733171,   .649659557991391, 108.585941809509, .793130857800019},
        {.111262650358789,   .517623760137052, 123.505168004206, 3.51754020662629}
    };
    for (int i = 0; i < 3; ++i) {
        if (!(affine[i] == 90 + i*10 && fabs(u[i]-samples[i][0]) < 1e-11 &&
              fabs(mu[i]-samples[i][1]) < 1e-10 && fabs(t[i]-samples[i][2]) < 1e-9 &&
              fabs(phi[i]-samples[i][3]) < 1e-10)) {
            std::printf("[fail] affine sample %g: u %.16g, mu %.16g, t %.16g, phi %.16g\n",
                        affine[i], u[i], mu[i], t[i], phi[i]);
            return 1;
        }
    }
    // A Schwarzschild orbit with L = 0 crosses one pole before returning
    // to r = 10. The azimuth must follow the new meridian.
    const Ray polar{.1, .1, 0, 0, 0, 36, 1, 1, Branch::AfterTurn};
    Endpoint end;
    if (nullpath::nullpath_trace(&polar, &end, 1) != cudaSuccess ||
        end.polar_turns != 1 || end.phi != std::acos(-1.0) ||
        nullpath_sample_affine(.1, .1, 0, 0, 0, 36, end.affine, 0, 1, u, mu, t, phi, affine) ||
        phi[0] != std::acos(-1.0) || fabs(u[0]-.1) > 1e-13 || fabs(mu[0]-end.mu) > 1e-12)
        return 1;
    std::puts("[pass] affine samples before and after the radial turn");
    return 0;
}

// Canonical Hamiltonian integration in affine time, repeated at 70
// and 84 decimal digits. The two plunges and two returns use the
// closest binary64 Carter constants on each side of capture. Their
// times are rounded before integration, not prescribed radii.
static int check_sensitive_samples() {
    struct Point {
        double u0, mu0, a, L, Q, time;
        double u, mu, t, phi;
    };
    const Point points[] = {
        {.04, .96, .9, 1e-14, 56, 37, .08164465504094982, -.9630692044969977, 46.47835507903317,
         3.269929344212583},
        {.04, .96, .9, -1e-8, 56, 37, .08164465505141967, -.9630692043631667, 46.47835508122609,
         -3.0132559626835267},
        // A narrow vortical cone stays close to the axis for the whole path.
        {.05, .9999999999999999, .9, 3.3306690738754695e-17, -.8099999999999998, 18, .5000000000000003,
         .9999999999999999, 26.137200578010916, .5970104833701487},
        {.035, .25, 0, 2, std::nextafter(23., 0.), 91.6334860031205, .4799999999999986, -.37352058764145696,
         229.37333953519874, 37.975719542112934},
        {.035, .25, 0, 2, std::nextafter(23., 24.), 108.89229346982829, .060000000000000005, -.9221375068211066,
         246.29415116210905, 39.2685926697545},
        {.035, .25, .9, -1.8, std::nextafter(27., 0.), 97.04300676421758, .47999999999999987, .9011703852634877,
         237.53575035169206, -28.206386564689463},
        {.035, .25, .9, -1.8, std::nextafter(27., 28.), 114.60892429856652, .06000000000000002,
         .6333573761050346, 257.7445616162886, -30.942936683364806},
        // Radial Schwarzschild at the last binary64 time outside the horizon.
        {.01, 0, 0, 0, 0, std::nextafter(98., 0.), .49999999999999695, 0, 171.25625842874393, 0}};
    int errors = 0;
    for (const auto& p : points) {
        double u, mu, t, phi, affine;
        if (nullpath_sample_affine(p.u0, .1, p.mu0, p.a, p.L, p.Q, p.time, 0, 1, &u, &mu, &t, &phi,
                                         &affine) ||
            affine != p.time || !within_two_ulps(u, p.u) || !within_two_ulps(mu, p.mu) ||
            !within_two_ulps(t, p.t) || !within_two_ulps(phi, p.phi)) {
            std::printf("[fail] affine time %.17g, L %.17g, Q %.17g\n", p.time, p.L, p.Q);
            ++errors;
        }
    }
    // The last group in the launch has only one sample. Check every
    // requested time independently using r(lambda) = 16 - lambda.
    constexpr int n = 33;
    double u[n], mu[n], t[n], phi[n], affine[n];
    if (nullpath_sample_affine(.0625, .1, 0, 0, 0, 0, 1, .25, n, u, mu, t, phi, affine)) return 1;
    for (int i = 0; i < n; ++i) {
        const double time = 1 + .25 * i;
        if (affine[i] != time || u[i] != 1 / (16 - time) || mu[i] != 0 || phi[i] != 0 ||
            !within_two_ulps(t[i], time - 2 * std::log1p(-time / 14)))
            ++errors;
    }
    // Reverse the motion from the first representable inverse radius
    // outside the horizon. The nearest pole changes from the horizon
    // to infinity. Form r0-2 without rounding r0 first.
    const double u0 = std::nextafter(0.5, 0.0);
    const double gap = (1 - 2*u0) / u0;
    for (double elapsed : {0.0, gap, 0.001, 1.0, 1000.0, 1e6}) {
        if (nullpath_sample_affine(u0, 0, .3, 0, 0, 0, elapsed, 0, 1, u, mu, t, phi, affine)) return 1;
        if (!within_two_ulps(u[0], u0 / (1 + u0 * elapsed)) || mu[0] != .3 || phi[0] != 0 ||
            !within_two_ulps(t[0], elapsed + 2 * std::log1p(elapsed / gap)) || affine[0] != elapsed)
            ++errors;
    }
    if (nullpath_sample_affine(.01, .1, 0, 0, 0, 0, 98, 0, 1, u, mu, t, phi, affine) != -4) ++errors;
    std::printf("Affine samples near the axis, capture and horizon: %d wrong\n", errors);
    return errors;
}

// Independent quadrature in u or sqrt(u_turn-u) and Jacobi addition
// for the angle. The two Q values at the largest binary64 spin below
// one are adjacent and give opposite sides of the shadow.
static int check_sensitive_endpoints() {
    const double spin = std::nextafter(1., 0.);
    constexpr double rapid = 1 - 0x1p-40;
    const Ray rays[] = {
        {.04, .08, .96, .9, 1e-8, 56, 1, -1, Branch::AfterTurn},
        {.04, .08, .96, .9, -1e-8, 56, 1, -1, Branch::AfterTurn},
        {.01, .62, .999, .95, 1e-8, -.1, 1, 1, Branch::Direct},
        {.01, .62, .5, .95, .1, 1e-40, 1, -1, Branch::Direct},
        {.01, .62, .5, .95, .1, -1e-40, 1, -1, Branch::Direct},
        {.05, .5, .9999999999999999, .9, 3.3306690738754695e-17, -.8099999999999998, 1, -1, Branch::Direct},
        {.035, .06, .1, spin, 2.0000000091848977, 2.620065943516228, 1, -1, Branch::AfterTurn},
        {.035, .999999968374458, .1, spin, 2.0000000091848977, 2.6200659435162277, 1, -1, Branch::Direct},
        // No exterior minimum. U' has a complex pair in the first case
        // and a minimum beyond the horizon in the second. Integrating
        // directly in u at 55 and 86 decimal digits gave the same doubles.
        {.03125, .9921875, 0, rapid, 1.99609375, 3, 1, 1, Branch::Direct},
        {.03125, .9921875, 0, -rapid, -1.99609375, 1.5, 1, 1, Branch::Direct},
        // Exterior minima of height 0.08019 and 0.12024.
        {.03125, .5, 0, .5, -1, 25, 1, 1, Branch::Direct},
        {.03125, .5, 0, .5, -1, 24, 1, 1, Branch::Direct},
        // Inside the radial barrier, the distance in affine time is
        // much smaller than the difference of the endpoint radii.
        {.65625, .6875, 0, -.9, 0x1p20, 3, 1, 1, Branch::Direct}};
    const Endpoint expected[] = {{Orbit::OuterQuartic, 1, 1, .4187928249659294, -.9589691373643734,
                                  3.270268930816196, 46.83938239103107, 37.302959556812986},
                                 {Orbit::OuterQuartic, 1, 1, .4187928251230072, -.9589691370289084,
                                  -3.0129163763077242, 46.83938239994444, 37.30295956059908},
                                 {Orbit::MixedQuartic, 0, 1, .55631916641306, .9060281165558212,
                                  4.334908539259178, 112.63198283456474, 98.46590320009385},
                                 {Orbit::MixedQuartic, 0, 0, .5612696928361853, .30787562149186787,
                                  1.2542072192883311, 112.27064343836885, 98.11342956106066},
                                 {Orbit::MixedQuartic, 0, 0, .5612696928361853, .30787562149186787,
                                  1.2542072192883311, 112.27064343836885, 98.11342956106066},
                                 {Orbit::ComplexQuartic, 0, 1, .4198714047562368, .9999999999999999,
                                  .5970104833701476, 26.13720057801091, 18.0},
                                 {Orbit::OuterQuartic, 1, 87, 108.94487012368387, -.44487250205351964,
                                  2408835037.239632, 4817670339.035109, 178.19151913479195},
                                 {Orbit::MixedQuartic, 0, 68, 85.2259567364171, .2743089184754418,
                                  2509582461.921541, 5019165121.903612, 132.42576958372285},
                                 {Orbit::MixedQuartic, 0, 4, 5.412305930602251, .6741315512223088,
                                  285.70883951153803, 621.1822721133343, 39.13585542069377},
                                 {Orbit::MixedQuartic, 0, 2, 3.5191100882244437, .5590316478548515,
                                  -181.31327152447233, 409.1886871856211, 35.757272014925334},
                                 {Orbit::MixedQuartic, 0, 1, .8830272034695307, -.9610724404386704,
                                  -2.868123159525598, 56.30800547243299, 36.14545213418736},
                                 {Orbit::MixedQuartic, 0, 1, .8096208010326958, -.7762528400263523,
                                  -2.4362844099030547, 54.076053857886606, 35.31552279373424},
                                 {Orbit::InnerQuartic, 0, 0, 7.577406339611998e-8, 1.311064785131123e-7,
                                  -1.4840358856047169, 5.143523886111697, 1.6812874329771874e-7}};
    constexpr int count = sizeof(rays) / sizeof(Ray);
    static_assert(sizeof(expected) / sizeof(Endpoint) == count);
    Endpoint results[count];
    if (nullpath::nullpath_trace(rays, results, count) != cudaSuccess) return 1;
    int errors = 0;
    for (int i = 0; i < count; ++i) {
        const auto& p = results[i];
        const auto& e = expected[i];
        if (p.orbit != e.orbit || p.radial_turns != e.radial_turns || p.polar_turns != e.polar_turns ||
            !(fabs(p.mino_time - e.mino_time) < 5e-15 * e.mino_time && fabs(p.mu - e.mu) < 3e-14 &&
              fabs(p.phi - e.phi) < 5e-15 * fabs(e.phi) && fabs(p.t - e.t) < 5e-15 * e.t &&
              fabs(p.affine - e.affine) < 5e-15 * e.affine)) {
            std::printf("[fail] sensitive endpoint %d, orbit %d, turns %d %d, mu %.17g, phi %.17g\n", i,
                        int(p.orbit), p.radial_turns, p.polar_turns, p.mu, p.phi);
            ++errors;
        }
    }
    std::printf("Endpoints near the axis, polar separatrix and maximal spin: %d wrong\n", errors);
    return errors;
}

// Hamilton's equations at fixed u. Exercise independently specified
// branches, winding azimuths and the analytic radial Schwarzschild limit.
static int check_coordinates() {
    const Ray rays[] = {
        {.01, .1, -.8, .5, 2, 36, 1, 1, Branch::AfterTurn},
        {.035, .06, .25, .9, -1.8, 27.0000001, 1, -1, Branch::AfterTurn},
        {.035, .48, .25, 0, 2, 22.999, 1, -1, Branch::Direct},
        {.12, .025, -.15, -.5, 2.5, 9, -1, 1, Branch::Direct},
        {.05, .1, -.6, 0, 0, 0, 1, 1, Branch::First},
        {.01, .01, -.8, .5, 2, 36, 1, 1, Branch::Direct},
        {.01, .01, -.8, .5, 2, 36, 1, 1, Branch::AfterTurn},
        {.05, .1, -.6, 0, 0, 0, 1, 1, Branch::AfterTurn},
        {.1, .01, -.8, .5, 2, 36, 1, 1, Branch::Direct},
    };
    const struct {
        int radial, polar;
        double affine, mu, t, phi;
    } expected[] = {
        {1, 1, 111.2601524050009, .44510145784581295, 125.09812747972572, 3.555883292524319},
        {1, 8, 82.21059922568355, .796365803262582, 163.05754182185981, -18.057157196459407},
        {0, 4, 45.970530401905506, .6710232555201909, 92.3852536807549, 12.287236401507402},
        {0, 0, 32.28832104274112, .14407646002894783, 35.99892542557203, .23924521808898253},
        {0, 0, 10, -.6, 10+2*log(18./8), 0},
        {0, 0, 0, -.8, 0, 0}
    };
    Endpoint results[sizeof(rays)/sizeof(Ray)];
    if (nullpath::nullpath_trace(rays, results, sizeof(rays)/sizeof(Ray)) != cudaSuccess) return 1;
    int errors = 0;
    for (size_t i = 0; i < sizeof(expected)/sizeof(expected[0]); ++i) {
        const auto& r = results[i];
        const auto& e = expected[i];
        if (!(r.radial_turns == e.radial && r.polar_turns == e.polar &&
              fabs(r.affine-e.affine) < 1e-11 && fabs(r.t-e.t) < 1e-11 &&
              fabs(r.mu-e.mu) < 1e-12 && fabs(r.phi-e.phi) < 1e-12)) {
            std::printf("[fail] fixed radius %zu: %d %d %.16g %.16g %.16g %.16g\n",
                        i, r.radial_turns, r.polar_turns, r.affine, r.mu, r.t, r.phi);
            ++errors;
        }
    }
    errors += !(results[6].radial_turns == 1 && results[6].affine > results[0].affine);
    errors += results[7].orbit != Orbit::MissingTurn || results[8].orbit != Orbit::MissingTurn;
    std::printf("Finite coordinates and radial branches: %d wrong\n", errors);
    return errors;
}

// The two equatorial orbits straddle the forbidden interval. Each
// endpoint lies one or two binary64 steps from the rounded turn. Use
// 75 digit quadrature in sqrt(|u-u_turn|) on both legs. The direct
// orbit uses one step in u. The last two are principal null rays
// (L=a, Q=0), for which U=1 and d phi/du=a/(1-2u+a^2 u^2).
static int check_short_and_horizon_paths() {
    const Ray rays[] = {
        {.2076789525343806, .20767895253438057, 0, .5, 6, 0, 1, 1, Branch::AfterTurn},
        {.5326505049663084, .5326505049663085, 0, .5, 6, 0, -1, 1, Branch::AfterTurn},
        {.125, std::nextafter(.125, 1.), .2, .5, 2, 36, 1, 1, Branch::Direct},
        {.125, .6964322291925094, 0, .9, .9, 0, 1, 1, Branch::Direct},
        {.125, .9955477860815312, 0, .99999, .99999, 0, 1, 1, Branch::Direct}
    };
    const double expected[][5] = {
        {1.0726918851322796e-8, 0, 6.693743642348055e-8, 4.016246185408833e-7, 2.487081550414668e-7},
        {1.3837698631141616e-8, 0, 3.462896072777336e-7, 2.0777376436664086e-6, 4.87729676746377e-8},
        {3.826542799353694e-17, .20000000000000023, 8.566763564183465e-17, 3.2519527013991358e-15, 2.449370045866299e-15},
        {.5714322291925094, 0, 36.96924077146897, 128.81509286706586, 6.564110105645932},
        {.8705477860815312, 0, 3646.698820474925, 7346.4100005486625, 6.995527875225364}
    };
    constexpr int count = sizeof(rays)/sizeof(Ray);
    Endpoint results[count];
    if (nullpath::nullpath_trace(rays, results, count) != cudaSuccess) return 1;
    int wrong = 0;
    for (int i = 0; i < count; ++i) {
        const auto& p = results[i];
        if (int(p.orbit) <= 0 || p.radial_turns != int(i < 2) || p.polar_turns != 0) ++wrong;
        const double observed[] = {p.mino_time, p.mu, p.phi, p.t, p.affine};
        for (int j = 0; j < 5; ++j) {
            const double value = expected[i][j];
            if (!(fabs(observed[j]-value) <= 5e-14*fabs(value))) {
                std::printf("[fail] short or horizon ray %d field %d: %.17g vs %.17g\n", i, j, observed[j], value);
                ++wrong;
            }
        }
    }
    std::printf("Short paths and endpoints near the horizon: %d wrong\n", wrong);
    return wrong;
}

// Adjacent binary64 values on either side of the double root at r=3.
// At Q above the boundary the ray visits 1/r=.06 twice. Select the
// outgoing event explicitly. Mino time comes from 76-digit quadrature,
// with the remaining coordinates from canonical Hamiltonian integration.
static int check_capture_boundary() {
    const Ray rays[] = {
        {.035, .48, .25, 0, 2, std::nextafter(23., 0.), 1, -1, Branch::Direct},
        {.035, .06, .25, 0, 2, std::nextafter(23., 24.), 1, -1, Branch::AfterTurn},
        {.035, .48, .25, .9, -1.8, std::nextafter(27., 0.), 1, -1, Branch::Direct},
        {.035, .06, .25, .9, -1.8, std::nextafter(27., 28.), 1, -1, Branch::AfterTurn},
        {.035, .06, .25, 0, 2, 23, 1, -1, Branch::AfterTurn},
        {.035, .06, .25, .9, -1.8, 27, 1, -1, Branch::AfterTurn}
    };
    const double expected[][5] = {
        {7.388169852134886, -.3735205876414641, 37.975719542112934, 229.3733395351989, 91.6334860031205},
        {7.602168952279902, -.9221375068211066, 39.2685926697545, 246.29415116210905, 108.89229346982829},
        {7.670361711181632, .9011703852634878, -28.206386564689463, 237.53575035169206, 97.04300676421758},
        {7.877212056947713, .6333573761050346, -30.942936683364806, 257.7445616162886, 114.60892429856652}
    };
    Endpoint results[6];
    if (nullpath::nullpath_trace(rays, results, 6) != cudaSuccess) return 1;
    int errors = 0;
    for (int i = 0; i < 4; ++i) {
        const auto& p = results[i];
        const auto& e = expected[i];
        if (!(p.radial_turns == i%2 && fabs(p.mino_time-e[0]) < 1e-12 && fabs(p.mu-e[1]) < 1e-12 &&
              fabs(p.phi-e[2]) < 1e-11 && fabs(p.t-e[3]) < 1e-11 && fabs(p.affine-e[4]) < 1e-11))
            ++errors;
    }
    errors += results[4].orbit != Orbit::Critical || results[5].orbit != Orbit::Critical;
    std::printf("Critical orbits and nearest neighbors: %d wrong\n", errors);
    return errors;
}

// Locate crossings independently by solving mu(lambda) = target on
// Hamiltonian trajectories. The fourth hit is just after a radial turn.
static int check_crossings() {
    const nullpath::LatitudeRay queries[] = {
        {.01, 0, -.8, .5, 2, 36, 1, 1, 1},
        {.035, .4, .25, .9, -1.8, 27.0000001, 1, -1, 4},
        {.05, .6, .65, .95, .15, -.1, 1, -1, 1},
        {.05, 0, .65, .95, .15, -.1, 1, -1, 1},
        {.01, 0, -.8, .5, 2, 36, 1, 1, 3}
    };
    const double expected[][4] = {
        {.14498713467483876, 95.97629066363116, 102.52195338191483, .47560070994417314},
        {.33331940874542515, 47.44939999471183, 88.89766975891877, -9.114998534571424},
        {.18252949152723405, 14.495340564269224, 17.74038073737943, .07047831039424927}
    };
    nullpath::Crossing hits[5];
    if (nullpath::nullpath_cross(queries, hits, 5) != cudaSuccess) return 1;
    int errors = 0;
    for (int i = 0; i < 3; ++i) {
        const auto& p = hits[i].event;
        const auto& e = expected[i];
        if (!(p.radial_turns == (i == 1) && fabs(p.mu-queries[i].target) < 1e-12 &&
              fabs(hits[i].u-e[0]) < 1e-12 && fabs(p.affine-e[1]) < 1e-11 &&
              fabs(p.t-e[2]) < 1e-11 && fabs(p.phi-e[3]) < 1e-11))
            ++errors;
    }
    errors += hits[3].event.orbit != Orbit::PolarLimit || hits[4].event.orbit != Orbit::BeyondExterior;
    std::printf("Latitude crossings: %d wrong\n", errors);
    return errors;
}

// Taylor integration of signed velocities in Mino time. At launch
// dmu/dtau = 6. The first positive target is hit immediately. Zero
// itself and the negative target occur after the radial turn.
static int check_encounter_order() {
    const nullpath::LatitudeRay queries[] = {
        {.01, 1e-16, 0, .5, 2, 36, 1, 1, 1},  {.01, 0, 0, .5, 2, 36, 1, 1, 1},
        {.01, -1e-16, 0, .5, 2, 36, 1, 1, 1}, {0, 1e-16, 0, .5, 2, 36, 1, 1, 1},
        {.1, 1, 0, 0, 0, 36, 1, 1, 1},        {.01, .4, .5, .95, .1, 0, 1, -1, 1},
        {.01, .4, .5, .95, .1, 0, 1, -1, 2}};
    constexpr int n = sizeof(queries) / sizeof(queries[0]);
    nullpath::Crossing hits[n];
    if (nullpath::nullpath_cross(queries, hits, n) != cudaSuccess) return 1;
    int errors = 0;
    for (int i = 0; i < n - 1; ++i) {
        const auto& p = hits[i].event;
        if (int(p.orbit) <= 0 || p.mu != queries[i].target) ++errors;
    }
    for (int i : {0, 3}) {
        const auto& p = hits[i].event;
        if (p.radial_turns != 0 || p.polar_turns != 0 || !within_two_ulps(p.mino_time, 1e-16 / 6)) ++errors;
    }
    const auto& first = hits[0].event;
    if (!within_two_ulps(hits[0].u, .010000000000000018) ||
        !within_two_ulps(first.affine, 1.6666666666666637e-13) ||
        !within_two_ulps(first.t, 1.700676853481626e-13) || !within_two_ulps(first.phi, 3.350254670374055e-17))
        ++errors;
    if (!within_two_ulps(hits[3].u, 1e-16 / 6) || hits[3].event.affine != INFINITY ||
        hits[3].event.t != INFINITY)
        ++errors;
    for (int i : {1, 2}) {
        const auto& p = hits[i].event;
        if (p.radial_turns != 1 || p.polar_turns != 1 || !within_two_ulps(p.mino_time, .4961864398926455) ||
            !(fabs(hits[i].u - .15658060269157884) < 1e-15))
            ++errors;
    }
    // The axial meridian jumps at the pole. A Q=0 photon approaching
    // the equator never returns to the same latitude.
    const auto& pole = hits[4].event;
    const double pi = std::acos(-1.0);
    if (pole.polar_turns != 1 || pole.phi != pi || !within_two_ulps(pole.mino_time, pi / 12) ||
        !(fabs(hits[4].u - .22270561549571447) < 1e-15))
        ++errors;
    if (!(fabs(hits[5].u - .27898098222609724) < 1e-15) || hits[6].event.orbit != Orbit::PolarLimit) ++errors;
    std::printf("Latitude encounter order and polar extrema: %d wrong\n", errors);
    return errors;
}

// Independent radial quadrature and Jacobi functions for near-critical
// orbits, small polar momenta and narrow cones around the spin axis.
static int check_quadrature() {
    std::ifstream input("../validation/test_data/endpoint_quadrature.csv");
    std::string line;
    if (!std::getline(input, line)) {
        std::puts("[fail] Missing independent endpoint quadrature");
        return 1;
    }
    using Coordinates = std::array<double, 5>;
    std::vector<Ray> rays;
    std::vector<Coordinates> expected;
    while (std::getline(input, line)) {
        std::replace(line.begin(), line.end(), ',', ' ');
        std::istringstream row(line);
        std::string group, branch, extra;
        Ray ray;
        Coordinates values;
        if (!(row >> group >> ray.u0 >> ray.uf >> ray.mu0 >> ray.a >> ray.L >> ray.Q >> ray.su >> ray.sm
                  >> branch >> values[0] >> values[1] >> values[2] >> values[3] >> values[4]) ||
            (branch != "direct" && branch != "return") || row >> extra) {
            std::printf("[fail] Malformed endpoint %zu\n", rays.size() + 1);
            return 1;
        }
        ray.branch = branch == "direct" ? Branch::Direct : Branch::AfterTurn;
        rays.push_back(ray);
        expected.push_back(values);
    }
    if (rays.size() != 291 || input.bad()) return 1;
    std::vector<Endpoint> results(rays.size());
    const auto status = nullpath::nullpath_trace(rays.data(), results.data(), static_cast<int>(rays.size()));
    if (status != cudaSuccess) {
        std::puts(cudaGetErrorString(status));
        return 1;
    }
    int errors = 0;
    double worst = 0;
    for (size_t i = 0; i < rays.size(); ++i) {
        const auto& p = results[i];
        if (int(p.orbit) <= 0 || p.radial_turns != int(rays[i].branch == Branch::AfterTurn)) {
            std::printf("[fail] Wrong radial branch for endpoint %zu\n", i + 1);
            ++errors;
            continue;
        }
        const Coordinates values{p.mino_time, p.mu, p.phi, p.t, p.affine};
        for (size_t j = 0; j < values.size(); ++j) {
            const double ref = expected[i][j];
            const double error = fabs(values[j] - ref) / fmax(1.0, fabs(ref));
            if (!(error < 2e-15)) {
                std::printf("[fail] Endpoint %zu, field %zu, scaled error %.3g\n", i + 1, j, error);
                ++errors;
            }
            worst = fmax(worst, error);
        }
    }
    std::printf("Independent quadrature: %zu endpoints, %d wrong, largest scaled error %.3g\n",
                results.size(), errors, worst);
    return errors;
}

int main() {
    const int orbit_errors = check_orbits() + check_quadrature();
    const int coordinate_errors = check_coordinates() + check_crossings() + check_capture_boundary()
                                + check_short_and_horizon_paths() + check_sensitive_endpoints()
                                + check_encounter_order();
    const int stream_errors = check_stream() + check_sensitive_samples();
    if (stream_errors) std::puts("[fail] affine sampling");
    const char* path = "../validation/test_data/geodesic_reference.dat";
    std::FILE* file = std::fopen(path, "r");
    int rows = 0;
    if (!file || std::fscanf(file, "%d", &rows) != 1 || rows != 384) {
        std::printf("[fail] cannot read %s from here\n", path);
        return 1;
    }
    std::vector<Ray> rays;
    struct Camera { int sky; double mu, phi, tolerance; };
    std::vector<Camera> expected;
    for (int i = 0; i < rows; ++i) {
        double spin, radius, theta, lambda, p_theta, mu, phi;
        int sign, from_sky;
        if (std::fscanf(file, "%lf %lf %lf %lf %lf %d %d %lf %lf", &spin, &radius, &theta, &lambda, &p_theta, &sign, &from_sky, &mu, &phi) != 9) {
            std::printf("[fail] malformed photon %d\n", i + 1);
            return 1;
        }
        const double c = fabs(cos(theta)) < 1e-15 ? 0.0 : cos(theta);
        const double q = p_theta*p_theta + c*c*(lambda*lambda/(sin(theta)*sin(theta))-spin*spin);
        rays.push_back({1/radius, 0, c, spin, lambda, q, sign, p_theta < 0 ? -1 : 1, Branch::First});
        // At a polar extremum converting the camera momentum to binary64
        // Q can change the initial speed by O(sqrt(machine epsilon)).
        expected.push_back({from_sky, mu, -phi, p_theta == 0 && c != 0 ? 1e-8 : 1e-10});
    }
    std::fclose(file);
    std::vector<Endpoint> results(rows);
    const auto status = nullpath::nullpath_trace(rays.data(), results.data(), rows);
    if (status != cudaSuccess) {
        std::puts(cudaGetErrorString(status));
        return 1;
    }
    int wrong = 0, captures = 0;
    double worst = 0;
    for (int i = 0; i < rows; ++i) {
        const auto& r = results[i];
        const auto& e = expected[i];
        if (!e.sky) {
            ++captures;
            wrong += r.orbit != Orbit::Captured;
            continue;
        }
        const double dm = fabs(r.mu - e.mu), dp = fabs(r.phi - e.phi);
        worst = fmax(worst, fmax(dm, dp));
        if (!(static_cast<int>(r.orbit) > 0 && r.radial_turns == (rays[i].su > 0) &&
              r.t == INFINITY && r.affine == INFINITY && dm < e.tolerance && dp < e.tolerance)) {
            std::printf("[fail] photon %d: orbit %d, mu error %.4g, phi error %.4g\n", i+1, int(r.orbit), dm, dp);
            ++wrong;
        }
    }
    std::printf("%d photons, %d captures, %d wrong, maximum mu or phi error %.3e\n",
                rows, captures, wrong, worst);
    if (captures != 96 || wrong + orbit_errors + coordinate_errors + stream_errors != 0) return 1;
    std::puts("[pass] captures and sky coordinates agree with FLINT");
    return 0;
}
