#pragma once

#include "carlson.h"
#include "kerr.h"

// Direct disk events in backward Mino time, with M=1. Keep E rather
// than dividing the constants by it: a camera can be in the ergosphere.
namespace kerr_disk {

struct Equator {
    double first, interval, q;
    // Signed dz/dtau at the first crossing, z = cos(theta).
    double first_speed;

    __host__ __device__ Equator(const KerrMotion<double>& motion, const GeodesicStateD& camera, int orders) {
        const double z = camera.theta == BH_PI_D/2 ? 0 : cos(camera.theta);
        const double s = camera.theta == BH_PI_D ? 0 : sin(camera.theta);
        const double dz = s * camera.ptheta;
        const double axial = s == 0 ? 0 : motion.L / s;
        // K - (L-aE)^2 loses small inclinations. Evaluate Q at launch.
        q = camera.ptheta*camera.ptheta + z*z*(axial-motion.A)*(axial+motion.A);
        if (!(q > 0)) {
            // No isolated equatorial crossings: vortical, asymptotic or in the plane.
            first = interval = first_speed = 0;
            return;
        }

        // z = sqrt(Q/k) sin(chi), chi'^2 = k + (aE z)^2.
        const double a2 = motion.A * motion.A;
        const double b = q + (motion.L-motion.A)*(motion.L+motion.A);
        const double root = sqrt(b*b + 4*a2*q);
        const double k = b >= 0 ? 0.5*(b+root) : 2*a2*q/(root-b);
        const double at_turn = k + a2*(q/k);
        const double at_camera = k + a2*z*z;
        first_speed = -copysign(sqrt(q), z == 0 ? dz : z);
        const double quarter = orders > 1 || z*dz >= 0 ? bh_carlson_rf(0, k, at_turn) : 0;
        interval = 2*quarter;
        if (z == 0) {
            first = interval;  // Exclude the camera.
        } else {
            const double u = dz / sqrt(at_camera);
            const double inv = 1 / sqrt(z*z + u*u);
            const double sn = fabs(z)*inv, cs = fabs(u)*inv;
            if (z*dz < 0)
                first = sn * bh_carlson_rf(k*cs*cs, at_camera, k);
            else
                first = quarter + cs * bh_carlson_rf(at_turn*sn*sn, at_camera, at_turn);
        }
    }

    __host__ __device__ double time(int index) const { return fma(double(index), interval, first); }
    __host__ __device__ double speed(int index) const { return index%2 ? -first_speed : first_speed; }
};

enum class Location { Crossing, PastDisk, Unfinished };

struct Event {
    Location location;
    double u, velocity;
};

// Auxiliary cubic Y'^2 = Y^3 + k Y^2 + b Y + c. At t=0 it has a
// double pole. Scale by z=t^2/4 so both X=zY and P=-z^(3/2)Y' start
// at one. No radius is advanced during argument reduction or doubling.
struct Cubic {
    double k, b, c;

    struct Phase {
        Location location;
        double x, p;
    };

    template<typename Real = double>
    __host__ __device__ Phase at(double time) const {
        double z = 0.25*time*time;
        if (!isfinite(z)) return {Location::Unfinished, 0, 0};
        int halves = 0;
        while (fabs(k*z) > 0.015625 || fabs(b*z*z) > 0x1p-12 || fabs(c*z*z*z) > 0x1p-18) {
            z *= 0.25;
            ++halves;
        }
        // Laurent expansion of Y=4 wp(t)-k/3 through degree 14 in t
        // after scaling. The coefficient of t^n in P is (1-n/2) times
        // the corresponding coefficient in X.
        Real a = Real(k*z), d = Real(b*z*z), e = Real(c*z*z*z);
        const double t4 = (a*a - 3*d)/15;
        const double t6 = (a*(d/3 - (2./27)*a*a) - e)/7;
        const double t8 = t4*t4/3;
        const double t10 = (3./11)*t4*t6;
        const double t12 = (2*t4*t8 + t6*t6)/13;
        const double t14 = (t4*t10 + t6*t8)/10;
        Real x = Real(1 + ((t4 + t6 + t8 + t10 + t12 + t14) - a/3));
        double p = 1 - (t4 + 2*t6 + 3*t8 + 4*t10 + 5*t12 + 6*t14);
        for (int i = 0; i < halves; ++i) {
            const Real f = x*(x*(x+a)+d)+e;
            const Real df = x*(3*x+2*a)+d;
            const Real h = x*x-d;
            const Real next = (h*h - 4*e*(2*x+a))/f;
            // Differentiate the duplication formula. The numerator
            // changes sign on doubling past the first half period.
            const Real derivative = 4*(x*h-2*e) - next*df;
            if (derivative <= 0) return {Location::PastDisk, 0, 0};
            if (i+1 == halves) p = derivative/sqrt(f);
            x = next;
            a *= 4;
            d *= 16;
            e *= 64;
        }
        return {Location::Crossing, x, p};
    }
};

// A captured ray runs inward from u0 to 1/ISCO without a radial turn.
// Express the solution at a crossing by a translation on the cubic.
// See docs/KERR_DISK.md for the shift and the test at the inner edge.
template<typename Real = double>
struct Plunge {
    Cubic cubic;
    double start, speed, slope, shift, third, quartic;
    double span, limit;

    __host__ __device__ Plunge(const KerrMotion<double>& m, const GeodesicStateD& camera,
                                double q, double inner) {
        const kerr_scattering::Scattering radial(m);
        const double c = 2*m.B*m.E - m.K, d = 2*m.K, e = -m.a*m.a*q;
        start = 1/camera.r;
        speed = kerr_delta_d(1, m.a, camera.r)*start*start*camera.pr;
        slope = start*(2*c + start*(3*d + 4*e*start));
        const double curvature = c + start*(3*d + 6*e*start);
        third = d + 4*e*start;
        quartic = e;

        // Center at a stationary point. Near a spherical photon orbit
        // the two small cubic coefficients then contain the small
        // potential itself instead of differences of large invariants.
        const double disc = 9*d*d - 32*c*e;
        const double minimum = c < 0 && disc > 0 ? -4*c/(3*d+sqrt(disc)) : 0;
        const double h = minimum <= 1 ? radial.residual(minimum) : radial.potential(minimum);
        const double k = c + minimum*(3*d + 6*e*minimum);
        const double j = d + 4*e*minimum;
        cubic = {k, -4*e*h, h*(j*j-4*k*e)};
        shift = (k-curvature)/3;
        const double edge = 1/inner;
        span = edge-start;
        const double end_speed = sqrt(fmax(0.,radial.potential(edge)));
        limit = 2*speed*(speed+end_speed) + slope*span;
    }

    __host__ __device__ Event at(double time) const {
        const auto phase = cubic.at<Real>(time);
        if (phase.location != Location::Crossing) return {phase.location, 0, 0};
        const double t = 0.5*time, z = t*t;
        const double g = phase.x + z*shift;
        if (g*span*span < z*limit) return {Location::PastDisk, 0, 0};

        const double f = speed*speed;
        const double denom = g*g - 4*quartic*f*z*z;
        const double delta = (2*t*speed*phase.p + z*(slope*g + 2*z*f*third))/denom;
        const double u = start + delta;
        const double df = phase.x*(3*phase.x + 2*cubic.k*z) + cubic.b*z*z;
        const double velocity = (phase.p*((2*g*delta-z*slope)/t) - speed*df)/denom;
        if (!(u > 0 && isfinite(u) && isfinite(velocity))) return {Location::Unfinished, 0, 0};
        return {Location::Crossing, u, velocity};
    }
};

// For scattering use the very same turning point as the sky calculation.
// The cubic is now Y=f0/(turn-u). The launch time is one symmetric
// integral, not a quadrature over positions along the trajectory.
struct Return {
    Cubic cubic;
    double turn, slope, approach;

    __host__ __device__ explicit Return(const kerr_scattering::Turn& root)
        : cubic{root.f1, root.f0*root.f2, root.f0*root.f0*root.e},
          turn(root.b), slope(root.f0) {
        // The three factors of the cubic are Y+lambda_i. Find the
        // largest lambda by the trigonometric solution. Recover the two
        // smaller RF arguments from their sum and product, avoiding
        // subtraction of nearly equal roots near capture.
        const double m = cubic.k/3;
        const double spread = sqrt(fmax(0.,m*m-cubic.b/3));
        const double cosine = (m*(m*m-0.5*cubic.b) + 0.5*cubic.c)/(spread*spread*spread);
        const double largest = m + 2*spread*cos(acos(fmin(1.,fmax(-1.,cosine)))/3);
        const double s = root.camera, distance = s*s;
        const double x = slope + largest*distance;
        const double symmetric = slope*(3*slope + distance*(2*root.f1 + distance*root.f2));
        const double speed = slope + distance*(root.f1 + distance*(root.f2 + distance*root.e));
        const double product = slope*slope*speed/x;
        const double sum = (symmetric - product)/x;
        const double y = 0.5*(sum + sqrt(fmax(0.,sum*sum-4*product)));
        approach = 2*s*bh_carlson_rf(x,y,product/y);
    }

    __host__ __device__ Event at(double time) const {
        const double elapsed = time-approach;
        const auto phase = cubic.at(fabs(elapsed));
        if (phase.location != Location::Crossing) return {phase.location, 0, 0};
        const double t = 0.5*elapsed, z = t*t;
        if (phase.x*turn <= slope*z) return {Location::PastDisk, 0, 0};
        const double u = turn - slope*z/phase.x;
        const double velocity = -slope*t*phase.p/(phase.x*phase.x);
        if (!isfinite(u) || !isfinite(velocity)) return {Location::Unfinished, 0, 0};
        if (elapsed > 0 && u < 1./40) return {Location::PastDisk, 0, 0};
        return {Location::Crossing, u, velocity};
    }
};

} // namespace kerr_disk
