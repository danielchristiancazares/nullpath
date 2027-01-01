#define BLACKHOLE_NO_MAIN
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <cstdlib>
#include <algorithm>
#include <cerrno>
#include <climits>
#include <cfloat>
#include <cctype>

#include "bh_common.h"
#include "bh_types.h"
#include "bh_schwarzschild.h"
#include "bh_kerr.h"

struct RenderParams {
    int width = 1280;
    int height = 720;
    float fov_y_deg = 50.0f;
    float theta_deg = 90.0f; // camera polar angle
    float mass = 10.0f;     // accepted, but the picture does not depend on it: the kernel works in units of M
    float r_cam = 50.0f;    // camera radius in units of Rs
    const char* out_path = "render.ppm";
    int samples = 1;        // samples per pixel
    int tile_h = 128;       // rows per tile for async copy/compute
    int frames = 1;         // number of frames
    float turns = 1.0f;     // camera turns around BH over all frames
    float phi0_deg = 0.0f;  // starting azimuth
    const char* out_pat = "frame_%05d.ppm"; // used when frames > 1
    float spin = 0.0f;      // a/M between -1 and 1; negative: the hole turns against the disk
    int spp_total = 0;      // total spp across passes (0 => just 'samples')
    int checkpoint_every = 0; // checkpoint every K passes (0 => final only)
    int check_invariants = 0; // 1 = track Hamiltonian/E/Lz drift and report
    const char* mode = "balanced"; // fast|balanced|accurate
    // Output mapping controls
    float exposure_ev = 0.0f;   // exposure in EV stops (scale = 2^EV)
    float gamma = 2.2f;         // display gamma (1.0 = linear)
    const char* tonemap = "none"; // none|reinhard
    // Background controls
    const char* bg = "gradient"; // gradient|point
    float bg_sigma_deg = 1.0f;   // Gaussian width (deg) for point source
    float bg_brightness = 3.0f;  // peak brightness for point source
    // Disk emission controls
    int disk_on = 1;             // 1=render thin disk, 0=disable
    float disk_gain = 1.0f;      // brightness multiplier for disk emission
    int disk_max_orders = 1;     // maximum order of equatorial crossing (1 = direct only)
};

#ifndef BH_FP64_GEODESIC
#define BH_FP64_GEODESIC 1
#endif

__device__ __host__ inline float3 make_float3_clamped(float x, float y, float z) {
    return make_float3(fminf(fmaxf(x, 0.f), 1.f), fminf(fmaxf(y, 0.f), 1.f), fminf(fmaxf(z, 0.f), 1.f));
}

// (Kerr metric, camera init, and Doppler are provided by headers)

__device__ inline float3 shade_disk(float r, float g) {
    // Emissivity j(r) ~ r^{-2} with r in units of M; apply relativistic beaming: I_obs = g^3 I_em
    // The 0.01 keeps the brightness the disk has always had at the default mass, 10.
    float j = 0.01f * powf(fmaxf(r, 1.0f), -2.0f);
    float I = j * g * g * g;
    float3 base = make_float3(1.0f, 0.75f, 0.45f);
    // Return unclamped radiance; tone mapping and clamp later
    return make_float3(base.x * I, base.y * I, base.z * I);
}

// The color of the sky toward the unit vector n (z is the spin axis)
__device__ inline float3 sky_color(const double n[3], double theta_cam, int bg_mode, float bg_sigma_rad, float bg_peak) {
    if (bg_mode == 1) {
        // One round star, straight behind the hole for a camera at azimuth 0
        const double dx = n[0] + sin((double)theta_cam), dy = n[1], dz = n[2] + cos((double)theta_cam);
        const float angle = (float)(2.0 * asin(fmin(1.0, 0.5 * sqrt(dx*dx + dy*dy + dz*dz)))) / bg_sigma_rad;
        const float I = bg_peak * expf(-0.5f * angle * angle) + 0.02f;
        return make_float3(I, I, I);
    }
    // Simple sky gradient from north to south, with a bright band in the plane of the disk to mimic stars
    const float v = (float)(0.5 - 0.5 * n[2]);
    float t = fminf(fmaxf(v, 0.f), 1.f);
    float3 top = make_float3(0.02f, 0.03f, 0.05f);
    float3 bottom = make_float3(0.08f, 0.09f, 0.12f);
    float3 c = make_float3(top.x*(1-t) + bottom.x*t,
                           top.y*(1-t) + bottom.y*t,
                           top.z*(1-t) + bottom.z*t);
    // Add faint band
    float band = expf(-50.0f * (v-0.5f)*(v-0.5f));
    c.x += 0.4f * band; c.y += 0.35f * band; c.z += 0.3f * band;
    return make_float3_clamped(c.x, c.y, c.z);
}

__device__ __host__ inline unsigned int wanghash(unsigned int a) {
    a = (a ^ 61u) ^ (a >> 16);
    a *= 9u;
    a = a ^ (a >> 4);
    a *= 0x27d4eb2d;
    a = a ^ (a >> 15);
    return a;
}

__device__ __host__ inline float rnd01(unsigned int seed) {
    return (wanghash(seed) & 0x00ffffff) * (1.0f / 16777216.0f);
}

// Where a sample falls within its pixel, from -0.5 to 0.5 each way
__device__ __host__ inline float2 jitter(int x, int y, unsigned sample_id) {
    return make_float2(rnd01((unsigned)(x*73856093u ^ y*19349663u ^ sample_id*83492791u)) - 0.5f,
                       rnd01((unsigned)(x*83492791u ^ y*2654435761u ^ sample_id*19349663u)) - 0.5f);
}

// Atomic max for float via CAS
__device__ inline void atomicMaxFloat(float* addr, float val) {
    int* address_as_i = (int*)addr;
    int old = *address_as_i, assumed;
    do {
        assumed = old;
        float old_f = __int_as_float(assumed);
        float max_f = fmaxf(old_f, val);
        old = atomicCAS(address_as_i, assumed, __float_as_int(max_f));
    } while (assumed != old);
}

// Ingoing momentum keeps the radial part of the Hamiltonian regular
// near the horizon. In units M=1, let w=1/r, D=1-2w+a²w², P=E+B w².
// For captured light integrate y=(P-w')/D in place of w'. Differentiating
// w'²=P²-K w² D gives y'=K w-2 B w y+(a² w-1)y². This equation
// propagates the momentum independently, even when D is very small.
// The captured orbit stays on the inward branch up to the horizon.
enum class RadialVariable { Velocity, IngoingMomentum };

template<typename Real>
struct CapturedMotion : KerrMotion<Real> {
    __device__ CapturedMotion(double a, const GeodesicStateD& camera)
        : KerrMotion<Real>(1, a, camera) {}

    __device__ Real horizon_factor(Real w) const {
        return (1-w)*(1-w) - (1-this->a*this->a)*w*w;
    }

    __device__ Real speed(const MinoState<Real>& s) const {
        const Real w = s.x[0];
        return this->E + this->B*w*w - horizon_factor(w)*s.v[0];
    }

    __device__ MinoState<Real> initial(const GeodesicStateD& camera) const {
        auto s = this->start(camera);
        // Rationalize (P-w')/D using the null constraint. P and w' are
        // positive here, even for negative energy in the ergosphere.
        // Keep the camera precision when E and the rotation term cancel.
        const double w = 1 / camera.r, E = -camera.pt, a = this->a;
        const double P = E + a*(a*E - camera.pphi)*w*w;
        s.v[0] = Real(this->K*w*w / (P + s.v[0]));
        return s;
    }
};

template<typename Real>
__device__ MinoState<Real> disk_increment(const CapturedMotion<Real>& motion,
                                          const MinoState<Real>& start, Real h) {
    // Classical fourth order Runge-Kutta in Mino time.
    MinoState<Real> stage = start, end{};
    for (int i = 0; i < 4; ++i) {
        Real acceleration[4];
        motion.force(stage.x, acceleration);
        const Real dw = motion.speed(stage);
        const Real w = stage.x[0], y = stage.v[0];
        acceleration[0] = motion.K*w - 2*motion.B*w*y + (motion.a*motion.a*w - 1)*y*y;
        const Real weight = h / ((i == 0 || i == 3) ? 6 : 3);
        const Real offset = i == 2 ? h : h/2;
        for (int j = 0; j < 4; ++j) {
            const Real velocity = j == 0 ? dw : stage.v[j];
            end.x[j] += weight * velocity;
            end.v[j] += weight * acceleration[j];
            stage.x[j] = start.x[j] + offset * velocity;
            stage.v[j] = start.v[j] + offset * acceleration[j];
        }
    }
    return end;
}

// Accumulate changes separately so a small increment is not repeatedly
// rounded against the much larger position at the start of the step.
template<int subdivisions>
__device__ MinoState<double> disk_substeps(const CapturedMotion<double>& motion,
                                           const MinoState<double>& start, double h) {
    MinoState<double> delta{}, current = start;
    for (int k = 0; k < subdivisions; ++k) {
        const auto part = disk_increment(motion, current, h/subdivisions);
        for (int i = 0; i < 4; ++i) {
            delta.x[i] += part.x[i];
            delta.v[i] += part.v[i];
            current.x[i] = start.x[i] + delta.x[i];
            current.v[i] = start.v[i] + delta.v[i];
        }
    }
    return delta;
}

// At a fixed interval the leading RK4 errors scale as n^-4 and n^-5
// for n equal substeps. Richardson extrapolation cancels both terms.
__device__ double extrapolate_disk(double full, double half, double third) {
    const double first = half + (half - full) / 15;
    const double second = third + 16.0 * (third - half) / 65;
    return second + (second - first) / 12;
}

__device__ double step_error(const MinoState<double>& full, const MinoState<double>& half) {
    auto error = [](double a, double b) {
        return fabs(a-b) / (BH_RK_ABS_TOL + BH_RK_REL_TOL * fmax(fabs(a), fabs(b)));
    };
    double worst = 0;
    for (int i = 0; i < 4; ++i) {
        worst = fmax(worst, error(full.x[i], half.x[i]));
        worst = fmax(worst, error(full.v[i], half.v[i]));
    }
    return worst;
}

// Interpolate the two coordinates with endpoint positions and velocities.
// One Newton correction locates the plane within the accepted step.
template<typename Real>
__device__ Real crossing_radius(const CapturedMotion<Real>& motion, const MinoState<Real>& prev,
                                const MinoState<Real>& next, Real h) {
    auto hermite = [&](int i, Real t) {
        const Real dx = next.x[i] - prev.x[i];
        const Real v0 = i == 0 ? motion.speed(prev) : prev.v[i];
        const Real v1 = i == 0 ? motion.speed(next) : next.v[i];
        return prev.x[i] + t * (dx + (1-t) * ((1-t)*(h*v0-dx) + t*(dx-h*v1)));
    };
    const Real dz = prev.x[3] - next.x[3];
    const Real t = prev.x[3] / dz;
    const Real root = fmin(Real(1), fmax(Real(0), t + hermite(3, t)/dz));
    return Real(1) / hermite(0, root);
}

struct Invariants {
    float hamiltonian, energy_error, momentum_error;
    unsigned int steps;

    __device__ void record(const Invariants& local) {
        atomicMaxFloat(&hamiltonian, local.hamiltonian);
        atomicMaxFloat(&energy_error, local.energy_error);
        atomicMaxFloat(&momentum_error, local.momentum_error);
        atomicMax(&steps, local.steps);
    }

    template<typename Real>
    __device__ void measure(const KerrMotion<Real>& m, const MinoState<Real>& state,
                            const GeodesicStateD& camera, RadialVariable variable) {
        // 2 Sigma H = (r'^2 - P^2)/Delta + |n'|^2 - 2 a E L + (a E sin(theta))^2.
        // The rotation due to frame dragging is excluded from n'. Reconstruct
        // L from n cross n' rather than comparing two copies of a constant.
        const double w = state.x[0], z = state.x[3], radial = state.v[0];
        const double a = m.a, E = m.E;
        const double L = double(state.x[2])*state.v[1] - double(state.x[1])*state.v[2];
        const double delta = (1-w)*(1-w) - (1-a*a)*w*w;
        const double p = E + a*(a*E - L)*w*w;
        double angular = a*E*(a*E*(1-z*z) - 2*L);
        for (int i = 1; i < 4; ++i) angular += double(state.v[i])*state.v[i];
        const double radial_term = variable == RadialVariable::IngoingMomentum
            ? -radial*(2*p - delta*radial) : (radial-p)*(radial+p)/delta;
        const double H = (radial_term + w*w*angular) / (2*(1+a*a*z*z*w*w));
        hamiltonian = fmaxf(hamiltonian, isfinite(H) ? float(fabs(H)) : INFINITY);
        energy_error = fmaxf(energy_error, float(fabs(E + camera.pt) / fmax(1e-12, fabs(camera.pt))));
        momentum_error = fmaxf(momentum_error, float(fabs(L - camera.pphi) / fmax(1e-12, fabs(camera.pphi))));
    }
};

enum class DiskView { Clear, Emission, Unfinished };

struct DiskImage {
    DiskView view;
    float3 color;

    __device__ void add_crossing(const GeodesicStateD& camera, double a, double radius, float gain) {
        GeodesicStateD hit = camera;
        hit.r = radius;
        hit.theta = BH_PI_D / 2;
        const float boost = float(doppler_g_general_d(hit, 1, a, 1));
        const float3 emission = shade_disk(float(radius), boost);
        color.x += gain * emission.x;
        color.y += gain * emission.y;
        color.z += gain * emission.z;
        view = DiskView::Emission;
    }
};

template<typename Real>
__device__ DiskImage captured_disk(const GeodesicStateD& camera, double a,
                                   int wanted, float gain, int integrator_mode, Invariants* stats) {
    DiskImage image{DiskView::Clear, make_float3(0,0,0)};
    if (wanted == 0 && !stats) return image;

    // The disk is axisymmetric. Align the camera with the xz plane so an
    // axial ray keeps exactly zero L even when its meridian is arbitrary.
    GeodesicStateD meridian = camera;
    meridian.phi = 0;
    const CapturedMotion<Real> motion(a, meridian);
    auto state = motion.initial(meridian);
    MinoState<Real> residual{};
    Invariants local{};
    if (stats) local.measure(motion, state, camera, RadialVariable::IngoingMomentum);

    const Real inner = Real(kerr_isco(1, a)), outer = 40;
    const Real horizon = Real(1 / (1 + sqrt(1 - a*a)));
    // Bound the angular advance, including nearly radial rays whose only
    // relevant scale is the energy. This stays finite on the axis.
    const Real rate = sqrt(motion.K + 3*motion.A*motion.A + 2*fabs(motion.B*motion.E)
                           + motion.E*motion.E);
    const Real max_step = Real(INTEGRATION_STEP_SIZE) / rate;
    Real suggested = max_step;
    int crossings = 0;
    for (int trial = 0; crossings < wanted; ++trial) {
        const Real w = state.x[0], dw = motion.speed(state);
        if (w > 1/inner) break;
        if (trial >= MAX_INTEGRATION_STEPS) {
            image.view = DiskView::Unfinished;
            break;
        }

        // Keep intermediate points outside the horizon. Never discard a
        // crossing solely because the endpoint is already inside the disk edge.
        Real h = fmin(suggested, max_step);
        if (dw > 0) h = fmin(h, (horizon - w) / (2*dw));
        auto delta = disk_increment(motion, state, h);
        if constexpr (BH_FP64_GEODESIC) {
            if (integrator_mode == 1) {
                const auto half = disk_substeps<2>(motion, state, h);
                const double error = step_error(delta, half);
                suggested = h * fmin(2.0, BH_RK_SAFETY * pow(fmax(1e-12, error), -0.2));
                if (error > 1.0) {
                    if (suggested > 0 && suggested < h) continue;
                    image.view = DiskView::Unfinished;
                    break;
                }
                const auto third = disk_substeps<3>(motion, state, h);
                for (int i = 0; i < 4; ++i) {
                    delta.x[i] = extrapolate_disk(delta.x[i], half.x[i], third.x[i]);
                    delta.v[i] = extrapolate_disk(delta.v[i], half.v[i], third.v[i]);
                }
            }
        }

        // Carry summation error into the next accepted step.
        MinoState<Real> next;
        for (int i = 0; i < 4; ++i) {
            const Real dx = delta.x[i] + residual.x[i], dv = delta.v[i] + residual.v[i];
            next.x[i] = state.x[i] + dx;
            next.v[i] = state.v[i] + dv;
            residual.x[i] = dx - (next.x[i] - state.x[i]);
            residual.v[i] = dv - (next.v[i] - state.v[i]);
        }
        if (!(h > 0) || !isfinite(next.x[0]) || !isfinite(next.x[3])) {
            image.view = DiskView::Unfinished;
            break;
        }

        // Count every crossing, even through the central gap. Include the
        // end of each step and exclude its start, in particular the camera.
        const Real z0 = state.x[3], z1 = next.x[3];
        if ((z0 > 0 && z1 <= 0) || (z0 < 0 && z1 >= 0)) {
            ++crossings;
            const Real radius = crossing_radius(motion, state, next, h);
            if (radius >= inner && radius <= outer) {
                image.add_crossing(camera, a, radius, gain);
            }
        }
        state = next;
        ++local.steps;
        if (stats) local.measure(motion, state, camera, RadialVariable::IngoingMomentum);
    }
    if (stats) stats->record(local);
    return image;
}

// A scattering orbit meets the equator at regular Mino intervals.
// Locate each radius relative to the turn so an error in the initial
// inward leg cannot grow throughout all the later crossings.
__device__ DiskImage scattering_disk(const GeodesicStateD& camera, double a, const kerr_scattering::Arc& arc,
                                     const kerr_scattering::Latitude& polar, int wanted, float gain,
                                     Invariants* stats) {
    DiskImage image{DiskView::Clear, make_float3(0, 0, 0)};
    if (wanted == 0 && !stats) return image;
    GeodesicStateD meridian = camera;
    meridian.phi = 0;
    const KerrMotion<double> motion(1, a, meridian);
    Invariants local{};
    if (stats) local.measure(motion, motion.start(meridian), camera, RadialVariable::Velocity);
    if (wanted > 0 && polar.top > 0) {
        const double inner = kerr_isco(1, a);
        const double first = polar.first_crossing();
        const double interval = wanted > 1 ? polar.half_period() : 0;
        for (int i = 0; i < wanted; ++i) {
            const double elapsed = first + i * interval;
            if (elapsed >= arc.time) break;
            const auto radial = arc.at(elapsed - arc.approach);
            if (!isfinite(radial.u) || !isfinite(radial.velocity)) return {DiskView::Unfinished, image.color};
            if (radial.velocity < 0 && radial.u < 1. / 40) break;
            const double radius = 1 / radial.u;
            if (stats) {
                local.measure(motion, polar.at_crossing(radial, i), camera, RadialVariable::Velocity);
                ++local.steps;
            }
            if (radius >= inner && radius <= 40) {
                image.add_crossing(camera, a, radius, gain);
            }
        }
    }
    if (stats) stats->record(local);
    return image;
}

// Kerr-aware render kernel
__global__ void renderKernel(int width, int height, int y0, int tile_h, int spp, int sample_offset,
                             float spin_a_over_M, float r_cam_Rs, double theta_cam, double phi_cam,
                             float fov_y_deg, int integrator_mode, int camera_mode,
                             int bg_mode, float bg_sigma_rad, float bg_peak,
                             int disk_on, float disk_gain, int disk_max_orders,
                             Invariants* stats, unsigned long long* unfinished, float3* out_tile) {
    unsigned int idx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned int tileN = (unsigned int)width * tile_h;
    if (idx >= tileN) return;
    int x = idx % width;
    int y = y0 + (idx / width);
    if (y >= height) return;

    // Units of M: every length below is r/M and the spin is a/M. In geometric units the picture depends on nothing
    // else, so the mass stays out and no step, tolerance or margin can be wrong for a heavy hole.
    const double M = 1.0, a = spin_a_over_M;
    const double r_cam = 2.0 * r_cam_Rs;
    const double pixel_scale = 2.0 * tan(fov_y_deg * (BH_PI_D / 360.0)) / height;
    float3 accum = make_float3(0,0,0);
    for (int s = 0; s < spp; ++s) {
        const float2 j = jitter(x, y, (unsigned)(sample_offset + s));
        // Normalize in FP64 even in a single precision build. The shadow
        // classifier and the sky solver must start with the same null ray.
        const double right = (x + 0.5 + j.x - 0.5 * width) * pixel_scale;
        const double up = (0.5 * height - y - 0.5 - j.y) * pixel_scale;
        const double n_r = 1.0 / sqrt(1.0 + right*right + up*up);
        const double n_theta = up * n_r, n_phi = -right * n_r;
        const GeodesicStateD camera = (camera_mode == 1 || !kerr_static_timelike(M, a, r_cam, theta_cam))
            ? init_ray_from_camera_zamo_d(M, a, r_cam, theta_cam, phi_cam, n_r, n_theta, n_phi)
            : init_ray_from_camera_general_d(M, a, r_cam, theta_cam, phi_cam, n_r, n_theta, n_phi);
        const bool captured = kerr_photon_captured(M, a, camera.r, camera.theta,
                                                    camera.pt, camera.ptheta, camera.pphi);
#if BH_FP64_GEODESIC
        using DiskPrecision = double;
#else
        using DiskPrecision = float;
#endif
        const int wanted = disk_on ? disk_max_orders : 0;
        double sky[3];
        DiskImage disk{DiskView::Clear, make_float3(0,0,0)};
        if (captured) {
            disk = captured_disk<DiskPrecision>(camera, a, wanted, disk_gain, integrator_mode, stats);
        } else {
            const kerr_scattering::Scattering path(KerrMotion<double>(M, a, camera));
            const auto arc = path.integrate(M/camera.r, camera.pr);
            if (!isfinite(arc.time)) {
                disk.view = DiskView::Unfinished;
            } else {
                const kerr_scattering::Latitude polar(path, camera, M);
                disk = scattering_disk(camera, a, arc, polar, wanted, disk_gain, stats);
                if (disk.view == DiskView::Clear) {
                    kerr_scattering::endpoint(polar, camera, arc, sky);
                    if (!(isfinite(sky[0]) && isfinite(sky[1]) && isfinite(sky[2])))
                        disk.view = DiskView::Unfinished;
                }
            }
        }
        float3 color;
        if (disk.view == DiskView::Emission) {
            color = disk.color;
        } else if (disk.view == DiskView::Clear && captured) {
            color = make_float3(0,0,0);
        } else if (disk.view == DiskView::Unfinished) {
            color = make_float3(1,0,1);
            atomicAdd(unfinished, 1ull);
        } else {
            // The sky sent the photon out with energy -p_t. Deep in the hole's well it arrives bluer, and brighter by g^3.
            const float g = (float)(-1.0 / camera.pt), boost = g * g * g;
            color = sky_color(sky, theta_cam, bg_mode, bg_sigma_rad, bg_peak);
            color = make_float3(boost * color.x, boost * color.y, boost * color.z);
        }

        accum.x += color.x; accum.y += color.y; accum.z += color.z;
    }
    out_tile[idx] = accum;
}

static bool write_ppm(const char* path, int w, int h, const std::vector<unsigned char>& rgb) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    size_t wrote = fwrite(rgb.data(), 1, rgb.size(), f);
    return fclose(f) == 0 && wrote == rgb.size(); // closing writes the last part, so it can fail too
}

static bool validate_out_pattern(const char* pat) {
    if (!pat) return false;
    int count = 0;
    for (const char* p = pat; *p; ++p) {
        if (*p != '%') continue;
        ++p;
        if (*p == '\0') return false;
        if (*p == '%') continue;
        if (*p == '-') ++p;
        // The entire padded frame number belongs to one filename.
        int width = 0;
        while (*p >= '0' && *p <= '9') {
            width = 10 * width + (*p++ - '0');
            if (width > FILENAME_MAX) return false;
        }
        if (*p != 'd') return false;
        count++;
    }
    return count == 1;
}

// Stops at the first option it does not understand. Drawing the picture without it would be a wrong answer.
static bool parse_args(int argc, char** argv, RenderParams& p) {
    for (int i = 1; i < argc; ++i) {
        std::string a(argv[i]);
        const char* value = i+1 < argc ? argv[i+1] : "";
        char* end = nullptr;
        bool ok = i+1 < argc;
        auto nextf = [&](float& ref){ ref = strtof(value, &end); ok = end != value && !*end && std::isfinite(ref); ++i; };
        auto nexti = [&](int& ref) {
            errno = 0;
            const long number = std::strtol(value, &end, 10);
            ok = end != value && !*end && errno != ERANGE && number >= INT_MIN && number <= INT_MAX;
            if (ok) ref = static_cast<int>(number);
            ++i;
        };
        auto nexts = [&](const char*& ref){ ref = value; ++i; };
        if (a == "--w" || a == "-w") nexti(p.width);
        else if (a == "--h" || a == "-h") nexti(p.height);
        else if (a == "--fov" ) nextf(p.fov_y_deg);
        else if (a == "--theta") nextf(p.theta_deg);
        else if (a == "--mass") nextf(p.mass);
        else if (a == "--rcam") nextf(p.r_cam);
        else if (a == "--out") nexts(p.out_path);
        else if (a == "--samples" || a == "-s") nexti(p.samples);
        else if (a == "--spp-total") nexti(p.spp_total);
        else if (a == "--checkpoint-every") nexti(p.checkpoint_every);
        else if (a == "--spin") nextf(p.spin); // a/M
        else if (a == "--check-invariants") { p.check_invariants = 1; ok = true; }
        else if (a == "--tile" ) nexti(p.tile_h);
        else if (a == "--frames") nexti(p.frames);
        else if (a == "--turns") nextf(p.turns);
        else if (a == "--phi0") nextf(p.phi0_deg);
        else if (a == "--outpat") nexts(p.out_pat);
        else if (a == "--mode") nexts(p.mode);
        else if (a == "--exposure") nextf(p.exposure_ev);
        else if (a == "--gamma") nextf(p.gamma);
        else if (a == "--tonemap") nexts(p.tonemap);
        else if (a == "--bg") nexts(p.bg);
        else if (a == "--bg-sigma") nextf(p.bg_sigma_deg);
        else if (a == "--bg-bright") nextf(p.bg_brightness);
        else if (a == "--no-disk") { p.disk_on = 0; ok = true; }
        else if (a == "--disk-gain") nextf(p.disk_gain);
        else if (a == "--disk-max-orders") nexti(p.disk_max_orders);
        else {
            std::fprintf(stderr, "Unknown option %s. A value follows after a space, as in --spin 0.9.\n", a.c_str());
            return false;
        }
        if (!ok) {
            std::fprintf(stderr, "Missing or unreadable value for %s.\n", a.c_str());
            return false;
        }
    }
    return true;
}

int main(int argc, char** argv) {
    RenderParams params;
    if (!parse_args(argc, argv, params)) return 1;

    if (params.width <= 0 || params.height <= 0) {
        std::fprintf(stderr, "Invalid image dimensions.\n");
        return 1;
    }
    if (params.tile_h <= 0) {
        std::fprintf(stderr, "Invalid tile height.\n");
        return 1;
    }
    if (params.tile_h > params.height) {
        params.tile_h = params.height;
    }
    // The kernel indexes one tile with ints. The host accumulates three floats per pixel.
    if (params.width > INT_MAX / params.tile_h) {
        std::fprintf(stderr, "Too many pixels per tile. Reduce --tile or --w.\n");
        return 1;
    }
    if (static_cast<size_t>(params.width) > std::vector<float>().max_size() / 3 / params.height) {
        std::fprintf(stderr, "Image dimensions exceed the maximum accumulation buffer size.\n");
        return 1;
    }
    if (params.samples <= 0) {
        std::fprintf(stderr, "Invalid samples per pixel.\n");
        return 1;
    }
    if (params.spp_total < 0) {
        std::fprintf(stderr, "Invalid total spp.\n");
        return 1;
    }
    const size_t pixels = static_cast<size_t>(params.width) * params.height;
    const int total_spp = params.spp_total > 0 ? params.spp_total : params.samples;
    if (pixels > ULLONG_MAX / total_spp) {
        std::fprintf(stderr, "The number of rays per frame exceeds the 64-bit counter.\n");
        return 1;
    }
    if (params.frames <= 0) {
        std::fprintf(stderr, "Invalid frame count.\n");
        return 1;
    }
    std::vector<char> frame_path;
    if (params.frames > 1) {
        if (!validate_out_pattern(params.out_pat)) {
            std::fprintf(stderr, "Invalid --outpat (expected a single %%d-like specifier).\n");
            return 1;
        }
        // The final frame has the most digits. Size the buffer before writing any frame.
        const int longest = std::snprintf(nullptr, 0, params.out_pat, params.frames - 1);
        if (longest < 0) {
            std::fprintf(stderr, "Cannot format the output path for --outpat.\n");
            return 1;
        }
        frame_path.resize(static_cast<size_t>(longest) + 1);
    }
    if (params.mass <= 0.0f || params.r_cam <= 0.0f) {
        std::fprintf(stderr, "Invalid mass or camera radius.\n");
        return 1;
    }
    if (fabsf(params.spin) >= 1.0f) {
        std::fprintf(stderr, "Spin must satisfy |a/M| < 1.\n");
        return 1;
    }
    if (params.checkpoint_every < 0) {
        std::fprintf(stderr, "--checkpoint-every must be zero or positive.\n");
        return 1;
    }
    if (params.disk_max_orders < 0) {
        std::fprintf(stderr, "--disk-max-orders must be nonnegative.\n");
        return 1;
    }
    if (params.disk_gain < 0 || params.bg_brightness < 0) {
        std::fprintf(stderr, "--disk-gain and --bg-bright must be nonnegative.\n");
        return 1;
    }
    if (params.gamma <= 0 || !std::isfinite(1.0f / params.gamma)) {
        std::fprintf(stderr, "--gamma must be positive with a finite reciprocal.\n");
        return 1;
    }
    const float exposure_scale_host = std::exp2(params.exposure_ev);
    if (!(exposure_scale_host > 0) || !std::isfinite(exposure_scale_host)) {
        std::fprintf(stderr, "--exposure produces an unrepresentable brightness multiplier.\n");
        return 1;
    }
    const double horizon_Rs = 0.5 * (1.0 + sqrt(1.0 - (double)params.spin * params.spin));
    if (params.r_cam <= horizon_Rs) {
        std::fprintf(stderr, "The camera is inside the black hole. Its horizon is at %g Rs.\n", horizon_Rs);
        return 1;
    }
    if (!(params.theta_deg >= 0.0f && params.theta_deg <= 180.0f)) {
        std::fprintf(stderr, "Invalid camera angle; expected 0 (north pole) to 180 degrees.\n");
        return 1;
    }
    if (params.fov_y_deg <= 0.0f || params.fov_y_deg >= 179.0f) {
        std::fprintf(stderr, "Invalid FOV; expected (0, 179) degrees.\n");
        return 1;
    }
    const float bg_sigma_rad_host = float(params.bg_sigma_deg * (BH_PI_D / 180.0));
    if (bg_sigma_rad_host < FLT_MIN) {
        std::fprintf(stderr, "Invalid star width; expected more than 0 degrees.\n");
        return 1;
    }

    auto tolower_str = [](std::string s){ for (auto& c: s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); return s; };
    const std::string mode = tolower_str(params.mode), tonemap_s = tolower_str(params.tonemap), bg_s = tolower_str(params.bg);
    if (mode != "fast" && mode != "balanced" && mode != "accurate") {
        std::fprintf(stderr, "Unknown mode %s; expected fast, balanced or accurate.\n", params.mode);
        return 1;
    }
    if (tonemap_s != "none" && tonemap_s != "reinhard") {
        std::fprintf(stderr, "Unknown tone mapping %s; expected none or reinhard.\n", params.tonemap);
        return 1;
    }
    if (bg_s != "gradient" && bg_s != "point") {
        std::fprintf(stderr, "Unknown background %s; expected gradient or point.\n", params.bg);
        return 1;
    }

    // Derive modes early so allocations match invariant tracking.
    int integrator_mode_host = 0; // 0=fixed, 1=adaptive
    int camera_mode_host = 0;     // 0=static,1=ZAMO
    if (mode == "accurate") { integrator_mode_host = 1; camera_mode_host = 1; params.check_invariants = 1; }
    else if (mode == "fast") { integrator_mode_host = 0; camera_mode_host = 0; }
    else { integrator_mode_host = 0; camera_mode_host = 0; }

    int device_count = 0; cudaGetDeviceCount(&device_count);
    if (device_count <= 0) {
        std::fprintf(stderr, "No CUDA devices found.\n");
        return 1;
    }
    BH_CUDA_CHECK(cudaSetDevice(0));

    const double theta_cam = (params.theta_deg / 180.0) * BH_PI_D;
    const double phi0 = (params.phi0_deg / 180.0) * BH_PI_D;

    // Allocate reusable resources once
    const int tile_h = params.tile_h;
    const size_t tileN = (size_t)params.width * (size_t)tile_h;
    float3* d_tile[2] = {nullptr, nullptr};
    float3* h_tile[2] = {nullptr, nullptr};
    cudaStream_t stream[2] = {nullptr, nullptr};
    Invariants* d_inv[2] = {nullptr, nullptr};
    unsigned long long* d_unfinished = nullptr; // rays per frame that could not be followed to the end
    BH_CUDA_CHECK(cudaMalloc(&d_unfinished, sizeof(*d_unfinished)));
    for (int i = 0; i < 2; ++i) {
        BH_CUDA_CHECK(cudaMalloc(&d_tile[i], tileN * sizeof(float3)));
        BH_CUDA_CHECK(cudaHostAlloc((void**)&h_tile[i], tileN * sizeof(float3), cudaHostAllocDefault));
        BH_CUDA_CHECK(cudaStreamCreate(&stream[i]));
        if (params.check_invariants) {
            BH_CUDA_CHECK(cudaMalloc(&d_inv[i], sizeof(Invariants)));
            BH_CUDA_CHECK(cudaMemsetAsync(d_inv[i], 0, sizeof(Invariants), stream[i]));
        }
    }

    int minGrid = 0, blockSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGrid, &blockSize, renderKernel, 0, 0);
    if (blockSize <= 0) blockSize = 256;

    // Tone mapping / gamma / exposure parameters
    int tonemap_mode_host = (tonemap_s == "reinhard") ? 1 : 0;
    const float gamma_host = params.gamma;

    // Background mode
    int bg_mode_host = (bg_s == "point") ? 1 : 0; // 0=gradient,1=point-source
    float bg_peak_host = params.bg_brightness;
    int disk_on_host = params.disk_on ? 1 : 0;
    float disk_gain_host = params.disk_gain;
    const int disk_max_orders_host = params.disk_max_orders;

    auto render_one = [&](double phi_cam, const char* path) -> bool {
        const int batch = params.samples;
        const int passes = 1 + (total_spp - 1) / batch;
        const size_t tiles = 1 + (params.height - 1) / tile_h;
        std::vector<float> accum(3 * pixels, 0.0f);
        int spp_done = 0;
        Invariants maxima{};
        unsigned long long unfinished = 0;
        BH_CUDA_CHECK(cudaMemcpy(d_unfinished, &unfinished, sizeof(unfinished), cudaMemcpyHostToDevice));
        for (int p = 0; p < passes; ++p) {
            int pass_spp = std::min(batch, total_spp - spp_done);
            // Render all tiles for this pass and accumulate
            for (size_t t = 0; t <= tiles; ++t) {
                int buf = t % 2;
                if (t < tiles) {
                    const int y0 = static_cast<int>(t * tile_h);
                    const int rows = std::min(tile_h, params.height - y0);
                    const size_t thisN = static_cast<size_t>(params.width) * rows;
                    dim3 block(blockSize);
                    dim3 grid((unsigned)((thisN + block.x - 1) / block.x));
                    // integrator_mode: 0=fixed RK4, 1=adaptive; camera_mode: 0=static, 1=ZAMO (host decides)
                    int integrator_mode = integrator_mode_host;
                    int camera_mode = camera_mode_host;
                    renderKernel<<<grid, block, 0, stream[buf]>>>(params.width, params.height, y0, rows, pass_spp, spp_done,
                                                                 params.spin, params.r_cam, theta_cam, phi_cam,
                                                                 params.fov_y_deg, integrator_mode, camera_mode,
                                                                 bg_mode_host, bg_sigma_rad_host, bg_peak_host,
                                                                 disk_on_host, disk_gain_host, disk_max_orders_host,
                                                                 d_inv[buf], d_unfinished, d_tile[buf]);
                    BH_CUDA_CHECK(cudaGetLastError());
                    BH_CUDA_CHECK(cudaMemcpyAsync(h_tile[buf], d_tile[buf], thisN * sizeof(float3), cudaMemcpyDeviceToHost, stream[buf]));
                }
                if (t > 0) {
                    int prev = (t - 1) % 2;
                    const int prev_y0 = static_cast<int>((t - 1) * tile_h);
                    const int prev_h = std::min(tile_h, params.height - prev_y0);
                    BH_CUDA_CHECK(cudaStreamSynchronize(stream[prev]));
                    if (params.check_invariants) {
                        Invariants tile{};
                        BH_CUDA_CHECK(cudaMemcpy(&tile, d_inv[prev], sizeof(tile), cudaMemcpyDeviceToHost));
                        maxima.hamiltonian = std::max(maxima.hamiltonian, tile.hamiltonian);
                        maxima.energy_error = std::max(maxima.energy_error, tile.energy_error);
                        maxima.momentum_error = std::max(maxima.momentum_error, tile.momentum_error);
                        maxima.steps = std::max(maxima.steps, tile.steps);
                        BH_CUDA_CHECK(cudaMemsetAsync(d_inv[prev], 0, sizeof(tile), stream[prev]));
                    }
                    // Accumulate this tile
                    for (int row = 0; row < prev_h; ++row) {
                        int y = prev_y0 + row;
                        size_t base_img = (size_t)y * params.width * 3;
                        size_t base_tile = (size_t)row * params.width;
                        for (size_t x = 0; x < static_cast<size_t>(params.width); ++x) {
                            float3 pix = h_tile[prev][base_tile + x];
                            accum[base_img + 3*x + 0] += pix.x;
                            accum[base_img + 3*x + 1] += pix.y;
                            accum[base_img + 3*x + 2] += pix.z;
                        }
                    }
                }
            }
            spp_done += pass_spp;
            bool do_ckpt = (p == passes - 1) || (params.checkpoint_every > 0 && ((p+1) % params.checkpoint_every == 0));
            if (do_ckpt) {
                std::vector<unsigned char> out(3 * pixels);
                float inv = 1.0f / (float)spp_done;
                for (size_t i = 0, n = out.size()/3; i < n; ++i) {
                    float r = accum[3*i + 0] * inv;
                    float g = accum[3*i + 1] * inv;
                    float b = accum[3*i + 2] * inv;
                    r *= exposure_scale_host; g *= exposure_scale_host; b *= exposure_scale_host;
                    if (tonemap_mode_host == 1) {
                        // An overexposed positive channel saturates instead of
                        // turning black through infinity divided by infinity.
                        auto reinhard = [](float value) {
                            return value > FLT_MAX ? 1.0f : value / (1.0f + value);
                        };
                        r = reinhard(r);
                        g = reinhard(g);
                        b = reinhard(b);
                    }
                    if (gamma_host != 1.0f) {
                        const float inv_g = 1.0f / gamma_host;
                        r = powf(fmaxf(r, 0.0f), inv_g);
                        g = powf(fmaxf(g, 0.0f), inv_g);
                        b = powf(fmaxf(b, 0.0f), inv_g);
                    }
                    r = fminf(fmaxf(r, 0.0f), 1.0f);
                    g = fminf(fmaxf(g, 0.0f), 1.0f);
                    b = fminf(fmaxf(b, 0.0f), 1.0f);
                    out[3*i + 0] = (unsigned char)(255.0f * r);
                    out[3*i + 1] = (unsigned char)(255.0f * g);
                    out[3*i + 2] = (unsigned char)(255.0f * b);
                }
                if (!write_ppm(path, params.width, params.height, out)) {
                    std::fprintf(stderr, "Failed to write %s\n", path); return false;
                }
                if (params.check_invariants) {
                    std::printf("[checkpoint] %s @ %d spp  %s  max disk steps/ray=%u  "
                                "H|max=%.3e  dE/E|max=%.3e  dL/L|max=%.3e\n",
                                path, spp_done, maxima.steps ? "camera and disk" : "camera only",
                                maxima.steps, maxima.hamiltonian, maxima.energy_error, maxima.momentum_error);
                } else {
                    std::printf("[checkpoint] %s @ %d spp\n", path, spp_done);
                }
            }
        }
        BH_CUDA_CHECK(cudaMemcpy(&unfinished, d_unfinished, sizeof(unfinished), cudaMemcpyDeviceToHost));
        if (unfinished > 0) {
            std::fprintf(stderr, "[warn] %s: %llu of %llu rays could not be followed to the end. They are magenta.\n",
                         path, unfinished, (unsigned long long)params.width * params.height * spp_done);
        }
        return true;
    };

    if (params.frames <= 1) {
        if (!render_one(phi0, params.out_path)) return 1;
        std::printf("Wrote %s\n", params.out_path);
    } else {
        for (int i = 0; i < params.frames; ++i) {
            const double t = double(i) / params.frames;
            double phi = phi0 + 2.0 * BH_PI_D * params.turns * t;
            const int length = std::snprintf(frame_path.data(), frame_path.size(), params.out_pat, i);
            if (length < 0 || static_cast<size_t>(length) >= frame_path.size()) {
                std::fprintf(stderr, "Cannot format the output path for frame %d.\n", i);
                return 1;
            }
            if (!render_one(phi, frame_path.data())) return 1;
        }
        std::printf("Wrote %d frames matching pattern %s\n", params.frames, params.out_pat);
    }

    for (int i = 0; i < 2; ++i) {
        cudaFree(d_tile[i]);
        cudaFreeHost(h_tile[i]);
        cudaStreamDestroy(stream[i]);
        if (d_inv[i]) cudaFree(d_inv[i]);
    }
    cudaFree(d_unfinished);
    return 0;
}
