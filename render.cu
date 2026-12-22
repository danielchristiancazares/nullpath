#define BLACKHOLE_NO_MAIN
#include <cuda_runtime.h>
#include <cstdio>
#include <cmath>
#include <vector>
#include <string>
#include <cstdlib>
#include <algorithm>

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
    int disk_max_orders = 1;     // number of disk intersections to accumulate (1 = direct only)
};

#ifndef BH_FP64_GEODESIC
#define BH_FP64_GEODESIC 1
#endif

// Least angle, in radians, between the spin axis and any ray; the camera keeps twice that. Too small to see, but wide
// enough for the integrators, which lose the metric at the axis itself (within 1e-3 in FP32).
constexpr float OFF_AXIS = BH_FP64_GEODESIC ? 1e-4f : 2e-3f;

__device__ __host__ inline float3 make_float3_clamped(float x, float y, float z) {
    return make_float3(fminf(fmaxf(x, 0.f), 1.f), fminf(fmaxf(y, 0.f), 1.f), fminf(fmaxf(z, 0.f), 1.f));
}

// (Kerr metric, camera init, and Doppler are provided by headers)

__device__ inline float3 shade_disk(float r, float Rs, float g) {
    // Emissivity j(r) ~ r^{-2} with r in units of M; apply relativistic beaming: I_obs = g^3 I_em
    // The 0.01 keeps the brightness the disk has always had at the default mass, 10.
    float j = 0.01f * powf(fmaxf(r, 1.0f), -2.0f);
    float I = j * g * g * g;
    float3 base = make_float3(1.0f, 0.75f, 0.45f);
    // Return unclamped radiance; tone mapping and clamp later
    return make_float3(base.x * I, base.y * I, base.z * I);
}

// The color of the sky toward the unit vector n (z is the spin axis)
__device__ inline float3 sky_color(const double n[3], float theta_cam, int bg_mode, float bg_sigma_rad, float bg_peak) {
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

// (Hamiltonians provided by headers)

// (Kerr derivatives/integrator provided by headers)

// Turn a ray that is aimed at the spin axis aside, so that it passes OFF_AXIS from it. Units of M.
__device__ inline void keep_off_axis(GeodesicStateD& st, double a) {
    const double s = sin(st.theta), pth = st.ptheta, L0 = st.pphi;
    const double least = OFF_AXIS * sqrt(pth * pth + L0 * L0 / (s * s));
    if (fabs(L0) >= least) return;
    const double L = copysign(least, L0);
    double gtt, gtphi, gphiphi, grr, gthth;
    kerr_blocks_contra_d(1.0, a, st.r, st.theta, gtt, gtphi, gphiphi, grr, gthth);
    // Whatever 2H gains from the larger p_phi, p_theta gives back, so the photon stays null
    const double gain = 2.0 * gtphi * st.pt * (L - L0) + gphiphi * (L * L - L0 * L0);
    st.pphi = L;
    st.ptheta = copysign(sqrt(fmax(0.0, pth * pth - gain / gthth)), pth);
}

// Step along a ray in units of M: 1% of the radius, or near the spin axis 5% of the distance to it, because a ray
// swings round the axis quickly. Both shrink in proportion, so even a far camera or a near miss costs only a few
// hundred steps more.
template <typename State>
__device__ inline auto step_length(const State& st) {
    const auto s = sin(st.theta), pth_s = st.ptheta * s;
    return fmin(INTEGRATION_STEP_SIZE * st.r, 0.05f * st.r * st.r * s * s / sqrt(pth_s * pth_s + st.pphi * st.pphi));
}

// Kerr-aware render kernel
__global__ void renderKernel(int width, int height, int y0, int tile_h, int spp, int sample_offset,
                             float spin_a_over_M, float r_cam_Rs, float theta_cam, float phi_cam,
                             float fov_y_deg, int check_inv, int integrator_mode, int camera_mode,
                             int bg_mode, float bg_sigma_rad, float bg_peak,
                             int disk_on, float disk_gain, int disk_max_orders,
                             float* inv_max3, unsigned long long* unfinished, float3* out_tile) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int tileN = width * tile_h;
    if (idx >= tileN) return;
    int x = idx % width;
    int y = y0 + (idx / width);
    if (y >= height) return;

    // Units of M: every length below is r/M and the spin is a/M. In geometric units the picture depends on nothing
    // else, so the mass stays out and no step, tolerance or margin can be wrong for a heavy hole.
    const float M = 1.0f;
    SchwarzschildMetric metric(M);
    float Rs = metric.Rs; // still equals 2M
    float a = spin_a_over_M * M;
    float r_cam = r_cam_Rs * Rs;

    float aspect = (float)width / (float)height;
    float fov_y = fov_y_deg * BH_PI / 180.0f;
    float tan_half = tanf(0.5f * fov_y);

    float3 accum = make_float3(0,0,0);
    for (int s = 0; s < spp; ++s) {
        const float2 j = jitter(x, y, (unsigned)(sample_offset + s));
        float ndc_x = ((x + 0.5f + j.x) / (float)width) * 2.0f - 1.0f;
        float ndc_y = ((y + 0.5f + j.y) / (float)height) * 2.0f - 1.0f;
        float cam_x = ndc_x * aspect * tan_half;
        float cam_y = -ndc_y * tan_half;
        float cam_z = -1.0f; // forward points toward -r (toward the BH)
        float norm = rsqrtf(cam_x*cam_x + cam_y*cam_y + cam_z*cam_z);
        cam_x *= norm; cam_y *= norm; cam_z *= norm;

        // The picture is upright: right is +phi, up is north (-theta). The photon seen in this pixel arrives from the
        // direction (cam_x, cam_y, cam_z), so it travels the opposite way, and it is followed back in time.
        float n_r = -cam_z;
        float n_theta = cam_y;
        float n_phi = -cam_x;

        // The photon at the camera is FP64 in both builds; only the way back is FP32 in the fast one. Its energy is 1 as
        // the camera measures it, and that is what the energies at the disk and the sky are compared with below.
        GeodesicStateD camera;
        if (camera_mode == 1 || !kerr_static_timelike(M, a, r_cam, theta_cam)) {
            camera = init_ray_from_camera_zamo_d(M, a, r_cam, theta_cam, phi_cam, n_r, n_theta, n_phi);
        } else {
            camera = init_ray_from_camera_general_d(M, a, r_cam, theta_cam, phi_cam, n_r, n_theta, n_phi);
        }
        // The constants of motion decide the shadow. Integration only has to find where the ray crosses the disk.
        keep_off_axis(camera, a);
        const bool captured = kerr_photon_captured(M, a, camera.r, camera.theta, camera.pt, camera.ptheta, camera.pphi);
        const int wanted = disk_on ? disk_max_orders : 0; // how many crossings of the disk count
        const double r_in = kerr_isco(M, a), r_out = 40.0 * M;

        #if BH_FP64_GEODESIC
        GeodesicStateD state = camera;
        double pt0 = state.pt;
        double pphi0 = state.pphi;
        int orders = 0;
        float3 disk_rgb = make_float3(0,0,0);
        GeodesicStateD prev_state = state;
        const double rin = r_in, rout = r_out;

        bool finished = false;
        double h_next = -1e30; // adaptive mode: the step suggested by the previous one
        for (int step = 0; step < MAX_INTEGRATION_STEPS; ++step) {
            // No crossing is left once a ray from the hole falls inside the disk, or one from the sky has left it behind
            finished = orders == wanted || (captured ? state.pr > 0.0 && state.r < rin : state.pr < 0.0 && state.r > rout);
            if (finished) break;
            double h = -step_length(state);
            if (integrator_mode == 1) {
                h = fmax(h, h_next);
                double fac = rk4_adaptive_step_d(state, (double)M, (double)a, h, BH_RK_REL_TOL, BH_RK_ABS_TOL);
                h_next = fac > 0.0 ? h * fac : h;
                if (fac == 0.0) continue; // rejected: the state has not moved, and h is now shorter
            } else if (!integrateGeodesicKerrD(state, (double)M, (double)a, h)) {
                break;
            }
            double d_prev = prev_state.theta - (double)BH_PI_D*0.5;
            double d_curr = state.theta - (double)BH_PI_D*0.5;
            {
                // The plane itself belongs to one side, so a step that ends on it is still a single crossing
                if ((d_prev > 0) != (d_curr > 0)) {
                    double alpha = d_prev / (d_prev - d_curr);
                    double r_cross = prev_state.r + alpha * (state.r - prev_state.r);
                    if (r_cross >= rin && r_cross <= rout) {
                        GeodesicStateD cross = state;
                        cross.r = r_cross;
                        cross.theta = (double)BH_PI_D*0.5;
                        cross.pt = prev_state.pt + alpha * (state.pt - prev_state.pt);
                        cross.pphi = prev_state.pphi + alpha * (state.pphi - prev_state.pphi);
                        float g_boost = (float)doppler_g_general_d(cross, (double)M, (double)a, 1.0);
                        float3 c = shade_disk((float)r_cross, Rs, g_boost);
                        disk_rgb.x += c.x * disk_gain;
                        disk_rgb.y += c.y * disk_gain;
                        disk_rgb.z += c.z * disk_gain;
                        orders++;
                        if (check_inv && inv_max3) {
                            // Drift of the integrated state; `cross` is interpolated and would add its own error
                            double gtt, gtphi, gphiphi, grr, gthth;
                            kerr_blocks_contra_d((double)M, (double)a, state.r, state.theta, gtt, gtphi, gphiphi, grr, gthth);
                            double Hc = 0.5*(gtt*state.pt*state.pt + 2.0*gtphi*state.pt*state.pphi + gphiphi*state.pphi*state.pphi
                                             + grr*state.pr*state.pr + gthth*state.ptheta*state.ptheta);
                            float Habs = (float)fabs(Hc);
                            float Erel = (float)(fabs(state.pt - pt0) / fmax(1e-12, fabs(pt0)));
                            float Lrel = (float)(fabs(state.pphi - pphi0) / fmax(1e-12, fabs(pphi0)));
                            atomicMaxFloat(&inv_max3[0], Habs);
                            atomicMaxFloat(&inv_max3[1], Erel);
                            atomicMaxFloat(&inv_max3[2], Lrel);
                        }
                    }
                }
            }
            prev_state = state;
        }
        #else
        GeodesicState state;
        state.r = (float)camera.r; state.theta = (float)camera.theta; state.phi = (float)camera.phi;
        state.pt = (float)camera.pt; state.pr = (float)camera.pr;
        state.ptheta = (float)camera.ptheta; state.pphi = (float)camera.pphi;
        float pt0 = state.pt;
        float pphi0 = state.pphi;
        int orders = 0;
        float3 disk_rgb = make_float3(0,0,0);
        GeodesicState prev_state = state;
        const float rin = (float)r_in, rout = (float)r_out;
        
        bool finished = false;
        for (int step = 0; step < MAX_INTEGRATION_STEPS; ++step) {
            finished = orders == wanted || (captured ? state.pr > 0.0f && state.r < rin : state.pr < 0.0f && state.r > rout);
            if (finished) break;
            bool ok = false;
            float h = -step_length(state);
            if (a == 0.0f) ok = integrateGeodesic(state, metric, h);
            else ok = integrateGeodesicKerr(state, M, a, h);
            if (!ok) break;
            float d_prev = prev_state.theta - BH_PI*0.5f;
            float d_curr = state.theta - BH_PI*0.5f;
            {
                if ((d_prev > 0) != (d_curr > 0)) {
                    float alpha = d_prev / (d_prev - d_curr);
                    float r_cross = prev_state.r + alpha * (state.r - prev_state.r);
                    if (r_cross >= rin && r_cross <= rout) {
                        GeodesicState cross = state;
                        cross.r = r_cross; cross.theta = PI_F*0.5f;
                        cross.pt = prev_state.pt + alpha * (state.pt - prev_state.pt);
                        cross.pphi = prev_state.pphi + alpha * (state.pphi - prev_state.pphi);
                        float g_boost = doppler_g_general(cross, M, a, 1.0f);
                        float3 c = shade_disk((float)r_cross, Rs, g_boost);
                        disk_rgb.x += c.x * disk_gain;
                        disk_rgb.y += c.y * disk_gain;
                        disk_rgb.z += c.z * disk_gain;
                        orders++;
                        if (check_inv && inv_max3) {
                            float Hc = (a == 0.0f) ? hamiltonian_schwarzschild(state, Rs) : hamiltonian_kerr(state, M, a);
                            float Habs = fabsf(Hc);
                            float Erel = fabsf(state.pt - pt0) / fmaxf(1e-9f, fabsf(pt0));
                            float Lrel = fabsf(state.pphi - pphi0) / fmaxf(1e-9f, fabsf(pphi0));
                            atomicMaxFloat(&inv_max3[0], Habs);
                            atomicMaxFloat(&inv_max3[1], Erel);
                            atomicMaxFloat(&inv_max3[2], Lrel);
                        }
                    }
                }
            }
            prev_state = state;
        }
        #endif

        // Behind everything is the sky. Its light was bent on the way here, so ask where it came from.
        double sky[3];
        if (finished && orders == 0 && !captured) finished = kerr_photon_origin(M, a, camera, sky);

        float3 color;
        if (!finished) {
            // Out of steps, or the integrator gave up, before the end of the ray was found. That is no result, so it
            // gets a color no scene contains, and render_one() reports how many rays it happened to.
            color = make_float3(1,0,1);
            atomicAdd(unfinished, 1ull);
        } else if (orders > 0) {
            color = disk_rgb; // it hides whatever is behind it, the hole included
        } else if (captured) {
            color = make_float3(0,0,0);
        } else {
            if (check_inv && inv_max3) {
                #if BH_FP64_GEODESIC
                double gtt, gtphi, gphiphi, grr, gthth;
                kerr_blocks_contra_d((double)M, (double)a, state.r, state.theta, gtt, gtphi, gphiphi, grr, gthth);
                double Hf = 0.5*(gtt*state.pt*state.pt + 2.0*gtphi*state.pt*state.pphi + gphiphi*state.pphi*state.pphi
                                  + grr*state.pr*state.pr + gthth*state.ptheta*state.ptheta);
                float Habs = (float)fabs(Hf);
                float Erel = (float)(fabs(state.pt - pt0) / fmax(1e-12, fabs(pt0)));
                float Lrel = (float)(fabs(state.pphi - pphi0) / fmax(1e-12, fabs(pphi0)));
                #else
                float Hf = (a == 0.0f) ? hamiltonian_schwarzschild(state, Rs) : hamiltonian_kerr(state, M, a);
                float Habs = fabsf(Hf);
                float Erel = fabsf(state.pt - pt0) / fmaxf(1e-9f, fabsf(pt0));
                float Lrel = fabsf(state.pphi - pphi0) / fmaxf(1e-9f, fabsf(pphi0));
                #endif
                atomicMaxFloat(&inv_max3[0], Habs);
                atomicMaxFloat(&inv_max3[1], Erel);
                atomicMaxFloat(&inv_max3[2], Lrel);
            }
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
        while (*p >= '0' && *p <= '9') ++p;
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
        auto nexti = [&](int& ref){ ref = (int)strtol(value, &end, 10); ok = end != value && !*end; ++i; };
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
    if (params.samples <= 0) {
        std::fprintf(stderr, "Invalid samples per pixel.\n");
        return 1;
    }
    if (params.spp_total < 0) {
        std::fprintf(stderr, "Invalid total spp.\n");
        return 1;
    }
    if (params.frames <= 0) {
        std::fprintf(stderr, "Invalid frame count.\n");
        return 1;
    }
    if (params.mass <= 0.0f || params.r_cam <= 0.0f) {
        std::fprintf(stderr, "Invalid mass or camera radius.\n");
        return 1;
    }
    if (fabsf(params.spin) >= 1.0f) {
        std::fprintf(stderr, "Spin must satisfy |a/M| < 1.\n");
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
    if (params.bg_sigma_deg <= 0.0f) {
        std::fprintf(stderr, "Invalid star width; expected more than 0 degrees.\n");
        return 1;
    }

    auto tolower_str = [](std::string s){ for (auto& c: s) c = (char)tolower(c); return s; };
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

    auto deg2rad = [](float d){ return d * PI_F / 180.0f; };
    float theta_cam = deg2rad(params.theta_deg);
    // On the spin axis itself a camera has no "right"; just beside it the view is the same.
    if (fabsf(sinf(theta_cam)) < 2 * OFF_AXIS) theta_cam = cosf(theta_cam) > 0.0f ? 2 * OFF_AXIS : PI_F - 2 * OFF_AXIS;
    float phi0 = deg2rad(params.phi0_deg);

    // Allocate reusable resources once
    const int tile_h = params.tile_h;
    const size_t tileN = (size_t)params.width * (size_t)tile_h;
    float3* d_tile[2] = {nullptr, nullptr};
    float3* h_tile[2] = {nullptr, nullptr};
    cudaStream_t stream[2] = {nullptr, nullptr};
    float* d_inv[2] = {nullptr, nullptr};
    unsigned long long* d_unfinished = nullptr; // rays per frame that could not be followed to the end
    BH_CUDA_CHECK(cudaMalloc(&d_unfinished, sizeof(*d_unfinished)));
    for (int i = 0; i < 2; ++i) {
        BH_CUDA_CHECK(cudaMalloc(&d_tile[i], tileN * sizeof(float3)));
        BH_CUDA_CHECK(cudaHostAlloc((void**)&h_tile[i], tileN * sizeof(float3), cudaHostAllocDefault));
        BH_CUDA_CHECK(cudaStreamCreate(&stream[i]));
        if (params.check_invariants) {
            BH_CUDA_CHECK(cudaMalloc(&d_inv[i], 3 * sizeof(float)));
            BH_CUDA_CHECK(cudaMemsetAsync(d_inv[i], 0, 3 * sizeof(float), stream[i]));
        }
    }

    int minGrid = 0, blockSize = 0;
    cudaOccupancyMaxPotentialBlockSize(&minGrid, &blockSize, renderKernel, 0, 0);
    if (blockSize <= 0) blockSize = 256;

    // Tone mapping / gamma / exposure parameters
    int tonemap_mode_host = (tonemap_s == "reinhard") ? 1 : 0;
    float exposure_scale_host = powf(2.0f, params.exposure_ev);
    float gamma_host = (params.gamma <= 0.0f ? 1.0f : params.gamma);

    // Background mode
    int bg_mode_host = (bg_s == "point") ? 1 : 0; // 0=gradient,1=point-source
    float bg_sigma_rad_host = params.bg_sigma_deg * PI_F / 180.0f;
    float bg_peak_host = params.bg_brightness;
    int disk_on_host = params.disk_on ? 1 : 0;
    float disk_gain_host = params.disk_gain;
    int disk_max_orders_host = std::max(1, params.disk_max_orders);

    auto render_one = [&](float phi_cam, const char* path) -> bool {
        int total_spp = (params.spp_total > 0 ? params.spp_total : params.samples);
        int batch = std::max(1, params.samples);
        int passes = (total_spp + batch - 1) / batch;
        std::vector<float> accum((size_t)params.width * params.height * 3, 0.0f);
        int spp_done = 0;
        float inv_max_host[3] = {0,0,0};
        unsigned long long unfinished = 0;
        BH_CUDA_CHECK(cudaMemcpy(d_unfinished, &unfinished, sizeof(unfinished), cudaMemcpyHostToDevice));
        for (int p = 0; p < passes; ++p) {
            int pass_spp = std::min(batch, total_spp - spp_done);
            // Render all tiles for this pass and accumulate
            int tiles = (params.height + tile_h - 1) / tile_h;
            for (int t = 0; t < tiles + 1; ++t) {
                int buf = t % 2;
                int y0 = t * tile_h;
                if (t < tiles) {
                    size_t thisN = (size_t)params.width * (size_t)tile_h;
                    dim3 block(blockSize);
                    dim3 grid((unsigned)((thisN + block.x - 1) / block.x));
                    // integrator_mode: 0=fixed RK4, 1=adaptive; camera_mode: 0=static, 1=ZAMO (host decides)
                    int integrator_mode = integrator_mode_host;
                    int camera_mode = camera_mode_host;
                    renderKernel<<<grid, block, 0, stream[buf]>>>(params.width, params.height, y0, tile_h, pass_spp, spp_done,
                                                                 params.spin, params.r_cam, theta_cam, phi_cam,
                                                                 params.fov_y_deg, params.check_invariants, integrator_mode, camera_mode,
                                                                 bg_mode_host, bg_sigma_rad_host, bg_peak_host,
                                                                 disk_on_host, disk_gain_host, disk_max_orders_host,
                                                                 d_inv[buf], d_unfinished, d_tile[buf]);
                    BH_CUDA_CHECK(cudaGetLastError());
                    BH_CUDA_CHECK(cudaMemcpyAsync(h_tile[buf], d_tile[buf], thisN * sizeof(float3), cudaMemcpyDeviceToHost, stream[buf]));
                }
                if (t > 0) {
                    int prev = (t - 1) % 2;
                    int prev_y0 = (t - 1) * tile_h;
                    int prev_h = (prev_y0 + tile_h <= params.height) ? tile_h : (params.height - prev_y0);
                    BH_CUDA_CHECK(cudaStreamSynchronize(stream[prev]));
                    if (params.check_invariants) {
                        float inv3[3];
                        BH_CUDA_CHECK(cudaMemcpy(inv3, d_inv[prev], 3 * sizeof(float), cudaMemcpyDeviceToHost));
                        inv_max_host[0] = std::max(inv_max_host[0], inv3[0]);
                        inv_max_host[1] = std::max(inv_max_host[1], inv3[1]);
                        inv_max_host[2] = std::max(inv_max_host[2], inv3[2]);
                        BH_CUDA_CHECK(cudaMemsetAsync(d_inv[prev], 0, 3 * sizeof(float), stream[prev]));
                    }
                    // Accumulate this tile
                    for (int row = 0; row < prev_h; ++row) {
                        int y = prev_y0 + row;
                        size_t base_img = (size_t)y * params.width * 3;
                        size_t base_tile = (size_t)row * params.width;
                        for (int x = 0; x < params.width; ++x) {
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
                std::vector<unsigned char> out((size_t)params.width * params.height * 3);
                float inv = 1.0f / (float)spp_done;
                for (size_t i = 0, n = out.size()/3; i < n; ++i) {
                    float r = accum[3*i + 0] * inv;
                    float g = accum[3*i + 1] * inv;
                    float b = accum[3*i + 2] * inv;
                    r *= exposure_scale_host; g *= exposure_scale_host; b *= exposure_scale_host;
                    if (tonemap_mode_host == 1) {
                        r = r / (1.0f + r);
                        g = g / (1.0f + g);
                        b = b / (1.0f + b);
                    }
                    if (fabsf(gamma_host - 1.0f) > 1e-6f) {
                        float inv_g = 1.0f / fmaxf(1e-6f, gamma_host);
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
                    std::printf("[checkpoint] %s @ %d spp  H|max=%.3e  dE/E|max=%.3e  dL/L|max=%.3e\n",
                                path, spp_done, inv_max_host[0], inv_max_host[1], inv_max_host[2]);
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
        if (!validate_out_pattern(params.out_pat)) {
            std::fprintf(stderr, "Invalid --outpat (expected a single %%d-like specifier).\n");
            return 1;
        }
        for (int i = 0; i < params.frames; ++i) {
            float t = (float)i / (float)params.frames;
            float phi = phi0 + 2.0f * PI_F * params.turns * t;
            char path[512];
            snprintf(path, sizeof(path), params.out_pat, i);
            if (!render_one(phi, path)) return 1;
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
