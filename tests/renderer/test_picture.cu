// Renders small pictures with render.cu and checks them against what an upright camera must see.
//
// Without spin a photon stays in one plane, so every pixel is followed back here with the textbook orbit equation
// u'' = -u + 3 u^2 (u = M/r, derivative with respect to the angle around the hole). With spin, seen from the equator, the
// left and right edges of the shadow are Bardeen's closed forms, and the left and right images of a star behind the hole
// are where Carter's equations put them. So is the inner edge of the disk, seen from above the pole. Nothing below uses
// kerr.h.

#define main render_main
#include "render.cu"
#undef main

static const char* PICTURE = "bin/render_test.ppm";
static const int W = 240, H = 135;
static const double R_CAM = 100.0, GAIN = 1500.0; // R_CAM in units of M, unless a check brings its own camera

struct Vec { double x, y, z; };
static Vec combine(double a, Vec p, double b, Vec q) { return {a * p.x + b * q.x, a * p.y + b * q.y, a * p.z + b * q.z}; }

static std::vector<unsigned char> picture(std::vector<const char*> options, int width = W, int height = H) {
    const auto w = std::to_string(width), h = std::to_string(height);
    std::vector<const char*> args = {"render", "--w", w.c_str(), "--h", h.c_str(), "--rcam", "50", "--disk-gain", "1500",
                                     "--bg-sigma", "1", "--bg-bright", "6", "--out", PICTURE};
    args.insert(args.end(), options.begin(), options.end());
    std::vector<unsigned char> rgb(3 * width * height);
    FILE* f = render_main((int)args.size(), const_cast<char**>(args.data())) == 0 ? fopen(PICTURE, "rb") : nullptr;
    if (!f || fseek(f, -(long)rgb.size(), SEEK_END) != 0 || fread(rgb.data(), 1, rgb.size(), f) != rgb.size()) {
        std::puts("[fail] no picture");
        std::exit(1);
    }
    fclose(f);
    return rgb;
}

// The byte render.cu writes for a brightness
static int level(double x) { return (int)(255.0 * std::pow(std::fmin(std::fmax(x, 0.0), 1.0), 1.0 / 2.2)); }

struct Seen {
    bool captured;     // the hole is behind this pixel
    double disk;       // red brightness of the disk, summed over the crossings that count
    bool unsure;       // within a hair of an edge
    Vec sky;           // unit vector toward the point of the sky behind everything
    double sky_boost;  // how much brighter the camera sees it, because light gains energy as it falls
};

// Follow the light of one pixel back from a camera at rest at radius R and polar angle theta, no spin
static Seen follow(int x, int y, double R, double theta, double fov, int orders) {
    const float2 j = jitter(x, y, 0);
    const double t = std::tan(fov * BH_PI_D / 360.0);
    const double right = (2.0 * (x + 0.5 + j.x) / W - 1.0) * t * W / H, up = (1.0 - 2.0 * (y + 0.5 + j.y) / H) * t;
    const double side = std::hypot(right, up), alpha = std::atan(side); // angle from the hole's center

    // In the plane of the orbit: `out` points from the hole to the camera, `across` toward the side the pixel looks at
    const Vec out = {std::sin(theta), 0.0, std::cos(theta)}, east = {0.0, 1.0, 0.0}, north = {-std::cos(theta), 0.0, std::sin(theta)};
    const Vec across = combine(right / side, east, up / side, north);

    const double f = 1.0 - 2.0 / R, b = R * std::sin(alpha) / std::sqrt(f);
    double u = 1.0 / R, v = std::sqrt(f) / (R * std::tan(alpha)); // v = du/dphi
    Seen s = {b * b < 27.0, 0.0, std::fabs(b * b / 27.0 - 1.0) < 1e-3, {}, std::pow(f, -1.5)};

    // The orbit crosses the disk's plane at this angle and every half turn after it
    double leg = out.z > 0.0 ? std::atan2(out.z, -across.z) : std::atan2(-out.z, across.z);
    double phi = 0.0;
    for (int order = 1;; ++order, leg = BH_PI_D) {
        const int n = (int)(leg / 0.005) + 1;
        const double h = leg / n;
        auto accel = [](double w) { return w * (3.0 * w - 1.0); };
        for (int i = 0; i < n; ++i) {
            const double k1 = accel(u), k2 = accel(u + 0.5 * h * v + 0.125 * h * h * k1), k3 = accel(u + h * v + 0.5 * h * h * k2);
            u += h * v + h * h / 6.0 * (k1 + 2.0 * k2);
            v += h / 6.0 * (k1 + 4.0 * k2 + k3);
            if (u < 0.0) { // out to the sky
                phi += (i + 1) * h - u / v;
                s.sky = combine(std::cos(phi), out, std::sin(phi), across);
            }
            if (u < 0.0 || u > 0.5) return s; // or back to the horizon
        }
        phi += leg;
        const double r = 1.0 / u;
        s.unsure |= std::fabs(r / 6.0 - 1.0) < 2e-3 || std::fabs(r / 40.0 - 1.0) < 2e-3;
        if (r > 6.0 && r < 40.0 && order <= orders) {
            // The photon travels toward the camera, and the disk circles toward +phi
            const double L = -b * (out.x * across.y - out.y * across.x);
            const double g = std::sqrt((1.0 - 3.0 / r) / f) / (1.0 - L * std::pow(r, -1.5));
            s.disk += 0.01 * GAIN * g * g * g / (r * r);
            if (order == orders) return s;
        }
    }
}

// Red brightness of the sky: one star straight behind the hole, or a gradient with a bright band along the equator. When the
// camera moves to the azimuth phi0, the star stays behind.
static double sky_red(Vec n, double theta, double phi0, bool star) {
    if (star) {
        const double x = n.x * std::cos(phi0) - n.y * std::sin(phi0);
        const double angle = std::acos(std::fmin(1.0, -(x * std::sin(theta) + n.z * std::cos(theta)))) * 180.0 / BH_PI_D;
        return 6.0 * std::exp(-0.5 * angle * angle) + 0.02;
    }
    const double v = 0.5 - 0.5 * n.z;
    return 0.02 * (1.0 - v) + 0.08 * v + 0.4 * std::exp(-50.0 * (v - 0.5) * (v - 0.5));
}

static int check_without_spin(const char* rcam, const char* theta, const char* phi0, const char* fov, const char* orders, const char* bg,
                              const char* mode) {
    std::vector<const char*> options = {"--rcam", rcam, "--theta", theta, "--phi0", phi0, "--fov", fov, "--disk-max-orders", orders,
                                        "--bg", bg, "--mode", mode};
    if (std::atoi(orders) == 0) options.push_back("--no-disk");
    const auto rgb = picture(options);
    const double angle = std::atof(theta) * BH_PI_D / 180.0, azimuth = std::atof(phi0) * BH_PI_D / 180.0;
    int checked = 0, wrong = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const Seen s = follow(x, y, 2.0 * std::atof(rcam), angle, std::atof(fov), std::atoi(orders));
            if (s.unsure) continue;
            const double red = s.disk > 0.0 ? s.disk : s.captured ? 0.0 : s.sky_boost * sky_red(s.sky, angle, azimuth, bg[0] == 'p');
            ++checked;
            wrong += std::abs(rgb[3 * (y * W + x)] - level(red)) > 1;
        }
    }
    std::printf("[picture] no spin, camera at %s Rs, theta %s, phi %s, fov %s, disk orders %s, sky %s, %s: %d of %d pixels checked, %d wrong\n",
                rcam, theta, phi0, fov, orders, bg, mode, checked, W * H, wrong);
    return wrong + (checked < 0.98 * W * H);
}

// How far from the center of the picture, in pixels, a camera on the equator at radius r sees the photon with L/E = b. The
// camera has no angular momentum; from far away one at rest sees the same.
static double offset(double a, double r, double b, const char* fov) {
    const double D = r * r - 2.0 * r + a * a, A = (r * r + a * a) * (r * r + a * a) - a * a * D;
    const double sine = r * r * std::sqrt(D) * b / (A - 2.0 * a * r * b);
    return std::fabs(std::tan(std::asin(sine))) / std::tan(std::atof(fov) * BH_PI_D / 360.0) * H / 2.0;
}

// L/E of the circular photon orbit that runs toward +phi (sign = +1) or -phi (-1), and its radius q
static double circular(double a, double sign, double& q) {
    q = 2.0 * (1.0 + std::cos(2.0 / 3.0 * std::acos(-sign * a)));
    return -(q * q * q - 3.0 * q * q + a * a * q + a * a) / (a * (q - 1.0));
}

// The angle a photon in the plane of the equator sweeps from the sky to the camera
static double sweep(double a, double r, double b) {
    const double k = (b - a) * (b - a), c2 = 2.0 * a * (a - b) - k, h = 2e-4;
    auto accel = [&](double w) { return w * (c2 + 3.0 * k * w); }; // the w^3 term is a^2 ((a - b)^2 - k) = 0
    auto turn = [&](double w) { return b + a * w * (2.0 - a * b * w) / (1.0 - 2.0 * w + a * a * w * w); };
    double w = 1.0 / r, v = std::sqrt(1.0 + w * w * (c2 + 2.0 * k * w)), phi = 0.0;
    while (w > 0.0) {
        const double k1 = accel(w), k2 = accel(w + 0.5 * h * v + 0.125 * h * h * k1), k3 = accel(w + h * v + 0.5 * h * h * k2);
        phi += h * turn(w + 0.5 * h * v);
        w += h * v + h * h / 6.0 * (k1 + 2.0 * k2);
        v += h / 6.0 * (k1 + 4.0 * k2 + k3);
    }
    return phi;
}

// Seen from the equator, the shadow of a spinning hole reaches as far as the two circular photon orbits
static int check_shadow(const char* spin, const char* rcam, const char* fov, const char* mode) {
    const auto rgb = picture({"--spin", spin, "--rcam", rcam, "--fov", fov, "--mode", mode, "--no-disk"});
    int left = 0, right = 0;
    for (int x = 0; x < W; ++x) {
        const int i = 3 * (H / 2 * W + x);
        if (rgb[i] + rgb[i + 1] + rgb[i + 2] == 0) ++(x < W / 2 ? left : right);
    }
    const double a = std::atof(spin), r = 2.0 * std::atof(rcam);
    auto edge = [&](double sign) { // +1: the left side, where the light runs toward +phi
        double q;
        const double b = circular(a, sign, q);
        return r < q ? W / 2.0 : offset(a, r, b, fov); // from inside the orbit, that whole side is dark
    };
    const bool ok = std::fabs(left - edge(1.0)) < 1.5 && std::fabs(right - edge(-1.0)) < 1.5;
    std::printf("[picture] spin %s, camera at %s Rs, %s: shadow %d px left and %d px right of the center, expected %.1f and %.1f\n",
                spin, rcam, mode, left, right, edge(1.0), edge(-1.0));
    return !ok;
}

// A star straight behind a hole is seen as a ring. Spin pushes the ring to one side.
static int check_ring(const char* spin, const char* rcam, const char* fov, const char* mode) {
    const auto rgb = picture({"--spin", spin, "--rcam", rcam, "--fov", fov, "--mode", mode, "--no-disk", "--bg", "point", "--bg-bright", "0.9"});
    const double a = std::atof(spin), r = 2.0 * std::atof(rcam);
    double seen[2], expected[2];
    for (int side = 0; side < 2; ++side) {
        double sum = 0.0, weight = 0.0;
        for (int i = 0; i < W / 2; ++i) { // outward from the center
            const double light = std::pow(rgb[3 * (H / 2 * W + (side == 0 ? W / 2 - 1 - i : W / 2 + i))] / 255.0, 2.2) - 0.02;
            if (light > 0.02) { sum += light * (i + 0.5); weight += light; }
        }
        seen[side] = sum / weight;
        // The image is where the light has gone half way round the hole
        const double sign = side == 0 ? 1.0 : -1.0;
        double q, near = std::fabs(circular(a, sign, q)) * 1.001, far = 0.9 * r;
        while (far - near > 1e-9) {
            const double b = 0.5 * (near + far);
            (std::fabs(sweep(a, r, sign * b)) > BH_PI_D ? near : far) = b;
        }
        expected[side] = offset(a, r, sign * near, fov);
    }
    const bool ok = std::fabs(seen[0] - expected[0]) < 1.0 && std::fabs(seen[1] - expected[1]) < 1.0;
    std::printf("[picture] spin %s, camera at %s Rs, %s: ring %.1f px left and %.1f px right of the center, expected %.1f and %.1f\n",
                spin, rcam, mode, seen[0], seen[1], expected[0], expected[1]);
    return !ok;
}

// Gas drifts inward by losing energy, so the disk ends at the circular orbit that has the least. Seen from above the pole,
// that edge is a circle.
static int check_disk(const char* spin, const char* mode) {
    const auto rgb = picture({"--spin", spin, "--theta", "0", "--fov", "14", "--bg", "point", "--bg-bright", "0", "--mode", mode});
    int seen[2] = {};
    for (int side = 0; side < 2; ++side) {
        for (int i = 60; i > 0 && seen[side] == 0; --i) { // inward from 11 M; the disk is orange, everything else is gray
            const int at = 3 * (H / 2 * W + (side == 0 ? W / 2 - 1 - i : W / 2 + i));
            if (rgb[at] == rgb[at + 2]) seen[side] = i + 1;
        }
    }
    const double a = std::atof(spin);
    auto energy = [&](double r) {
        const double w = a * std::pow(r, -1.5);
        return (1.0 - 2.0 / r + w) / std::sqrt(1.0 - 3.0 / r + 2.0 * w);
    };
    double edge;
    circular(a, 1.0, edge);
    for (edge += 1e-3; energy(edge + 1e-4) < energy(edge);) edge += 1e-4;

    // The radius at which a photon without angular momentum, arriving at the pole, left the plane of the disk
    auto start = [&](double k) {
        double w = 1.0 / R_CAM, theta = 0.0, dtheta = std::sqrt(k), h = 1e-3 / dtheta;
        double dw = std::sqrt((1.0 + a * a * w * w) * (1.0 + a * a * w * w) - k * w * w * (1.0 - 2.0 * w + a * a * w * w));
        while (theta < BH_PI_D / 2.0 && w > 0.0 && w < 1.0) {
            dw += h * w * (2.0 * a * a * (1.0 + a * a * w * w) - k * (1.0 - 3.0 * w + 2.0 * a * a * w * w));
            dtheta -= h * a * a * std::sin(theta) * std::cos(theta);
            w += h * dw;
            theta += h * dtheta;
        }
        return w > 0.0 ? 1.0 / w : 1e9;
    };
    double low = 0.01, high = 400.0;
    while (high - low > 1e-6) (start(0.5 * (low + high)) < edge ? low : high) = 0.5 * (low + high);
    const double sine = std::sqrt(low * (R_CAM * R_CAM - 2.0 * R_CAM + a * a)) / (R_CAM * R_CAM + a * a);
    const double expected = std::tan(std::asin(sine)) / std::tan(7.0 * BH_PI_D / 180.0) * H / 2.0;
    const bool ok = std::fabs(seen[0] - expected) < 1.5 && std::fabs(seen[1] - expected) < 1.5;
    std::printf("[picture] spin %s, from above, %s: disk ends %d px left and %d px right of the center, expected %.1f (r = %.2f M)\n",
                spin, mode, seen[0], seen[1], expected, edge);
    return !ok;
}

// No camera can stay at rest inside the horizon, which is at 1 Rs without spin and at 0.53 Rs at spin 0.998, or beyond a pole.
// And a picture without the option that was misspelled is not the picture that was asked for.
static int check_refusals() {
    const struct { std::vector<const char*> options; bool possible; } cases[] = {
        {{"--rcam", "0.6"}, false}, {{"--rcam", "0.6", "--spin", "0.998"}, true}, {{"--theta", "200"}, false}, {{"--theta", "180"}, true},
        {{"--spin=0.9"}, false}, {{"--spn", "0.9"}, false}, {{"--spin", "0,9"}, false}, {{"--samples", "2.5"}, false}, {{"--spin"}, false},
        {{"--mode", "acurate"}, false}, {{"--bg", "stars"}, false}, {{"--tonemap", "filmic"}, false}, {{"--bg-sigma", "0"}, false},
        {{"--mode", "Fast", "--bg", "point", "--tonemap", "reinhard", "--no-disk", "--check-invariants"}, true}};
    int wrong = 0;
    for (const auto& c : cases) {
        std::vector<const char*> args = {"render", "--w", "8", "--h", "8", "--out", PICTURE};
        args.insert(args.end(), c.options.begin(), c.options.end());
        const bool drawn = render_main((int)args.size(), const_cast<char**>(args.data())) == 0;
        std::printf("[picture]");
        for (const char* option : c.options) std::printf(" %s", option);
        std::printf(": %s\n", drawn ? "drawn" : "refused");
        wrong += drawn != c.possible;
    }
    return wrong;
}

// The one pixel cases use sample zero. Its two offsets are both 0.1612764596939087.
// The expected colors below are from independent radial and polar quadratures.
static int check_boundaries(const char* mode) {
    int wrong = 0;
    auto pixel = [&](const char* name, std::vector<const char*> options, int r, int g, int b) {
        options.insert(options.end(), {"--mode", mode});
        const auto rgb = picture(options, 1, 1);
        const int error = std::max({std::abs(rgb[0]-r), std::abs(rgb[1]-g), std::abs(rgb[2]-b)});
        if (error > 1) {
            ++wrong;
            std::printf("[fail] %s (%s) got (%d,%d,%d), expected (%d,%d,%d)\n",
                        name, mode, rgb[0], rgb[1], rgb[2], r, g, b);
        }
    };
    pixel("camera above disk", {"--rcam","10","--theta","89.999","--fov","10"}, 54,47,38);
    pixel("camera in disk", {"--rcam","10","--theta","90","--fov","10"}, 0,0,0);
    pixel("camera below disk", {"--rcam","10","--theta","90.001","--fov","10"}, 0,0,0);
    // The first equator crossing is in the gap at 5.119932 M. The second is at 7.510635 M.
    pixel("direct", {"--theta","20","--fov","14","--bg","point","--bg-bright","0","--disk-max-orders","1"}, 43,43,43);
    pixel("second order", {"--theta","20","--fov","14","--bg","point","--bg-bright","0","--disk-max-orders","2"}, 91,80,63);
    // The separated radial integral turns at 3.0003171791 M, outside the photon sphere.
    pixel("close escape", {"--rcam","38","--fov","16.863723754882812","--no-disk","--bg","point","--bg-bright","0"}, 43,43,43);
    for (auto polar : {"0", "180"}) {
        for (auto phi : {"0", "180"}) {
            pixel("axial ring", {"--theta",polar,"--phi0",phi,"--fov","51.06688","--no-disk",
                                 "--bg","point","--bg-sigma","0.005"}, 255,255,255);
        }
    }

    const auto limit = picture({"--mode",mode,"--spin","0.9","--theta","90","--rcam","1","--no-disk"});
    wrong += std::count_if(limit.begin(), limit.end(), [](unsigned char channel) { return channel != 0; });
    // Compare every pixel with the known b^2 = 27 M^2 shadow at two distant cameras.
    for (auto rcam : {"1000000", "50000000"}) {
        const double R = 2 * std::atof(rcam);
        const char* fov = R == 2e6 ? "0.0005" : "0.00001";
        const auto rgb = picture({"--mode",mode,"--rcam",rcam,"--fov",fov,"--no-disk"});
        const double scale = 2 * std::tan(std::atof(fov) * BH_PI_D / 360) / H;
        for (int y=0; y<H; ++y) for (int x=0; x<W; ++x) {
            const auto j = jitter(x,y,0);
            const double tangent = scale * std::hypot(x+0.5+j.x-W/2.0, y+0.5+j.y-H/2.0);
            const double b = R * std::sin(std::atan(tangent)) / std::sqrt(1-2/R);
            const int i = 3*(y*W+x);
            const bool black = rgb[i] == 0 && rgb[i+1] == 0 && rgb[i+2] == 0;
            const bool failed = rgb[i] == 255 && rgb[i+1] == 0 && rgb[i+2] == 255;
            wrong += failed || black != (b*b < 27);
        }
    }
    // At spin 0.99999 the horizon comes before the next equator crossing.
    pixel("near-extreme capture", {"--spin","0.99999","--fov","11"}, 0,0,0);
    if (std::string(mode) == "balanced") {
        // Static camera. The disk at 1.028502 M is outside the ISCO at 1.016167 M.
        pixel("near-extreme disk", {"--spin","0.999999","--theta","120","--fov","9","--exposure","16"}, 120,105,83);
    }
    const auto hole = picture({"--mode",mode,"--spin","0.99999","--fov","7"}, 40, 25);
    for (size_t i=0; i<hole.size(); i+=3)
        wrong += hole[i] == 255 && hole[i+1] == 0 && hole[i+2] == 255;
    std::printf("[picture] camera, disk order and horizon checks, %s: %d wrong\n", mode, wrong);
    return wrong;
}

// Independently evaluate a single sample where the shadow or a disk edge
// lies between adjacent representable fields of view. Other rows exercise
// the accumulated light from rays that visit the equator many times.
struct PixelCase {
    const char *mode, *spin, *rcam, *fov, *orders, *gain, *phi, *sigma, *peak;
    int expected[3];
};
#include "fixtures/kerr_pixels.h"

static int check_critical_pixels() {
    int wrong = 0;
    for (const auto& p : KERR_PIXELS) {
        std::vector<const char*> args{
            "--mode", p.mode, "--spin", p.spin, "--rcam", p.rcam, "--theta", "90",
            "--fov", p.fov, "--disk-max-orders", p.orders, "--disk-gain", p.gain,
            "--phi0", p.phi, "--bg", "point", "--bg-sigma", p.sigma, "--bg-bright", p.peak};
        const auto rgb = picture(args, 3, 1);
        int error = 0;
        for (int channel = 0; channel < 3; ++channel)
            error = std::max(error, std::abs(rgb[channel] - p.expected[channel]));
        if (error > 1) {
            ++wrong;
            std::printf("[fail] %s spin %s fov %s order %s got (%d,%d,%d), expected (%d,%d,%d)\n",
                        p.mode, p.spin, p.fov, p.orders, rgb[0], rgb[1], rgb[2],
                        p.expected[0], p.expected[1], p.expected[2]);
        }
    }
    std::printf("[picture] shadow edge and disk crossings, %zu samples, %d wrong\n",
                sizeof(KERR_PIXELS) / sizeof(PixelCase), wrong);
    return wrong;
}

// Check physical event times and radii before shading or quantization.
// One extra request after the last event detects spurious later periods.
struct CrossingCase {
    double spin, radius, theta, energy, angular, polar;
    int count;
    struct Expected {
        double time, radius;
        int direction;
    } events[8];
};
#include "fixtures/kerr_crossings.h"

struct Observed {
    double time;
    kerr_disk::Event event;
};

template<class Orbit>
__device__ void observe_events(const kerr_disk::Equator& plane, const Orbit& orbit, Observed* out, int count) {
    for (int i = 0; i <= count; ++i) {
        const double time = plane.time(i);
        out[i] = {time, orbit.at(time)};
    }
}

__global__ void crossing_kernel(const CrossingCase* cases, Observed* results) {
    const auto& c = cases[threadIdx.x];
    auto* out = results + 9*threadIdx.x;
    GeodesicStateD camera{};
    camera.r = c.radius;
    camera.theta = c.theta;
    camera.pt = -c.energy;
    camera.pphi = c.angular;
    camera.ptheta = c.polar;
    const KerrMotion<double> m(1, c.spin, camera);
    const double delta = kerr_delta_d(1, c.spin, c.radius);
    const double p = c.energy*c.radius*c.radius + m.B;
    camera.pr = sqrt(p*p - delta*m.K)/delta;
    const kerr_disk::Equator plane(m, camera, c.count+1);
    if (plane.q <= 0) {
        out[0] = {0, {kerr_disk::Location::PastDisk, 0, 0}};
    } else if (kerr_photon_captured(1, c.spin, c.radius, c.theta, camera.pt, c.polar, c.angular)) {
        const kerr_disk::Plunge<double> orbit(m, camera, plane.q, kerr_isco(1, c.spin));
        observe_events(plane, orbit, out, c.count);
    } else {
        const kerr_scattering::Scattering path(m);
        const kerr_disk::Return orbit(path.closest_approach(1/c.radius, camera.pr));
        observe_events(plane, orbit, out, c.count);
    }
}

static int check_crossings() {
    constexpr int rays = sizeof(CROSSINGS)/sizeof(CrossingCase);
    Observed results[9*rays];
    CrossingCase* cases;
    Observed* events;
    BH_CUDA_CHECK(cudaMalloc(&cases, sizeof(CROSSINGS)));
    BH_CUDA_CHECK(cudaMalloc(&events, sizeof(results)));
    BH_CUDA_CHECK(cudaMemcpy(cases, CROSSINGS, sizeof(CROSSINGS), cudaMemcpyHostToDevice));
    crossing_kernel<<<1, rays>>>(cases, events);
    BH_CUDA_CHECK(cudaGetLastError());
    BH_CUDA_CHECK(cudaMemcpy(results, events, sizeof(results), cudaMemcpyDeviceToHost));
    BH_CUDA_CHECK(cudaFree(events));
    BH_CUDA_CHECK(cudaFree(cases));

    int wrong = 0, total = 0;
    double worst = 0;
    for (int i = 0; i < rays; ++i) {
        const auto& c = CROSSINGS[i];
        for (int j = 0; j < c.count; ++j) {
            const auto& expected = c.events[j];
            const auto& hit = results[9*i+j];
            const double error = std::abs(1/hit.event.u-expected.radius)/expected.radius;
            worst = std::max(worst,error);
            ++total;
            if (hit.event.location != kerr_disk::Location::Crossing ||
                !(hit.event.velocity*expected.direction > 0 && error < 2e-12 &&
                  std::abs(hit.time-expected.time) < 8e-15*expected.time)) {
                std::printf("[fail] ray %d crossing %d: time %.17g, radius %.17g, expected %.17g %.17g\n",
                            i, j+1, hit.time, 1/hit.event.u, expected.time, expected.radius);
                ++wrong;
            }
        }
        if (results[9*i+c.count].event.location != kerr_disk::Location::PastDisk) {
            std::printf("[fail] ray %d did not stop after %d crossings\n", i, c.count);
            ++wrong;
        }
    }
    std::printf("[picture] %d equatorial crossings of %d rays, max relative radius error %.3g, %d wrong\n",
                total, rays, worst, wrong);
    return wrong;
}

int main() {
    int wrong = check_refusals() + check_critical_pixels() + check_crossings();
    for (const char* mode : {"balanced", "accurate"}) {
        wrong += check_boundaries(mode);
        wrong += check_without_spin("50", "80", "0", "14", "1", "gradient", mode);
        wrong += check_without_spin("50", "130", "0", "40", "3", "gradient", mode);
        wrong += check_without_spin("50", "80", "0", "40", "0", "point", mode);
        wrong += check_without_spin("50", "80", "3", "40", "0", "point", mode);
        wrong += check_without_spin("3", "70", "0", "100", "1", "gradient", mode);
        wrong += check_shadow("0.9", "50", "14", mode);
        wrong += check_shadow("-0.9", "50", "14", mode);
        wrong += check_shadow("0.998", "0.9", "120", mode); // inside the ergosphere
        wrong += check_ring("0.9", "10", "80", mode);
        wrong += check_ring("-0.9", "10", "80", mode);
        wrong += check_disk("0.9", mode);
        wrong += check_disk("-0.9", mode);
        wrong += check_disk("0.5", mode);
    }
    std::remove(PICTURE);
    std::puts(wrong == 0 ? "[pass] Picture test." : "[fail] Picture test.");
    return wrong != 0;
}
