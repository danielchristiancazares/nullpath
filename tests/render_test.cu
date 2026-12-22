// Renders small pictures with render.cu and checks them against what an upright camera must see.
//
// Without spin a photon stays in one plane, so every pixel is followed back here with the textbook orbit equation
// u'' = -u + 3 u^2 (u = M/r, derivative with respect to the angle around the hole). With spin, the left and right edges
// of the shadow seen from the equator are Bardeen's closed forms. Nothing below uses bh_kerr.h.

#define main render_main
#include "../render.cu"
#undef main

static const char* PICTURE = "bin/render_test.ppm";
static const int W = 240, H = 135;
static const double FOV = 14.0, R_CAM = 100.0, GAIN = 1500.0; // R_CAM in units of M

struct Vec { double x, y, z; };
static Vec combine(double a, Vec p, double b, Vec q) { return {a * p.x + b * q.x, a * p.y + b * q.y, a * p.z + b * q.z}; }

static std::vector<unsigned char> picture(std::vector<const char*> options) {
    std::vector<const char*> args = {"render", "--w", "240", "--h", "135", "--fov", "14", "--rcam", "50", "--disk-gain", "1500", "--out", PICTURE};
    args.insert(args.end(), options.begin(), options.end());
    std::vector<unsigned char> rgb(3 * W * H);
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
};

// Follow the light of one pixel back from a camera at rest at polar angle theta, no spin
static Seen follow(int x, int y, double theta, int orders) {
    const float2 j = jitter(x, y, 0);
    const double t = std::tan(FOV * BH_PI_D / 360.0);
    const double right = (2.0 * (x + 0.5 + j.x) / W - 1.0) * t * W / H, up = (1.0 - 2.0 * (y + 0.5 + j.y) / H) * t;
    const double side = std::hypot(right, up), alpha = std::atan(side); // angle from the hole's center

    // In the plane of the orbit: `out` points from the hole to the camera, `across` toward the side the pixel looks at
    const Vec out = {std::sin(theta), 0.0, std::cos(theta)}, east = {0.0, 1.0, 0.0}, north = {-std::cos(theta), 0.0, std::sin(theta)};
    const Vec across = combine(right / side, east, up / side, north);

    const double f = 1.0 - 2.0 / R_CAM, b = R_CAM * std::sin(alpha) / std::sqrt(f);
    double u = 1.0 / R_CAM, v = std::sqrt(f) / (R_CAM * std::tan(alpha)); // v = du/dphi
    Seen s = {b * b < 27.0, 0.0, std::fabs(b * b / 27.0 - 1.0) < 1e-3};

    // The orbit crosses the disk's plane at this angle and every half turn after it
    double leg = out.z > 0.0 ? std::atan2(out.z, -across.z) : std::atan2(-out.z, across.z);
    for (double phi = 0.0; orders > 0; leg = BH_PI_D) {
        const int n = (int)(leg / 0.005) + 1;
        const double h = leg / n;
        auto accel = [](double w) { return w * (3.0 * w - 1.0); };
        for (int i = 0; i < n; ++i) {
            const double k1 = accel(u), k2 = accel(u + 0.5 * h * v + 0.125 * h * h * k1), k3 = accel(u + h * v + 0.5 * h * h * k2);
            u += h * v + h * h / 6.0 * (k1 + 2.0 * k2);
            v += h / 6.0 * (k1 + 4.0 * k2 + k3);
            if (u < 0.0 || u > 0.5) return s; // out to the sky, or back to the horizon
        }
        phi += leg;
        const double r = 1.0 / u;
        s.unsure |= std::fabs(r / 6.0 - 1.0) < 2e-3 || std::fabs(r / 40.0 - 1.0) < 2e-3;
        if (r > 6.0 && r < 40.0) {
            // The photon travels toward the camera, and the disk circles toward +phi
            const double L = -b * (out.x * across.y - out.y * across.x);
            const double g = std::sqrt(1.0 - 3.0 / r) / (1.0 - L * std::pow(r, -1.5));
            s.disk += 0.01 * GAIN * g * g * g / (r * r);
            --orders;
        }
    }
    return s;
}

static int check_without_spin(const char* theta, const char* orders, const char* mode) {
    const auto rgb = picture({"--theta", theta, "--disk-max-orders", orders, "--mode", mode});
    int checked = 0, wrong = 0;
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const Seen s = follow(x, y, std::atof(theta) * BH_PI_D / 180.0, std::atoi(orders));
            if (s.unsure || (!s.captured && s.disk == 0.0)) continue; // an edge, or the sky
            ++checked;
            wrong += std::abs(rgb[3 * (y * W + x)] - level(s.disk)) > 1;
        }
    }
    std::printf("[picture] no spin, theta %s, disk orders %s, %s: %d disk and shadow pixels, %d wrong\n", theta, orders, mode, checked, wrong);
    return wrong + (checked < 10000);
}

// Seen from the equator, the shadow of a spinning hole reaches as far as the two circular photon orbits
static int check_with_spin(const char* spin, const char* rcam, const char* fov, const char* mode) {
    const auto rgb = picture({"--spin", spin, "--rcam", rcam, "--fov", fov, "--mode", mode, "--no-disk"});
    int left = 0, right = 0;
    for (int x = 0; x < W; ++x) {
        const int i = 3 * (H / 2 * W + x);
        if (rgb[i] + rgb[i + 1] + rgb[i + 2] == 0) ++(x < W / 2 ? left : right);
    }
    // For a camera without angular momentum; from far away one at rest sees the same
    const double a = std::atof(spin), r = 2.0 * std::atof(rcam);
    const double D = r * r - 2.0 * r + a * a, A = (r * r + a * a) * (r * r + a * a) - a * a * D;
    auto edge = [&](double sign) { // +1: the left side, where the light runs toward +phi
        const double q = 2.0 * (1.0 + std::cos(2.0 / 3.0 * std::acos(-sign * a)));
        if (r < q) return W / 2.0; // from inside the orbit, that whole side is dark
        const double b = -(q * q * q - 3.0 * q * q + a * a * q + a * a) / (a * (q - 1.0));
        const double s = r * r * std::sqrt(D) * b / (A - 2.0 * a * r * b); // sine of the angle from the center
        return std::fabs(std::tan(std::asin(s))) / std::tan(std::atof(fov) * BH_PI_D / 360.0) * H / 2.0;
    };
    const bool ok = std::fabs(left - edge(1.0)) < 1.5 && std::fabs(right - edge(-1.0)) < 1.5;
    std::printf("[picture] spin %s, camera at %s Rs, %s: shadow %d px left and %d px right of the center, expected %.1f and %.1f\n",
                spin, rcam, mode, left, right, edge(1.0), edge(-1.0));
    return !ok;
}

int main() {
    int wrong = 0;
    for (const char* mode : {"balanced", "accurate"}) {
        wrong += check_without_spin("80", "1", mode);
        wrong += check_without_spin("130", "3", mode);
        wrong += check_with_spin("0.9", "50", "14", mode);
        wrong += check_with_spin("-0.9", "50", "14", mode);
        wrong += check_with_spin("0.998", "0.9", "120", mode); // inside the ergosphere
    }
    std::remove(PICTURE);
    std::puts(wrong == 0 ? "[pass] Picture test." : "[fail] Picture test.");
    return wrong != 0;
}
