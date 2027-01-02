// Read batches from standard input. All coordinates use M = E = 1.
#include "nullpath.h"
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using nullpath::Branch;
using nullpath::Endpoint;
using nullpath::Ray;
using nullpath::LatitudeRay;
using nullpath::Crossing;

static void print_event(const Endpoint& p) {
    std::cout << static_cast<int>(p.orbit) << ' ' << p.radial_turns << ' ' << p.polar_turns << ' '
              << p.mino_time << ' ' << p.mu << ' ' << p.phi << ' ' << p.t << ' ' << p.affine << '\n';
}

static void trace(const std::vector<Ray>& rays) {
    std::vector<Endpoint> results(rays.size());
    const auto status = nullpath::nullpath_trace(rays.data(), results.data(), static_cast<int>(rays.size()));
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    for (const Endpoint& p : results) print_event(p);
}

static void trace(const std::vector<LatitudeRay>& rays) {
    std::vector<Crossing> hits(rays.size());
    const auto status = nullpath::nullpath_cross(rays.data(), hits.data(), static_cast<int>(rays.size()));
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    for (const Crossing& hit : hits) {
        std::cout << hit.u << ' ';
        print_event(hit.event);
    }
}

static Branch branch(const std::string& selection) {
    if (selection == "first") return Branch::First;
    if (selection == "direct") return Branch::Direct;
    if (selection == "return") return Branch::AfterTurn;
    throw std::invalid_argument("expected first, direct or return");
}

static void stream(std::istringstream& row, const Ray& ray) {
    double start, step;
    int count;
    std::string extra;
    if (!(row >> start >> step >> count) || row >> extra || count <= 0)
        throw std::invalid_argument("expected start step count");
    std::vector<double> u(count), mu(count), t(count), phi(count), affine(count);
    const int code = nullpath::nullpath_sample_affine(ray.u0, ray.uf, ray.mu0, ray.a, ray.L, ray.Q,
        start, step, count, u.data(), mu.data(), t.data(), phi.data(), affine.data());
    if (code) throw std::runtime_error("affine sampling failed with code " + std::to_string(code));
    for (int i = 0; i < count; ++i)
        std::cout << affine[i] << ' ' << u[i] << ' ' << mu[i] << ' ' << phi[i] << ' ' << t[i] << '\n';
}

int main(int argc, char** argv) {
    const std::string mode = argc == 1 ? "--radius" : argv[1];
    if (argc > 2 || (mode != "--radius" && mode != "--affine" && mode != "--latitude")) {
        std::cerr << "Read one ray per line from stdin. Use M = E = 1, u = 1/r, mu = cos(theta).\n"
                  << "  --radius   u0 uf mu0 a L Q su sm first|direct|return\n"
                  << "  --latitude u0 target_mu mu0 a L Q su sm encounter\n"
                  << "  --affine   u0 uf mu0 a L Q start step count\n";
        return mode == "--help" && argc == 2 ? 0 : 2;
    }
    std::cout << std::setprecision(17);
    if (mode == "--affine") std::cout << "# affine u mu phi t\n";
    else {
        std::cout << (mode == "--latitude" ? "# u " : "# ")
                  << "orbit radial_turns polar_turns mino mu phi t affine\n";
    }
    std::vector<Ray> rays;
    std::vector<LatitudeRay> planes;
    std::string line;
    int number = 0;
    try {
        while (std::getline(std::cin, line)) {
            ++number;
            std::istringstream row(line);
            row >> std::ws;
            if (row.eof() || row.peek() == '#') continue;
            if (mode == "--latitude") {
                LatitudeRay query{};
                std::string extra;
                if (!(row >> query.u0 >> query.target >> query.mu0 >> query.a >> query.L >> query.Q
                          >> query.su >> query.sm >> query.encounter) || row >> extra)
                    throw std::invalid_argument("expected u0 target_mu mu0 a L Q su sm encounter");
                planes.push_back(query);
                if (planes.size() == 65536) {
                    trace(planes);
                    planes.clear();
                }
                continue;
            }
            Ray ray{};
            if (!(row >> ray.u0 >> ray.uf >> ray.mu0 >> ray.a >> ray.L >> ray.Q))
                throw std::invalid_argument("expected u0 uf mu0 a L Q");
            if (mode == "--affine") {
                stream(row, ray);
                continue;
            }
            std::string selection, extra;
            if (!(row >> ray.su >> ray.sm >> selection) || row >> extra)
                throw std::invalid_argument("expected su sm first|direct|return");
            ray.branch = branch(selection);
            rays.push_back(ray);
            if (rays.size() == 65536) {
                trace(rays);
                rays.clear();
            }
        }
        if (!rays.empty()) trace(rays);
        if (!planes.empty()) trace(planes);
        if (std::cin.bad() || !std::cout) throw std::runtime_error("stream error");
    } catch (const std::exception& error) {
        std::cerr << "Line " << number << " - " << error.what() << '\n';
        return 1;
    }
    return 0;
}
