// Build the same kernels as the CLI in this translation unit so CUDA
// events can time device work separately from the public host calls.
#include "../cuda/geokerr_complete.cu"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace {
using namespace nullpath;

void check(cudaError_t code) {
    if (code != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(code));
        std::exit(1);
    }
}

template <class DeviceCall, class HostCall>
void measure(const char* name, int count, DeviceCall kernel, HostCall host) {
    cudaEvent_t start, stop;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&stop));
    std::vector<double> device_ms, host_ms;
    for (int i = -3; i < 11; ++i) {
        check(cudaEventRecord(start));
        kernel();
        check(cudaGetLastError());
        check(cudaEventRecord(stop));
        check(cudaEventSynchronize(stop));
        float time;
        check(cudaEventElapsedTime(&time, start, stop));
        auto begin = std::chrono::steady_clock::now();
        host();
        auto end = std::chrono::steady_clock::now();
        if (i >= 0) {
            device_ms.push_back(time);
            host_ms.push_back(std::chrono::duration<double, std::milli>(end - begin).count());
        }
    }
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(stop));
    std::sort(device_ms.begin(), device_ms.end());
    std::sort(host_ms.begin(), host_ms.end());
    std::printf("%-12s %7d %12.6f %12.6f\n", name, count, device_ms[5], host_ms[5]);
}

const Endpoint& event(const Endpoint& p) {
    return p;
}
const Endpoint& event(const Crossing& p) {
    return p.event;
}

template <class Input, class Output, class Generate>
void endpoints(const char* name, cudaError_t (*call)(const Input*, Output*, int), Generate generate) {
    constexpr int count = 32768;
    std::vector<Input> rays(count);
    std::vector<Output> results(count);
    for (int i = 0; i < count; ++i) rays[i] = generate(i, (i + 0.5) / count);
    Input* input;
    Output* output;
    check(cudaMalloc(&input, count * sizeof(Input)));
    check(cudaMalloc(&output, count * sizeof(Output)));
    check(cudaMemcpy(input, rays.data(), count * sizeof(Input), cudaMemcpyHostToDevice));
    measure(
        name, count,
        [&] {
            endpoint_kernel<<<1 + (count - 1) / endpoint_threads, endpoint_threads>>>(input, output, count);
        },
        [&] { check(call(rays.data(), results.data(), count)); });
    check(cudaFree(input));
    check(cudaFree(output));
    for (int i = 0; i < count; ++i) {
        const auto& p = event(results[i]);
        if (int(p.orbit) <= 0 || !std::isfinite(p.mino_time) || !std::isfinite(p.phi) ||
            !(fabs(p.mu) <= 1 && p.t > 0 && p.affine > 0)) {
            std::fprintf(stderr, "Unfinished %s ray %d, orbit %d\n", name, i, int(p.orbit));
            std::exit(1);
        }
    }
}

void stream() {
    constexpr int n = 4096;
    constexpr double step = 110.0 / (n - 1);
    std::vector<double> u(n), mu(n), t(n), phi(n), affine(n);
    double* data;
    check(cudaMalloc(&data, 5 * n * sizeof(double)));
    measure(
        "affine", n,
        [&] {
            geokerr_complete_stream_kernel<<<1 + (n - 1) / samples_per_block, stream_threads>>>(
                .01, .1, -.8, .5, 2, 36, 0, step, n, data, data + n, data + 2 * n, data + 3 * n, data + 4 * n);
        },
        [&] {
            if (geokerr_complete_stream_cuda(.01, .1, -.8, .5, 2, 36, 0, step, n, u.data(), mu.data(), t.data(),
                                             phi.data(), affine.data())) {
                std::fprintf(stderr, "Affine sampling failed\n");
                std::exit(1);
            }
        });
    check(cudaFree(data));
}
} // namespace

int main() {
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop, 0));
    std::printf("%s, compute capability %d.%d\n", prop.name, prop.major, prop.minor);
    std::puts("query          count    kernel_ms       api_ms");
    endpoints("return", nullpath_trace, [](int, double x) {
        return Ray{.025, .06, -.52, 1.96 * x - .98, 4, 49, 1, 1, Branch::AfterTurn};
    });
    endpoints("plunge", nullpath_trace, [](int, double x) {
        const double a = 1.96 * x - .98;
        return Ray{.02, .95 / (1 + sqrt(1 - a * a)), .45, a, -1.3, 4, 1, -1, Branch::Direct};
    });
    endpoints("critical", nullpath_trace, [](int i, double x) {
        const double shift = pow(10.0, -3 - 9 * x);
        return i % 2 ? Ray{.035, .06, .25, .9, -1.8, 27 + shift, 1, -1, Branch::AfterTurn}
                     : Ray{.035, .48, .25, .9, -1.8, 27 - shift, 1, -1, Branch::Direct};
    });
    endpoints("infinity", nullpath_trace,
              [](int, double x) { return Ray{0, 0, -.52, 1.96 * x - .98, 4, 49, 1, 1, Branch::AfterTurn}; });
    endpoints("latitude", nullpath_cross,
              [](int i, double x) { return LatitudeRay{.01, 0, -.8, .45 + .1 * x, 2, 36, 1, 1, 1 + i % 2}; });
    // Interleave all eight radial classes in each warp.
    endpoints("mixed", nullpath_trace, [](int i, double x) {
        switch (i % 8) {
            case 0:
                return Ray{.025, .06, -.52, 0, 4, 49, 1, 1, Branch::AfterTurn};
            case 1:
                return Ray{.48, .46, .25, 0, 3, 27, -1, -1, Branch::AfterTurn};
            case 2:
                return Ray{.02, .45, .45, 0, -1.3, 4, 1, -1, Branch::Direct};
            case 3:
                return Ray{.01, .1, 0, .5, .5, 0, 1, 1, Branch::Direct};
            case 4:
                return Ray{.02, .48, .45, .5 + .48 * x, -1.3, 4, 1, -1, Branch::Direct};
            case 5:
                return Ray{.02, .4, .96, .5, 0, -.2, 1, -1, Branch::Direct};
            case 6:
                return Ray{.04, .08, .96, .5 + .48 * x, -.3, 56, 1, -1, Branch::AfterTurn};
            default:
                return Ray{.525, .51, .2, .5, 2, 36, -1, -1, Branch::AfterTurn};
        }
    });
    stream();
}
