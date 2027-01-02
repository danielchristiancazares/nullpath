#pragma once

#ifdef __cplusplus
#include <cuda_runtime_api.h>

namespace nullpath {

// Positive codes are the radial cases in Dexter & Agol (2009), Table 1.
enum class Orbit : int {
    Forbidden = 0, MissingTurn = -1, Critical = -2, PolarLimit = -3, IntegrationLimit = -4,
    Captured = -5, BeyondExterior = -6,
    OuterCubic = 1, InnerCubic = 2, ComplexCubic = 3, Radial = 4,
    MixedQuartic = 5, ComplexQuartic = 6, OuterQuartic = 7, InnerQuartic = 8
};

enum class Branch : int { First, Direct, AfterTurn };

// M = E = 1. su and sm are the initial signs of du/dtau and dmu/dtau.
// tau is Mino time. Zero inverse radius denotes infinity.
struct Ray {
    double u0, uf, mu0, a, L, Q;
    int su, sm;
    Branch branch;
};

struct Endpoint {
    Orbit orbit;
    int radial_turns, polar_turns;
    double mino_time, mu, phi, t, affine;
};

// Find the nth encounter with mu = target, excluding the initial event.
struct LatitudeRay {
    double u0, target, mu0, a, L, Q;
    int su, sm, encounter;
};

struct Crossing {
    double u;
    Endpoint event;
};

extern "C" cudaError_t nullpath_cross(const LatitudeRay* rays, Crossing* results, int count);

// Host arrays, one result per ray. Transport errors are separate from
// each ray's orbit. At infinity phi remains unwrapped, t and affine diverge.
extern "C" cudaError_t nullpath_trace(const Ray* rays, Endpoint* results, int count);

extern "C" {
#endif

// Uniform affine times, start + i * step. uf sets the radial direction.
// Returns 0 for a completed grid, -1 for invalid arguments, -2 for an
// allocation error, -3 for a CUDA error or -4 for a nonphysical sample.
int nullpath_sample_affine(
    double u0, double uf, double mu0, double spin, double L, double Q,
    double start, double step, int n, double* u, double* mu, double* t, double* phi, double* affine);

#ifdef __cplusplus
} // extern "C"
} // namespace nullpath
#endif
