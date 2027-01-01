"""Compare both CUDA parameterizations with canonical Hamiltonian integration."""

import csv
import ctypes as ct
import math
import os
import struct
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from typing import NamedTuple

import mpmath as mp

BUILD = Path(__file__).resolve().parents[1] / "build"


class Ray(NamedTuple):
    u0: float
    uf: float
    mu0: float
    spin: float
    angular: float
    carter: float


def rays():
    yield "original", Ray(0.01, 0.1, -0.8, 0.5, 2.0, 36.0)
    for spin in (-0.99999, -0.998, -0.9, -0.5, 0.0, 0.5, 0.9, 0.998, 0.99999):
        end = 0.95 / (1 + math.sqrt(1 - spin * spin))
        yield f"scatter {spin:+}", Ray(0.025, 0.06, -0.52, spin, 4.0, 49.0)
        yield f"polar {spin:+}", Ray(0.04, 0.08, 0.96, spin, -0.3, 56.0)
        yield f"plunge {spin:+}", Ray(0.02, end, 0.45, spin, -1.3, 4.0)
        yield f"escape {spin:+}", Ray(0.12, 0.025, -0.15, spin, 2.5, 9.0)
    # At r=3, L=-2a and Q=27 give a double radial root. In the
    # Schwarzschild case choose L=2 and Q=23 to avoid the polar axis.
    for spin, angular, critical in [(0.0, 2.0, 23.0), (0.9, -1.8, 27.0)]:
        for shift in (-1e-3, -1e-7, 1e-7, 1e-3):
            end = 0.06 if shift > 0 else 0.48
            yield (
                f"critical {spin:+} {shift:+}",
                Ray(0.035, end, 0.25, spin, angular, critical + shift),
            )
    yield "equatorial", Ray(0.02, 0.06, 0.0, 0.8, 6.0, 0.0)
    yield "near equator", Ray(0.02, 0.06, -0.0001, 0.8, 6.0, 1e-6)
    yield "vortical", Ray(0.05, 0.5, 0.65, 0.95, 0.15, -0.1)
    yield "radial", Ray(0.05, 0.48, -0.6, 0.0, 0.0, 0.0)
    yield "inner cubic", Ray(0.48, 0.46, 0.25, 0.0, 3.0, 27.0)
    yield "inner quartic", Ray(0.525, 0.51, 0.2, 0.5, 2.0, 36.0)
    yield "vortical axial", Ray(0.02, 0.4, 0.96, 0.5, 0.0, -0.2)
    yield "near latitude turn", Ray(0.02, 0.45, 0.5, 0.0, 3.0, math.nextafter(3.0, 4.0))
    yield "nearly axial", Ray(0.04, 0.08, 0.96, 0.9, 0.001, 56.0)
    yield "critical plunge", Ray(0.035, 0.48, 0.25, 0.9, -1.8, 27.0 - 1e-11)
    yield "critical return", Ray(0.035, 0.06, 0.25, 0.9, -1.8, 27.0 + 1e-11)


class Request(ct.Structure):
    _fields_ = [(name, ct.c_double) for name in Ray._fields] + [
        (name, ct.c_int) for name in ("su", "sm", "branch")
    ]


class Endpoint(ct.Structure):
    _fields_ = [(name, ct.c_int) for name in ("orbit", "radial", "polar")] + [
        (name, ct.c_double) for name in ("mino", "mu", "phi", "t", "affine")
    ]


def cuda_solver():
    lib = ct.CDLL(str(BUILD / "libgeokerr_cuda.so"))
    trace = lib.nullpath_trace
    trace.argtypes = [ct.POINTER(Request), ct.POINTER(Endpoint), ct.c_int]
    trace.restype = ct.c_int
    real = ct.c_double
    stream = lib.geokerr_complete_stream_cuda
    stream.argtypes = [real] * 8 + [ct.c_int] + [ct.POINTER(real)] * 5
    stream.restype = ct.c_int

    def endpoint(ray, turns):
        request = Request(*ray, 1 if ray.uf >= ray.u0 else -1, 1 if ray.mu0 <= 0 else -1, 1 + turns)
        result = Endpoint()
        code = trace(ct.byref(request), ct.byref(result), 1)
        if code or result.orbit <= 0 or result.radial != turns:
            raise ArithmeticError(f"CUDA status {code}, orbit {result.orbit}, turns {result.radial} for {ray}")
        return result

    def sample(ray, affine):
        values = [real() for _ in range(5)]
        code = stream(*ray, affine, 0.0, 1, *map(ct.byref, values))
        if code:
            raise ArithmeticError(f"CUDA returned {code} at {affine}")
        if values[-1].value != affine:
            raise ArithmeticError("CUDA returned a different affine time")
        return tuple(x.value for x in values[:4])

    return sample, endpoint


def hamiltonian(ray, digits):
    u, uf, mu, a, angular, q = map(mp.mpf, ray)
    r = 1 / u
    delta, sine2 = r * r - 2 * r + a * a, 1 - mu * mu
    radial = (r * r + a * a - a * angular) ** 2 - delta * (q + (angular - a) ** 2)
    polar = (q - mu * mu * (angular * angular / sine2 - a * a)) / sine2
    if min(radial, polar) < 0:
        raise ValueError("Nonphysical initial momenta")
    pr = (-1 if uf >= u else 1) * mp.sqrt(radial) / delta
    pm = (1 if mu <= 0 else -1) * mp.sqrt(polar)

    # Canonical momenta conjugate to r and cos(theta), with p_t = -1.
    # No roots, elliptic integrals or branch choices after initialization.
    def rates(affine, state):
        r, m, pr, pm, _t, _phi = state
        delta = r * r - 2 * r + a * a
        sigma = r * r + a * a * m * m
        p = (r * r + a * a - a * angular) / delta
        sine2 = 1 - m * m
        return [
            delta * pr / sigma,
            sine2 * pm / sigma,
            (2 * r * p - (r - 1) * (pr * pr + p * p)) / sigma,
            m * (pm * pm + a * a - (angular / sine2) ** 2) / sigma,
            ((r * r + a * a) * p + a * (angular - a * sine2)) / sigma,
            (a * p + angular / sine2 - a) / sigma,
        ]

    return mp.odefun(
        rates,
        0,
        [r, mu, pr, pm, mp.mpf(0), mp.mpf(0)],
        tol=mp.mpf(10) ** (-digits),
        degree=digits - 5,
    )


def radial_turns(name, ray):
    if name.startswith("critical"):
        return int(ray.carter > (23 if ray.spin == 0 else 27))
    return int(name.startswith(("original", "scatter", "polar", "equatorial", "near equator",
                                "inner", "nearly axial")))


def at_radius(reference, ray, turns, digits):
    """Bracket the desired crossing in forward affine time, then solve for it."""
    target, a = 1 / mp.mpf(ray.uf), mp.mpf(ray.spin)
    horizon = 1 + mp.sqrt(1 - a*a)
    outward = (ray.uf < ray.u0) != (turns == 1)
    direction = 1 if outward else -1
    lam = mp.mpf(0)
    # Bound |dr/dlambda| by |r^2+a(a-L)|/r^2 outside the horizon.
    for _ in range(2000):
        r, _m, pr, *_ = reference(lam)
        if direction*pr > 0 and direction*(r-target) >= 0:
            break
        lo = lam
        lam += (r-horizon) / (3*(1 + abs(a*(a-ray.angular))/max(horizon, r/2)**2))
    else:
        raise ArithmeticError(f"No crossing at {target} on {ray}")
    hi = lam
    for _ in range(30):
        r, m, pr, _pm, t, phi = reference(lam)
        rate = (r*r - 2*r + a*a)*pr / (r*r + a*a*m*m)
        correction = (r-target)/rate
        if abs(correction) < mp.mpf(10)**(-digits) and direction*pr > 0:
            return lam, m, t, phi
        if direction*pr > 0 and direction*(r-target) > 0:
            hi = lam
        else:
            lo = lam
        candidate = lam - correction
        lam = candidate if lo < candidate < hi else (lo+hi)/2
    raise ArithmeticError(f"Cannot refine the crossing on {ray}")


def integrate(ray, turns, digits):
    with mp.workdps(digits + 18):
        solution = hamiltonian(ray, digits)
        radial = tuple(map(float, at_radius(solution, ray, turns, digits)))
        duration = radial[0]
        times = {duration * (i/12) for i in range(1, 13)}
        times.update(t for t in (0.01, 0.1, 1.0, 6.0) if t < duration)
        grid = []
        for value in sorted(times):
            r, m, _pr, _pm, t, phi = solution(mp.mpf(value))
            grid.append((value, float(1/r), float(m), float(t), float(phi)))
        return radial, grid


def solve(item):
    name, ray = item
    turns = radial_turns(name, ray)
    first = integrate(ray, turns, 30)
    refined = integrate(ray, turns, 38)
    if first != refined and integrate(ray, turns, 46) != refined:
        raise ArithmeticError(f"Hamiltonian integrations disagree after rounding on {name}")
    print(f"Hamiltonian agreed after rounding for {name}", flush=True)
    return name, ray, turns, *refined


def ordered(value):
    # Map both signs of zero to 0 and adjacent binary64 numbers to
    # adjacent integers, including at powers of two.
    if not math.isfinite(value):
        raise ArithmeticError(f"Nonfinite coordinate {value}")
    bits = struct.unpack(">q", struct.pack(">d", value))[0]
    return bits if bits >= 0 else -(1 << 63) - bits


def distances(values, expected):
    return [abs(ordered(a) - ordered(b)) for a, b in zip(values, expected, strict=True)]


def measure(solutions, sample, endpoint):
    for name, ray, turns, radial, grid in solutions:
        result = endpoint(ray, turns)
        at_radius = (result.affine, result.mu, result.t, result.phi)
        errors = [abs(a-b)/max(1, abs(b)) for a, b in zip(at_radius, radial, strict=True)]
        yield [name, *ray, result.orbit, "radius", ray.uf, *at_radius, *radial, *errors]
        for lam, *expected in grid:
            observed = sample(ray, lam)
            yield [name, *ray, result.orbit, "affine", lam, *observed, *expected, *distances(observed, expected)]


def main():
    output = BUILD / "accuracy.csv"
    cases = sorted(rays(), key=lambda pair: not pair[0].startswith("critical"))
    workers = min(len(cases), len(os.sched_getaffinity(0)))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        rows = list(measure(pool.map(solve, cases), *cuda_solver()))
    with output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        fields = [f"{source}_{field}" for source in ("cuda", "reference", "error")
                  for field in ("u_or_affine", "mu", "t", "phi")]
        writer.writerow(["case", *Ray._fields, "orbit", "fixed", "target", *fields])
        writer.writerows(rows)
    if {row[7] for row in rows} != set(range(1, 9)):
        raise ArithmeticError("The study did not cover all eight radial classes")
    fixed = [e for row in rows if row[8] == "affine" for e in row[-4:]]
    radial = [e for row in rows if row[8] == "radius" for e in row[-4:]]
    print(f"{len(cases)} rays. See {output}")
    print(f"Fixed affine time: {len(fixed)} values, {fixed.count(0)} exact, worst {max(fixed)} ULP")
    print(f"Fixed radius: {len(radial)} values, worst scaled absolute error {max(radial):.3g}")
    if max(fixed) > 2 or not all(e < 1e-10 for e in radial):
        raise ArithmeticError("CUDA coordinates outside tolerance")


if __name__ == "__main__":
    main()
