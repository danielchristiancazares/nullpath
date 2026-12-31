"""Measure errors in two Kerr solvers independently of GeoKerr interpolation."""

import csv
import ctypes as ct
import math
import os
import struct
import subprocess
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


class Knot(NamedTuple):
    index: int
    orbit: int
    turns: int
    polar: int
    affine: float
    u: float
    mu: float
    t: float
    phi: float


def native_knots(ray):
    run = subprocess.run(
        [BUILD / "geokerr_knots"],
        input=" ".join(map(str, ray)) + "\n",
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    samples = []
    for line in run.stdout.splitlines():
        fields = line.split()
        samples.append(Knot(*map(int, fields[:4]), *map(float, fields[4:])))
    if len(samples) < 9 or samples[-1].index != 4096:
        raise ValueError(f"GeoKerr returned an incomplete grid. {run.stderr[:120]}")
    return samples


def cuda_solver():
    real = ct.c_double
    stream = ct.CDLL(str(BUILD / "libgeokerr_cuda.so")).geokerr_complete_stream_cuda
    stream.argtypes = [real] * 8 + [ct.c_int] + [ct.POINTER(real)] * 5
    stream.restype = ct.c_int

    def sample(ray, affine):
        values = [real() for _ in range(5)]
        code = stream(*ray, affine, 0.0, 1, *map(ct.byref, values))
        if code:
            raise ArithmeticError(f"CUDA returned {code} at {affine}")
        if values[-1].value != affine:
            raise ArithmeticError("CUDA returned a different affine time")
        return tuple(x.value for x in values[:4])

    return sample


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


def at_radius(reference, ray, knot, digits):
    # GeoKerr specifies u and computes lambda. Invert r(lambda) near
    # the returned point so that we can also score its native problem.
    lam, target, a = mp.mpf(knot.affine), 1 / mp.mpf(knot.u), mp.mpf(ray.spin)
    for _ in range(10):
        r, m, pr, _pm, t, phi = reference(lam)
        rate = (r * r - 2 * r + a * a) * pr / (r * r + a * a * m * m)
        correction = (r - target) / rate
        if abs(correction) < mp.mpf(10) ** (-digits):
            inward = (ray.uf >= ray.u0) != (knot.turns == 1)
            if (pr < 0) != inward:
                raise ArithmeticError(f"Wrong branch at knot {knot.index} on {ray}")
            return lam, m, t, phi
        lam -= correction
    raise ArithmeticError(f"Cannot locate knot {knot.index} on {ray}")


def integrate(ray, grid, knots, digits):
    with mp.workdps(digits + 18):
        solution = hamiltonian(ray, digits)
        affine_points = []
        for value in grid:
            r, m, _pr, _pm, t, phi = solution(mp.mpf(value))
            affine_points.append(tuple(map(float, (1 / r, m, t, phi))))
        radial_points = [
            tuple(map(float, at_radius(solution, ray, point, digits)))
            for point in knots
        ]
        return affine_points, radial_points


def solve(item):
    name, ray = item
    raw = native_knots(ray)
    if any(not all(map(math.isfinite, k)) for k in raw):
        raise ArithmeticError(f"Nonfinite GeoKerr output on {name}")
    times = [k.affine for k in raw]
    if all(x < y for x, y in zip([0.0] + times, times)):
        knots = raw
        grid = times
    else:
        # A backward native grid cannot test a forward trajectory.
        # Preserve the rejected points in the report. Check CUDA against
        # the Hamiltonian at independent forward times on those rays.
        knots = []
        grid = [1.0, 4.0, 8.0, 12.0, 16.0, 20.0, 24.0, 28.0, 32.0]
    grid = sorted(set(grid + [t for t in (0.01, 0.1, 1.0, 6.0) if t < grid[-1]]))
    first = integrate(ray, grid, knots, 30)
    refined = integrate(ray, grid, knots, 38)
    if first != refined:
        print(f"Checking {name} again at 64 decimal digits", flush=True)
        if integrate(ray, grid, knots, 46) != refined:
            raise ArithmeticError(
                f"The independent integrations disagree after rounding on {name}"
            )
    print(f"Hamiltonian agreed after rounding for {name}", flush=True)
    return name, ray, raw, grid, *refined


def ordered(value):
    # Map both signs of zero to 0 and adjacent binary64 numbers to
    # adjacent integers, including at powers of two.
    if not math.isfinite(value):
        raise ArithmeticError(f"Nonfinite coordinate {value}")
    bits = struct.unpack(">q", struct.pack(">d", value))[0]
    return bits if bits >= 0 else -(1 << 63) - bits


def distances(values, expected):
    return [abs(ordered(a) - ordered(b)) for a, b in zip(values, expected, strict=True)]


def measure(solutions, cuda):
    for name, ray, raw, grid, fixed, radial in solutions:
        knots = (
            {k.affine: (k, ref) for k, ref in zip(raw, radial, strict=True)}
            if radial
            else {}
        )
        if not knots:
            print(
                f"{name} has no forward GeoKerr grid. First affine time {raw[0].affine:.9g}"
            )
            for k in raw:
                yield [
                    name,
                    *ray,
                    "backward",
                    k.index,
                    k.orbit,
                    k.turns,
                    k.polar,
                    k.affine,
                    *k[5:],
                    *([""] * 24),
                ]
        for lam, ref in zip(grid, fixed, strict=True):
            observed = cuda(ray, lam)
            errors = distances(observed, ref)
            if lam in knots:
                point, at_u = knots[lam]
                yield [
                    name,
                    *ray,
                    "both",
                    point.index,
                    point.orbit,
                    point.turns,
                    point.polar,
                    lam,
                    *point[5:],
                    *observed,
                    *ref,
                    *at_u,
                    *errors,
                    *distances(point[5:], ref),
                    *distances((lam, *point[6:]), at_u),
                ]
            else:
                yield [
                    name,
                    *ray,
                    "cuda",
                    "",
                    raw[0].orbit,
                    "",
                    "",
                    lam,
                    *([""] * 4),
                    *observed,
                    *ref,
                    *([""] * 4),
                    *errors,
                    *([""] * 8),
                ]


def columns():
    yield from (
        "case",
        *Ray._fields,
        "comparison",
        "knot",
        "orbit",
        "turns",
        "polar",
        "affine",
    )
    for prefix in (
        "geokerr",
        "cuda",
        "reference",
        "reference_at_u",
        "cuda_ulps",
        "geokerr_ulps",
        "geokerr_at_u_ulps",
    ):
        first = "affine" if "at_u" in prefix else "u"
        for coordinate in (first, "mu", "t", "phi"):
            yield f"{prefix}_{coordinate}"


def summarize(rows):
    print("Comparison                      Values  Exact   <=2 ULP    Worst ULP")
    for title, method, subset in [
        ("CUDA at all times", "cuda_ulps", ("cuda", "both")),
        ("CUDA at GeoKerr times", "cuda_ulps", ("both",)),
        ("GeoKerr at returned times", "geokerr_ulps", ("both",)),
        ("GeoKerr at fixed u", "geokerr_at_u_ulps", ("both",)),
    ]:
        errors = [
            value
            for row in rows
            if row["comparison"] in subset
            for field, value in row.items()
            if field.startswith(method + "_")
        ]
        print(
            f"{title:30} {len(errors):6} {errors.count(0):6} {sum(e <= 2 for e in errors):9} {max(errors):12}"
        )


def main():
    # Only the parent uses CUDA. Spawn fresh interpreters for mpmath.
    output = BUILD / "accuracy.csv"
    cases = sorted(rays(), key=lambda pair: not pair[0].startswith("critical"))
    workers = min(len(cases), len(os.sched_getaffinity(0)))
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        solutions = pool.map(solve, cases)
        header = list(columns())
        rows = [
            dict(zip(header, row, strict=True))
            for row in measure(solutions, cuda_solver())
        ]
    with output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=header)
        writer.writeheader()
        writer.writerows(rows)
    summarize(rows)
    print(f"Results for {len(cases)} rays in {output}")


if __name__ == "__main__":
    main()
