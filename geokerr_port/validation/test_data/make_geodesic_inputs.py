"""Writes geodesic_inputs.dat, the photons for which NullPath is compared with GeoKerr.

    python make_geodesic_inputs.py

The grid of docs/PLAN.md: four spins, a camera on the equator and one 30 degrees above it, and light from just inside the edge
of the shadow to far away from the hole. reference/geodesic_batch.f explains the columns and finds the answers.
"""
from math import pi, sin, sqrt
from pathlib import Path


def edge(a, theta, right, up):
    """How far from the hole, seen from far away, the shadow ends in the direction (right, up)."""
    def dark(b):                                                    # the rule of kerr_photon_captured
        lam, p_theta = b * right * sin(theta), b * up
        k = p_theta ** 2 + (a * sin(theta) - lam / sin(theta)) ** 2
        p, q = a * a + a * lam - 3, 2 * (1 - a * a)
        x = q ** (1 / 3) + sqrt(max(0, -p))
        for _ in range(20):
            x -= ((x * x + p) * x - q) / (3 * x * x + p)
        return k * x * x < 4 * (1 + x) ** 2 * (x * x - 1 + a * a)
    low, high = 0.0, 10.0
    for _ in range(60):
        b = (low + high) / 2
        low, high = (b, high) if dark(b) else (low, b)
    return low


rows = []
for a in (0.0, 0.5, 0.9, 0.99):
    for theta in (pi / 2, pi / 3):
        for right, up in ((1, 0), (-1, 0), (0.8, 0.6), (-0.8, 0.6), (0.6, -0.8), (-0.6, -0.8)):
            b0 = edge(a, theta, right, up)
            # Seven photons that a camera 1000 M away catches looking at the hole, and one that hits a camera at 10 M from behind
            for r, b, s in [(1000.0, f * b0, 1) for f in (0.5, 0.999, 1.001, 1.01, 1.1, 2.0, 10.0)] + [(10.0, 1.3 * b0, -1)]:
                rows.append(f"{a} {r} {theta!r} {b * right * sin(theta)!r} {b * up!r} {s}\n")

path = Path(__file__).parent / "geodesic_inputs.dat"
path.write_text(f"{len(rows)}\n" + "".join(rows), newline="\n")
print(f"wrote {len(rows)} photons to {path}")
