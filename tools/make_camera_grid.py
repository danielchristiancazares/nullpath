"""Generate the camera grid and independent FLINT enclosures for both CUDA and renderer tests."""
from math import pi, sin, sqrt

from make_kerr_sky import Captured, sky_coordinates
from reference_paths import TRAJECTORY_DATA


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


answers = []
for a in (0.0, 0.5, 0.9, 0.99):
    for theta in (pi / 2, pi / 3):
        for right, up in ((1, 0), (-1, 0), (0.8, 0.6), (-0.8, 0.6), (0.6, -0.8), (-0.6, -0.8)):
            b0 = edge(a, theta, right, up)
            # Seven photons that a camera 1000 M away catches looking at the hole, and one that hits a camera at 10 M from behind
            for r, b, s in [(1000.0, f * b0, 1) for f in (0.5, 0.999, 1.001, 1.01, 1.1, 2.0, 10.0)] + [(10.0, 1.3 * b0, -1)]:
                ray = (a, r, theta, b * right * sin(theta), b * up, s)
                row = " ".join(map(repr, ray))
                try:
                    mu, phi, _, time = sky_coordinates(*ray)
                except Captured:
                    answers.append(f"{row} 0 0 0")
                else:
                    assert all(float(v.rad()) < 1e-25 for v in (mu, phi, time)), (ray, mu, phi, time)
                    answers.append(f"{row} 1 {float(mu.mid())!r} {float(phi.mid())!r}")

path = TRAJECTORY_DATA / "geodesic_reference.dat"
path.write_text(f"{len(answers)}\n" + "\n".join(answers) + "\n", newline="\n")
print(f"wrote {len(answers)} photons to {path}")
