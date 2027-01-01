"""Writes tests/kerr_golden.h, the proven values behind test_kerr_sky.

    pip install python-flint
    python tools/make_kerr_golden.py

Where on the sky did a photon come from? No orbit is stepped here. In units of M, with u = 1/r, mu = cos(theta),
lambda = L/E, k = K/E^2 and q = k - (lambda - a)^2, Carter's equations in Mino time are

    (du/dtau)^2  = 1 + (2 a (a - lambda) - k) u^2 + 2 k u^3 + a^2 ((a - lambda)^2 - k) u^4
    (dmu/dtau)^2 = q + (a^2 - lambda^2 - q) mu^2 - a^2 mu^4
    dphi/dtau    = lambda / (1 - mu^2) + a u (2 - a lambda u) / (1 - 2 u + a^2 u^2)

The time back to u = 0 is an integral over u. Then an elliptic integral of the first kind, solved for its amplitude,
gives mu, and one of the third kind gives the azimuth. Everything is done in ball arithmetic, so each result provably
contains the true value.
"""
from math import copysign, pi, sin, sqrt
from pathlib import Path

from flint import acb, acb_poly, arb, ctx

ctx.prec = 200


def integral(f, a, b):
    r = acb.integral(f, a, b)
    assert r.is_finite()
    return r.real


def amplitude(v, m):
    """The angle chi at which the elliptic integral F(chi | m) reaches v."""
    slope = lambda chi: (1 - m * chi.sin() ** 2).rsqrt()
    error = lambda chi: acb.elliptic_f(acb(chi), acb(m)).real - v
    chi = arb(v.mid())
    for _ in range(40):
        chi = arb((chi - error(chi) / slope(chi)).mid())
    near = arb(chi, 1e-30)
    chi = chi - error(chi) / slope(near)                            # Newton's step on the whole ball proves the root
    assert near.contains(chi)
    return chi


class Captured(Exception):
    """An initially inward path reaches the horizon before a radial turn."""


def sky_coordinates(a, r, theta, lam, p_theta, sign):
    """Return mu, unwrapped azimuth, radial momentum and elapsed Mino time."""
    equatorial_camera = theta == pi / 2
    a, r, theta, lam, p_theta = (arb(x) for x in (a, r, theta, lam, p_theta))
    s, mu = (arb(1), arb(0)) if equatorial_camera else (theta.sin(), theta.cos())
    u0 = 1 / r
    k = p_theta ** 2 + (a * s - lam / s) ** 2
    q = p_theta ** 2 + mu ** 2 * ((lam / s) ** 2 - a ** 2)

    # The time to the sky and how far the hole's rotation turns the photon in it
    c2, c3, c4 = 2 * a * (a - lam) - k, 2 * k, -a ** 2 * q
    drag = lambda u: a * u * (2 - a * lam * u) / (1 - 2 * u + a ** 2 * u ** 2)
    p_r = sign * (1 + u0 ** 2 * (c2 + u0 * (c3 + u0 * c4))).sqrt() / (1 - 2 * u0 + a ** 2 * u0 ** 2)
    if sign < 0:                                                    # it came straight from the sky
        rate = lambda u, an: (1 + u * u * (c2 + u * (c3 + u * c4))).rsqrt(analytic=an)
        time = integral(rate, 0, u0)
        turn = integral(lambda u, an: drag(u) * rate(u, an), 0, u0)
    else:                                                           # it first went in, as far as u = top
        roots = acb_poly([1, 0, c2, c3, c4]).roots(tol=arb(2) ** -140)
        horizon = 1 / (1 + (1 - a ** 2).sqrt())
        turns = [z.real for z in roots if z.imag.contains(0) and u0 < z.real < horizon]
        if not turns:
            raise Captured
        top = min(turns, key=lambda x: float(x.mid()))
        h2 = c3 + top * c4                                          # the quartic is (top - u) h(u), and u = top - x^2
        h1 = c2 + top * h2                                          # takes the square root out of the integral
        rate = lambda u, an: 2 * (-(top * h1 + u * (h1 + u * (h2 + u * c4)))).rsqrt(analytic=an)
        ends = (top - u0).sqrt(), top.sqrt()
        time = sum(integral(lambda x, an: rate(top - x * x, an), 0, x1) for x1 in ends)
        turn = sum(integral(lambda x, an: drag(top - x * x) * rate(top - x * x, an), 0, x1) for x1 in ends)

    if mu == 0 and p_theta == 0:
        return mu, -turn - lam * time, p_r, time
    b = a ** 2 - lam ** 2 - q
    root = (b ** 2 + 4 * a ** 2 * q).sqrt()
    if q > 0:                                                       # it swings through the equator: mu = sqrt(x) sin(chi)
        kappa = ((root - b) / 2).sqrt()
        x = q / kappa ** 2
        m, n, scale = -(a / kappa) ** 2 * x, x, lam / kappa
        if p_theta == 0:
            chi = arb.pi() / 2 if mu > 0 else -arb.pi() / 2
        else:
            chi = (mu / x.sqrt()).asin()
            chi = chi if p_theta > 0 else arb.pi() - chi
        height = lambda chi: x.sqrt() * chi.sin()
    else:                                                           # it stays on one side: mu^2 = x - y sin(chi)^2
        x = (b + root) / (2 * a ** 2)
        y = x + q / (a ** 2 * x)
        kappa = abs(a) * x.sqrt()
        m, n, scale = y / x, -y / (1 - x), lam / (kappa * (1 - x))
        chi = ((x - mu ** 2) / y).sqrt().asin() * (-1 if mu * p_theta > 0 else 1)
        height = lambda chi: (x - y * chi.sin() ** 2).sqrt() * (1 if mu > 0 else -1)
    end = amplitude(kappa * time + acb.elliptic_f(acb(chi), acb(m)).real, m)
    around = lambda chi: acb.elliptic_pi_inc(acb(n), acb(chi), acb(m)).real
    phi = -turn - scale * (around(end) - around(chi))
    return height(end), phi, p_r, time


def origin(a, r, theta, lam, p_theta, sign):
    """Unit vector toward the sky and signed p_r, with E = 1 and phi = 0 at the camera."""
    z, phi, p_r, _time = sky_coordinates(a, r, theta, lam, p_theta, sign)
    rho = (1 - z ** 2).sqrt()
    return (rho * phi.cos(), rho * phi.sin(), z), p_r


def edge(a, radius, theta, gap):
    """lambda and p_theta of a photon whose k is 1 + gap times that of the spherical orbit of this radius (Teo, arXiv:2007.04022)."""
    lam = -(radius ** 3 - 3 * radius ** 2 + a * a * radius + a * a) / (a * (radius - 1))
    q = radius ** 3 * (4 * a * a - radius * (radius - 3) ** 2) / (a * a * (radius - 1) ** 2)
    return lam, sqrt((q + (lam - a) ** 2) * (1 + gap) - (a * sin(theta) - lam / sin(theta)) ** 2)


ROWS = [  # what it is, a, r, theta, lambda, p_theta, sign of p_r, gap: how far k is above the edge of the shadow (1 = not close)
    ("no spin", 0.0, 100.0, 1.4, 5.0, 3.0, 1, 1),
    ("no spin, close to the edge of the shadow", 0.0, 100.0, 1.4, 5.0, 1.5, 1, 0.03),
    ("no spin, looking away from the hole", 0.0, 10.0, 2.0, -4.0, 1.0, -1, 1),
]
for a in (0.5, 0.9, 0.998, -0.9):
    ROWS += [
        ("light running with the spin", a, 100.0, 1.4, copysign(6.0, a), 2.0, 1, 1),
        ("light running against the spin", a, 100.0, 1.4, -copysign(7.5, a), -2.0, 1, 1),
        ("almost over the axis", a, 100.0, 1.0, 1e-3, 6.0, 1, 1),
        ("camera beside the axis", a, 100.0, 2e-4, 1e-3, -7.0, 1, 1),
        ("camera close by", a, 8.0, 2.2, 3.0, 5.0, 1, 1),
        ("looking away from the hole", a, 5.0, 1.2, 3.0, -2.0, -1, 1),
        ("never crosses the equator", a, 20.0, 0.1, 0.0005, 0.2, -1, 1),
        ("far away", a, 1e6, 1.5, 30.0, 40.0, 1, 1),
    ]
for a, radius, theta in ((0.9, 2.0, 1.4), (0.9, 2.5, 1.0), (0.9, 3.4, 1.4), (-0.998, 2.8, 2.0), (0.998, 1.5, 1.5), (0.998, 1.13, 1.5)):
    for gap in (1e-2, 1e-4, 1e-6):
        ROWS.append(("close to the edge of the shadow", a, 100.0, theta, *edge(a, radius, theta, gap), 1, gap))
ROWS.append(("inside the ergosphere", 0.998, 1.8, pi / 2, 1.0, 3.0, -1, 1))

if __name__ == "__main__":
    out = ["// Generated by tools/make_kerr_golden.py. Do not edit.",
           "// Units of M, E = 1, phi = 0. The point of the sky is a proven enclosure rounded to double.",
           "static const GoldenRow GOLDEN[] = {",
           "    // a, r, theta, p_r, p_theta, p_phi, unit vector toward the point of the sky, gap to the edge of the shadow"]
    for note, a, r, theta, lam, p_theta, sign, gap in ROWS:
        sky, p_r = origin(a, r, theta, lam, p_theta, sign)
        assert all(float(x.rad()) < 1e-25 for x in (*sky, p_r)), (note, a, sky, p_r)
        row = ", ".join(repr(float(v)) for v in (a, r, theta, p_r.mid(), p_theta, lam, *(x.mid() for x in sky), gap))
        out.append(f"    {{{row}}}, // {note}")
    out.append("};")
    path = Path(__file__).resolve().parent.parent / "tests" / "kerr_golden.h"
    path.write_bytes(("\n".join(out) + "\n").encode())
    print(f"wrote {len(ROWS)} rows to {path}")
