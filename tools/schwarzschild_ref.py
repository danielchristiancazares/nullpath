"""Rigorous reference for null geodesics in Schwarzschild spacetime (G = c = 1).

No ODE is ever stepped here, and no code is shared with NullPath or GeoKerr.

Fate
    With u = M/r and beta = b/M, a null ray obeys

        (du/dphi)^2 = P(u) = 1/beta^2 - u^2 + 2 u^3 .

    P' = 2u(3u - 1), so on 0 <= u <= 1/2 (infinity to horizon) P falls to a single
    minimum at u = 1/3 (r = 3M) and rises again, with P(0) = P(1/2) = 1/beta^2 > 0 and
    P(1/3) = 1/beta^2 - 1/27.  The fate therefore depends only on

        sign(b^2 - 27 M^2),   sign(P(M/r0)),   sign(M/r0 - 1/3)   and the initial direction.

    All of these are evaluated on exact rationals, so there is nothing to converge.
    b^2 = 27 M^2 has no nonzero rational solution: "critical" is never a possible answer.

Angles
    dphi = du/sqrt(P).  Two enclosures are computed by unrelated routes:
      quad : rigorous quadrature (Petras / acb_calc_integrate) on the raw potential.  Only
             the turning point is needed; it comes from certified polynomial root isolation.
      rf   : Carlson R_F at trigonometric roots written without cancellation.
    Each result is a ball that provably contains the true value.  They must overlap.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from fractions import Fraction

from flint import acb, arb, ctx, fmpq, fmpq_poly

INF = "inf"          # radius at infinity
HORIZON = "horizon"  # radius 2M


class Fate(Enum):
    ESCAPE = 0
    CAPTURE = 1
    FORBIDDEN = 4    # no null ray with this b passes through this r0


def exact(x) -> fmpq:
    """The exact rational value of an int, float, numpy scalar, Fraction or decimal string."""
    if isinstance(x, fmpq):
        return x
    if isinstance(x, str):
        f = Fraction(x)
    elif isinstance(x, (int, Fraction)):
        f = Fraction(x)
    else:
        f = Fraction(float(x))   # float32 -> float64 is exact
    return fmpq(f.numerator, f.denominator)


def _u(M: fmpq, r) -> fmpq:
    if r is INF:
        return fmpq(0)
    if r is HORIZON:
        return fmpq(1, 2)
    return M / exact(r)


def P(kappa: fmpq, u):
    """Radial potential; kappa = 1/beta^2 = M^2/b^2."""
    return kappa - u * u + 2 * u * u * u


# --------------------------------------------------------------------------- fate

def fate(M, b, r0=INF, direction: int = -1) -> Fate:
    """Decide what the ray does.  direction: -1 ingoing, +1 outgoing.  Exact arithmetic."""
    M, b = exact(M), exact(b)
    if M <= 0:
        raise ValueError("M must be positive")
    u0 = _u(M, r0)
    if not 0 <= u0 < fmpq(1, 2):
        raise ValueError("r0 must lie outside the horizon")
    if r0 is INF and direction > 0:
        raise ValueError("a ray at infinity must be ingoing")
    if b == 0:
        return Fate.CAPTURE if direction < 0 else Fate.ESCAPE
    disc = b * b - 27 * M * M
    assert disc != 0, "sqrt(27) is irrational, so this cannot happen"
    if disc < 0:                                   # P > 0 everywhere: no turning point
        return Fate.CAPTURE if direction < 0 else Fate.ESCAPE
    if P(M * M / (b * b), u0) < 0:                 # inside the barrier u2 < u < u3
        return Fate.FORBIDDEN
    return Fate.ESCAPE if u0 < fmpq(1, 3) else Fate.CAPTURE


# --------------------------------------------------------------------- turning points

def potential_roots(M, b):
    """Certified roots of P by polynomial root isolation (independent of any trig formula)."""
    M, b = exact(M), exact(b)
    poly = fmpq_poly([M * M, 0, -b * b, 2 * b * b]).numer()
    roots = []
    for z, mult in poly.complex_roots():
        assert mult == 1
        roots.append(z)
    return roots


def _ball_in(x: arb, lo: fmpq, hi: fmpq) -> bool:
    return bool(x > arb(lo)) and bool(x < arb(hi))


def turning_u(M, b):
    """(u2, u3): outer and inner turning points as balls, or None when b < b_crit."""
    real = [z.real for z in potential_roots(M, b) if z.imag == 0]
    inside = sorted((x for x in real if _ball_in(x, fmpq(0), fmpq(1, 2))), key=lambda x: float(x.mid()))
    if not inside:
        return None
    assert len(inside) == 2
    assert _ball_in(inside[0], fmpq(0), fmpq(1, 3)) and _ball_in(inside[1], fmpq(1, 3), fmpq(1, 2))
    return inside[0], inside[1]


# ------------------------------------------------------------------------ quadrature

def _to_turning_point(u0, ut: arb) -> arb:
    """|integral of du/sqrt(P) from u0 to the turning point ut|, for either turning point.

    u = ut -/+ s^2 cancels the endpoint singularity.  Expanding the cubic about its root,
    P(u)/s^2 = G(s) = |P'(ut)| + (6 ut - 1) s^2 -/+ 2 s^4, which needs only that one root.
    """
    u0 = arb(u0)
    outer = bool(u0 < ut)
    gap = (ut - u0) if outer else (u0 - ut)
    S = gap.sqrt()
    c0 = 2 * ut * (1 - 3 * ut) if outer else 2 * ut * (3 * ut - 1)
    c2 = 6 * ut - 1
    c4 = -2 if outer else 2

    def f(x, analytic):
        s2 = (S * x) * (S * x)
        return 2 * S * (c0 + s2 * (c2 + c4 * s2)).rsqrt(analytic=analytic)

    return _integrate(f)


def _direct(kappa: fmpq, ua: fmpq, ub: fmpq) -> arb:
    """integral of du/sqrt(P) from ua to ub when P > 0 on the closed interval.

    With v = u - 1/3 the potential is exactly (kappa - 1/27) + v^2 (1 + 2v).  In the raw form
    the linear terms cancel only on paper, so balls stay wide and the work grows like
    |b/b_crit - 1|^(-1/2); in this form it grows like its logarithm.
    """
    gap, a, w = arb(kappa - fmpq(1, 27)), arb(ua - fmpq(1, 3)), arb(ub - ua)

    def f(x, analytic):
        v = a + w * x
        return w * (gap + v * v * (1 + 2 * v)).rsqrt(analytic=analytic)

    return _integrate(f)


def _integrate(f) -> arb:
    r = acb.integral(f, 0, 1, eval_limit=200000, depth_limit=4000)
    if not r.is_finite():
        raise ArithmeticError("quadrature did not converge")
    return r.real


@dataclass
class Ray:
    fate: Fate
    dphi: arb | None      # total |delta phi| from r0 to the end point
    r_turn: arb | None    # turning radius, if the ray has one
    alpha: arb | None     # bending angle, only for infinity -> infinity
    end: str


def trace(M, b, r0=INF, direction: int = -1, r_end=None, prec: int = 128) -> Ray:
    """Follow the ray from r0 to infinity (escape) or the horizon (capture).

    r_end overrides the end radius on the final leg, to match a finite integration.
    """
    M, b = exact(M), exact(b)
    kind = fate(M, b, r0, direction)
    if kind is Fate.FORBIDDEN:
        return Ray(kind, None, None, None, "none")
    end = r_end if r_end is not None else (INF if kind is Fate.ESCAPE else HORIZON)
    u0, u1 = _u(M, r0), _u(M, end)
    old = ctx.prec
    try:
        while True:
            ctx.prec = prec
            if b == 0:
                return Ray(kind, arb(0), None, arb(0) if r0 is INF and end is INF else None, str(end))
            kappa = M * M / (b * b)
            tp = turning_u(M, b)
            assert (tp is not None) == (b * b > 27 * M * M)   # root count agrees with the sign test
            turns = tp is not None and ((kind is Fate.ESCAPE and direction < 0) or
                                        (kind is Fate.CAPTURE and direction > 0))
            if turns:
                ut = tp[0] if kind is Fate.ESCAPE else tp[1]
                total = _to_turning_point(u0, ut) + _to_turning_point(u1, ut)
                r_turn = arb(M) / ut
            else:
                total = abs(_direct(kappa, u0, u1))
                r_turn = None
            if total.rel_accuracy_bits() >= prec // 2:
                break
            prec *= 2
        alpha = total - arb.pi() if (r0 is INF and end is INF) else None
        return Ray(kind, total, r_turn, alpha, str(end))
    finally:
        ctx.prec = old


# ------------------------------------------------------------ closed form (second route)

def _rf(x, y, z) -> arb:
    return acb.elliptic_rf(acb(x), acb(y), acb(z)).real


def trig_roots(M, b):
    """Roots and root gaps for b > b_crit, each a product of sines: no subtraction anywhere."""
    M, b = exact(M), exact(b)
    s, c = arb(b * b - 27 * M * M).sqrt(), arb(27 * M * M).sqrt()
    th = arb(fmpq(2, 3))
    eps, psi = th * arb.atan2(s, c), th * arb.atan2(c, s)
    t3, h, r3 = arb.pi() / 3, psi / 2, arb(3).sqrt()
    u1 = -th * h.sin() * (t3 - h).sin()
    u2 = th * h.sin() * (t3 + h).sin()
    u3 = (arb(fmpq(1, 2)) + psi.cos()) / 3
    return u1, u2, u3, psi.sin() / r3, eps.sin() / r3      # ..., u2-u1, u3-u2


def leg_rf(M, b, r) -> arb:
    """Closed form for the angle from radius r (or INF) to the outer turning point."""
    u0 = arb(_u(exact(M), r))
    u1, u2, u3, d21, d32 = trig_roots(M, b)
    g = u2 - u0
    return arb(2).sqrt() * _rf((u0 - u1) * d32 / g, d21 * d32 / g, (u3 - u0) * d21 / g)


def alpha_rf(M, b) -> arb:
    return 2 * leg_rf(M, b, INF) - arb.pi()


def capture_rf(M, b) -> arb:
    """Closed form for the angle from infinity to the horizon when b < b_crit."""
    M, b = exact(M), exact(b)
    eta = arb(fmpq(2, 3)) * (arb(27 * M * M - b * b).sqrt() / arb(b)).asinh()
    ch, sh = eta.cosh(), eta.sinh()
    u1 = arb(fmpq(1, 6)) - ch / 3
    p, q2 = arb(fmpq(1, 6)) + ch / 6, sh * sh / 12
    x = arb(fmpq(1, 2))
    A0, A1 = p * p + q2, (x - p) ** 2 + q2
    C = q2 - p * (x - p)
    S1 = ((x - u1).sqrt() + (-u1).sqrt()) ** 2
    S2 = 2 * q2 * x * x / ((A0 * A1).sqrt() - C)
    U = S1 * S2 / (x * x)
    D = 2 * (p - u1)
    V = (D * D + 4 * q2).sqrt()
    return 4 / arb(2).sqrt() * _rf(U, U - 4 * q2 / (D + V), U + D + V)


# ------------------------------------------------------------------------ limits

def strong_deflection(M, b) -> arb:
    """Bozza's logarithmic limit: -ln(b/b_crit - 1) + ln[216(7 - 4 sqrt 3)] - pi."""
    M, b = exact(M), exact(b)
    delta = arb(b * b - 27 * M * M) / (arb(27 * M * M).sqrt() * (arb(b) + arb(27 * M * M).sqrt()))
    return -delta.log() + (216 * (7 - 4 * arb(3).sqrt())).log() - arb.pi()


def weak_deflection(M, b) -> arb:
    """Post-Newtonian series through (M/b)^6 (Keeton & Petters 2005)."""
    x, pi = arb(exact(M) / exact(b)), arb.pi()
    c = [4, 15 * pi / 4, arb(128) / 3, 3465 * pi / 64, arb(3584) / 5, 255255 * pi / 256]
    s = arb(0)
    for k in reversed(c):
        s = (s + k) * x
    return s


if __name__ == "__main__":
    import sys
    M_, b_ = (sys.argv[1:3] + ["1", "6"])[:2] if len(sys.argv) > 2 else ("1", "6")
    ctx.prec = 128
    ray = trace(M_, b_)
    print(f"M={M_} b={b_}: {ray.fate.name}, dphi={ray.dphi.str(30)}")
    if ray.alpha is not None:
        print(f"  alpha={ray.alpha.str(30)}  r_turn/M={(ray.r_turn / arb(exact(M_))).str(30)}")
        print(f"  Carlson route: {alpha_rf(M_, b_).str(30)}")
