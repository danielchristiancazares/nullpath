"""Generate independent equatorial events for run-picture with python-flint.

Use the stored binary64 constants as inputs. Integrate radial time from a
real root of the quartic and invert it by bisection and interval Newton.
No renderer code or time duplication formula enters the calculation.
"""
from math import pi

from flint import acb, acb_poly, arb, ctx

from reference_paths import HEADER_FIXTURES


def inner_edge(a):
    if a == 0:
        return arb(6)
    # The outermost positive root x is sqrt(r_ISCO).
    roots = acb_poly([-3*a*a, 8*a, -6, 0, 1]).roots(tol=arb(2)**-160)
    return max(x.real for x in roots if x.imag.contains(0) and x.real > 1)**2


def radial_events(a, energy, angular, q, start, times):
    c = (a*energy)**2 - angular**2 - q
    d = 2*(q + (angular-a*energy)**2)
    e = -a*a*q
    inner = inner_edge(a)
    if energy == 0:
        # dr/dtau = -sqrt(c*r^2+d*r+e). Complete the square.
        center = -d/(2*c)
        amplitude = (center**2-e/c).sqrt()
        phase = ((1/start-center)/amplitude).acos()
        limit = ((inner-center)/amplitude).acos()
        return [(time, center + amplitude*angle.cos(), 1) for time in times
                if (angle := phase+(-c).sqrt()*time) <= limit]

    coefficients = [energy**2, 0, c, d]
    if a != 0:
        coefficients.append(e)
    roots = acb_poly(coefficients).roots(tol=arb(2)**-160)
    real = [x for x in roots if x.imag.contains(0)]
    horizon = 1/(1+(1-a*a).sqrt())
    turns = [x for x in real if start < x.real < horizon]
    if turns:
        origin = min(turns, key=lambda x: float(x.real))
        sign = -1
    else:
        origin = max((x for x in real if x.real < start), key=lambda x: float(x.real))
        sign = 1

    # X = sign/(u-origin) transforms the time integral to Carlson RF.
    u = origin.real
    rate = (sign*u*(2*c+3*d*u+4*e*u**2)).sqrt()
    poles = [sign/(x-u) for x in roots if x is not origin]
    if a == 0:
        poles.append(0)

    def clock(w):
        x = sign/(w-u)
        return 2*acb.elliptic_rf(*(x-p for p in poles)).real/rate

    launch = clock(start)
    end = launch+clock(arb(0)) if turns else clock(1/inner)-launch
    events = []
    for time in times:
        if time > end:
            break
        target = abs(launch+sign*time)
        lo, hi = (arb(0), u) if turns else (start, 1/inner)
        for _ in range(80):
            mid = ((lo+hi)/2).mid()
            if sign*(clock(mid)-target) < 0:
                lo = mid
            else:
                hi = mid
        mid = (lo+hi)/2
        box = arb(mid, 1e-21)
        speed = (energy**2+box**2*(c+box*(d+box*e))).sqrt()
        root = mid + sign*(target-clock(mid))*speed
        assert box.contains(root) and root.is_finite()
        direction = -1 if turns and time > launch else 1
        radius = 1/root
        if direction < 0 and radius > 40:
            break
        events.append((time, radius, direction))
    return events


def crossings(spin, radius, theta, energy, angular, polar, count):
    a, r, energy, angular, polar = map(arb, (spin, radius, energy, angular, polar))
    z = arb(0) if theta == pi/2 else arb(theta).cos()
    along = 0 if theta in (0, pi) else angular/arb(theta).sin()
    if theta == pi:
        z = arb(-1)
    q = polar**2 + z**2*(along**2-(a*energy)**2)
    if q <= 0:
        return []
    b = q+angular**2-(a*energy)**2
    k = (b+(b*b+4*(a*energy)**2*q).sqrt())/2
    m = acb(-(a*energy)**2*q/k**2)
    half = 2*acb.elliptic_k(m).real/k.sqrt()
    if theta == pi/2:
        first = half
    elif theta in (0, pi) or polar == 0:
        first = half/2
    else:
        chi = abs(z*(k/q).sqrt()).asin()
        part = acb.elliptic_f(acb(chi), m).real/k.sqrt()
        first = part if z*polar < 0 else half-part
    times = [first+i*half for i in range(count)]
    return radial_events(a, energy, angular, q, 1/r, times)


# Spin, radius in M, theta, energy, axial momentum and polar momentum.
CASES = [
    (0, 100, pi/2, 1, 1, 5.1),
    (0, 100, 1.3, 1, 2, 1),
    (0.9, 100, 1.38, 1, 2.8, -0.41),
    (0.9, 100, 1.38, 1, 2.9, -0.41),
    (0.9, 100, 1.396, 1, -6.6, 0.9),
    (0.9, 100, 1.396, 1, -6.65, 0.9),
    (0.9, 100, 1.57, 1, 3.5, -0.55),
    (0.9, 100, 2, 1, 2, 1),
    (0.9, 100, 0, 1, 0, 4),
    (0.9, 100, pi, 1, 0, 4),
    (0.9, 100, 1.3, 1, 0, 0.05),    # Vortical
    (0.9, 100, pi/2, 1, 1, 0),      # Equatorial
    (0.9, 100, 1.38, 1, 2.8, -0.06723291579256933),   # Just outside ISCO
    (0.9, 100, 1.38, 1, 2.8, -0.06723291578856926),   # Just inside ISCO
    (-0.9, 100, 1.57, 1, -1, -1),
    (0.998, 1.6, 1.55, -0.1, -1, -0.5),
    (0.998, 1.6, 1.55, 0, -1, -0.5),
    (0.998, 100, pi/2, 1, 2.08, -1.2),
    (0.998, 100, pi/2, 1, 2.09, -1.2),
    (0.99999994, 100, 1.57, 1, 2, 0.1),
    (0.99999994, 100, 1.57, 1, 2.0007, -0.15),
    # Multiple crossings near the shadow. Small errors in R at its
    # minimum change the last crossing much more than the first one.
    (0.8999999761581421, 100, 1.3962634015954636, 0.9899495183335639, -4.079337807596573, 4.501717357808472),
    (0.8999999761581421, 100, 1.3962634015954636, 0.9899379424261223, -6.440423801365642, 1.4233018671058968),
    (0.9999999403953552, 100, pi/2, 0.9899439219203826, -2.796256241554791, 5.07156753217685),
    (0.9999999403953552, 100, pi/2, 0.9899533848991585, 1.9357160403331586, -2.214499784261661),
]


def main():
    ctx.prec = 220
    lines = ["// Generated by tools/make_kerr_crossings.py. Each event gives time, radius and sign of du/dtau.",
             "static constexpr CrossingCase CROSSINGS[] = {"]
    for case in CASES:
        events = crossings(*case, 9)
        assert len(events) <= 8
        fields = ", ".join(map(str, case))
        hits = []
        for time, radius, sign in events:
            assert time.rad() < arb("1e-20") and radius.rad() < arb("1e-20")
            hits.append(f"{{{float(time)!r}, {float(radius)!r}, {sign}}}")
        lines.append(f"    {{{fields}, {len(events)}, {{" + ", ".join(hits) + "}},")
    lines.append("};")
    path = HEADER_FIXTURES / "kerr_crossings.h"
    path.write_text("\n".join(lines)+"\n", encoding="ascii")


if __name__ == "__main__":
    main()
