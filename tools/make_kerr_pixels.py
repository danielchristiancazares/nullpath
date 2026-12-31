"""Calculate the left pixel of a 3 by 1 exposure for the renderer tests.

Run with python-flint, as for make_kerr_golden.py. The camera is on the
equator. The calculation starts with the physical direction of sample zero.
It uses neither the renderer's camera routines nor its orbit solver.
"""
from pathlib import Path
from struct import pack, unpack

from flint import acb, acb_poly, arb, ctx

from make_kerr_golden import amplitude


def parameter(x):
    """The renderer reads its angles, radius and spin as binary32."""
    return arb(unpack("f", pack("f", float(x)))[0])


def camera(a, r, fov, mode):
    # Sample zero lies 0.1612764596939087 pixels right and down from center.
    jitter = arb(2705770) / (1 << 24)
    scale = 2 * (arb.pi() * fov / 360).tan()
    right, up = (jitter - 1) * scale, -jitter * scale
    norm = (1 + right**2 + up**2).rsqrt()
    delta = r**2 - 2*r + a**2
    if mode == "accurate":
        # Zero angular momentum observer.
        area = (r**2 + a**2)**2 - a**2 * delta
        angular = -right * norm * area.sqrt() / r
        energy = r * (delta / area).sqrt() + 2*a*r*angular / area
    else:
        energy = (1 - 2/r).sqrt()
        angular = (-2*a/r - right*norm*delta.sqrt()) / energy
    return energy, angular / energy, up * norm * r / energy


def intensity(mode, spin, distance, fov, orders, gain, azimuth, sigma, peak):
    a, r, fov = parameter(spin), 2*parameter(distance), parameter(fov)
    energy, lam, polar = camera(a, r, fov, mode)
    q = polar**2
    k = q + (lam - a)**2
    c, d, e = 2*a*(a - lam) - k, 2*k, -a*a*q
    roots = acb_poly([1, 0, c, d, e]).roots(tol=arb(2)**-170)
    real = sorted([x.real for x in roots if x.imag.contains(0)], key=float)
    horizon = 1 + (1-a*a).sqrt()
    outside = [x for x in real if 1/r < x < 1/horizon]
    if not outside:
        assert orders == 0  # These capture cases have the disk off.
        return (arb(0),) * 3
    turn = outside[0]

    # X = 1/(turn-u) transforms the radial integral to Carlson's RF.
    # For Schwarzschild one reciprocal difference vanishes.
    scale = 2 / (-(2*c + 3*d*turn + 4*e*turn**2)*turn).sqrt()
    poles = [1/(turn-x) for x in real if x is not turn]
    if a == 0:
        poles.append(arb(0))
    assert len(poles) == 3

    def time(u):
        return scale * acb.elliptic_rf(*(1/(turn-u) - x for x in poles)).real

    def drag(u):
        if a == 0:
            return arb(0)
        x = 1/(turn-u)
        t = time(u)

        def part(radius):
            z = radius / (1-radius*turn)
            third = acb.elliptic_rj(*(x-p for p in poles), x+z).real
            return (t - z*scale*third/3) / (1-radius*turn) - t

        inner = 2 - horizon
        weight = (2*a-inner*lam) / (horizon-inner)
        return weight*part(horizon) + (lam-weight)*part(inner)

    def crossing_radius(t):
        # Invert the integral on one leg, then enclose the root by
        # interval Newton using d time / du = -1/sqrt(R(u)).
        lo, hi = arb(0), turn
        for _ in range(105):
            mid = arb(((lo+hi)/2).mid())
            if time(mid) > t:
                lo = mid
            else:
                hi = mid
        mid = (lo + hi) / 2
        u = arb(mid, 1e-28)
        root = mid + (time(mid)-t)*(1+u**2*(c+u*(d+u*e))).sqrt()
        assert u.contains(root)
        return 1/root

    approach = time(1/r)
    total = approach + time(0)
    b = q + lam**2 - a**2
    frequency = ((b + (b*b+4*a*a*q).sqrt())/2).sqrt()
    height = -polar/frequency
    m = -(a*height/frequency)**2
    period = 2*acb.elliptic_k(acb(m)).real
    half_cycle = period / frequency

    if orders:
        # Solve x^4 - 6x^2 + 8ax - 3a^2 = 0 for x = sqrt(r_ISCO).
        edge = arb(6)
        if a != 0:
            stable = acb_poly([-3*a*a, 8*a, -6, 0, 1]).roots(tol=arb(2)**-150)
            edge = max((x.real for x in stable if x.imag.contains(0) and x.real > 1), key=float)**2
        red = arb(0)
        for order in range(1, orders+1):
            event = order*half_cycle
            if event > total:
                break
            radius = crossing_radius(abs(approach-event))
            if edge <= radius <= 40:
                g = (radius**3-3*radius**2+2*a*radius*radius.sqrt()).sqrt()
                g /= energy*(radius*radius.sqrt() + a - lam)
                red += gain*g**3 / (100*radius**2)
        if red > 0:
            return red, red*3/4, red*9/20

    light = arb(1)/50
    if peak:
        # The sample starts on the equator with negative polar velocity.
        # Its latitude is -height*sin(chi) with chi initially zero.
        end = amplitude(frequency*total, m)
        third = acb.elliptic_pi_inc(acb(height**2), acb(end), acb(m)).real
        phi = parameter(azimuth)*arb.pi()/180 - drag(1/r) - drag(0) - lam*third/frequency
        rho = (1 - (height*end.sin())**2).sqrt()
        angle = (-rho*phi.cos()).acos()
        light += peak * (-(angle*180/(parameter(sigma)*arb.pi()))**2/2).exp()
    return (light / energy**3,) * 3


def rgb(*case):
    channels = []
    for value in intensity(*case):
        level = arb(255) if value >= 1 else 255*value**(arb(5)/11)
        assert level.is_finite() and level.rad() < arb("1e-16")
        channels.append(int(float(level)))
    return channels


def examples():
    for spin, fov, phi, sigma in [
        (".99999", "1.3715949058532715", "17.60413", 4),
        (".99999", "1.371595025062561", "17.60413", 4),
        (".99999", "1.3715951442718506", "17.60413", 4),
        (".99999994", "1.36687433719635", "272.92859", 3),
        (".99999994", "1.3668744564056396", "272.92859", 3),
        (".99999994", "1.3668745756149292", "272.92859", 3),
    ]:
        yield "balanced", spin, 50, fov, 0, 1, phi, sigma, 1
    yield "accurate", ".99999994", 50, "1.353073000907898", 0, 1, "332.53806", 3, 1

    for spin, radius, fov, orders, gain in [
        ("0", 50, "4.2667741775512695", 1, 1500),  # Just inside 6 M
        ("0", 50, "4.266774654388428", 1, 1500),
        ("0", 50, "8.229351043701172", 1, 1500),  # Just inside 40 M
        ("0", 50, "8.229351997375488", 1, 1500),
        ("0", 241, ".7217238545417786", 12, 1500),
        ("0", 55, "3.1426196098327637", 8, 1500),  # Only crossing nine emits
        ("0", 55, "3.1426196098327637", 9, 1500),
        ("0", 137.5, "1.2631161212921143", 12, 1500),
        (".998", 70, "1.0283443927764893", 12, 200),
        (".99999994", 64, "1.0678048133850098", 12, 140),
        (".99999994", 50, "1.3668744564056396", 12, 140),
    ]:
        yield "balanced", spin, radius, fov, orders, gain, 0, 1, 0


if __name__ == "__main__":
    ctx.prec = 220
    lines = ["// Generated by tools/make_kerr_pixels.py. Left pixel of a 3 by 1 exposure.",
             "// Mode, spin, camera (Rs), field of view, orders, gain, azimuth, sigma, peak, RGB.",
             "static const PixelCase KERR_PIXELS[] = {"]
    for case in examples():
        fields = ", ".join(f'"{v}"' for v in case)
        color = ", ".join(map(str, rgb(*case)))
        lines.append(f"    {{{fields}, {{{color}}}}},")
    lines.append("};")
    path = Path(__file__).resolve().parent.parent / "tests" / "kerr_pixels.h"
    path.write_bytes(("\n".join(lines) + "\n").encode())
    print(f"Wrote {len(lines)-4} cases to {path}")
