"""Writes elliptic_reference.dat: Carlson's integrals for the arguments in elliptic_inputs.dat, proven to every digit.

    pip install python-flint
    python make_elliptic_reference.py

python-flint evaluates the integrals in ball arithmetic, with code that has nothing in common with Carlson's duplication
algorithm as printed in Numerical Recipes, which GeoKerr, geokerr_batch.f and the CUDA port all use.
"""
from pathlib import Path

from flint import acb, arb, ctx

ctx.prec = 160
HERE = Path(__file__).parent


def value(kind, x, y, z, p):
    x, y, z, p = (acb(arb(v)) for v in (x, y, z, p))
    f = {"RF": lambda: acb.elliptic_rf(x, y, z), "RC": lambda: acb.elliptic_rc(x, y),
         "RD": lambda: acb.elliptic_rj(x, y, z, z), "RJ": lambda: acb.elliptic_rj(x, y, z, p)}[kind]()
    # A negative y in R_C or p in R_J puts a pole on the path. python-flint passes it on one side, which adds an imaginary
    # part; the real part is Cauchy's principal value.
    assert f.imag.contains(0) or (y if kind == "RC" else p).real < 0
    assert f.real.rel_accuracy_bits() > 80
    return float(f.real.mid())


if __name__ == "__main__":
    rows = [line.split() for line in (HERE / "elliptic_inputs.dat").read_text().splitlines()[1:]]
    lines = [str(len(rows))]
    for row in rows:
        lines.append(" ".join([row[0], *(f"{arg:>20s}" for arg in row[1:]), f"{value(*row):.16e}"]))
    with open(HERE / "elliptic_reference.dat", "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"wrote {len(rows)} values")
