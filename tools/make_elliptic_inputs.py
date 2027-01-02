#!/usr/bin/env python3
"""
Generate random inputs for the Carlson integral tests.
"""

from pathlib import Path

import numpy as np

from reference_paths import TRAJECTORY_DATA


def generate_elliptic_integral_tests(num_tests=5000):
    """
    Generate test cases for Carlson elliptic integrals RF, RD, RJ, RC
    """
    print(f"Generating {num_tests} elliptic integral test cases...")

    tests = []

    # RF(x,y,z) tests - requires x,y,z ≥ 0 with at most one zero
    for i in range(num_tests // 4):
        if i < 100:
            # Edge cases: one parameter near zero
            x = np.random.uniform(1e-12, 1e-8) if i % 3 == 0 else np.random.uniform(0.1, 10)
            y = np.random.uniform(1e-12, 1e-8) if i % 3 == 1 else np.random.uniform(0.1, 10)
            z = np.random.uniform(1e-12, 1e-8) if i % 3 == 2 else np.random.uniform(0.1, 10)
        else:
            # General cases
            x = np.random.lognormal(0, 2)  # Log-normal for wide dynamic range
            y = np.random.lognormal(0, 2)
            z = np.random.lognormal(0, 2)

        tests.append({
            'type': 'RF',
            'x': x, 'y': y, 'z': z, 'p': 0.0
        })

    # RD(x,y,z) tests - requires x,y ≥ 0, z > 0, with at most one of x,y zero
    for i in range(num_tests // 4):
        x = np.random.lognormal(0, 2) if i % 2 == 0 else np.random.uniform(1e-12, 1e-8)
        y = np.random.lognormal(0, 2) if x > 1e-6 else np.random.lognormal(0, 2)
        z = np.random.lognormal(0, 2) + 1e-6  # Ensure z > 0

        tests.append({
            'type': 'RD',
            'x': x, 'y': y, 'z': z, 'p': 0.0
        })

    # RJ(x,y,z,p) tests - more complex constraints
    for i in range(num_tests // 4):
        x = np.random.lognormal(0, 1) + 1e-6
        y = np.random.lognormal(0, 1) + 1e-6
        z = np.random.lognormal(0, 1) + 1e-6
        p = (np.random.lognormal(0, 1) + 1e-6) * (1 if np.random.rand() > 0.5 else -1)  # Can be negative

        tests.append({
            'type': 'RJ',
            'x': x, 'y': y, 'z': z, 'p': p
        })

    # RC(x,y) tests - requires x ≥ 0, y ≠ 0
    for i in range(num_tests // 4):
        x = np.random.lognormal(0, 2)
        y = np.random.lognormal(0, 2) * (1 if np.random.rand() > 0.5 else -1)  # Can be negative

        tests.append({
            'type': 'RC',
            'x': x, 'y': y, 'z': 0.0, 'p': 0.0
        })

    return tests


def save_test_cases(elliptic_tests, output_dir):
    """Write the same rounded arguments for FLINT and the CUDA validator."""
    path = Path(output_dir) / "elliptic_inputs.dat"
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="\n") as f:
        f.write(f"{len(elliptic_tests)}\n")
        for test in elliptic_tests:
            f.write(f"{test['type']:<2} {test['x']:20.12e} {test['y']:20.12e} "
                    f"{test['z']:20.12e} {test['p']:20.12e}\n")
    print(f"Wrote {len(elliptic_tests)} elliptic integral tests to {path}")
    return path


def main():
    tests = generate_elliptic_integral_tests()
    path = save_test_cases(tests, TRAJECTORY_DATA)
    print("Run python tools/make_elliptic_reference.py to evaluate these inputs with FLINT.")
    return path


if __name__ == "__main__":
    main()
