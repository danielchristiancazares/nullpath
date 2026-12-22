#!/usr/bin/env python3
"""
Generate test cases for the elliptic integrals (make_geodesic_inputs.py writes the photons)
"""

import numpy as np
from pathlib import Path
import json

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
            'x': x, 'y': y, 'z': z, 'p': 0.0,
            'expected': 0.0  # To be filled by FORTRAN
        })
    
    # RD(x,y,z) tests - requires x,y ≥ 0, z > 0, with at most one of x,y zero
    for i in range(num_tests // 4):
        x = np.random.lognormal(0, 2) if i % 2 == 0 else np.random.uniform(1e-12, 1e-8)
        y = np.random.lognormal(0, 2) if x > 1e-6 else np.random.lognormal(0, 2)
        z = np.random.lognormal(0, 2) + 1e-6  # Ensure z > 0
        
        tests.append({
            'type': 'RD',
            'x': x, 'y': y, 'z': z, 'p': 0.0,
            'expected': 0.0
        })
    
    # RJ(x,y,z,p) tests - more complex constraints
    for i in range(num_tests // 4):
        x = np.random.lognormal(0, 1) + 1e-6
        y = np.random.lognormal(0, 1) + 1e-6
        z = np.random.lognormal(0, 1) + 1e-6
        p = (np.random.lognormal(0, 1) + 1e-6) * (1 if np.random.rand() > 0.5 else -1)  # Can be negative
        
        tests.append({
            'type': 'RJ', 
            'x': x, 'y': y, 'z': z, 'p': p,
            'expected': 0.0
        })
    
    # RC(x,y) tests - requires x ≥ 0, y ≠ 0
    for i in range(num_tests // 4):
        x = np.random.lognormal(0, 2)
        y = np.random.lognormal(0, 2) * (1 if np.random.rand() > 0.5 else -1)  # Can be negative
        
        tests.append({
            'type': 'RC',
            'x': x, 'y': y, 'z': 0.0, 'p': 0.0,
            'expected': 0.0
        })
    
    return tests

def save_test_cases(elliptic_tests, output_dir):
    """
    Save test cases in multiple formats for easy processing
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Save as JSON for Python processing
    all_tests = {
        'elliptic_tests': elliptic_tests,
        'metadata': {
            'num_elliptic': len(elliptic_tests),
            'generated_by': 'generate_test_cases.py'
        }
    }
    
    with open(output_dir / 'test_cases.json', 'w') as f:
        json.dump(all_tests, f, indent=2)
    
    # Save elliptic integrals as FORTRAN-readable format
    with open(output_dir / 'elliptic_inputs.dat', 'w') as f:
        f.write(f"{len(elliptic_tests)}\n")
        for test in elliptic_tests:
            f.write(f"{test['type']:<2} {test['x']:20.12e} {test['y']:20.12e} "
                   f"{test['z']:20.12e} {test['p']:20.12e}\n")
    
    print(f"Test cases saved to {output_dir}")
    print(f"  - {len(elliptic_tests)} elliptic integral tests")
    
    return output_dir / 'test_cases.json'

def main():
    """
    Main function to generate all test cases
    """
    print("GEOKERR VALIDATION TEST CASE GENERATOR")
    print("=====================================")
    
    # Generate test cases
    elliptic_tests = generate_elliptic_integral_tests(5000)
    
    # Save test cases
    output_dir = Path(__file__).parent / 'test_data'
    test_file = save_test_cases(elliptic_tests, output_dir)
    
    print(f"\\nTest generation complete!")
    print(f"Next steps:")
    print(f"  1. Run FORTRAN geokerr on these inputs to generate reference data")
    print(f"  2. Implement CUDA Carlson elliptic integrals") 
    print(f"  3. Implement CUDA semi-analytic geodesic solver")
    print(f"  4. Validate CUDA against FORTRAN reference")
    
    return test_file

if __name__ == '__main__':
    main()