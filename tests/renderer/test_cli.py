"""Exercise the renderer executable. Run with python tests/renderer/test_cli.py bin/render."""

import os
import re
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


class RenderCLI(unittest.TestCase):
    renderer = Path("bin/render.exe" if os.name == "nt" else "bin/render").resolve()

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.output = Path(directory.name)

    def render(self, *options, **process_options):
        # A distant camera and a uniform sky give every sample the same brightness.
        return subprocess.run(
            [self.renderer, "--w", "2", "--h", "5", "--rcam", "10000", "--no-disk",
             "--bg", "point", "--bg-bright", "0", *options],
            cwd=self.output, capture_output=True, text=True, timeout=30, **process_options,
        )

    def check_picture(self, name):
        gray = int(255 * 0.02 ** (1 / 2.2))
        expected = b"P6\n2 5\n255\n" + bytes([gray]) * (2 * 5 * 3)
        self.assertEqual((self.output / name).read_bytes(), expected)

    def test_large_batch_with_small_total(self):
        result = self.render("--samples", "2147483647", "--spp-total", "2")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("@ 2 spp", result.stdout)
        self.check_picture("render.ppm")

    def test_partial_tile_and_pass(self):
        result = self.render("--tile", "2", "--samples", "2", "--spp-total", "3")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("@ 3 spp", result.stdout)
        self.check_picture("render.ppm")

    def test_invariant_coverage(self):
        captured = self.render("--rcam", "1.2", "--check-invariants")
        self.assertEqual(captured.returncode, 0, captured.stderr)
        self.assertIn("camera only", captured.stdout)
        self.assertIn("max disk steps/ray=0", captured.stdout)
        disk = subprocess.run(
            [self.renderer, "--w", "1", "--h", "1", "--theta", "20", "--fov", "14",
             "--check-invariants"],
            cwd=self.output, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(disk.returncode, 0, disk.stderr)
        self.assertIn("camera and disk", disk.stdout)
        self.assertRegex(disk.stdout, r"max disk steps/ray=[1-9]")

    def test_polar_angular_momentum(self):
        result = subprocess.run(
            [self.renderer, "--w", "32", "--h", "18", "--theta", "0", "--phi0", "37",
             "--spin", "0.9", "--fov", "14", "--check-invariants"],
            cwd=self.output, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("camera and disk", result.stdout)
        self.assertIn("dL/L|max=0.000e+00", result.stdout)

    def test_invalid_controls(self):
        for option, value in (
            ("--gamma", "0"), ("--gamma", "-1"), ("--exposure", "512"),
            ("--exposure", "-512"), ("--checkpoint-every", "-1"),
            ("--disk-gain", "-1"), ("--disk-max-orders", "-1"), ("--bg-bright", "-1"),
        ):
            with self.subTest(option=option, value=value):
                result = self.render(option, value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(option, result.stderr)
                self.assertFalse((self.output / "render.ppm").exists())

    def test_zero_disk_orders(self):
        result = subprocess.run(
            [self.renderer, "--w", "1", "--h", "1", "--theta", "20", "--fov", "14",
             "--disk-max-orders", "0", "--check-invariants"],
            cwd=self.output, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("camera only", result.stdout)

    def test_balanced_disk_near_horizon(self):
        # This view mixes capture with a ray that turns near the horizon.
        # The Hamiltonian should stay small even where Delta tends to zero.
        result = subprocess.run(
            [self.renderer, "--w", "3", "--h", "1", "--rcam", "64", "--spin", ".99999994",
             "--theta", "90", "--fov", "1.0678048133850098", "--disk-max-orders", "12",
             "--mode", "balanced", "--check-invariants"],
            cwd=self.output, capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("camera and disk", result.stdout)
        self.assertNotIn("could not be followed", result.stderr)
        residual = re.search(r"H\|max=(\S+)", result.stdout)
        self.assertIsNotNone(residual, result.stdout)
        self.assertLess(float(residual[1]), 1e-8, result.stdout)

    def test_camera_next_to_horizon(self):
        # The adjacent float radii straddle the horizon at this spin.
        # Reversing the spin changes the sign of the sampled photon's energy.
        for spin in ("0.99999994", "-0.99999994"):
            with self.subTest(spin=spin):
                options = ("--mode", "accurate", "--spin", spin, "--theta", "90",
                           "--w", "1", "--h", "1", "--fov", "50")
                inside = self.render(*options, "--rcam", "0.5001726150512695")
                self.assertNotEqual(inside.returncode, 0)
                self.assertIn("horizon", inside.stderr)
                outside = self.render(*options, "--rcam", "0.5001726746559143")
                self.assertEqual(outside.returncode, 0, outside.stderr)
                self.assertIn("camera only", outside.stdout)
                self.assertNotIn("could not be followed", outside.stderr)
                residual = re.search(r"H\|max=(\S+)", outside.stdout)
                self.assertIsNotNone(residual, outside.stdout)
                self.assertLess(float(residual[1]), 1e-12, outside.stdout)
                self.assertEqual((self.output / "render.ppm").read_bytes(), b"P6\n1 1\n255\n\0\0\0")

    def test_accurate_disk_drift(self):
        for spin, orders, angle in (("0.9", "1", "80"), ("0.998", "3", "80"), ("0.99999", "5", "90")):
            with self.subTest(spin=spin, orders=orders):
                result = subprocess.run(
                    [self.renderer, "--w", "320", "--h", "180", "--theta", angle,
                     "--spin", spin, "--disk-max-orders", orders, "--fov", "14",
                     "--samples", "4", "--mode", "accurate"],
                    cwd=self.output, capture_output=True, text=True, timeout=30,
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("camera and disk", result.stdout)
                self.assertNotIn("could not be followed", result.stderr)
                count = re.search(r"max disk steps/ray=(\d+)", result.stdout)
                self.assertIsNotNone(count, result.stdout)
                self.assertLessEqual(int(count[1]), int(orders))
                for quantity in ("H", "dE/E", "dL/L"):
                    match = re.search(re.escape(quantity) + r"\|max=(\S+)", result.stdout)
                    self.assertIsNotNone(match, result.stdout)
                    self.assertLessEqual(float(match[1]), 1e-12, result.stdout)

    def test_out_of_range_integers(self):
        for value in ("2147483648", "-2147483649", "4294967297", "1" * 40):
            with self.subTest(value=value):
                result = self.render("--checkpoint-every", value)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("--checkpoint-every", result.stderr)

    def test_unrepresentable_sizes(self):
        # Keep large allocations impossible even if a future parser misses one of these.
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        for options, diagnostic in (
            ("--w 65536 --h 32768 --tile 32768", "pixels per tile"),
            ("--w 2147483647 --h 2147483647 --tile 1", "Image dimensions"),
            ("--w 131072 --h 65537 --samples 2147483647", "rays per frame"),
        ):
            with self.subTest(options=options):
                result = self.render(*options.split(), env=env)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(diagnostic, result.stderr)

    def test_frame_number_gains_a_digit(self):
        result = self.render("--frames", "11", "--outpat", "frame%%_%d.ppm")
        self.assertEqual(result.returncode, 0, result.stderr)
        for frame in range(11):
            self.check_picture(f"frame%_{frame}.ppm")

    def test_frame_number_after_511_bytes(self):
        pattern = "./" * 253 + "frame%d.ppm"
        result = self.render("--frames", "2", "--outpat", pattern)
        self.assertFalse((self.output / "frame").exists())
        if result.returncode:
            # Some Windows C runtimes reject long paths even with short components.
            self.assertIn(pattern % 0, result.stderr)
        else:
            self.check_picture("frame0.ppm")
            self.check_picture("frame1.ppm")

    def test_invalid_field_width(self):
        result = self.render("--frames", "2", "--outpat", "frame%4294967297d.ppm")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("--outpat", result.stderr)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        RenderCLI.renderer = Path(sys.argv.pop(1)).resolve()
    unittest.main()
