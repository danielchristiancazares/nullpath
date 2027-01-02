# NullPath

NullPath traces photons around spinning black holes in CUDA C++17. Compute trajectories on an NVIDIA GPU, render a thin accretion disk or measure gravitational bending. The [trajectory solver](trajectories/README.md) and [renderer](docs/ARCHITECTURE.md) solve the Kerr equations independently. The tests use FLINT, quadrature and Hamilton’s equations to check their answers.

[Quickstart](#quickstart) · [Photon trajectories](#trace-a-photon) · [Colab](#run-on-colab) · [Camera and disk](#camera-and-disk) · [Video](#frame-sequences) · [Tests](#test-the-physics) · [Solvers](#explore-the-solvers) · [Layout](#repository-layout)

![A bright crescent on the left and a thin arc of light around a black hole, seen just above the disk](docs/images/kerr-disk.png)

*The camera looks across the disk from 10° above its plane. Gravity bends light from the far side over the shadow. Gas moving toward the camera makes the left side brighter.*

## Quickstart

Install the NVIDIA driver, the [CUDA Toolkit](https://developer.nvidia.com/cuda/toolkit) with `nvcc`, GNU Make and a compatible C++17 compiler. NullPath builds, runs, tests and regenerates reference data without GeoKerr or a Fortran compiler.

- On [Linux](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/index.html), use GCC.
- On [Windows](https://docs.nvidia.com/cuda/cuda-installation-guide-microsoft-windows/index.html), open a Visual Studio Developer PowerShell with `cl.exe`, `make` and PowerShell 7 (`pwsh`) on the path.

Run these commands from the repository root in Bash or PowerShell.

```sh
make auto-render
./bin/render --spin 0.9 --theta 80 --fov 16 --samples 4 --disk-max-orders 3 --disk-gain 800 --tonemap reinhard
```

Look for `Wrote render.ppm`. The renderer writes a 1280 × 720 binary PPM image (P6, 8 bits per channel). To open it in a browser, convert it to PNG with FFmpeg.

```sh
ffmpeg -i render.ppm -frames:v 1 -update 1 disk.png
```

**GPU architecture.** `make auto-render` reads the first GPU's [compute capability](https://developer.nvidia.com/cuda/gpus) from `nvidia-smi` and falls back to `SM=89`. For an A100 (8.0), run `make SM=80 render`. Use `SM=89` for an L4 or `SM=90` for an H100. `SM` sets the compiler target. The renderer always runs on CUDA device 0.

<details>
<summary>Reproduce the 4K view above with 64 samples per pixel</summary>

```sh
./bin/render --mode accurate --w 3840 --h 2160 --fov 16 --spin 0.9 --theta 80 --samples 4 --spp-total 64 --disk-max-orders 3 --disk-gain 800 --tonemap reinhard --tile 256 --out disk-4k.ppm
```

The preview shows a smaller copy of this image. The quickstart uses four samples per pixel and the default observer. See [how the observer changes the view](#choose-the-observer).

</details>

## Trace a photon

Build the [CUDA trajectory solver](trajectories/README.md) from the repository root. Set `SM=80` for an A100 or `SM=89` for an L4.

```sh
make SM=80 trajectories
echo "0.01 0.1 -0.8 0.5 2 36 1 1 return" | ./bin/trajectories
echo "0.01 0 -0.8 0.5 2 36 1 1 1" | ./bin/trajectories --latitude
echo "0.01 0.1 -0.8 0.5 2 36 90 10 3" | ./bin/trajectories --affine
```

The first example follows one photon from 100 M to 10 M **after** its closest approach. Change `return` to `direct` for its first visit to 10 M. The second finds its first equatorial crossing at about 6.90 M. The third samples the same trajectory at affine parameters 90, 100 and 110.

These commands use inverse radius in units of M and μ = cos θ. The renderer takes camera distances in Schwarzschild radii and angles in degrees. The [input and output guide](trajectories/README.md#input-and-output) explains the constants, signs, turn counts and orbit codes.

## Run on Colab

Put the current source tree in `/content/nullpath` on a Colab GPU runtime. The renderer needs the root Makefile, `src/` and `include/nullpath/`. Include `tests/`, `tools/` and `trajectories/` to run the tests. For GPUs other than the A100, adjust `SM` as above.

```python
%cd /content/nullpath
!make SM=80 render
!./bin/render --spin 0.9 --theta 80 --fov 16 --samples 4 --disk-max-orders 3 --disk-gain 800 --tonemap reinhard

from PIL import Image
Image.open("render.ppm")
```

## Camera and disk

Separate each option from its value with a space, as in `--spin 0.9`. Angles use degrees. In geometric units (`G = c = 1`), the Schwarzschild radius is `Rs = 2M`, where M is the black hole mass. The default camera sits at 50 Rs, or 100 M.

| Default setting | What it controls |
| --- | --- |
| `--spin 0` | Set `a/M` strictly between −1 and 1. Negative spin opposes the disk's rotation. |
| `--rcam 50` | Set the camera radius in **Rs**. Keep it outside the horizon. |
| `--theta 90` | View from the north pole at 0°, the disk plane at 90° or the south pole at 180°. |
| `--fov 50` | Set the vertical field of view, `0° < fov < 179°`. Reduce it to zoom in. |
| `--mass 10` | Set a positive mass. All lengths scale with M, so the pixels stay the same. |
| `--disk-gain 1` | Scale disk brightness. If the disk looks dark, try `800` with `--tonemap reinhard`. |
| `--disk-max-orders 1` | Consider the first N crossings of the disk plane. Try `3` to see extra arcs. |
| `--bg gradient` | Show a bright band along the equator. Use `point` for a single star. |
| `--bg-sigma 1` | Set the star's Gaussian width in degrees. |
| `--bg-bright 3` | Set the star's peak brightness. |

**Where do the extra arcs come from?** As the renderer traces light backward from the camera, it counts every crossing of the equatorial plane. The disk extends from the innermost stable circular orbit to 40 M. Within those limits, the renderer adds light at each crossing in proportion to `g³ / r²`, where `g` is the [ratio of observed to emitted photon energy](docs/ARCHITECTURE.md#brightness) and `r` is the radius in M.

[One test ray](tests/renderer/test_picture.cu) crosses the plane at 5.12 M and 7.51 M. At zero spin the disk starts at 6 M, so the first crossing falls in the gap. With `--disk-max-orders 2`, the second crossing adds disk light. To hide the disk entirely, use `--no-disk` or `--disk-max-orders 0`.

### Choose the observer

- `--mode balanced` (default) and `--mode fast` use a static camera outside the ergosphere. At the static limit and inside the ergosphere they use a zero angular momentum observer (ZAMO).
- `--mode accurate` always uses a ZAMO. It enables diagnostics.

**Changing the observer can shift the shadow.** To inspect a specific view, keep the same mode and add `--check-invariants`. All modes use the [direct disk solver](docs/KERR_DISK.md). It finds the times when the photon crosses the equator and evaluates the radius at those times.

### Image quality and checkpoints

| Default setting | What it controls |
| --- | --- |
| `--w 1280`, `--h 720` | Set width and height in pixels. Short forms are `-w` and `-h`. |
| `--out render.ppm` | Choose the path for a single image. Create its parent directory first. |
| `--samples 1` | Trace up to this many rays per pixel per pass. Short form is `-s`. |
| `--spp-total 0` | Set the total samples per pixel for each frame. Zero means one pass. |
| `--checkpoint-every 0` | Write the image every N passes. Zero writes only the final image. |
| `--tile 128` | Process this many rows at once. Reduce it to use less GPU memory. |
| `--exposure 0` | Adjust brightness in stops. `1` doubles the light before tone mapping. |
| `--tonemap none` | Use `reinhard` to compress bright highlights. |
| `--gamma 2.2` | Apply display gamma after tone mapping. Use `1` with `--tonemap none` for linear output. |

For example, `--samples 4 --spp-total 18 --checkpoint-every 2` writes the image at 8, 16 and 18 samples per pixel. Each checkpoint replaces the same file with the average so far. A new run starts from zero.

## Frame sequences

The disk and gradient sky are symmetric around the spin axis, so orbiting the camera can produce identical frames. This example uses a fixed star instead. Over four seconds, the camera moves into alignment with the star and back out again.

```sh
./bin/render --w 640 --h 360 --no-disk --bg point --bg-sigma 0.3 --samples 4 --phi0 -9 --turns 0.05 --frames 96 --outpat "ring_%04d.ppm"
make encode PAT=ring_%04d.ppm FPS=24 OUT=ring.mp4
```

`--phi0` sets the starting azimuth (default 0°) and `--turns` sets the number of revolutions (default 1). Here the camera starts at −9° and advances 0.1875° per frame. **Frame 48** shows the Einstein ring at 0°. The encoder uses FFmpeg with `libx264`.

When `--frames` exceeds its default of one, `--outpat` replaces `--out`. The default pattern is `frame_%05d.ppm`. Use one integer field, such as `%04d`, and `%%` for a literal percent sign. Numbering starts at zero.

## Test the physics

Set `SM` for your GPU. The example targets an A100. The first command runs on the CPU after compilation with `nvcc`. The others use the GPU. The last one also needs Python 3.

```sh
make SM=80 run-derivs run-capture run-sky run-camera-grid
make SM=80 run-trajectories
make SM=80 quick-test run-exact run-picture run-cli
```

| Target | What it checks |
| --- | --- |
| `run-derivs`, `run-capture`, `run-sky` | Metric derivatives, horizon areas, photon capture near the shadow and sky directions against independent calculations. |
| `run-camera-grid` | Compare the renderer with [384 independent calculations](tools/make_camera_grid.py) using FLINT. Expect 96 captures and `0 wrong`. |
| `run-trajectories` | Check CUDA elliptic integrals, all eight radial cases, both visits to a radius, latitude crossings, affine samples, sky coordinates and 291 endpoints from independent quadrature. |
| `quick-test`, `run-exact` | Schwarzschild radii, capture, deflection, weak bending and [first arrivals](#measure-first-arrivals). Set `BH_NUM_RAYS` to change the sample count for `quick-test`. |
| `run-picture` | Check crossing times, radii and radial directions against FLINT. Check rendered pixels in double precision, mixed precision and CUDA fast math, including [18 cases near the shadow and disk edges](tools/make_kerr_pixels.py). |
| `run-cli` | Arguments, frame names, partial tiles, sample counts and diagnostics. It rebuilds the renderer with CUDA fast math. |

`make SM=80 test` only builds the Schwarzschild sanity test. `make SM=80 render-fast` enables CUDA fast math at compile time, independently of `--mode fast`. After `run-cli`, rebuild with `make SM=80 render` on an A100 to restore standard math.

### Check trajectories independently

On Linux, the [validation tools](trajectories/validation/README.md) integrate Hamilton’s equations independently of the CUDA solver. Run these commands from the repository root.

| Command | What it checks | Requirements |
| --- | --- | --- |
| `make -C trajectories/validation SM=80 test-validator native` | Test the grids, reports and Hamiltonian solver on the CPU. | GNU Make, GCC and glibc with `_Float128` support |
| `make -C trajectories/validation SM=80 test` | Compare CUDA with the CPU solver at 4,096 affine times through a radial turn. | The same tools plus CUDA and a GPU |
| `make -C trajectories SM=80 accuracy` | Compare 56 rays at fixed radius and fixed affine time using increasing precision. | CUDA, a GPU, Python 3.10 or newer and `mpmath` |

Ordinary tests read the supplied reference values. To regenerate the camera and elliptic integral tables, install `python-flint` and run `make -C trajectories SM=80 reference-data`. To regenerate the expected pixel colors, run `python tools/make_kerr_pixels.py`. To regenerate the equatorial crossings, run `python tools/make_kerr_crossings.py` with `python-flint`. Each command overwrites the corresponding test data.

### Read the diagnostics

`--check-invariants` reports the largest absolute Hamiltonian (ideally zero for light) and the largest relative errors in energy and axial angular momentum at each checkpoint.

- `camera and disk` includes the camera and the equatorial crossings of both captured and escaping rays. `max disk steps/ray` counts the most crossings evaluated on any ray so far. `camera only` means that count is zero.
- The solver carries energy as a constant, so zero energy drift is expected. Use `run-sky` to check the final sky direction separately.
- If a ray cannot finish, the renderer marks that sample magenta. Averaging can hide the color, so check the warning count after each frame.

## Repository layout

| Directory | What it contains |
| --- | --- |
| [`src/`](src) | The Kerr renderer and the Schwarzschild demo |
| [`include/nullpath/`](include/nullpath) | Shared math, geometry and camera headers |
| [`tests/`](tests) | Kerr, renderer and Schwarzschild tests, with reference headers in `fixtures/` |
| [`tools/`](tools) | Python programs that generate reference values |
| [`trajectories/`](trajectories/README.md) | The CUDA solver, its public header, tests and benchmarks |
| [`trajectories/validation/`](trajectories/validation/README.md) | The independent CPU solver, accuracy study and numerical tables in `test_data/` |
| [`docs/`](docs/ARCHITECTURE.md#file-reference) | Source guide, equations, measurements and example images |

The renderer and tests use `-Iinclude` and include headers such as `#include "nullpath/kerr.h"`. The trajectory library exposes its C interface through [`nullpath.h`](trajectories/include/nullpath.h).

The root Makefile writes programs to `bin/`. The two Makefiles under `trajectories/` use their own `build/` directories.

The `render-run`, `render-4k` and `render-long` targets write images to `results/renders/`. Running the renderer directly still writes to the current directory unless you specify `--out`. You can keep local reports in `results/reports/`. The `clean` targets leave both directories in place.

Run `make SM=80 docs` with Doxygen installed to generate the code reference. Open `docs/build/html/index.html` to read it.

## Explore the solvers

The **[CUDA trajectory solver](trajectories/include/nullpath.h)** returns Mino time, latitude, unwrapped azimuth, coordinate time, affine distance and turn counts. The [accuracy study](trajectories/validation/README.md#independent-accuracy-study) compares 56 rays with independent solutions of Hamilton’s equations at fixed radius and at fixed affine time.

Use `nullpath_trace` to reach a radius, `nullpath_cross` to reach a latitude and `nullpath_sample_affine` to sample one path. On Linux, `make -C trajectories SM=80 build/libnullpath.so` builds the shared library.

Run `make -C trajectories SM=80 benchmark` on an A100 to measure the CUDA kernels and complete host calls. The [numerical guide](docs/KERR_ENDPOINTS.md) explains the equations and compares timings and errors.

The **[Kerr renderer](src/render.cu)** uses the [Kerr equations](include/nullpath/kerr.h) even at zero spin. The [architecture guide](docs/ARCHITECTURE.md#integrator-design) explains how it finds the closest approach, disk crossings and sky direction.

The **[Schwarzschild demo](src/schwarzschild_precompute.cu)** counts how many of 100,000 rays escape. Run `make SM=80 app` on an A100, then `./bin/nullpath`. Set `BH_B_MIN_RS` and `BH_B_MAX_RS` to choose a range of impact parameters in Rs.

The photon sphere lies at 3 M. The impact parameter `b = L/E` has a critical value of 3√3 M. For escaping rays the solver stores the swept angle Δφ and the bend Δφ − π separately. This preserves small bends even when Δφ rounds to π.

## Measure first arrivals

Which ray from a point on the **past horizon** arrives first in a given direction at infinity? OpenAI describes this stationary experiment in [section 18.9 of *Vacuum gravitational collapse VI* (2026)][collapse-vi]. The renderer still treats the future event horizon as a boundary. These queries run on the CPU after compilation. The tests also exercise the equations on CUDA.

```sh
make SM=80 app
./bin/nullpath --first-arrival 180
./bin/nullpath --kerr-arc 0.01 90
```

- **Schwarzschild.** Give the angular separation from the source in degrees, from 0 to 180. The radial ray sets the zero of retarded time. At 180° a circle of rays ties for first place at `b/M = 4.457280418126654`, with a delay of `8.26502276358924 M`. Reversing the path gives a captured ray that sweeps π radians.
- **Kerr.** Give a small nonzero signed spin `a/M` and the source angle from the north pole in degrees, from 60 to 120. Two rays arrive together along an arc of directions at infinity. The command estimates its angular length and how much the angular gradient of arrival time changes across the arc. For the example above the length is about 4.53 microradians. These are [leading terms as spin tends to zero](docs/ARCHITECTURE.md#first-arrivals).

## References

### Prior work and historical comparisons

The eight radial orbit codes follow Table 1 of Dexter and Agol (2009). Earlier versions used GeoKerr via grtrans for comparison. The [numerical guide](docs/KERR_ENDPOINTS.md) describes NullPath’s current algorithms, accuracy and performance.

- **GeoKerr.** J. Dexter and E. Agol (2009). [A Fast New Public Code for Computing Photon Orbits in a Kerr Spacetime](https://doi.org/10.1088/0004-637X/696/2/1616). *The Astrophysical Journal* **696**, 1616–1629. [arXiv:0903.0620](https://arxiv.org/abs/0903.0620).
- **grtrans.** J. Dexter (2016). [A public code for general relativistic, polarised radiative transfer around spinning black holes](https://doi.org/10.1093/mnras/stw1526). *Monthly Notices of the Royal Astronomical Society* **462**, 115–136. [arXiv:1602.03184](https://arxiv.org/abs/1602.03184).

<details>
<summary>MIT license notice from the grtrans repository</summary>

[Original notice in grtrans](https://github.com/jadexter/grtrans/blob/master/LICENSE)

```text
MIT License

Copyright (c) 2016 jadexter

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

</details>

### Black hole physics and numerical methods

| Topic | Reference |
| --- | --- |
| Elliptic integrals | B. C. Carlson (1995). [Numerical computation of real or complex elliptic integrals](https://doi.org/10.1007/BF02198293). *Numerical Algorithms* **10**, 13–26. [arXiv:math/9409227](https://arxiv.org/abs/math/9409227). |
| Photon paths | S. E. Gralla and A. Lupsasca (2020). [Null geodesics of the Kerr exterior](https://doi.org/10.1103/PhysRevD.101.044032). *Physical Review D* **101**, 044032. [arXiv:1910.12881](https://arxiv.org/abs/1910.12881). |
| Gravitational lensing | S. E. Gralla and A. Lupsasca (2020). [Lensing by Kerr black holes](https://doi.org/10.1103/PhysRevD.101.044031). *Physical Review D* **101**, 044031. [arXiv:1910.12873](https://arxiv.org/abs/1910.12873). |
| Spherical photon orbits | E. Teo (2021). [Spherical orbits around a Kerr black hole](https://doi.org/10.1007/s10714-020-02782-z). *General Relativity and Gravitation* **53**, 10, Appendix B. [arXiv:2007.04022](https://arxiv.org/abs/2007.04022). |
| Black hole shadows | V. Perlick and O. Yu. Tsupko (2022). [Calculating black hole shadows: Review of analytical studies](https://doi.org/10.1016/j.physrep.2021.10.004). *Physics Reports* **947**, 1–39. [arXiv:2105.07101](https://arxiv.org/abs/2105.07101). |
| Spin and shadow shape | R. Takahashi (2004). [Shapes and Positions of Black Hole Shadows in Accretion Disks and Spin Parameters of Black Holes](https://doi.org/10.1086/422403). *The Astrophysical Journal* **611**, 996–1004. [arXiv:astro-ph/0405099](https://arxiv.org/abs/astro-ph/0405099). |
| Radiative transfer | R. W. Lindquist (1966). [Relativistic transport theory](https://doi.org/10.1016/0003-4916(66)90207-7). *Annals of Physics* **37**, 487–518. |
| First arrivals | OpenAI (2026). [Vacuum gravitational collapse VI: Black hole formation and the concealment of vacuum singularities][collapse-vi]. OpenAI Math Release preprint, section 18.9. |

The [architecture guide](docs/ARCHITECTURE.md#references) lists further reading on disk images, circular orbits and observer frames.

[collapse-vi]: https://github.com/openai/math/blob/main/preprints/Vacuum-gravitational-collapse-VI-Black-hole-formation-and-the-concealment-of-vacuum-singularities-December-30-2026/paper.pdf
