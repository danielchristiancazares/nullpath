# NullPath — CUDA/C++ Null‑Geodesic Tracer and Renderer

NullPath is a CUDA/C++ prototype that integrates photon paths (null geodesics) in curved spacetime and renders black‑hole imagery. It includes an RK4 integrator, precomputed deflection/bending tables, a thin‑disk renderer with progressive accumulation, and tests. Black holes without spin (Schwarzschild) and with spin (Kerr) are both checked against proven values, and against the original GeoKerr code.

## Quickstart
- Build renderer: `make render-fast`
- Render a still: `./bin/render --w 1280 --h 720 --samples 4 --theta 80 --disk-gain 800 --tonemap reinhard --out frame.ppm`
- Kerr preview: `./bin/render --spin 0.9 --w 1920 --h 1080 --samples 4 --spp-total 16 --checkpoint-every 4 --theta 80 --disk-gain 800 --tonemap reinhard --out kerr.ppm`
- Tone mapping (recommended): `./bin/render --tonemap reinhard --gamma 2.2 --exposure 0.7 --out frame_tm.ppm`
 - Einstein ring demo (point source at infinity):
   `./bin/render --bg point --bg-sigma 0.3 --bg-bright 6 --no-disk --theta 80 --fov 55 --tonemap reinhard --gamma 2.2 --exposure 0.7 --out ring_demo.ppm`
- Tests: `make quick-test run-exact run-derivs run-capture run-sky run-geokerr run-picture` (`quick-test` honors `BH_NUM_RAYS`)
- Build app: `make app`
- Run demo: `./bin/nullpath`

Example demo output (varies by GPU):
```
NullPath — CUDA null-geodesic tracer (Schwarzschild)
====================================================
Using GPU: NVIDIA ...
CUDA Cores (approx): ~...
Global Memory: ... GB
Precomputing 100000 geodesics for black hole mass 10.00...
Precomputation took 1234 ms
Results for mass 10.00 solar masses:
Escaped rays: ... (...%)
Captured rays: ... (...%)
```

GeoKerr note
- `make run-geokerr` compares the shadow and the sky with the original GeoKerr (Dexter & Agol 2009) for 384 photons around holes with spin 0 to 0.99. All have the same fate, and the points of the sky agree to 3e-8 rad.
- Impact parameter conventions sometimes differ. NullPath uses `b = L/E` with lengths in geometric units. For Schwarzschild (mass `M`, Schwarzschild radius `Rs=2M`):
  - Critical impact parameter: `b_crit = 3√3 M = (3√3/2) Rs`.
  - Photon sphere: `r_ph = 3M = 1.5 Rs`.
- When comparing with GeoKerr (which reports in `M` units via `ξ = Lz/E`), divide any length by `M`. The sanity test prints both `b` and `b/M` for cross‑checks.

## Citations & References (with arXiv IDs where available)
- Bardeen, Press, Teukolsky (1972), “Rotating Black Holes: Locally Nonrotating Frames, Energy Extraction, and Scalar Synchrotron Radiation,” ApJ 178, 347. Classic LNRF and circular orbits in Kerr. (no arXiv; ADS bibcode 1972ApJ...178..347B)
- Chandrasekhar (1983), The Mathematical Theory of Black Holes, Oxford. Canonical text for Kerr/Schwarzschild geodesics. (no arXiv)
- Luminet (1979), “Image of a spherical black hole with thin accretion disk,” A&A 75, 228–235. Thin‑disk appearance; Doppler beaming. (no arXiv; ADS 1979A&A....75..228L)
- Misner, Thorne, Wheeler (1973), Gravitation, Freeman. Hamiltonian geodesics H = ½ g^{μν}p_μ p_ν; conserved quantities. (no arXiv)
- Lindquist (1966), “Relativistic Transport Theory,” Ann. Phys. 37, 487. Invariance of I_ν/ν³ ⇒ I_obs = g³ I_em. (no arXiv)
- Teo (2020), “Spherical photon orbits around a Kerr black hole,” Gen. Rel. Grav. 52, 5. arXiv:2007.04022 — practical formulas for Kerr photon orbits.
- Perlick & Tsupko (2021), “Calculating black hole shadows: Review,” Phys. Rep. 947, 1–39. arXiv:2105.07101 — comprehensive review of lensing/shadows in Kerr/Schwarzschild.
- Gralla & Lupsasca (2019), “Null geodesics of the Kerr exterior,” Phys. Rev. D 101, 044032. arXiv:1910.12881 — geodesic structure and photon rings; see also arXiv:1910.12873.
- Takahashi (2004), “Shapes and positions of black hole shadows...,” ApJ 611, 996. arXiv:astro-ph/0405099 — observational aspects tied to lensing/shadows.
- Kerr metric (Boyer–Lindquist): Σ=r²+a²cos²θ, Δ=r²−2Mr+a², A=(r²+a²)²−a²Δ sin²θ; g^{tt}=−A/(ΣΔ), g^{tφ}=−2aMr/(ΣΔ), g^{φφ}=(Δ−a² sin²θ)/(ΣΔ sin²θ), g^{rr}=Δ/Σ, g^{θθ}=1/Σ. We use these with analytic ∂g^{μν}/∂(r,θ) for the Hamiltonian integrator.
- Schwarzschild null turning point: for b≡L/E, r_min solves b² = r³/(r−2M); photon sphere r=3M, critical impact b_crit=3√3 M.

Notes
- Deflection storage: `deflection_angles` stores total Δφ; `bending_angles` = Δφ − π for escaped rays (conventional lensing bend).
- Units: geometric (G=c=1). Rs=2M, so r_ph=1.5 Rs and b_crit=(3√3/2)Rs.
- Mass: the renderer works in units of M, and in those units every mass looks the same. `--mass` is accepted but does not change the picture.
- Options: the renderer stops with an error at an option it does not know or a value it cannot read. A value follows after a space: `--spin 0.9`, not `--spin=0.9`.
- Magenta pixels: rays the integrator could not follow to the end. The renderer prints how many there are. There should be none, except in a build with 32-bit rays (`-DBH_FP64_GEODESIC=0`), which can lose a few in ten million right at the edge of the shadow.
- Camera frame: at rest outside the ergosphere. Inside it, and everywhere with `--mode accurate`, a camera without angular momentum (ZAMO), which the hole's spin drags along.

### Output Mapping Controls
- `--exposure EV` sets exposure in EV stops (scale = 2^EV). Default `0`.
- `--gamma G` applies display gamma; default `2.2` (sRGB-like). Use `1.0` to keep linear.
- `--tonemap {none|reinhard}` enables highlight rolloff before quantization. Default `none`.

### Background Controls
- `--bg {gradient|point}` selects the sky, which is seen through the bent light around the hole. Default `gradient`, with a bright band in the plane of the disk. `point` is one star straight behind the hole, seen as an Einstein ring. The star stays put, so the ring breaks up when `--phi0` or `--turns` moves the camera.
- `--bg-sigma deg` angular width (degrees) of the point source Gaussian. Typical 0.2–1.0.
- `--bg-bright x` peak brightness scale of the point source (before tone mapping). Typical 3–10.

### Disk Controls
- The disk turns toward +phi and reaches from the last stable orbit to 40 M. That orbit follows the spin: 6 M without spin, 2.3 M at `--spin 0.9`, 8.7 M at `--spin -0.9` (a hole turning against the disk).
- `--disk-max-orders N` accumulate up to N equatorial crossings (N=1 shows only the direct image; N=2/3 reveals higher‑order arcs).
- `--disk-gain x` scales disk brightness. At the default `1` the disk is nearly black next to the sky; about `800` with `--tonemap reinhard` shows it well. `--no-disk` disables disk shading entirely.
