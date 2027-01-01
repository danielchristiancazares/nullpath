# Computing Kerr photon trajectories

[NullPath](../geokerr_port/README.md) solves three problems. A radius may have two visits, a latitude can have many encounters, and an affine grid can cross both radial and polar turns. All three use $M=E=1$, inverse radius $u=1/r$ and $\mu=\cos\theta$. Define

$$
c=a^2-L^2-Q,\qquad d=2[Q+(L-a)^2],\qquad e=-a^2 Q.
$$

A prime denotes a derivative in Mino time $\tau$. The equations separate into

$$
u'^2=U(u)=1+cu^2+du^3+eu^4,\qquad
\mu'^2=Q+c\mu^2-a^2\mu^4,\qquad
\lambda'=u^{-2}+a^2\mu^2.
$$

## Prescribed radius

The [endpoint solver](../geokerr_port/cuda/geokerr_complete.cu) finds the exterior minimum $b$ of $U$ from the quadratic factor of $U'$. A negative minimum separates the two allowed radial regions. The solver brackets the simple zero $v$ on the launch side of $b$ and refines it with Halley and Newton steps. A double zero has its own orbit code.

Near a spherical photon orbit, rounding the coefficients first can change the sign of $U(b)$. Here the solver evaluates the polynomial from the original inputs with a leading double and a residual carried in two more doubles. If $b=b_h+b_l$, stationarity gives

$$
U(b)=U(b_h)-\tfrac12 U''(b)b_l^2+O(b_l^3).
$$

For nearby roots it refines the displacement from $b$ in the local polynomial. This also resolves orbits near maximal spin where adjacent values of $Q$ change the minimum by less than the square of binary64 machine epsilon.

### Coordinates for radial quadrature

Write $u=v+s x$, where $x\ge0$ and $s=-1$ on the outer branch or $+1$ on the inner branch. Then

$$
U(v+s x)=x(A+Bx+Cx^2+ex^3),\quad
A=sU'(v)>0,\quad B=U''(v)/2,\quad C=s(d+4ev).
$$

For $Bv\le A$ the solver uses $x=y^2$. This removes the singularity at the turn with only a multiplication at each node. The constant part of the rate is $2/\sqrt A$. Otherwise the quadratic $Bx(x+g)$ with $g=A/B$ captures the steep change in speed close to the root. Set

$$
p=x+g/2+\sqrt{x(x+g)},\qquad y=\log(p_{\rm far}/p),\qquad
x=\frac{(p-g/2)^2}{2p}.
$$

Now $|dx/dy|=\sqrt{x(x+g)}$. The normalized rate has no term linear in $x$ at the turn,

$$
\left|\frac{d\tau}{dy}\right|
=\frac{1}{\sqrt{B}}\,(1+\rho)^{-1/2},\qquad
\rho=\frac{x^2(C+ex)}{A+Bx}.
$$

For a small positive minimum no turn occurs. Split at $b$ if the ray crosses the minimum. With $x=|u-b|$, $k=U''(b)/2$ and $w^2=U(b)/k$, use $p=x+\sqrt{x^2+w^2}$ and $x=(p-w^2/p)/2$. Both logarithmic maps evaluate $p=p_{\rm far}\exp(-y)$ from the far endpoint. This keeps small offsets out of large hyperbolic arguments. For $U(b)\ge0.1$ the solver integrates in $u$ directly. When $U=1$ it uses the elementary formulas without any quadrature.

Each map integrates the constant part of the Mino rate analytically. For the remainder, start with $r=1/\sqrt{1+\rho}$ and compute

$$
(r-1)-\tfrac12 r[(r^2-1)+\rho r^2].
$$

The fused multiply and add for $r^2-1$ retains the rounding error. Keeping $\rho$ separately resolves the correction even when $1+\rho$ rounds to one.

### Shared radial integrals

On a return, integrate the common interval from the turn to the nearer endpoint once and double it. Add the interval between the endpoints once. A direct ray only needs the latter. The solver uses the same nodes for Mino time, frame dragging, coordinate time and affine distance.

Logarithmic panels start at the far endpoint with width at most 1.5 and double toward the minimum, where the rates change more slowly. A 29 point Gauss–Kronrod rule includes the 14 Gauss nodes. Both rules integrate the midpoint value as a constant and sum the deviations from it. The solver bisects a panel when any coordinate fails the embedded error test. The tolerance on the two weighted sums is $5\times10^{-14}\max(1,|I_{29}|)$.

For the horizon terms, write $D=(1-u)^2-(1-a^2)u^2$, $H=1+a(a-L)u^2$, $W=\sqrt{U}$ and $K=d/2$. From $H^2-W^2=Ku^2D$,

$$
\frac{H}{D}=\frac{\sigma W}{D}+\frac{K u^2}{H+\sigma W},
\qquad \sigma=\operatorname{sign}(H).
$$

The first term gives elementary logarithms. The second supplies both the time delay and the azimuth. With $r_\pm=1\pm\sqrt{1-a^2}$, the solver forms $1-r_-u$ as $(1-u)+u\sqrt{1-a^2}$ and $1-r_+u$ as $D/(1-r_-u)$. It also carries $1-u$ from the local radial coordinate when evaluating $H$. These choices preserve the distance to the horizon near maximal spin.

## Polar phase and prescribed latitude

Let $b_\mu$ and $b_\mu+h$ denote the minimum and maximum of $\mu^2$. A ray crossing the equator has $b_\mu=0$. For a vortical ray, which stays in one hemisphere, the solver obtains the extrema from the roots in $1-\mu^2$ to resolve narrow cones around the axis.

Introduce an increasing phase $\chi$ with $\mu^2=b_\mu+h\cos^2\chi$. Set $G=1-b_\mu$. For $Q\ge0$ use $S^2=a^2+(\sqrt{c^2+4a^2Q}-c)/2$, and for $Q<0$ use $S=|a|$. Then, for nonconstant latitude,

$$
\beta=\frac{L}{SG},\quad k=\frac{a^2G}{S^2},\quad
g=\frac{1-\mu^2}{G}=\sin^2\chi+\beta^2\cos^2\chi,\quad
\chi'=Sv,\qquad v=\sqrt{1-kg}.
$$

The polar part of the azimuth separates into an angle and a smooth remainder,

$$
\frac{d\phi_\mu}{d\chi}=\frac{\beta}{g}+\frac{\beta k}{v(1+v)}.
$$

The first term is the derivative of the angle of $(\beta\cos\chi,\sin\chi)$. The solver evaluates the change with the cross product, dot product and a count of half periods. For $L=0$ each pole passage changes the meridian by $\pi$. A vortical ray also turns at the opposite latitude extremum, where the meridian stays continuous.

For $k\le3/8$ one binomial expansion of $1/v$ supplies all three integrals. With $I_j=\int g^j\,d\chi$, integration by parts gives

$$
2j I_j=(2j-1)(1+\beta^2) I_{j-1}
       -(2j-2)\beta^2 I_{j-2}
       -(1-\beta^2)[\sin\chi\cos\chi\,g^{j-1}]_{\rm start}^{\rm end}.
$$

The recurrence starts with $I_0=\Delta\chi$. The weight of $I_j$ in the time integral is $\binom{2j}{j}(k/4)^j$. The recurrence stops when this weight falls below $2\times10^{-18}$ or after 48 terms. For larger $k$ the solver integrates the same smooth rates by quadrature. Given Mino time, Halley steps solve for the phase advance, retaining the low part of the angle.

For a prescribed latitude the phase comes first. The solver orders both possible encounters, excludes the launch event and counts a tangency once. On a short monotone arc it uses $\tan(\Delta\chi/2)=(\cos\chi_0-\cos\chi_1)/(\sin\chi_0+\sin\chi_1)$, forming the numerator from the supplied latitudes. This distinguishes a tiny positive advance from a full period.

On a radial orbit with a turn, $X=A/x$ obeys $X'^2=X^3+BX^2+ACX+A^2e$. The solver starts with the even series for $1/X$ near the turn and repeatedly doubles the elapsed time with the tangent formula for the cubic. This replaces a sequence of radial quadratures inside a root search. On monotone orbits the solver still uses bracketed Newton steps. The radial integrals independently measure the time of the predicted event. The solver uses the difference to refine the radius and the other coordinates.

## Prescribed affine time

The [affine sampler](../geokerr_port/cuda/geokerr_affine.cuh) advances both signed velocities through turns. It applies the [Biermann–Weierstrass formula, equation 28 of Cieślik, Hackmann and Mach (2023)](https://arxiv.org/pdf/2305.07771#page=6) locally. For either quartic $x'^2=f(x)$, let $s$ be the Mino step and define

$$
W=s^2\wp(s),\quad P=-s^3\wp'(s)/2,\quad
R=W-s^2f''/24,\quad B=R^2-s^4ff^{(4)}/96.
$$

Evaluate $f$ and its derivatives at the initial $x$. The secant and the new position are

$$
V=\frac{x'P+s(f'R/4+s^2ff'''/48)}{B},\qquad x_{\rm next}=x+sV.
$$

Both scaled elliptic functions approach one at $s=0$. The solver evaluates their series through $s^{20}$ using $\wp''=6\wp^2-g_2/2$. For $f(x)=q+cx^2+dx^3+ex^4$ the invariants are $g_2=qe+c^2/12$ and $g_3=cqe/6-c^3/216-qd^2/16$. Differentiating the secant formula gives the signed final velocity. Near a spherical orbit, the solver corrects the incoming speed from the compensated radial potential before small velocity errors can grow.

Four neighboring CUDA threads work on one sample. Each evaluates three nodes of a 12 point Gauss–Legendre rule for $\lambda$, $t-\lambda$ and $\phi$. They sum in the same order and take the same next step. Newton's correction to Mino time is the remaining affine interval divided by $u^{-2}+a^2\mu^2$. The solver limits each step by the phase speed and the distances to infinity, the horizon and the axis. For rays confined near the axis, $\sqrt{Q+L^2+a^2}$ bounds the polar speed $|d\theta/d\tau|$. It can be very small even when the spin is large. It allows a signed final correction. Near the axis it recovers the small denominator in the azimuth from

$$
1-\mu^2=\frac{\mu'^2+L^2}{Q+L^2+a^2\mu^2}.
$$

The solver carries rounding residuals in a second double for the state, the leading series terms, the quadrature nodes and weights, and the sums. The build disables implicit multiply and add contraction. Explicit fused operations recover product residuals where needed.

## Measurements

Run the commands from the repository root. The last two require Linux. The independent study uses Python 3.10 or later and mpmath.

```sh
make -C geokerr_port SM=80 test
make -C geokerr_port SM=80 benchmark
make -C geokerr_port/validation SM=80 test native
make -C geokerr_port SM=80 accuracy
```

The [benchmark](../geokerr_port/tests/benchmark.cu) uses CUDA events for the kernel with arrays already on the GPU. A host clock measures the public API including allocation, transfers, synchronization and cleanup. Each invocation warms up three times and prints the median of eleven measurements.

The comparison used the previous NullPath solver and the current solver on one Colab NVIDIA A100 SXM4 40 GB with CUDA 13.0.88, `-O3 -arch=sm_80 -std=c++17` and `--fmad=false` for the trajectory code. Both used 128 threads per block for radius and latitude. The previous affine sampler used one thread per sample and 256 threads per block. The current sampler uses four threads per sample and 128 threads per block. Each entry below is the median of five invocations with alternating order. All timed requests completed.

| Query | Count | Previous kernel (ms) | Current kernel (ms) | Kernel speedup | Previous API (ms) | Current API (ms) | API speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Return | 32,768 | 0.160992 | 0.115616 | 1.39× | 1.408487 | 1.385539 | 1.02× |
| Plunge | 32,768 | 0.132384 | 0.098528 | 1.34× | 1.390205 | 1.344697 | 1.03× |
| Near capture | 32,768 | 0.939872 | 0.545952 | 1.72× | 2.162991 | 1.792693 | 1.21× |
| Infinity to infinity | 32,768 | 0.173824 | 0.074016 | 2.35× | 1.392033 | 1.319200 | 1.06× |
| Latitude | 32,768 | 0.451712 | 0.152768 | 2.96× | 1.792570 | 1.454837 | 1.23× |
| Mixed | 32,768 | 0.289728 | 0.233408 | 1.24× | 1.537868 | 1.481767 | 1.04× |
| Affine grid | 4,096 | 112.841057 | 2.037344 | 55.39× | 113.046692 | 2.158790 | 52.37× |

The return and plunge batches sweep spin from $-0.98$ to $0.98$ using the [accuracy study](../geokerr_port/validation/accuracy.py) parameters. The infinity batch uses the return constants. Near capture, $a=0.9$, $L=-1.8$ and $Q=27\pm 10^{-3-9x}$ for $x=(i+0.5)/32768$, alternating plunges and returns. The latitude batch alternates the first and second equatorial encounters of the [example photon](../geokerr_port/README.md#prescribe-a-latitude) with spin from 0.45 to 0.55. The mixed batch interleaves all eight radial classes in every warp. The affine grid samples the example photon from $\lambda=0$ through $110$.

### Accuracy

The [independent Hamiltonian study](../geokerr_port/validation/README.md#independent-accuracy-study) uses the same binary64 inputs for each calculation. At a fixed radius it divides each absolute error by the larger of one and the absolute reference value. At a fixed affine time it counts units in the last place (ULPs). Rounding the time of a radius crossing changes the event, so the study uses a separate reference for each comparison.

| Hamiltonian comparison | Previous | Current |
| --- | ---: | ---: |
| Mean scaled error, 224 coordinates at prescribed radii | 1.21 × 10⁻¹⁶ | 5.60 × 10⁻¹⁷ |
| Largest scaled error, same 224 coordinates | 8.88 × 10⁻¹⁶ | 3.04 × 10⁻¹⁶ |
| Exact matches at 893 prescribed affine times | 3,572 of 3,572 | 3,572 of 3,572 |

For an additional check, [291 rays with independent answers](../geokerr_port/validation/test_data/endpoint_quadrature.csv) cover the axis and the capture boundary. Gaussian quadrature in $u$ or $\sqrt{|u-v|}$ supplied the radial integrals. Jacobi functions and elliptic integrals supplied the polar coordinates. The two builds received identical binary64 rays. Every endpoint was reachable. The counts include only solutions on the requested branch with all coordinates.

| Additional rays at fixed radii | Previous complete | Current complete |
| --- | ---: | ---: |
| 64 spins, $L=-2a$ and $Q$ on both sides of 27 | 128/128 | 128/128 |
| Small $L$ or $Q$ near zero | 7/28 | 28/28 |
| Rays near other spherical orbits, including rapid spin | 81/96 | 96/96 |
| Adjacent $Q$ at $\lvert a\rvert=1-2^{-52}$ or $1-2^{-53}$ | 0/32 | 32/32 |
| Narrow cones around the polar axis | 7/7 | 7/7 |

The first batch used $x=(i+0.5)/64$, $a=-0.997+1.994x$, $Q=27\pm10^{-3-12x}$, with the next representable value on the requested side if rounding gave 27. It used the same endpoints as the timed batch near capture. Increasing quadrature order confirmed the rounded reference coordinates.

Across the 128 rays near $r=3$, the largest absolute error in $\mu$ fell from $4.44\times10^{-15}$ to $3.33\times10^{-16}$. The largest scaled error across all 291 current endpoints was $7.33\times10^{-15}$. These rays are separate from the 56 in the Hamiltonian study.

The [CUDA tests](../geokerr_port/cuda/geokerr_compare.cu) also include a ray with $L=10^{-14}$ that passes close to the axis, a polar turn at the target, a latitude just north of launch, and adjacent values of $Q$ at the largest binary64 spin below one. The orbits with adjacent $Q$ make 87 and 68 polar turns. The [uniform affine grid](../geokerr_port/validation/README.md#uniform-affine-grids) matched the CPU solver bit for bit at all 4,096 times.

These measurements apply to the stated inputs. The [renderer](../render.cu) uses a separate solver.

## Related work

- [Dexter and Agol (2009)](https://arxiv.org/abs/0903.0620) separate the equations in Mino time and reduce the integrals to Carlson form.
- [Gralla and Lupsasca (2020)](https://arxiv.org/abs/1910.12881) classify the radial roots and give solutions in terms of elliptic functions.
- [Bozza (2002), equation 15](https://arxiv.org/pdf/gr-qc/0208075#page=3) uses a local quadratic to isolate the divergence in strong gravitational lensing.
- [Cieślik, Hackmann and Mach (2023)](https://doi.org/10.1103/PhysRevD.108.024056) apply the Biermann–Weierstrass formula to Kerr geodesics.
