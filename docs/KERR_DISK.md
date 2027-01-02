# Direct equatorial crossings in Kerr

The [renderer](../src/render.cu) sums light from a thin, axisymmetric disk. It needs the radius at a sequence of events. The [disk solver](../include/nullpath/kerr_disk.h) first finds the Mino times of the equatorial crossings. It evaluates a single elliptic function at each requested time, then converts that value to a radius and a signed radial velocity. Captured and escaping photons use the same evaluator.

The previous renderer advanced captured rays with RK4 and interpolated the crossing between steps. It already evaluated escaping rays at crossings, but first integrated all the way to infinity. The direct solver needs the integral to infinity only when the sky is visible.

## The polar motion gives the times

Use $M=1$ and backward Mino time $\tau$. The stored photon momentum points toward the camera. At launch $u_0=1/r_0$, $u'_0=\Delta u_0^2 p_r>0$, $z_0=\cos\theta_0$ and $z'_0=\sin\theta_0\,p_\theta$. With $E=-p_t$, $L=p_\phi$, $A=aE$ and $B=a(A-L)$, define

$$
K=p_\theta^2+(A\sin\theta_0-L/\sin\theta_0)^2,\qquad
Q=p_\theta^2+z_0^2\left[(L/\sin\theta_0)^2-A^2\right].
$$

At a pole the camera chooses the meridian and the axial term vanishes. This expression for $Q$ retains small inclinations that can be lost in $K-(L-A)^2$. Keeping $E$ explicit allows zero and negative energies inside the ergosphere.

The separated equations share the coefficient $c=2BE-K=A^2-L^2-Q$. Set $d=2K$, $e=-a^2Q$.

$$
(z')^2=Q+c z^2-A^2 z^4,\qquad
(u')^2=R(u)=E^2+c u^2+d u^3+e u^4.
$$

Only $Q>0$ gives isolated crossings. Let $k$ be the positive root of $k^2+c k-A^2Q=0$. Substituting $z=\sqrt{Q/k}\sin\chi$ cancels the polar turning factor and gives $\chi'=\sqrt{k+A^2 z^2}$. Define

$$
w=k+A^2 z_0^2,\quad W=k+A^2 Q/k,\quad
T=R_F(0,k,W).
$$

Here $T$ is the quarter period. Normalize $(z_0,z'_0/\sqrt{w})$ to unit length and take the absolute values $(s,h)=(|\sin\chi_0|,|\cos\chi_0|)$. Integrating from the equator for an approaching photon, or from the polar turn for a receding photon, gives

$$
\tau_0 =
\begin{cases}
2T & z_0=0,\\
s\,R_F(k h^2,w,k) & z_0 z'_0<0,\\
T+h\,R_F(W s^2,w,W) & \text{otherwise}.
\end{cases}
\qquad \tau_i=\tau_0+2iT,\quad i=0,1,\ldots
$$

The first case excludes the camera itself. The two partial integrals avoid subtracting nearly equal periods. For a single crossing toward the equator the solver skips $T$ entirely.

## One cubic for both radial branches

Use an auxiliary solution with a pole at $t=0$,

$$
Y'^2=F(Y)=Y^3+\kappa Y^2+\beta Y+\gamma,\qquad
Y(t)\sim 4/t^2,\qquad V=-Y'.
$$

The time origin and the three coefficients determine how to recover $u$. This is the shifted Weierstrass function $Y=4\wp(t)-\kappa/3$. The [trajectory solver](KERR_ENDPOINTS.md) also uses elliptic inversion. Here the origin and shift are chosen to simplify the disk calculation near the shadow.

### Captured rays

Measure $t$ from the camera. Write the radial quartic about the camera as

$$
R(u_0+x)=v^2+s_0x+k_0x^2+j_0x^3+e x^4,\qquad v=u'_0.
$$

On the inward branch define $G$ by $Gx^2=2v(v+u')+s_0x$. Squaring to eliminate $u'$ and cancelling $x^2$ gives a quadratic,

$$
(G^2-4ev^2)x^2-2(s_0G+2v^2j_0)x+s_0^2-4v^2(G+k_0)=0.
$$

Differentiate the defining relation and use $u''=R'(u)/2$. Eliminating $u'$ gives $(G^2-4ev^2)x-(s_0G+2v^2j_0)=-2vG'$. Squaring this identity and using the quadratic to cancel $x$ gives

$$
G'^2=G^3+k_0G^2+(s_0j_0-4ev^2)G+e s_0^2+v^2(j_0^2-4k_0e).
$$

The last two coefficients can lose precision near a spherical orbit. Instead expand at the first radial minimum $m$ when it exists, otherwise at the stationary point $m=0$. Write $R(m+y)=H+\kappa y^2+j y^3+e y^4$. Collecting powers of $Y$ after the shift $G=Y+(\kappa-k_0)/3$ gives

$$
\beta=-4eH,\qquad \gamma=H(j^2-4\kappa e).
$$

Both coefficients now contain the small potential $H$ as a factor. The [radial calculation](../include/nullpath/kerr.h) retains rounding errors in $K$ and $B$ and uses fused multiply and add operations to evaluate the residual in $R=(E+Bu^2)^2-Ku^2[(1-u)^2-(1-a^2)u^2]$.

Before reconstructing the position, compare $G$ with its value at the inner edge. With $\ell=1/r_{\rm ISCO}-u_0$, the crossing is already past the disk if

$$
G\ell^2 < 2v\left(v+\sqrt{R(u_0+\ell)}\right)+s_0\ell .
$$

This follows from the defining relation and the decrease of $G$ on this branch. Otherwise the inward solution and its derivative are

$$
x=\frac{2vV+s_0G+2v^2j_0}{G^2-4ev^2},\qquad
u=u_0+x,\qquad
u'=\frac{V(2Gx-s_0)-vF'(Y)}{G^2-4ev^2}.
$$

For the Hamiltonian check, the ingoing radial momentum is $Ku^2/(E+Bu^2+u')$. This form remains finite at the horizon.

### Escaping rays

Bracket the first root $b$ between the camera and the first minimum of $R$. Halley's method uses $\delta=RR'/(R'^2-RR''/2)$ and falls back to the bracket midpoint when $b-\delta$ leaves the bracket. A final correction with the compensated residual refines both $b$ and its slope. Disk and sky share that root.

Factor $R(b-y)=y(f_0+f_1y+f_2y^2+e y^3)$. Substituting $Y=f_0/(b-u)$ gives the same cubic with

$$
\kappa=f_1,\qquad\beta=f_0f_2,\qquad\gamma=f_0^2e .
$$

With $F(Y)=\prod_{j=1}^3(Y+\lambda_j)$ and $D=b-u_0$, the definition of Carlson's $R_F$ gives the time from the camera to the radial turn,

$$
\tau_b=\int_{f_0/D}^\infty\frac{dY}{\sqrt{F(Y)}}
=2\sqrt D\,R_F(f_0+D\lambda_1,f_0+D\lambda_2,f_0+D\lambda_3).
$$

The solver computes the largest $\lambda_j$ by the trigonometric formula and recovers the other two integral arguments from their sum and product. This avoids subtracting nearby roots at the shadow. Near a tangential launch it recovers $\sqrt D$ from the camera momentum.

For $t=|\tau_i-\tau_b|$ the radius follows from $u=b-f_0/Y(t)$. Its derivative is $-\operatorname{sgn}(\tau_i-\tau_b) f_0 V/Y^2$. At the turn the velocity is zero. On the return leg the search stops at infinity or once the photon passes 40 M.

## Evaluating the cubic without radial steps

Set $q=t^2/4$, $X=qY$, $P=q^{3/2}V$ and $(a_2,a_4,a_6)=(\kappa q,\beta q^2,\gamma q^3)$. Both $X$ and $P$ approach one at the pole. Halve $t$ until the magnitudes of the three coefficients are at most $2^{-6},2^{-12},2^{-18}$ respectively.

In the series $X=1+\sum X_n$ with $X_n$ of degree $n$ in $t$, substituting into the cubic gives

$$
X_2=-a_2/3,\quad X_4=(a_2^2-3a_4)/15,\quad
X_6=\big[a_2(a_4/3-2a_2^2/27)-a_6\big]/7 .
$$

For even $n=8$ through $14$, differentiating the cubic gives $Y''=F'(Y)/2$ and hence
$X_n=6\sum_{i+j=n,\ i,j\ge4} X_i X_j/[(n+1)(n-6)]$.
The corresponding term in $P$ is $(1-n/2)X_n$.

The tangent to the cubic at $Y$ gives $Y(2t)=F'(Y)^2/(4F(Y))-\kappa-2Y$. Expand the numerator and differentiate once. With $f=X^3+a_2 X^2+a_4 X+a_6$ and $f_X=3X^2+2a_2X+a_4$ the scaled formulas are

$$
X(2t)=\frac{(X^2-a_4)^2-4a_6(2X+a_2)}{f},\qquad
P(2t)=\frac{4[X(X^2-a_4)-2a_6]-X(2t) f_X}{\sqrt f}.
$$

Each doubling multiplies the coefficients by $4,16,64$. The numerator of $P(2t)$ detects the first doubling that reaches or passes the half period. This prevents a later period of the elliptic function from generating a false crossing. Only the last doubling needs the square root. The calculation forms no intermediate radii and each requested order starts from its own crossing time.

## Checks and measurements

Run `make SM=80 run-picture` on an A100. The [test](../tests/renderer/test_picture.cu) checks 50 crossing times, radii and velocity signs across 25 rays and requests the next order to test termination. The cases cover both sides of the shadow and the inner edge, polar and equatorial cameras, negative spin, zero and negative photon energy, and several turns of the polar motion. The [reference generator](../tools/make_kerr_crossings.py) uses FLINT at 220 bits. It computes the polar times with Legendre integrals and inverts the radial time integral by bisection and interval Newton iteration. It never uses the duplication formula. The test reads the supplied values.

### Radius error

A separate A100 comparison supplied the same binary64 camera constants to both solvers and recorded each radius before shading. The reference used the same independent inversion as the test. Each of four views used a 320 × 180 grid, the first jitter sample, a camera at 50 Schwarzschild radii and a 14° field of view. The views used spins 0.9 and 0.998 in balanced mode at 80°, 0.9 in accurate mode at 80°, and 0.99999994 in accurate mode at 90°. For each view the study selected both horizontal neighbors of every change in capture and 140 uniformly sampled pixels without replacement, removing duplicates. NumPy's default generator used seed 2408 across the four views in the order 0.9 balanced, 0.9 accurate, 0.998 balanced and 0.99999994 accurate.

Both solvers matched the fates and crossing counts of all 1,833 rays, with up to ten orders requested. The table gives relative error in the radius, $|r-r_{\rm ref}|/r_{\rm ref}$.

| Crossings | Count | Previous RMS | Direct RMS | Previous maximum | Direct maximum |
| --- | ---: | ---: | ---: | ---: | ---: |
| All | 3,146 | 2.61e−9 | 2.61e−15 | 1.42e−7 | 8.64e−14 |
| Captured | 1,114 | 4.39e−9 | 1.14e−15 | 1.42e−7 | 3.02e−14 |
| Escaping | 2,032 | 4.60e−14 | 3.13e−15 | 1.37e−12 | 8.64e−14 |
| Captured with positive $L$ | 328 | 3.62e−11 | 4.74e−16 | 2.37e−10 | 4.39e−15 |

Among captured rays, the maximum error for the previous adaptive solver was 1.14e−10. For the same rays the direct solver reached 3.02e−14. The maximum for the previous fixed step solver was 1.42e−7 and fell to 1.26e−14. These are measurements on the selected rays.

### Frame time

The comparison used the same Colab NVIDIA A100 SXM4 40 GB, CUDA 13.0.88, `nvcc -O3 -std=c++17 -arch=sm_80`, standard math and FP64 for both renderers. The command below gives the view for the first row.

```sh
./bin/render --w 1280 --h 720 --rcam 50 --theta 80 --fov 16 --spin 0.9 --mode balanced --samples 4 --tile 128 --disk-max-orders 3 --disk-gain 800 --tonemap reinhard --turns 0
```

Each entry is the median in milliseconds of 40 repeated frames with the same azimuth and jitter, after 40 warmup frames in balanced mode or 12 in accurate mode. Nsight Systems measured time during which at least one of the six tile kernels ran. Overlapping intervals count once. A host timer around each render included transfers, accumulation, tone mapping and writing a PPM to `/dev/shm`. It excluded process and CUDA startup. No frame reported an unfinished ray.

| Mode | Spin | Orders | Previous GPU | Direct GPU | Previous frame | Direct frame | Frame time saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced | 0.9 | 3 | 23.27 | 6.21 | 73.97 | 56.61 | 23.5% |
| Balanced | 0.998 | 3 | 26.52 | 6.13 | 77.32 | 55.95 | 27.6% |
| Balanced | 0.9 | 1 | 11.81 | 5.39 | 62.79 | 54.93 | 12.5% |
| Accurate | 0.9 | 3 | 227.51 | 7.36 | 280.91 | 59.40 | 78.9% |

Accurate mode uses a ZAMO and checks invariants. The previous renderer reported up to 1,159 disk steps per ray. The direct solver evaluated at most three crossings. The final renderer also combines the diagnostics for a pixel before reporting the maxima to the GPU buffer. With the direct math alone the accurate kernel took 20.48 ms. Combining diagnostics reduced it to 7.36 ms. The Hamiltonian check samples different points in the two methods, so the radius study above measures accuracy independently.
