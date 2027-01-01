# Computing Kerr photon trajectories

[NullPath](../trajectories/README.md) solves three problems. A radius may have two visits, a latitude can have many encounters, and an affine grid can cross both radial and polar turns. All three use $M=E=1$, inverse radius $u=1/r$ and $\mu=\cos\theta$. Define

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

The [endpoint solver](../trajectories/cuda/endpoints.cu) finds the exterior minimum $b$ of $U$ from the quadratic factor of $U'$. A negative minimum separates the two allowed radial regions. The solver brackets the simple zero $v$ on the launch side of $b$ and refines it with Halley and Newton steps. A double zero has its own orbit code.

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

A final quadratic change of variable redistributes the nodes on each leg $[t_0,t_1]$ without moving its endpoints,

$$
y=t+\eta(t-t_0)(t_1-t),\qquad \frac{dy}{dt}=1+\eta(t_1+t_0-2t).
$$

For an outer turn with $x=y^2$, set $\eta=1/(3\sqrt v)$. This places more nodes at the far end, where the remaining radical varies fastest. The Jacobian stays between $2/3$ and $4/3$. On a regular direct leg in $u$, set $\eta=-(t_1-t_0)/2$ to put more nodes near the smaller $u$. Inner turns and logarithmic intervals use $\eta=0$. In all cases the constant part of the Mino rate integrates to the same value as before the change of variable. The same reciprocal root $r$ gives the radial speed $W=\sqrt{U_{\rm model}}\,(r+\rho r)$.

Logarithmic panels start at the far endpoint with width at most 1.25 and grow by a factor of 2.5 toward the minimum. A 21 point Kronrod rule includes the 10 Gauss nodes. Both rules integrate the midpoint value as a constant and sum the deviations from it. With $I_n$ the weighted sum on $[-1,1]$, the solver bisects the panel if any coordinate has

$$
|I_{21}-I_{10}|>4\times10^{-12}\max(1,|I_{21}|).
$$

The difference estimates the error of the coarser rule. The solver keeps the 21 point result. [Independent tests](#accuracy) measure the error of the final coordinates.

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

The recurrence starts with $I_0=\Delta\chi$. The weight of $I_j$ in the time integral is $\binom{2j}{j}(k/4)^j$. The recurrence stops when this weight falls below $2\times10^{-18}$ or after 48 terms. For larger $k$ the solver integrates the same smooth rates by quadrature.

### Recover the phase from elapsed time

Write $s=S\tau$, $A=1-k(1+\beta^2)/2$ and $D=k(1-\beta^2)$. Then $v=d\chi/ds$ satisfies $v^2=A+(D/2)\cos(2\chi)$. For $k\le3/8$ the first estimate advances by $s\sqrt A$. For $k<0.1$, integrating the first oscillating term in $1/v$ gives an additional phase advance

$$
\delta=\frac{D}{8A}\big[\sin(2\chi_1)-\sin(2\chi_0)\big],
\qquad \chi_1=\chi_0+s\sqrt A.
$$

The solver evaluates the sine difference as $2\cos(\chi_1+\chi_0)\sin(\chi_1-\chi_0)$ and applies this correction when $|\delta|\le0.01$. For $k>3/8$ it estimates the first step from the phase speed at launch.

The integral over the proposed arc gives the remaining scaled time $\epsilon$. If $|\epsilon|>0.0006\min(1,s)$, the solver refines the phase with Halley’s method. Otherwise it completes the short arc using $d^2v/ds^2=2v(A-v^2)$. Let $z$ denote scaled time measured from the proposed endpoint, with $\chi,v$ evaluated there. Then

$$
v(z)=v+D\,b(z)+O(z^4),\quad
b(z)=a_1z-\tfrac12 v\cos(2\chi)z^2+
      \tfrac13(A-3v^2)a_1z^3,\quad a_1=-\sin\chi\cos\chi.
$$

Integrating the cubic terms of $v(z)$, $\mu^2(z)$ and $k/(1+v(z))$ together corrects the phase, latitude integral and smooth azimuth term through order $\epsilon^4$. This avoids evaluating the entire arc again. Keeping the factor $D$ separate avoids division by a vanishing modulation at zero spin.

### Locate the requested encounter

For a prescribed latitude the phase comes first. The solver orders both possible encounters, excludes the launch event and counts a tangency once. On a short monotone arc it uses $\tan(\Delta\chi/2)=(\cos\chi_0-\cos\chi_1)/(\sin\chi_0+\sin\chi_1)$, forming the numerator from the supplied latitudes. This distinguishes a tiny positive advance from a full period.

On a radial orbit with a turn, $X=A/x$ obeys $X'^2=X^3+BX^2+ACX+A^2e$. The solver starts with the even series for $1/X$ near the turn and repeatedly doubles the elapsed time with the tangent formula for the cubic. This replaces a sequence of radial quadratures inside a root search. On monotone orbits the solver still uses bracketed Newton steps. The radial integrals independently measure the time of the predicted event. The solver uses the difference to refine the radius and the other coordinates.

## Prescribed affine time

The [affine sampler](../trajectories/cuda/affine.cuh) advances both signed velocities through turns. It applies the [Biermann–Weierstrass formula, equation 28 of Cieślik, Hackmann and Mach (2023)](https://arxiv.org/pdf/2305.07771#page=6) locally. For either quartic $x'^2=f(x)$, let $s$ be the Mino step and define

$$
W=s^2\wp(s),\quad P=-s^3\wp'(s)/2,\quad
R=W-s^2f''/24,\quad B=R^2-s^4ff^{(4)}/96.
$$

Evaluate $f$ and its derivatives at the initial $x$. The secant and the new position are

$$
V=\frac{x'P+s(f'R/4+s^2ff'''/48)}{B},\qquad x_{\rm next}=x+sV.
$$

Both scaled elliptic functions approach one at $s=0$. The solver evaluates their series through $s^{20}$ using $\wp''=6\wp^2-g_2/2$. For $f(x)=q+cx^2+dx^3+ex^4$ the invariants are $g_2=qe+c^2/12$ and $g_3=cqe/6-c^3/216-qd^2/16$. Differentiating the secant formula gives the signed final velocity. Near a spherical orbit, the solver corrects the incoming speed from the compensated radial potential before small velocity errors can grow.

### Choose the step and the quadrature nodes together

During an inward step the photon recedes from infinity while it approaches the horizon. A symmetric limit on the step treats both distances as if they were shrinking. Instead, the sampler estimates the two rates separately. Write $v=u'$, $g=u_+-u$ for the gap to the outer horizon in inverse radius, and

$$
\alpha_\infty=\frac{|v|}{u},\qquad
\alpha_H=\frac{\sqrt{v^2+|U'(u)|g/2}}{g},\qquad
\Omega=\max\left(\sqrt{1+|c|+2a^2},\sqrt{\frac{Q+L^2+a^2}{1-\mu^2}}\right).
$$

The term in $U'$ accounts for radial acceleration near a turn. For $L=0$ the azimuth has no axial pole and the sampler drops the second term in $\Omega$. For $v>0$ take $A=\max(\Omega,\alpha_\infty)$ for the receding pole and $B=\max(\Omega,\alpha_H)$ for the approaching pole. For $v\le0$ exchange $\alpha_\infty$ and $\alpha_H$.

Model the two distances over a Mino step $h$ by the factors $1+As$ and $1-Bs$. Map a quadrature node $t\in[0,1]$ to

$$
s=\frac{ht}{q+(1-q)t},\qquad
\frac{ds}{dt}=\frac{hq}{[q+(1-q)t]^2}.
$$

After clearing the common denominator, the ratios of the larger to smaller endpoint values are $(1+hA)/q$ and $q/(1-hB)$. The sampler chooses a ratio limit of $4/3$ for the 16 point rule. Equating the ratios and solving for the largest step gives

$$
q=\sqrt{(1+hA)(1-hB)},\qquad h_{\max}=\frac{7}{9A+16B}.
$$

This concentrates nodes where the rates change quickly. The limit applies to the two linear models. The solver evaluates the full Kerr rates at every node. When $A=B$ or the correction goes backward, it keeps the step limit and uses the ordinary nodes with $q=1$.

To predict $h$ from the remaining affine distance $\Delta\lambda$, approximate $u(s)$ by $u+vs$ and hold $1+a^2u^2\mu^2$ fixed in $u^2\lambda'$. The integral can then be inverted,

$$
h_0=\frac{\Delta\lambda\,u^2}{1+a^2u^2\mu^2-\Delta\lambda\,uv}.
$$

If the denominator is nonpositive or $|h_0|>h_{\max}$, take $h=\operatorname{sign}(\Delta\lambda)\,h_{\max}$. Eight neighboring CUDA threads share a sample. Each evaluates two nodes of a 16 point Gauss–Legendre rule, including the Jacobian and the full rates for $\lambda$, $t-\lambda$ and $\phi$. All eight sum in the same order. The solver subtracts the integrated affine interval and repeats with the signed remainder until it reaches the requested time.

Near the axis the solver recovers the small denominator in the azimuth from

$$
1-\mu^2=\frac{\mu'^2+L^2}{Q+L^2+a^2\mu^2}.
$$

The solver carries rounding residuals in a second double for the state, the leading series terms, the quadrature nodes and weights, and the sums. The build disables implicit multiply and add contraction. Explicit fused operations recover product residuals where needed.

## Measurements

Run the commands from the repository root. The last two require Linux. The independent study uses Python 3.10 or later and mpmath.

```sh
make -C trajectories SM=80 test
make -C trajectories SM=80 benchmark
make -C trajectories/validation SM=80 test native
make -C trajectories SM=80 accuracy
```

The [benchmark](../trajectories/tests/benchmark.cu) uses CUDA events for the kernel with arrays already on the GPU. A host clock measures the public API including allocation, transfers, synchronization and cleanup. Each invocation warms up three times and prints the median of eleven measurements.

We compared the previous NullPath solver with the method above on the same Colab NVIDIA A100 SXM4 80 GB with CUDA 13.0.88. Both used `-O3 -arch=sm_80 -std=c++17 --fmad=false` and 128 threads per block. The previous sampler used a symmetric step limit, a linear prediction and 12 Gauss nodes across four threads per sample. The new sampler uses 16 nodes across eight threads. For radius and latitude, the previous solver used 14 and 29 nodes with an embedded tolerance of $5\times10^{-14}$. The new solver uses 10 and 21 nodes with the subdivision test described above. The host functions now allocate one block of memory per call and wait for the result when copying it to the host.

The table gives the median of ten invocations per version. We alternated which version ran first in each pair. Every request completed. Every batch ran faster in all ten pairs, both in the kernel and for the full host call.

| Query | Count | Previous kernel (ms) | Current kernel (ms) | Kernel speedup | Previous call (ms) | Current call (ms) | Call speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Return | 32,768 | 0.11507 | 0.09803 | 1.17× | 1.35763 | 1.24326 | 1.09× |
| Plunge | 32,768 | 0.09850 | 0.08725 | 1.13× | 1.32288 | 1.23963 | 1.07× |
| Near capture | 32,768 | 0.54450 | 0.48810 | 1.12× | 1.77933 | 1.64687 | 1.08× |
| Infinity to infinity | 32,768 | 0.07405 | 0.06355 | 1.17× | 1.31056 | 1.21815 | 1.08× |
| Latitude | 32,768 | 0.15250 | 0.12974 | 1.18× | 1.44292 | 1.35321 | 1.07× |
| Mixed | 32,768 | 0.23184 | 0.21859 | 1.06× | 1.46879 | 1.37474 | 1.07× |
| Affine grid | 4,096 | 2.03754 | 0.69926 | 2.91× | 2.15913 | 0.81014 | 2.67× |

The return and plunge batches sweep spin from $-0.98$ to $0.98$ using the [accuracy study](../trajectories/validation/accuracy.py) parameters. The infinity batch uses the return constants. Near capture, $a=0.9$, $L=-1.8$ and $Q=27\pm 10^{-3-9x}$ for $x=(i+0.5)/32768$, alternating plunges and returns. The latitude batch alternates the first and second equatorial encounters of the [example photon](../trajectories/README.md#prescribe-a-latitude) with spin from 0.45 to 0.55. The mixed batch interleaves all eight radial classes in every warp. The affine grid samples the example photon from $\lambda=0$ through $110$.

### Accuracy

The [independent Hamiltonian study](../trajectories/validation/README.md#independent-accuracy-study) uses the same binary64 inputs for each calculation. At a fixed radius it divides each absolute error by the larger of one and the absolute reference value. At a fixed affine time it counts units in the last place (ULPs). Rounding the time of a radius crossing changes the event, so the study uses a separate reference for each comparison.

| Hamiltonian comparison | Result |
| --- | ---: |
| Mean scaled error, 224 coordinates at prescribed radii | 5.54 × 10⁻¹⁷ |
| Largest scaled error, same 224 coordinates | 3.04 × 10⁻¹⁶ |
| Exact matches at 893 prescribed affine times | 3,572 of 3,572 |

The CUDA tests also check [291 independent endpoints](../trajectories/validation/test_data/endpoint_quadrature.csv) at prescribed radii. Gaussian quadrature in $u$ or $\sqrt{|u-v|}$ supplied the radial integrals. Jacobi functions and elliptic integrals supplied the polar coordinates. The tests require the correct radial branch and check Mino time, $\mu$, unwrapped $\phi$, coordinate time and affine distance. The largest scaled error was $7.33\times10^{-15}$ against a limit of $3\times10^{-14}$.

| Additional rays at fixed radii | Passed |
| --- | ---: |
| 64 spins, $L=-2a$ and $Q$ on both sides of 27 | 128/128 |
| Small $L$ or $Q$ near zero | 28/28 |
| Rays near other spherical orbits, including rapid spin | 96/96 |
| Adjacent $Q$ at $\lvert a\rvert=1-2^{-52}$ or $1-2^{-53}$ | 32/32 |
| Narrow cones around the polar axis | 7/7 |

The first batch used $x=(i+0.5)/64$, $a=-0.997+1.994x$, $Q=27\pm10^{-3-12x}$, with the next representable value on the requested side if rounding gave 27. It used the same endpoints as the timed batch near capture. Increasing quadrature order confirmed the rounded reference coordinates.

The [CUDA tests](../trajectories/tests/endpoints.cu) also include a ray with $L=10^{-14}$ that passes close to the axis, a polar turn at the target, a latitude just north of launch, and adjacent values of $Q$ at the largest binary64 spin below one. The orbits with adjacent $Q$ make 87 and 68 polar turns. The [uniform affine grid](../trajectories/validation/README.md#uniform-affine-grids) matched the CPU solver bit for bit at all 4,096 times.

These measurements apply to the stated inputs. The [renderer](../render.cu) uses a separate solver.

## Related work

- [Dexter and Agol (2009)](https://arxiv.org/abs/0903.0620) separate the equations in Mino time and reduce the integrals to Carlson form.
- [Gralla and Lupsasca (2020)](https://arxiv.org/abs/1910.12881) classify the radial roots and give solutions in terms of elliptic functions.
- [Bozza (2002), equation 15](https://arxiv.org/pdf/gr-qc/0208075#page=3) uses a local quadratic to isolate the divergence in strong gravitational lensing.
- [Cieślik, Hackmann and Mach (2023)](https://doi.org/10.1103/PhysRevD.108.024056) apply the Biermann–Weierstrass formula to Kerr geodesics.
