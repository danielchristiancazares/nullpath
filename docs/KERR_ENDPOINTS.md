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

The [endpoint solver](../trajectories/src/endpoints.cu) finds the exterior minimum $b$ of $U$ from the quadratic factor of $U'$. A negative minimum separates the two allowed radial regions. The solver brackets the simple zero $v$ on the launch side of $b$ and uses Halley steps. To retain the rounding residual, it inverts the Taylor expansion at the last estimate $u$. With $q=U(u)/U'(u)$, the result is $v=u-q-q^2 U''(u)/(2U'(u))+O(q^3)$. A double zero has its own orbit code.

Near a spherical photon orbit, rounding the coefficients first can change the sign of $U(b)$. Here the solver evaluates the polynomial from the original inputs with a leading double and a residual carried in two more doubles. If $b=b_h+b_l$, stationarity gives

$$
U(b)=U(b_h)-\tfrac12 U''(b)b_l^2+O(b_l^3).
$$

For $b_h>0.9$, the minimum can be as small as $10^{-34}$ on the supplied rays. Set $K=d/2$, $\gamma=1-a^2$, $F=1+a(a-L)$ and $x=1-u$. Evaluate the small factors before subtracting,

$$
H=x(1+u)+Fu^2,\quad D=x^2-\gamma u^2,\quad U=H^2-Ku^2D.
$$

To recover $b_l$, subtract the values of $U'(u)/u$ at $1$ and $b$. The second vanishes, so

$$
1-b=\frac{4[(2a-L)(a-L)+\gamma Q]}{3d+4e(1+b)},\qquad b_l=(1-b_h)-(1-b).
$$

The solver includes the cubic term $(d+4eb)b_l^3$ in $U(b)$. For nearby roots it solves for the displacement from $b$ and differentiates the same local polynomial. This preserves the slope even when the root and minimum round to the same radius.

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

### Plunges near capture

For $0<h=U(b)<0.1$, the ray slows near a conjugate pair of roots. Using only the quadratic Taylor expansion in the change of variable leaves a rapidly varying quotient in the integrand. Instead, factor out the entire pair. Write $x=u-b$, $k=U''(b)/2$ and $j=d+4eb$. Then

$$
U=h+kx^2+jx^3+ex^4=(x^2-2s x+p)(A+B x+ex^2).
$$

Matching coefficients gives $p=h/A$, $B=j+2es$ and $2As=Bp$. Set $z=A+ep$. Since $(A-ep)^2=z^2-4eh$ and $z-k=2Bs$, the only root search is

$$
(z-k)(z^2-4eh)=j^2h,\qquad z\ge k.
$$

The left side increases on this branch because $e\le0$ and $k>0$. Newton iteration gives $z$. Recover $A=(z+\sqrt{z^2-4eh})/2$ and $s=jp/(2\sqrt{z^2-4eh})$. In $X=x-s$, let $w^2=p-s^2$ and $C=A+s(j+3es)$. The factorization becomes

$$
U=(X^2+w^2)\,[C+(j+4es)X+eX^2].
$$

Split at $X=0$ if the photon passes it. Use $P=|X|+\sqrt{X^2+w^2}$, $y=\log(P_{\rm far}/P)$ and $|X|=(P-w^2/P)/2$. The Jacobian cancels the first radical exactly. The remaining rate is $C^{-1/2}(1+\rho)^{-1/2}$ with $\rho=X(j+4es+eX)/C$. Each node now needs only a quadratic to compute $\rho$.

On regular paths the solver integrates directly in $u$. Even without an exterior minimum, $U$ can approach zero near the horizon. When the inner endpoint has $u>0.75$ and $U<1/8$, use $y=-\log x$ with $x=1-u$. Expanding $H^2-Ku^2D$ gives

$$
\left(\frac{dy}{d\tau}\right)^2=\frac{U}{x^2}
=x(1+3u)+u^2\left[4-K+\frac{2F(1+u)}{x}+(F^2+K\gamma)\frac{u^2}{x^2}\right].
$$

This retains the cubic zero in the limit $a=1,L=2,Q=3$. When $U=1$ the solver uses elementary formulas.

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

The solver uses the same 15 Gauss–Legendre nodes to integrate and decide where to subdivide. For each mapped rate $f$ on $[-1,1]$, let $d_i=f(t_i)-f(0)$, with nodes $t_i$ and weights $w_i$. Compute

$$
I=2f(0)+\sum_i w_i d_i,\qquad E=\sum_i w_i P_{14}(t_i)d_i.
$$

The rule integrates polynomials through degree 29. By orthogonality, $E$ vanishes through degree 13. It measures the highest even Legendre component available on these nodes. The solver bisects if any $|E|>3\times10^{-9}\max(1,|I|)$. This is an empirical test for smoothness. [Independent tests](#accuracy) measure the final error. Logarithmic panels start with width at most $7/8$ and grow by a factor of $9/4$. Direct integration in $u$ starts with two subdivisions when $|c|(\Delta u)^2>0.65$.

One division now supplies the smooth parts of all three radial coordinates. Set $\sigma=\operatorname{sign}(H)$ and $J=K/(H+\sigma W)$. From $H^2-W^2=Ku^2D$,

$$
\begin{aligned}
\phi'_r/a &= \sigma W/D + u^2J-1,\\
(t-\lambda)' &= 2\sigma W/(uD)+2uJ,\\
\lambda'_r &= \sigma W/u^2+DJ-a(a-L).
\end{aligned}
$$

Since $W\,d\tau=|du|$, the first term in each line integrates to logarithms or a difference of radii. On inner orbits that difference can dwarf the entire affine interval. There the solver instead subtracts a constant $1/u_{\max}^2$ and integrates the remainder. At small $u$ it uses the direct drag rate $au(2-aLu)/D$ to avoid cancellation. The solver keeps the low parts of the affine distance and azimuth through the final sums.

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

### Separate the mean squared speed from the oscillation

An error in the constant part of the phase speed accumulates on every turn. Set $m=k(1+\beta^2)/2$, $A=1-m$, $z=-\cos(2\chi)$, $\delta=k(1-\beta^2)/(2A)$ and $R=m/A$. Then $v^2=A(1-\delta z)$. Averaging $(\chi')^2$ over the phase $\chi$ gives $\omega^2=S^2 A$. Compute it directly from the constants, retaining the rounding residual,

$$
\omega^2=
\begin{cases}
(3\sqrt{c^2+4a^2Q}-c)/4 & Q\ge0,\\
c/2 & Q<0.
\end{cases}
$$

For $m\le3/11$, both $\delta$ and $R$ lie in $[0,3/8]$. Expand $(1-y)^{-1/2}=\sum_j C_j y^j$ at $y=\delta z$, with $C_j=\binom{2j}{j}/4^j$. Let $I_j=\int z^j\,d\chi$. Integration by parts gives

$$
j I_j=(j-1)I_{j-2}-[\sin\chi\cos\chi\,z^{j-1}]_{\rm start}^{\rm end}.
$$

Start with $I_0=\Delta\chi$ and omit the first term for $j=1$. The scaled time is $\omega\tau=I_0+\sum_{j\ge1}C_j\delta^j I_j$. The leading correction vanishes on each complete half period. The integral of $\mu^2$ uses the same weights with $b_\mu I_j+h(I_j-I_{j+1})/2$ in place of $I_j$.

For the smooth azimuth term, use $kg=A(y+R)$ and $(1+R)^{-1/2}=\sqrt A$. This gives the divided difference

$$
\frac{1/v-1}{g}=\frac{k}{A^{3/2}}\,
\frac{(1-y)^{-1/2}-(1+R)^{-1/2}}{y+R}.
$$

Integrate the polynomial quotient for each power of $y$ before evaluating it. Its weighted integral satisfies $J_0=0$ and

$$
J_j=\left(1-\frac{1}{2j}\right)
\left(C_{j-1}\delta^{j-1}I_{j-1}-R J_{j-1}\right).
$$

The smooth azimuth is $\beta k A^{-3/2}\sum J_j$. This recurrence avoids division by $g$ near the axis. Stop when $C_j R^j<2\times10^{-18}$ or after 48 terms. For $m>3/11$ the solver integrates the smooth rates by quadrature.

### Recover the phase from elapsed time

Write $s=S\tau$ and $D=k(1-\beta^2)$. Then $v=d\chi/ds$ satisfies $v^2=A+(D/2)\cos(2\chi)$. For the series, advance first by $\omega\tau$. For $k<0.1$, integrating the first oscillating term in $1/v$ gives an additional phase advance

$$
\Delta=\frac{D}{8A}\big[\sin(2\chi_1)-\sin(2\chi_0)\big],
\qquad \chi_1=\chi_0+s\sqrt A.
$$

The solver evaluates the sine difference as $2\cos(\chi_1+\chi_0)\sin(\chi_1-\chi_0)$ and applies this correction when $|\Delta|\le0.01$. For quadrature it estimates the first step from the phase speed at launch.

The solver converts the remaining time to units of $s$, giving $\epsilon$. If $|\epsilon|>0.0006\min(1,T)$, where $T=\omega\tau$ for the series and $T=S\tau$ for quadrature, it refines the phase with Halley’s method. Otherwise it completes the short arc using $d^2v/ds^2=2v(A-v^2)$. Let $z$ denote scaled time measured from the proposed endpoint, with $\chi,v$ evaluated there. Then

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

The [affine sampler](../trajectories/src/affine.cuh) advances both signed velocities through turns. It applies the [Biermann–Weierstrass formula, equation 28 of Cieślik, Hackmann and Mach (2023)](https://arxiv.org/pdf/2305.07771#page=6) locally. For either quartic $x'^2=f(x)$, let $s$ be the Mino step and define

$$
W=s^2\wp(s),\quad P=-s^3\wp'(s)/2,\quad
R=W-s^2f''/24,\quad B=R^2-s^4ff^{(4)}/96.
$$

Evaluate $f$ and its derivatives at the initial $x$. The secant and the new position are

$$
V=\frac{x'P+s(f'R/4+s^2ff'''/48)}{B},\qquad x_{\rm next}=x+sV.
$$

Both scaled elliptic functions approach one at $s=0$. For $f(x)=q+cx^2+dx^3+ex^4$ the invariants are $g_2=qe+c^2/12$ and $g_3=cqe/6-c^3/216-qd^2/16$. To accommodate longer steps, expand $W=1+\sum T_n$ through $s^{24}$. Matching powers in $(\wp')^2=4\wp^3-g_2\wp-g_3$ gives $T_4=g_2s^4/20$ and $T_6=g_3s^6/28$. For even $n\ge8$, the derivative equation $\wp''=6\wp^2-g_2/2$ gives

$$
T_n=\frac{6\sum_{i=4,6,\dots,n-4}T_iT_{n-i}}{(n-2)(n-3)-12},
\qquad P=1+\sum_n(1-n/2)T_n.
$$

Differentiating the secant gives the signed final velocity. Near a spherical orbit, the solver corrects the incoming speed from the compensated radial potential before small velocity errors can grow.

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

After clearing the common denominator, the ratios of the larger to smaller endpoint values are $(1+hA)/q$ and $q/(1-hB)$. The sampler limits their product to two. Equating them gives a common ratio of at most $\sqrt 2$ and the largest forward step

$$
q=\sqrt{(1+hA)(1-hB)},\qquad h_{\max}=\frac{1}{A+2B}.
$$

This concentrates nodes where the rates change quickly. The limit applies to the two linear models. The solver evaluates the full Kerr rates at every node. When $A=B$ or the correction goes backward, it keeps the step limit and uses the ordinary nodes with $q=1$.

To predict $h$ from the remaining affine distance $\Delta\lambda$, approximate $u(s)$ by $u+vs$ and hold $1+a^2u^2\mu^2$ fixed in $u^2\lambda'$. The integral can then be inverted,

$$
h_0=\frac{\Delta\lambda\,u^2}{1+a^2u^2\mu^2-\Delta\lambda\,uv}.
$$

If the denominator is nonpositive or $|h_0|>h_{\max}$, take $h=\operatorname{sign}(\Delta\lambda)\,h_{\max}$. For $|h|\max(A,B)<1/40$, both linear factors change by less than 2.5%. Use eight ordinary Gauss–Legendre nodes for these short corrections and sixteen nodes otherwise. The eight point rule integrates through degree 15. For a simple linear pole, the first omitted power about the midpoint is at most $(1/79)^{16}$. This estimates the scale for the model alone.

Eight neighboring CUDA threads share a sample. Each evaluates one or two nodes, including the Jacobian and the full rates for $\lambda$, $t-\lambda$ and $\phi$. All eight sum in the same order. The solver subtracts the integrated affine interval and repeats with the signed remainder until it reaches the requested time.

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

The [benchmark](../trajectories/benchmarks/benchmark.cu) uses CUDA events for the kernel with arrays already on the GPU. A host clock measures the public API including allocation, transfers, synchronization and cleanup. Each invocation warms up three times and prints the median of eleven measurements.

We compared both methods on one Colab NVIDIA A100 SXM4 40 GB with CUDA 13.0.88. Both used `-O3 -arch=sm_80 -std=c++17 --fmad=false` and 128 threads per block. The previous solver used 10 and 21 Gauss–Kronrod nodes, approximated a positive minimum by its local quadratic and expanded the polar integrals in powers of $kg$. The previous affine sampler used 16 nodes on every step with $h_{\max}=7/(9A+16B)$. The host code and inputs stayed the same.

The table gives the medians of 20 invocations per version. We alternated which version ran first in each pair. Every request completed. The new kernels ran faster in all 20 pairs for every batch. The differences for full calls were smaller. The new full call ran faster in 16 to 20 pairs depending on the batch.

| Query | Count | Previous kernel (ms) | Current kernel (ms) | Kernel speedup | Previous call (ms) | Current call (ms) | Call speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Return | 32,768 | 0.097968 | 0.081200 | 1.21× | 1.241756 | 1.226832 | 1.01× |
| Plunge | 32,768 | 0.087072 | 0.062112 | 1.40× | 1.231505 | 1.203413 | 1.02× |
| Near capture | 32,768 | 0.487536 | 0.314288 | 1.55× | 1.635949 | 1.463083 | 1.12× |
| Infinity to infinity | 32,768 | 0.063728 | 0.057312 | 1.11× | 1.208140 | 1.196788 | 1.01× |
| Latitude | 32,768 | 0.129632 | 0.109616 | 1.18× | 1.330874 | 1.314231 | 1.01× |
| Mixed | 32,768 | 0.218832 | 0.189040 | 1.16× | 1.364807 | 1.337991 | 1.02× |
| Affine grid | 4,096 | 0.699200 | 0.596976 | 1.17× | 0.809799 | 0.707643 | 1.14× |

The return and plunge batches sweep spin from $-0.98$ to $0.98$ using the [accuracy study](../trajectories/validation/accuracy.py) parameters. The infinity batch uses the return constants. Near capture, $a=0.9$, $L=-1.8$ and $Q=27\pm 10^{-3-9x}$ for $x=(i+0.5)/32768$, alternating plunges and returns. The latitude batch alternates the first and second equatorial encounters of the [example photon](../trajectories/README.md#prescribe-a-latitude) with spin from 0.45 to 0.55. The mixed batch interleaves all eight radial classes in every warp. The affine grid samples the example photon from $\lambda=0$ through $110$.

### Accuracy

The [independent Hamiltonian study](../trajectories/validation/README.md#independent-accuracy-study) uses the same binary64 inputs for each calculation. At a fixed radius it divides each absolute error by the larger of one and the absolute reference value. At a fixed affine time it counts units in the last place (ULPs). Rounding the time of a radius crossing changes the event, so the study uses a separate reference for each comparison.

| Hamiltonian comparison | Previous | Current |
| --- | ---: | ---: |
| Mean scaled error, 224 coordinates at prescribed radii | 5.54 × 10⁻¹⁷ | 3.08 × 10⁻¹⁷ |
| Largest scaled error, same 224 coordinates | 3.04 × 10⁻¹⁶ | 2.22 × 10⁻¹⁶ |
| Exact matches at prescribed radii | 135 of 224 | 163 of 224 |
| Exact matches at 893 prescribed affine times | 3,572 of 3,572 | 3,572 of 3,572 |

The CUDA tests also check [291 independent endpoints](../trajectories/validation/test_data/endpoint_quadrature.csv) at prescribed radii. Gaussian quadrature in $u$ or $\sqrt{|u-v|}$ supplied the radial integrals. Jacobi functions and elliptic integrals supplied the polar coordinates. The tests require the correct radial branch and check Mino time, $\mu$, unwrapped $\phi$, coordinate time and affine distance. Across these 1,455 coordinates, the mean scaled error fell from $9.58\times10^{-17}$ to $5.38\times10^{-17}$. The largest fell from $7.33\times10^{-15}$ to $5.10\times10^{-16}$. The test now requires each error to be below $2\times10^{-15}$.

| Additional rays at fixed radii | Passed |
| --- | ---: |
| 64 spins, $L=-2a$ and $Q$ on both sides of 27 | 128/128 |
| Small $L$ or $Q$ near zero | 28/28 |
| Rays near other spherical orbits, including rapid spin | 96/96 |
| Adjacent $Q$ at $\lvert a\rvert=1-2^{-52}$ or $1-2^{-53}$ | 32/32 |
| Narrow cones around the polar axis | 7/7 |

The first batch used $x=(i+0.5)/64$, $a=-0.997+1.994x$, $Q=27\pm10^{-3-12x}$, with the next representable value on the requested side if rounding gave 27. It used the same endpoints as the timed batch near capture. Increasing quadrature order confirmed the rounded reference coordinates.

The [CUDA tests](../trajectories/tests/test_endpoints.cu) also include a ray with $L=10^{-14}$ that passes close to the axis, a polar turn at the target, a latitude just north of launch, and adjacent values of $Q$ at the largest binary64 spin below one. The orbits with adjacent $Q$ make 87 and 68 polar turns. The [uniform affine grid](../trajectories/validation/README.md#uniform-affine-grids) matched the CPU solver bit for bit at all 4,096 times.

These measurements apply to the stated inputs. The [renderer](../src/render.cu) uses a separate solver.

## Related work

- [Dexter and Agol (2009)](https://arxiv.org/abs/0903.0620) separate the equations in Mino time and reduce the integrals to Carlson form.
- [Gralla and Lupsasca (2020)](https://arxiv.org/abs/1910.12881) classify the radial roots and give solutions in terms of elliptic functions.
- [Bozza (2002), equation 15](https://arxiv.org/pdf/gr-qc/0208075#page=3) uses a local quadratic to isolate the divergence in strong gravitational lensing.
- [Cieślik, Hackmann and Mach (2023)](https://doi.org/10.1103/PhysRevD.108.024056) apply the Biermann–Weierstrass formula to Kerr geodesics.
