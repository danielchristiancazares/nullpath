# Computing Kerr photon endpoints

The [CUDA solver](../geokerr_port/cuda/geokerr_complete.cu) follows a photon to a prescribed radius or latitude. The cost of a return grows near capture because the photon spends a long time close to a spherical orbit. NullPath uses the local shape of the radial potential to resolve that part of the path.

## Selecting a radial coordinate

Let $u=1/r$ and $K=Q+(L-a)^2$. In Mino time $\tau$ the radial equation is

$$
\left(\frac{du}{d\tau}\right)^2=U(u)=1+cu^2+du^3+eu^4,\qquad
c=a^2-L^2-Q,\quad d=2K,\quad e=-a^2Q.
$$

When the exterior minimum is negative, the forbidden interval separates the two allowed regions. Bracket the zero $v$ on the same side of the minimum as the initial radius. Use Halley steps within that bracket and retain the rounding residual when refining the root. Both visits to a radius use this same value.

Write $u=v+s x$ with $x\ge 0$. Choose $s=-1$ on the outer branch and $s=1$ on the inner branch. The following factorization is exact for a simple turn.

$$
U(v+sx)=x(A+Bx+Cx^2+ex^3),\quad
A=sU'(v)>0,\quad B=U''(v)/2,\quad C=s(d+4ev).
$$

Set $x=g\sinh^2 y$. The square root at the turn cancels and the time per unit $y$ becomes

$$
R(x)=\left|\frac{d\tau}{dy}\right|
=2\sqrt{\frac{g+x}{A+Bx+Cx^2+ex^3}}.
$$

At the turn the logarithmic derivative of $R^2$ with respect to $x$ is $1/g-B/A$. Choosing $g=A/B$ makes this derivative zero. This is the unique positive scale in this family with that property when $B>0$. NullPath uses $g=A/\max(B,A/v)$ to cap the scale at $v$ when the quadratic term is weak or negative. The full cubic factor stays in the integrand. This choice eliminates a search for the root on the far side of the forbidden interval.

If the minimum at $b$ is small and positive, substitute $u=b+\sqrt{2U(b)/U''(b)}\sinh y$ instead. A double root remains a separate critical case. For a prescribed latitude, the known polar travel time gives a scalar equation for $y$. A bracketed Newton step uses the same rate $R$ as its derivative. Each step integrates the displacement since the preceding estimate.

## Computing all coordinates together

On a return, let $y_n\le y_f$ denote the two endpoint distances in the new coordinate. For each radial contribution $F$, the solver computes

$$
2\int_0^{y_n} F(y)\,dy + \int_{y_n}^{y_f} F(y)\,dy .
$$

The common interval costs one integration even if the two radii coincide. For a direct path the solver uses only the second term. It rationalizes the difference of the two inverse hyperbolic sines for short intervals.

One embedded Gauss–Kronrod rule uses 25 points, including the 12 Gauss points, to estimate all four radial integrals and their errors. The solver subdivides a panel when any coordinate requires it. It integrates the midpoint value of the Mino rate as a constant and sums the deviations around it. Near a critical orbit it retains the rounding residuals of the logarithms, panel sums and half periods when computing the polar angle.

For the horizon terms, write $D=1-2u+a^2u^2$, $H=1+a(a-L)u^2$ and $w=\sqrt{U}$. The identity $H^2-w^2=Ku^2D$ gives

$$
\frac{H}{D}=\frac{\sigma w}{D}+\frac{K u^2}{H+\sigma w},\qquad \sigma=\operatorname{sign}(H).
$$

The solver integrates the pole analytically. The second term supplies both azimuth and time delay. It evaluates $1-r_+u$ as $D/(1-r_-u)$ with extra precision in $D$ so that rounding the horizon radius cannot erase a small distance.

## Measurements

The comparison uses the preceding standalone NullPath solver and the revised solver. Both ran on the same Colab NVIDIA A100 SXM4 40 GB with CUDA 13.0.88, `-O3`, `-arch=sm_80`, `--fmad=false` for the endpoint code and 128 threads per block. CUDA events measured the kernel with arrays on the device. A host clock measured the public API including allocation, transfers and cleanup. Each entry is the median of five runs in alternating order. Each run used three warmups and eleven measurements. All batches finished with zero incomplete rays.

| 32,768 requests | Previous kernel (ms) | Revised kernel (ms) | Kernel speedup | Previous API (ms) | Revised API (ms) | API speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Return | 0.81024 | 0.16061 | 5.04× | 2.05467 | 1.40656 | 1.46× |
| Plunge | 0.24608 | 0.13200 | 1.86× | 1.52318 | 1.40929 | 1.08× |
| Near capture | 17.39238 | 0.93469 | 18.61× | 18.67058 | 2.21285 | 8.44× |
| Infinity to infinity | 0.48880 | 0.17293 | 2.83× | 1.76403 | 1.45066 | 1.22× |
| Latitude | 2.05082 | 0.44944 | 4.56× | 3.39399 | 1.77809 | 1.91× |

The return and plunge batches vary spin from −0.98 to 0.98 using the [accuracy study](../geokerr_port/validation/accuracy.py) parameters. The infinity batch uses the return constants. Near capture, $a=0.9$, $L=-1.8$ and $Q=27\pm 10^{-3-9x}$ for $x=(i+0.5)/32768$, alternating plunges and returns. The latitude batch alternates the first and second equatorial encounters of the [example photon](../geokerr_port/README.md#prescribe-a-latitude) with spin from 0.45 to 0.55.

| Independent check | Previous maximum error | Revised maximum error |
| --- | ---: | ---: |
| 224 coordinates at prescribed radii, scaled | 1.377 × 10⁻¹⁴ | 8.882 × 10⁻¹⁶ |
| 128 additional rays near capture, absolute error in Mino time | 9.770 × 10⁻¹⁵ | 1.776 × 10⁻¹⁵ |
| Same 128 rays, absolute error in $\mu=\cos\theta$ | 4.741 × 10⁻¹⁴ | 3.553 × 10⁻¹⁵ |

The [Hamiltonian study](../geokerr_port/validation/README.md#independent-accuracy-study) divides absolute error by the larger of one and the absolute reference value. Across the 224 values the mean fell from $3.88\times10^{-16}$ to $1.21\times10^{-16}$. The additional rays bracket 64 spherical orbits. An independent calculation used 65 decimal digits, Gaussian quadrature in $u$ or $\sqrt{|u-v|}$, and the Jacobi addition formula for latitude. These are measured errors on the stated samples. The renderer and the sampler at prescribed affine times use separate algorithms.

## Related work

[Dexter and Agol (2009)](https://arxiv.org/abs/0903.0620) reduce the separated equations to Carlson integrals. [Gralla and Lupsasca (2020)](https://arxiv.org/abs/1910.12881) classify the radial roots and give solutions in terms of elliptic functions. [Bozza (2002), equation 15](https://arxiv.org/pdf/gr-qc/0208075#page=3) uses a local quadratic to isolate the divergence in strong gravitational lensing. The proposal here combines a scale chosen from one accessible zero, quadrature over the shared part of a return and simultaneous evaluation of four Kerr integrals. The comparison establishes performance on these inputs. Priority for the combination remains open.
