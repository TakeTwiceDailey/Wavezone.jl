# Radiation diagnostics at future null infinity

This note fixes the signs and normalizations used to extract scalar radiation
from Wavezone's stationary hyperboloidal layer.  It uses the metric signature
`(-,+,+,+)` and the canonical real-scalar action

```math
I[\psi]=-
\frac{1}{2}\int \eta^{\mu\nu}\partial_\mu\psi\,\partial_\nu\psi\,d^4x.
```

The corresponding stress tensor is

```math
T_{\mu\nu}
=\partial_\mu\psi\,\partial_\nu\psi
-\frac{1}{2}\eta_{\mu\nu}
 \partial_\alpha\psi\,\partial^\alpha\psi .
```

All formulas below are for the real field evolved by the code.  In
particular, there is no extra factor of `1/2` in an instantaneous flux.  A
factor of `1/2` appears only when a real monochromatic signal is averaged over
a cycle, or when one elects to work with a one-sided complex-amplitude
convention.

## Radiation field and news

Write the conformal factor as `omega_c` here to distinguish it from an
orbital angular velocity.  The layer coordinates satisfy

```math
r=\frac{\rho}{\omega_c},\qquad
t=\tau+r-\rho,\qquad
q:=t-r=\tau-\rho,
```

and the physical and regular fields are related by

```math
\psi=\omega_c u.
```

Future null infinity is the finite grid surface `rho=S`, where
`omega_c=0`.  The radiation field and its news are therefore

```math
\mathcal F(q,\theta,\phi)
:=\lim_{r\rightarrow\infty}r\psi
=S u(\tau,S,\theta,\phi),
\qquad
\mathcal N:=\partial_q\mathcal F
=S\partial_\tau u .
```

At scri, `q=tau-S`, so `partial_q=partial_tau`; the constant shift changes
only Fourier phases, not frequencies or fluxes.

The layer state is `(u,D_X,D_Y,D_Z,P)`, although the storage fields retain
their Cauchy names `(psi,psix,psiy,psiz,Psi)`.  Define

```math
n^i=\frac{X^i}{\rho},\qquad
D_n=n^iD_i,\qquad
Q:=aP+bD_n=-\partial_\tau u.
```

Since `a=b=1/2` at scri,

```math
\boxed{
\mathcal F=S u,
\qquad
\mathcal N=-S Q=-\frac{S}{2}(P+D_n).
}
```

The azimuthal rotation vector and angular derivative are

```math
L_z:=\partial_\phi=-Y\partial_X+X\partial_Y,
\qquad
L_z u=-Y D_X+X D_Y,
```

so that

```math
\partial_\phi\mathcal F=S(-Y D_X+X D_Y).
```

These expressions are regular and use only fields stored on the scri ring;
neither `r=rho/omega_c` nor the physical time needs to be formed there.

## Energy and angular-momentum fluxes

Let `xi=partial_t` and `varphi=partial_phi` be the time-translation and
axial-rotation Killing vectors.  Choose the currents

```math
j_E^\mu=-T^\mu{}_{\nu}\xi^\nu,
\qquad
j_J^\mu= T^\mu{}_{\nu}\varphi^\nu.
```

On a Cauchy slice, with `pi=partial_t psi`, these choices give

```math
E=\frac12\int\left[\pi^2+|\boldsymbol\nabla\psi|^2\right]d^3x,
\qquad
J_z=-\int\pi\,\partial_\phi\psi\,d^3x.
```

The sign of `J_z` is deliberate: a positive-frequency mode proportional to
`exp(-i omega t+i m phi)` has positive angular momentum for `m>0`.

For an outgoing solution,

```math
\psi=\frac{\mathcal F(q,\theta,\phi)}{r}+O(r^{-2}),
\quad
\partial_t\psi=\frac{\mathcal N}{r}+O(r^{-2}),
\quad
\partial_r\psi=-\frac{\mathcal N}{r}+O(r^{-2}).
```

It follows from `j_E^r=-partial_t(psi) partial_r(psi)` and
`j_J^r=partial_r(psi) partial_phi(psi)` that the outward fluxes through
future null infinity are

```math
\boxed{
\dot E_{\mathscr I^+}
=\int_{S^2}\mathcal N^2\,d\Omega,
\qquad
\dot J_{z,\mathscr I^+}
=-\int_{S^2}\mathcal N\,\partial_\phi\mathcal F\,d\Omega.
}
```

In Wavezone's layer variables these become

```math
\boxed{
\dot E_{\mathscr I^+}
=S^2\int_{S^2}Q^2\,d\Omega,
\qquad
\dot J_{z,\mathscr I^+}
=S^2\int_{S^2}Q\,L_z u\,d\Omega.
}
```

For a prescribed orbital frequency `Omega_o`, the helical charge is
`H=E-Omega_o J_z`.  Its outward flux is

```math
\boxed{
\dot H_{\mathscr I^+}
=\dot E_{\mathscr I^+}-\Omega_o\dot J_{z,\mathscr I^+}
=S^2\int_{S^2}
 \left(Q^2-\Omega_o Q L_z u\right)d\Omega.
}
```

Equivalently, it is
`integral(N*(N+Omega_o*partial_phi(F)),dOmega)`.  This last form is useful
for checking signs independently of the first-order state convention.

## Cubed-sphere surface quadrature

On each of the six outer faces, let `X(p,q)` be the compact Cartesian
position at `rho=S`, and let

```math
J_2(p,q):=|X_p\times X_q|.
```

Because this surface is the sphere of compact radius `S`,

```math
dA_c=J_2\,dp\,dq=S^2d\Omega,
\qquad
d\Omega=\frac{J_2}{S^2}\,dp\,dq.
```

For the gnomonic map used by Wavezone, with
`ptilde=2p/l` and `qtilde=2q/l`, this also gives the analytic geometry
check

```math
J_2=\frac{4S^2}
{l^2(1+\widetilde p^2+\widetilde q^2)^{3/2}}.
```

If `h` is the angular logical-grid spacing and `H_i`, `H_j` are the
dimensionless diagonal SBP norm weights selected with `stencil_id`, define

```math
w_{fij}=h^2 H_i^{(p)}H_j^{(q)}J_{2,fij}.
```

There is no radial SBP weight in a surface integral, and these are the
ordinary endpoint weights from `H_table`, not cut-cell weights from
`Halpha_table`.

The direct discrete fluxes are then

```math
\dot E^h_{\mathscr I^+}
=\sum_{f=1}^6\sum_{i,j}w_{fij}Q_{fij}^2,
```

```math
\dot J^h_{z,\mathscr I^+}
=\sum_{f=1}^6\sum_{i,j}w_{fij}Q_{fij}(L_z u)_{fij},
```

```math
\dot H^h_{\mathscr I^+}
=\sum_{f=1}^6\sum_{i,j}w_{fij}
 \left[Q_{fij}^2-\Omega_o Q_{fij}(L_z u)_{fij}\right].
```

Thus no explicit factor of `S^2` remains in the code-level flux sum.  The
surface Jacobian must be computed as `norm(cross(Lambda.Xp,Lambda.Xq))`;
the stored three-dimensional `SqrtDetMetric` is a volume Jacobian and is not
the surface measure.

The implementation stores the solid-angle weight
`what_fij=w_fij/S^2`, not `w_fij` itself. It evaluates the equivalent sums
`sum(what*N^2)` and `-sum(what*N*partial_phi(F))`. Keeping the area and
solid-angle symbols distinct is important: combining either stored weight
with the other form of the integrand would introduce a spurious factor of
`S^2`.

For an embedded layer the data are on shell 1 at `ri=nr`.  For an aligned
layer they are on shell 2 at `ri=nr2`.

The face-edge and face-corner nodes must not be deduplicated.  Each closed
patch is one SBP element, and its endpoint weights represent the one-sided
cell fractions belonging to that element.  The neighboring patch supplies
the other side of the same measure-zero interface.  Removing one stored copy
would remove one element's boundary quadrature contribution and destroy the
composite SBP rule.  Useful geometry tests are convergence of the discrete
integral of `1` to `4pi` and of spherical-harmonic inner products to the
Kronecker delta.

## Spherical-harmonic modes

Use orthonormal complex scalar spherical harmonics with the
Condon--Shortley convention,

```math
\int_{S^2}\overline{Y_{\ell m}}Y_{\ell' m'}\,d\Omega
=\delta_{\ell\ell'}\delta_{mm'},
\qquad
\partial_\phi Y_{\ell m}=imY_{\ell m}.
```

Define

```math
\mathcal F_{\ell m}(\tau)
=\int_{S^2}\overline{Y_{\ell m}}\mathcal F\,d\Omega,
\qquad
\mathcal N_{\ell m}(\tau)
=\int_{S^2}\overline{Y_{\ell m}}\mathcal N\,d\Omega
=\partial_\tau\mathcal F_{\ell m}.
```

Their cubed-sphere sums are

```math
\mathcal F^h_{\ell m}
=\sum_{fij}\frac{w_{fij}}{S}
 \overline{Y_{\ell m}(n_{fij})}\,u_{fij},
\qquad
\mathcal N^h_{\ell m}
=-\sum_{fij}\frac{w_{fij}}{S}
 \overline{Y_{\ell m}(n_{fij})}\,Q_{fij}.
```

For a real field,

```math
\mathcal F_{\ell,-m}=(-1)^m\overline{\mathcal F_{\ell m}},
\qquad
\mathcal N_{\ell,-m}=(-1)^m\overline{\mathcal N_{\ell m}}.
```

Parseval's identity gives the mode diagnostics

```math
\boxed{
\dot E_{\mathscr I^+}
=\sum_{\ell,m}|\mathcal N_{\ell m}|^2,
\qquad
\dot J_{z,\mathscr I^+}
=-\sum_{\ell,m}m\,
 \operatorname{Im}\!\left(
 \mathcal N_{\ell m}\overline{\mathcal F_{\ell m}}
 \right).
}
```

Consequently

```math
\dot H_{\mathscr I^+}
=\sum_{\ell,m}\left[
 |\mathcal N_{\ell m}|^2
 +\Omega_o m\operatorname{Im}\!\left(
 \mathcal N_{\ell m}\overline{\mathcal F_{\ell m}}
 \right)\right].
```

For a monochromatic contribution with
`F_lm proportional to exp(-i omega tau)`, these formulas give
`dot(J_z)=(m/omega)dot(E)`; its helical-flux contribution is proportional to
`omega*(omega-m*Omega_o)*abs(F_lm)^2`.  This confirms both the sign and the
usual superradiant threshold without assuming a one-sided normalization.

These Parseval sums require the complete `ell=0,...,infinity` expansion.
The finite `lmax` stored by the code gives a truncated diagnostic; its
difference from the direct surface flux measures omitted or unresolved mode
content. A nondefault `ScriDiagnosticSpec.normalization=C` multiplies all
stress-tensor fluxes by `C` but does not rescale `F`, `N`, or their modes, so
the corresponding modal right-hand sides must also be multiplied by `C`.

With the two-sided Fourier convention

```math
\widetilde{\mathcal F}_{\ell m}(\omega)
=\int_{-\infty}^{\infty}e^{i\omega\tau}
 \mathcal F_{\ell m}(\tau)\,d\tau,
```

the time-integrated fluxes are

```math
E_{\mathscr I^+}
=\frac{1}{2\pi}\sum_{\ell,m}\int_{-\infty}^{\infty}
 \omega^2|\widetilde{\mathcal F}_{\ell m}|^2\,d\omega,
```

```math
J_{z,\mathscr I^+}
=\frac{1}{2\pi}\sum_{\ell,m}\int_{-\infty}^{\infty}
 m\omega|\widetilde{\mathcal F}_{\ell m}|^2\,d\omega,
```

```math
H_{\mathscr I^+}
=\frac{1}{2\pi}\sum_{\ell,m}\int_{-\infty}^{\infty}
 \omega(\omega-m\Omega_o)
 |\widetilde{\mathcal F}_{\ell m}|^2\,d\omega.
```

These equations sum over all signed frequencies and all `m`; no additional
one-sided factor should be inserted.  Windowed numerical transforms should
be checked by comparing their integrated energy and angular momentum with
the direct time-domain flux integrals.

For a helically periodic scatterer, `omega-m*Omega_o` is conserved.  An
incident `(omega_i,m_i)` mode can therefore feed

```math
\omega'=\omega_i+(m'-m_i)\Omega_o.
```

An equal binary is invariant under a half turn in the corotating frame, so
its leading selection rule is `m'-m_i=2k`; predicted sidebands are separated
by `2*Omega_o`.  This is a sharper diagnostic than an unconstrained FFT peak
search.

## Exact outgoing-dipole oracle

`OutgoingDipolePulseIC` differentiates the outgoing monopole

```math
\phi_0=\frac{f(q)}{r},\qquad q=t-r,
```

in a fixed unit direction `p`.  With `mu=p dot n`, its physical scalar is

```math
\psi=\mu\left[-\frac{f'(q)}{r}-\frac{f(q)}{r^2}\right].
```

The exact scri data are therefore

```math
\boxed{
\mathcal F=-\mu f'(q),
\qquad
\mathcal N=-\mu f''(q),
\qquad
\dot E_{\mathscr I^+}=\frac{4\pi}{3}[f''(q)]^2,
\qquad
\dot J_{z,\mathscr I^+}=0.
}
```

Equivalently, the stored state must satisfy

```math
u=-\frac{\mu f'}{S},
\qquad
Q=\frac{P+D_n}{2}=\frac{\mu f''}{S}
```

on scri.  The angular identity used here is
`integral(mu^2,dOmega)=4pi/3`; angular momentum vanishes because
`integral(mu*partial_phi(mu),dOmega)=0`.  This provides four independent
oracles for one test problem:

1. pointwise `F` and `N` from the numerical state;
2. direct surface energy flux against `(4pi/3)*(f'')^2`;
3. zero angular-momentum flux, including its sign convention;
4. agreement of the direct flux with the `ell=1` mode sum.

The exact total emitted energy is

```math
E_{\mathscr I^+}=\frac{4\pi}{3}\int_{-\infty}^{\infty}[f''(q)]^2dq,
```

whose remaining one-dimensional compact integral can be evaluated to much
higher accuracy than the evolution.

### End-to-end convergence protocol

The validation runner in `scripts/validate_scri_diagnostics.jl`
uses an embedded layer with `R=90`, `S=120`, DP5-2/RK53, and an outgoing
dipole with `r0=44`, `width=42`, bump shape `4`, and direction `(1,2,3)`.
Its initial support is `2 <= r <= 86`: it is wholly below the hyperboloidal
onset, and a substantial part must cross the Cartesian--shell SAT interface
before reaching scri.  The shape parameter multiplies the exponent of the
same C-infinity compact bump;
it leaves the support and exact solution unchanged in character while
spreading the `f''` power away from very narrow endpoint lobes.  This matters
because a visually smooth field can still have an underresolved news and flux
oracle and hence a misleading pre-asymptotic rate.

The refinement family

```text
(n,nr) = (49,33), (61,41), (73,49)
```

keeps `(nr-1)/(n-1)=2/3`, so the continuum shell map is identical at every
resolution.  Sampling every RK step makes the fourth-order time quadrature
subleading to the expected third-order DP5-2/RK53 evolution error.  The
primary convergence measure is the full compact-domain scalar-field error
against the analytic solution.  The solver records this norm every step in a
temporary checkpoint; the runner retains its time-rms value and maximum, and
reports the final value separately as a numerical-tail measure.  This norm
uses the physical field in the Cauchy region and the regular conformal field
in the layer, with the mapped SBP volume quadrature in both regions.
For scale, the runner also evaluates the continuum compact-volume norm

```math
 \|u(\tau)\|_X^2=\frac{4\pi}{3}\int_0^S
 \rho^2\left[-\frac{f'}{\rho}
 -\frac{\Omega f}{\rho^2}\right]^2\,d\rho
```

by independent Gauss--Legendre quadrature.  The reported relative time-rms
error divides the time integral of the SBP error norm by the corresponding
continuum time integral.  The maximum and final numerical-tail norms are
scaled by the peak continuum norm.  The common continuum denominator keeps
the convergence comparison independent of finite-grid quadrature changes.

Independent scri measures are the time-integrated relative errors in the
three exact `ell=1` field and news modes and in the direct energy-flux
waveform.  The integrated-flux error compares the final radiated energy with
the analytic compact integral.  Direct/modal agreement is reported both for
the instantaneous flux waveform and for its time integral.  Pairwise and
least-squares rates for all of these errors are retained in the summary TSV.
The integrated-energy error is an accuracy check but not by itself a clean
order oracle because integration can cancel leading phase error.  The exact
signal clears scri at `tau=118`; the run continues to `tau=130` and also
reports the residual endpoint flux and post-support radiated energy to show
whether numerical dispersion has left a delayed tail.

Run the family with

```sh
julia --startup-file=no --threads=auto --project=. \
  scripts/validate_scri_diagnostics.jl \
  --placement=embedded --n=49,61,73 --nr=33,41,49 \
  --onset=90 --scri=120 --shape=4 --tfinal=130 --cfl=0.3 \
  --output=run_output/scri_validation_R90_S120.tsv \
  --plot=run_output/scri_validation_R90_S120.pdf
```

## Normalization relative to Ribeiro--Zilhao--Cardoso

Ribeiro, Zilhao, and Cardoso's binary-superradiance model uses the same
dissipative wave equation but monitors

```math
\epsilon=\frac{1}{V}\int
 \left[(\partial_t\psi)^2+|\boldsymbol\nabla\psi|^2\right]d^dx
```

without the canonical `1/2`; see Eq. (7) of
[arXiv:2201.13407](https://arxiv.org/abs/2201.13407).  Their energy is thus
twice the canonical energy used in this note (and is also divided by the
cavity volume).  Dimensionless amplification ratios and fitted exponential
growth rates are unchanged.  Their published evolutions are in `2+1`
dimensions and use a reflecting cavity, whereas the diagnostics above are
`3+1`-dimensional fluxes at future null infinity.

## Volume-absorber balance identity

The implemented orbiting-binary model uses

```math
\Box\psi=\alpha K\psi,
\qquad
K=\partial_t+\Omega_o\partial_\phi,
\qquad
\alpha\geq0.
```

Equivalently,
`partial_t^2(psi)-Laplacian(psi)=-alpha*K(psi)`.  In the Cartesian code
variables

```math
\pi=-\Psi,
\qquad
L_z\psi=-yD_x+xD_y,
\qquad
K\psi=-\Psi+\Omega_o(-yD_x+xD_y).
```

The modeled contribution to the fifth first-order equation is therefore
`+alpha*K(psi)`.  Its energy work and torque are

```math
P_E=-\int\alpha\,\pi K\psi\,d^3x,
\qquad
P_J= \int\alpha\,(K\psi)L_z\psi\,d^3x.
```

Their helical combination is negative definite:

```math
\boxed{
P_E-\Omega_oP_J
=-\int\alpha(K\psi)^2d^3x
=:-\mathcal D_H\leq0.
}
```

For a source profile with helical symmetry, the continuum balance law is

```math
\frac{d}{dt}(E-\Omega_oJ_z)
+\dot H_{\mathscr I^+}
=-\mathcal D_H.
```

The simple Cartesian expressions for `E` and `J_z` apply only where
`tau=t` and `rho=r`. `SliceChargeDiagnosticSpec` implements the regular
physical Noether charges on the complete hyperboloidal slice. The exact
finite-time check is

```math
H(T)-H(0)+H_{\mathscr I^+}(T)+\int_0^T\mathcal D_Hdt=0.
```

The cleared-grid formula follows only when `H(T)` is negligible. The
finite-time identity is the decisive sign and normalization check for the
open binary scattering experiment. The regular slice density, Cartesian and
shell SBP quadratures, and paired validation runs are described in
[`binary_scattering.md`](binary_scattering.md).
