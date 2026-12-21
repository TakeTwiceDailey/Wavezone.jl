# Incident-energy normalization

The annular injector is generated from an exact advanced-time multipole
profile `f(v)`, with `v=t+r`.  Its incident energy can therefore be fixed
independently of the numerical evolution.

For a rotating sectoral mode, write the real field as

```math
\psi=\operatorname{Re}\left[Y_{\ell m}(\theta,\phi)
G_\ell(v,r)\right],\qquad m\ne0,
```

where

```math
G_0=\frac{f}{r},\qquad
G_1=\frac{f'}r-\frac f{r^2},\qquad
G_2=\frac{f''}r-\frac{3f'}{r^2}+\frac{3f}{r^3}.
```

The outward canonical energy flux through a sphere is

```math
P_E(r,t)=r^2\int_{S^2}\Psi\,\partial_r\psi\,d\Omega,
\qquad \Psi=-\partial_t\psi.
```

Using `integral(abs2(Y_lm),dOmega)=1` and
`integral(Y_lm^2,dOmega)=0` for `m != 0`, then integrating over the complete
compact profile, all finite-radius terms are endpoint derivatives and
cancel.  The inward energy is exactly

```math
\boxed{
E_{\rm in}^{\rm analytic}
=-\int P_E\,dt
=\frac12\int_{v_-}^{v_+}|f^{(\ell+1)}(v)|^2\,dv.}
```

The factor `1/2` is required because the code evolves the real part of a
normalized complex spherical harmonic.  For the supported real monopole,
the corresponding expression is
`integral(real(f'(v))^2,dv)`.

`incoming_profile_energy(profile)` evaluates this one-dimensional integral
with Gauss--Legendre quadrature, splitting at every analytic join of the
profile.  It is independent of the source-annulus radii, Cartesian grid,
SAT interfaces, hyperboloidal layer, and scri quadrature.

For a unit-amplitude, unit-ramp-width C7 tone burst with zero carrier and
phase zero, the reduction has the exact checks

```math
E_{\ell=0}=\frac{981552}{215441},\qquad
E_{\ell=1}=\frac{528528}{7429},\qquad
E_{\ell=2}=\frac{46702656}{7429}.
```

For amplitude `A` and ramp width `w`, these scale as
`A^2/w^(2ell+1)`.  The test suite evaluates all three with only 16
Gauss--Legendre points per smooth piece.

## Comparison of practical choices

| Normalization | What it tests | Main limitation |
|---|---|---|
| Analytic profile energy | Independent continuum oracle; essentially free | Does not by itself measure finite-grid injection error |
| Numerical inward worldtube flux | Measures the wave that actually enters the binary region | A useful sphere must satisfy `20 < r_w < 28` for the default geometry; no such sphere is grid-aligned, so accurate Cartesian interpolation and surface quadrature are required |
| Cleared injector-only scri energy | Direct fixed-grid S-matrix normalization and no new evolution machinery | Uses the same propagation, layer, and scri extraction as the scattering numerator, so common numerical loss can be hidden |

The minimal publication-quality strategy is to use the cleared injector-only
scri energy for the matched finite-resolution amplification ratios and use
the analytic profile energy as an independent end-to-end accuracy check:

```math
\eta_{\rm scri}
=\frac{E_{\mathscr I^+}^{\rm ctrl}}
       {E_{\rm in}^{\rm analytic}},\qquad
\eta_{\rm accounted}
=\frac{E_{\mathscr I^+}^{\rm ctrl}+E_\Sigma^{\rm ctrl}(T)}
       {E_{\rm in}^{\rm analytic}}.
```

Both approach one under refinement after the source has finished; after the
grid has cleared, the second must agree with the first.  The validation
driver reports these ratios together with the discrete injector-work ratio.
A numerical worldtube diagnostic is valuable later for detailed scattering
decompositions, but it is not required to establish the incident-energy
normalization now.
