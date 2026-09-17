#=============================================================================
Conjugate priors used across LDS-family models.

Currently:
  * `IWPrior`  — inverse-Wishart prior on a covariance matrix (Q, P0, R, ...).
  * `MNPrior`  — matrix-normal prior on a regression coefficient matrix
                 ([A B], [C D], ...). Pair with an `IWPrior` on the same
                 regression to obtain the full MNIW conjugate prior on
                 (W, Σ).
  * `IGPrior`  — inverse-gamma prior on a *scalar* variance. Used by the
                 structured state models, whose noise covariance is
                 parameterized by one variance per component rather than by a
                 full matrix (so `IWPrior` does not apply).
  * `VMPrior`  — von Mises prior on a *scalar* angle. Used for the rotation
                 frequency of an `OscillatorStateModel`.

Each prior ships with a small `*_map` helper that returns the closed-form
MAP update so M-steps stay one-liner-clean.
=============================================================================#

"""
    IWPrior{T<:Real, M<:AbstractMatrix}

Inverse-Wishart prior for a covariance matrix Σ ~ IW(Ψ, ν), with density
p(Σ) ∝ |Σ|^{-(ν + d + 1)/2} exp(-½ tr(Ψ Σ^{-1})) for d = size(Σ,1).

# Fields
- `Ψ::M`: Scale matrix (d×d, SPD).
- `ν::T`: Degrees of freedom (must satisfy `ν > d + 1` for a proper mode).

# Notes
- The MAP update for a posterior IW(Ψ + S, ν + n) is `(Ψ + S) / (ν + n + d + 1)`.
"""
Base.@kwdef struct IWPrior{T<:Real,M<:AbstractMatrix}
    Ψ::M
    ν::T
end

# helpers for new priors on cov matrices
@inline function iw_map(
    Ψ::AbstractMatrix{T}, ν::T, S::AbstractMatrix{T}, n::T, d::Int
) where {T}
    return (Ψ .+ S) ./ (ν + n + d + one(T))
end

# TODO: this should use PD Mats
@inline function iw_logprior_term(Σ::AbstractMatrix{T}, prior::IWPrior{T}) where {T}
    D = size(Σ, 1)
    Ψ, ν = prior.Ψ, prior.ν
    # log|Σ| via Cholesky
    F = cholesky(Symmetric(Σ))
    logdetΣ = 2sum(log, diag(F.U))
    # tr(Ψ Σ^{-1}) via triangular solves
    X = F \ Ψ                 # solves Σ * X = Ψ
    return -T(0.5) * ((ν + D + one(T)) * logdetΣ + tr(X))
end

"""
    MNPrior{T<:Real, M<:AbstractMatrix}

Matrix-normal prior on a regression coefficient matrix W (size `k × p`)
appearing in a linear regression `Y = W X + ε` with row-noise covariance Σ:

```math
W | Σ ~ MN(M₀, Σ ⊗ Λ⁻¹)
```

equivalently `vec(W) ~ N(vec(M₀), Λ⁻¹ ⊗ Σ)`. Σ is the regression's row
covariance (paired with `IWPrior` when both halves of an MNIW prior are
desired); Λ is the column precision and is the only piece that enters the MAP
update for W.

# Fields
- `M₀::M`: prior mean (`k × p`, same shape as W). Use a zero matrix for plain
    ridge; an identity-like matrix for shrinkage toward a random walk on `A`.
- `Λ::M`: column precision (`p × p`, SPD).

# Notes
- The MAP update for W given the regression sufficient statistics `XX = X Xᵀ`
    and `XY = X Yᵀ` is
    ```math
    W = (XYᵀ + M₀ Λ) (XX + Λ)⁻¹
    ```
    Reduces to OLS when `Λ = 0`, and to ordinary ridge regression when
    `M₀ = 0`.
- Mathematically half of an MNIW prior; combine with an `IWPrior` on the same
    regression to recover the full conjugate prior on `(W, Σ)`.
"""
Base.@kwdef struct MNPrior{T<:Real,M<:AbstractMatrix{T}}
    M₀::M
    Λ::M
end

"""
    mn_map(XX, XY, prior) -> Matrix

MAP estimate for the regression coefficient `W` under an `MNPrior`:
returns `W = (XYᵀ + M₀ Λ)(XX + Λ)⁻¹`. Falls back to OLS (`W = XYᵀ XX⁻¹`)
when `prior === nothing`.

`XX` may be a plain `AbstractMatrix` or a `PDMat`; the latter is preferred so
the cached Cholesky of `XX + Λ` is reused (PDMats handles the addition).
"""
@inline function mn_map(
    XX::AbstractMatrix{T}, XY::AbstractMatrix{T}, prior::MNPrior{T}
) where {T}
    return transpose((XX + prior.Λ) \ (XY + prior.Λ * prior.M₀'))
end

@inline function mn_map(XX::AbstractMatrix{T}, XY::AbstractMatrix{T}, ::Nothing) where {T}
    return transpose(XX \ XY)
end

"""
    mn_logprior_term(W, Σ, prior) -> Real

W-dependent part of the matrix-normal log prior `log p(W | Σ)` evaluated at the
current `(W, Σ)`. Drops Σ- and Λ-only constants that the IW prior + the `mn_map`
M-step already cover, leaving the quadratic term

    -½ tr(Σ^{-1} (W - M₀) Λ (W - M₀)')

This is the contribution the ELBO needs to display the true MAP objective when
an `MNPrior` is set on a regression coefficient (e.g. `[A b B]` or `[C d D]`).
Without it, EM is still maximizing the right thing internally, but the displayed
ELBO can decrease under strong shrinkage — see git log for the fix context.
"""
@inline function mn_logprior_term(
    W::AbstractMatrix{T}, Σ::AbstractMatrix{T}, prior::MNPrior{T}
) where {T<:Real}
    Wm = W .- prior.M₀
    # tr(Σ^{-1} Wm Λ Wm') = tr(Λ Wm' Σ^{-1} Wm); pick the cheaper order based
    # on shape, but both are k × k after the trace, so just go left-to-right.
    M = Wm * prior.Λ * Wm'
    F = cholesky(Symmetric(Σ))
    return -T(0.5) * tr(F \ M)
end

@inline mn_logprior_term(W::AbstractMatrix, ::AbstractMatrix, ::Nothing) = zero(eltype(W))

"""
    x0_mean_prior(μ₀; κ₀=1) -> MNPrior

Convenience constructor for the mean half of a Normal–Inverse–Wishart prior on
the initial latent state.

- pair this `MNPrior` (on `x0`, via `state_model.x0_prior`) with an `IWPrior` on
  `P0` (via `state_model.P0_prior`) to obtain the full NIW conjugate prior:

  ```math
  x0 | P0 ~ N(μ₀, P0 / κ₀),   P0 ~ IW(Ψ, ν)
  ```
"""
function x0_mean_prior(μ₀::AbstractVector{T}; κ₀::Real=one(T)) where {T<:Real}
    κ₀ > zero(T) || throw(ArgumentError("x0_mean_prior: κ₀ must be positive, got $κ₀"))
    D = length(μ₀)
    return MNPrior{T,Matrix{T}}(; M₀=reshape(collect(μ₀), D, 1), Λ=fill(T(κ₀), 1, 1))
end

#=============================================================================
Scalar priors for the structured state models.

`OscillatorStateModel` and `AutoRegressiveStateModel` parameterize their process
noise by a single variance per component, so the matrix-valued `IWPrior` does not
apply; `IGPrior` is its scalar analogue. `VMPrior` is a circular prior for the
oscillator rotation frequency, which lives on the circle rather than the line.

Both follow somata's parameterization (see `somata/basic_models/osc.py`), where the
prior is specified by its *mode* plus a strength that scales with the data length so
that the prior's influence stays fixed relative to the likelihood as `T` grows.
=============================================================================#

"""
    IGPrior{T<:Real}

Inverse-gamma prior on a scalar variance `σ² ~ IG(α, β)`, with density
`p(σ²) ∝ (σ²)^{-(α+1)} exp(-β/σ²)`.

Rather than `(α, β)` directly, the prior is specified the way somata does — by the
*mode* you want to shrink toward plus a strength hyperparameter:

# Fields
- `mode::T`: prior mode for `σ²` (must be `> 0`). Typically the initial value of the
    parameter, which shrinks the estimate toward its starting point.
- `hyperparameter::T = 0.1`: prior strength. The effective shape is
    `α = n·hyperparameter/2` for effective sample size `n`, so the prior contributes
    roughly `hyperparameter` times the weight of the data. `0.1` matches somata's
    default; larger values pin `σ²` harder to `mode`.

# Notes
- Because `α` scales with `n`, the prior does *not* wash out as `T → ∞`. This is
    deliberate: it regularizes long recordings where the likelihood alone can drive a
    component's variance to zero.
- See [`ig_map`](@ref) for the closed-form MAP update and [`ig_logprior_term`](@ref)
    for the ELBO contribution.
"""
struct IGPrior{T<:Real}
    mode::T
    hyperparameter::T
end

function IGPrior(; mode::Real, hyperparameter::Real=oftype(float(mode), 0.1))
    mode > 0 || throw(ArgumentError("IGPrior `mode` must be positive, got $mode"))
    hyperparameter >= 0 || throw(
        ArgumentError("IGPrior `hyperparameter` must be non-negative, got $hyperparameter"),
    )
    return IGPrior(promote(float(mode), float(hyperparameter))...)
end

"""
    ig_map(prior::IGPrior, ss, n) -> T

MAP estimate (posterior mode) of a scalar variance under an [`IGPrior`](@ref), given
the residual sum of squares `ss = Σ E[(x - μ)²]` and the effective sample size `n`.

Converts `(mode, hyperparameter)` into `(α, β)` as
`α = n·hyperparameter/2` and `β = mode·(α + 1)` — the latter is exactly the `β` that
places the prior's mode at `mode` — then returns the posterior mode

```math
σ² = (β + ss/2) / (α + n/2 + 1)
```

!!! note "This does not reduce to the MLE at `hyperparameter = 0`"
    Setting `hyperparameter = 0` gives `α = 0` but `β = mode`, leaving the weak residual
    prior `σ² = (mode + ss/2)/(n/2 + 1)` rather than the MLE `ss/n`. This is somata's
    parameterization, kept as-is for comparability.

    The large-sample behaviour is the useful characterization. Writing `s = ss/n` for the
    per-sample residual variance (so `ss` grows with `n`, as a sum of squares does), the
    update tends to the blend

        σ² → (mode·hyperparameter + s) / (1 + hyperparameter)   as n → ∞

    which recovers the MLE `s` only as `hyperparameter → 0`. To get the exact MLE, leave
    the prior unset (`nothing`) rather than setting `hyperparameter = 0`.
"""
@inline function ig_map(prior::IGPrior{T}, ss::T, n::T) where {T<:Real}
    α = n * prior.hyperparameter / T(2)
    β = prior.mode * (α + one(T))
    return (β + ss / T(2)) / (α + n / T(2) + one(T))
end

"""
    ig_logprior_term(σ², prior::IGPrior, n) -> T

`σ²`-dependent part of the inverse-gamma log prior, dropping the normalizing
constant (which does not depend on the estimate):

```math
-(α + 1)·log(σ²) - β/σ²
```

with `(α, β)` derived from the prior's `mode` and `hyperparameter` exactly as in
[`ig_map`](@ref), so that the term the ELBO reports is the one the M-step maximizes.
`n` is the same effective sample size passed to `ig_map`.
"""
@inline function ig_logprior_term(σ²::T, prior::IGPrior{T}, n::T) where {T<:Real}
    α = n * prior.hyperparameter / T(2)
    β = prior.mode * (α + one(T))
    return -(α + one(T)) * log(σ²) - β / σ²
end

"""
    VMPrior{T<:Real}

Von Mises (circular normal) prior on a scalar angle `ω ~ VM(μ, κ)`, with density
`p(ω) ∝ exp(κ·cos(ω - μ))`.

# Fields
- `μ::T`: prior mean angle in **radians per sample**, matching the `ω` convention of
    [`Somata.OscillatorStateModel`](@ref). Use `hz_to_rad(f, fs)` to convert from hertz.
- `κ::T`: concentration. `κ = 0` is uniform on the circle; large `κ` pins `ω` to `μ`.
    somata's default is `1e4`, which is a fairly tight prior — appropriate when the
    frequency band of interest is known a priori.

# Notes
- Conjugate for the oscillator's frequency update: the MAP `ω` stays a single `atan`
    call, just with the prior's resultant vector added to the data's. See
    [`vm_map_angle`](@ref).
- The *effective* concentration in the M-step is `κ·a/σ²` — the prior competes against
  the likelihood on a scale set by the current damping and noise, as in somata.
"""
struct VMPrior{T<:Real}
    μ::T
    κ::T
end

function VMPrior(; μ::Real, κ::Real=1e4)
    κ >= 0 || throw(ArgumentError("VMPrior concentration `κ` must be non-negative, got $κ"))
    return VMPrior(promote(float(μ), float(κ))...)
end

"""
    vm_map_angle(prior::VMPrior, sin_ss, cos_ss) -> T

MAP angle under a [`VMPrior`](@ref). `sin_ss` and `cos_ss` are the data's sufficient
statistics for the sine and cosine components (for the oscillator these are `rt(B)` and
`tr(B)`; see [`Somata.OscillatorStateModel`](@ref)).

Adding the prior amounts to adding its resultant vector `κ·(cos μ, sin μ)` to the
data's `(cos_ss, sin_ss)` before taking the angle:

```math
ω = atan(sin_ss + κ·sin μ,  cos_ss + κ·cos μ)
```

Falls back to the MLE `atan(sin_ss, cos_ss)` when `prior === nothing`.
"""
@inline function vm_map_angle(prior::VMPrior{T}, sin_ss::T, cos_ss::T) where {T<:Real}
    return atan(sin_ss + prior.κ * sin(prior.μ), cos_ss + prior.κ * cos(prior.μ))
end

@inline function vm_map_angle(::Nothing, sin_ss::T, cos_ss::T) where {T<:Real}
    return atan(sin_ss, cos_ss)
end

"""
    vm_logprior_term(ω, prior::VMPrior) -> T

`ω`-dependent part of the von Mises log prior, `κ·cos(ω - μ)`, dropping the
`log(2π I₀(κ))` normalizer that does not depend on `ω`.
"""
@inline function vm_logprior_term(ω::T, prior::VMPrior{T}) where {T<:Real}
    return prior.κ * cos(ω - prior.μ)
end
