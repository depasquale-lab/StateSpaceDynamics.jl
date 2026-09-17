#=============================================================================
Matsuda oscillator state model.

A structured `AbstractLinearGaussianStateModel` in which the transition matrix is
block-diagonal with 2×2 damped-rotation blocks and the process noise is isotropic
within each block:

    A = blockdiag(aᵢ · R(ωᵢ)),   R(ω) = [cos ω  -sin ω; sin ω  cos ω]
    Q = blockdiag(σ²ᵢ · I₂)

Each 2×2 block is one oscillator, whose two latent coordinates are the real and
imaginary parts of an analytic signal rotating by `ωᵢ` radians per sample and decaying
by a factor `aᵢ` per sample. Ported from `somata/basic_models/osc.py`; the closed-form
M-step below follows Matsuda & Komaki (2017), https://doi.org/10.1162/NECO_a_00916.

The E-step, ELBO and `fit!` are entirely inherited — only `A`, `Q` and `P0` need
constrained M-step updates, which is what this file provides.
=============================================================================#

"""
    hz_to_rad(f, fs)

Convert a rotation frequency from hertz to radians per sample: `2π f / fs`.
"""
@inline hz_to_rad(f, fs) = 2 * oftype(float(f), π) * f / fs

"""
    rad_to_hz(ω, fs)

Convert a rotation frequency from radians per sample to hertz: `ω fs / 2π`.
"""
@inline rad_to_hz(ω, fs) = ω * fs / (2 * oftype(float(ω), π))

"""
    _rot_block(a, ω) -> 2×2 Matrix

The damped rotation block `a · R(ω)`.
"""
@inline function _rot_block(a::T, ω::T) where {T<:Real}
    c = a * cos(ω)
    s = a * sin(ω)
    return T[c -s; s c]
end

"""
    _rot_params(F) -> (a, ω)

Inverse of [`_rot_block`](@ref): recover the damping and rotation angle from a 2×2
damped-rotation matrix. `a = √(F₁₁² + F₂₁²)` and `ω = atan(F₂₁, F₁₁)`.
"""
@inline function _rot_params(F::AbstractMatrix{T}) where {T<:Real}
    return (sqrt(F[1, 1]^2 + F[2, 1]^2), atan(F[2, 1], F[1, 1]))
end

"""
    OscillatorStateModel{T<:Real, M<:AbstractMatrix{T}, V<:AbstractVector{T}}

State model for a bank of independent Matsuda oscillators, a structured special case of
[`GaussianStateModel`](@ref) in which

```math
A = blockdiag(aᵢ · R(ωᵢ)),  R(ω) = [cos ω  -sin ω; sin ω  cos ω]
Q = blockdiag(σ²ᵢ · I₂)
b ≡ 0
```

Each oscillator contributes two latent dimensions (the real and imaginary parts of a
rotating analytic signal), so `latent_dim = 2·ncomp`. The bias `b` is identically zero
and is never fit — a nonzero mean would break the rotational symmetry that makes the
closed-form M-step possible.

Because this is an `AbstractLinearGaussianStateModel`, it reuses the package's
block-tridiagonal smoother, sufficient statistics, ELBO and `fit!` unchanged; only the
`A`, `Q` and `P0` M-step updates are specialized to preserve the structure above.

# Oscillator parameters
- `a::V`: damping factor per oscillator (length `ncomp`). Values in `[0, 1)` give a
    stationary process; `aᵢ → 1` approaches a pure undamped rotation.
- `ω::V`: rotation frequency per oscillator in **radians per sample** (length `ncomp`).
- `σ²::V`: process-noise variance per oscillator (length `ncomp`).
- `fs::Union{Nothing,T}`: sampling frequency in Hz, kept so frequencies can be reported
    in hertz via [`oscillator_frequencies`](@ref). Purely for bookkeeping — no
    computation depends on it.

# Linear-Gaussian fields (derived from the parameters above; kept in sync by the M-step)
- `A::M`: transition matrix (`2·ncomp × 2·ncomp`), block-diagonal.
- `Q::M`: process noise covariance (`2·ncomp × 2·ncomp`), block-diagonal and isotropic
    within each block.
- `b::V`: bias, identically `zeros(2·ncomp)`.
- `x0::V`: initial state mean (length `2·ncomp`).
- `P0::M`: initial state covariance, constrained block-diagonal and isotropic per block.
- `B::M`: always a zero-column `2·ncomp × 0` matrix. Dynamics inputs are not supported
    for this model — see the note below.

# Priors
- `ω_prior::Vector{Union{Nothing,VMPrior{T}}}`: optional per-oscillator von Mises prior
    on the rotation frequency. This is the main tool for pinning an oscillator to a known
    band (e.g. alpha) and preventing components from collapsing onto each other.
- `σ²_prior::Vector{Union{Nothing,IGPrior{T}}}`: optional per-oscillator inverse-gamma
    prior on the process-noise variance, which keeps a component's power from
    collapsing to zero.

There is deliberately no prior on `P0` — it matches somata, and with more than a handful
of trials `P0` is well determined anyway.

!!! note "Dynamics inputs are not supported"
    `B` is always zero-column. The closed-form M-step derives `(aᵢ, ωᵢ, σ²ᵢ)` from a
    residual that assumes `b ≡ 0` and `B ≡ 0`; with a nonzero `B u` term those updates
    would no longer maximize the Q-function and the ELBO would stop being monotone.
    somata has no input support either. If you need exogenous drive, use a plain
    [`GaussianStateModel`](@ref) (optionally initialized via
    `GaussianStateModel(osc)`), which fits `[A b B]` jointly.

# Examples
```julia
using StateSpaceDynamics, StateSpaceDynamics.Somata

# Two oscillators at 10 Hz and 20 Hz, sampled at 100 Hz
osc = OscillatorStateModel(; a=[0.99, 0.95], freq=[10.0, 20.0], σ²=[1.0, 2.0], fs=100.0)

# Wrap in an LDS that sums the oscillators into one observed channel
lds = LinearDynamicalSystem(osc; R=0.5)
x, y = rand(lds, 1000)
elbos = fit!(lds, y)
```

See also [`AutoRegressiveStateModel`](@ref), [`VMPrior`](@ref), [`IGPrior`](@ref),
[`theoretical_spectrum`](@ref).
"""
mutable struct OscillatorStateModel{T<:Real,M<:AbstractMatrix{T},V<:AbstractVector{T}} <:
               AbstractLinearGaussianStateModel{T}
    a::V
    ω::V
    σ²::V
    A::M
    Q::M
    b::V
    x0::V
    P0::M
    B::M
    fs::Union{Nothing,T}
    ω_prior::Vector{Union{Nothing,VMPrior{T}}}
    σ²_prior::Vector{Union{Nothing,IGPrior{T}}}
end

ncomps(sm::OscillatorStateModel) = length(sm.a)

# Each oscillator owns a 2×2 damped-rotation block of `A` and an isotropic 2×2 block of
# `Q`, and the oscillators are dynamically independent — so `Q⁻¹A` is block-diagonal with
# 2×2 blocks. Lets the smoother skip the off-block zeros; see `state_block_sizes`.
state_block_sizes(sm::OscillatorStateModel) = fill(2, ncomps(sm))

"""
    oscillator_frequencies(osc) -> Vector

Rotation frequencies in hertz. Requires `osc.fs` to be set; use `osc.ω` directly for
radians per sample.
"""
function oscillator_frequencies(osc::OscillatorStateModel)
    fs = osc.fs
    fs === nothing && throw(
        ArgumentError("`fs` is not set on this model; cannot report frequencies in Hz")
    )
    return rad_to_hz.(osc.ω, fs)
end

"""
    _build_oscillator_A!(A, a, ω)

Overwrite `A` with `blockdiag(aᵢ · R(ωᵢ))`. Zeros the whole matrix first so
off-diagonal blocks stay exactly zero across M-step iterations.
"""
function _build_oscillator_A!(
    A::AbstractMatrix{T}, a::AbstractVector{T}, ω::AbstractVector{T}
) where {T<:Real}
    fill!(A, zero(T))
    for i in eachindex(a)
        p1 = 2i - 1
        p2 = 2i
        c = a[i] * cos(ω[i])
        s = a[i] * sin(ω[i])
        A[p1, p1] = c
        A[p1, p2] = -s
        A[p2, p1] = s
        A[p2, p2] = c
    end
    return A
end

"""
    _build_blockdiag_isotropic!(M, σ²)

Overwrite `M` with `blockdiag(σ²ᵢ · I₂)`.
"""
function _build_blockdiag_isotropic!(
    M::AbstractMatrix{T}, σ²::AbstractVector{T}
) where {T<:Real}
    fill!(M, zero(T))
    for i in eachindex(σ²)
        M[2i - 1, 2i - 1] = σ²[i]
        M[2i, 2i] = σ²[i]
    end
    return M
end

"""
    OscillatorStateModel(;
        a,
        σ²,
        ω=nothing,
        freq=nothing,
        fs=nothing,
        x0=nothing,
        P0=nothing,
        ω_prior=nothing,
        σ²_prior=nothing
    )

Construct an [`OscillatorStateModel`](@ref) from oscillator parameters.

# Keywords
- `a`: damping factor(s). Scalar (single oscillator) or vector.
- `σ²`: process-noise variance(s). Scalar or vector; must match `a` in length.
- `ω`: rotation frequency in radians per sample. Scalar or vector.
- `freq`: rotation frequency in hertz, as an alternative to `ω`. Requires `fs`. If both
    `freq` and `ω` are given they must agree.
- `fs`: sampling frequency in Hz. Required when `freq` is used; otherwise optional and
    retained only so frequencies can be reported in hertz.
- `x0`: initial state mean (length `2·ncomp`). Defaults to zeros.
- `P0`: initial state covariance. Defaults to `Q`, the stationary-ish choice somata
    uses. Must be block-diagonal and isotropic per block to be consistent with the
    constrained M-step; this is checked.
- `ω_prior` / `σ²_prior`: `nothing`, a single prior applied to every oscillator, or a
    per-oscillator vector (entries may be `nothing`).

Exactly one of `ω` or `freq` must pin down the frequency.
"""
function OscillatorStateModel(;
    a,
    σ²,
    ω=nothing,
    freq=nothing,
    fs=nothing,
    x0=nothing,
    P0=nothing,
    ω_prior=nothing,
    σ²_prior=nothing,
)
    _license_notice_once()
    a_v = collect(float.(_aslist(a)))
    σ²_v = collect(float.(_aslist(σ²)))
    T = promote_type(eltype(a_v), eltype(σ²_v), _param_eltype(ω), _param_eltype(freq))

    # Resolve the frequency, which may arrive in radians/sample or hertz.
    if freq !== nothing
        fs === nothing && throw(
            ArgumentError(
                "`freq` is given in Hz, so `fs` (sampling frequency) is required"
            ),
        )
        ω_from_freq = [T(hz_to_rad(f, fs)) for f in _aslist(freq)]
        if ω !== nothing
            ω_given = [T(w) for w in _aslist(ω)]
            ω_given ≈ ω_from_freq || throw(
                ArgumentError(
                    "`freq` and `ω` disagree: freq=$(collect(_aslist(freq))) Hz at fs=$fs " *
                    "implies ω=$ω_from_freq, but ω=$ω_given was given",
                ),
            )
        end
        ω_v = ω_from_freq
    elseif ω !== nothing
        ω_v = [T(w) for w in _aslist(ω)]
    else
        throw(ArgumentError("must provide either `ω` (radians/sample) or `freq` (Hz)"))
    end

    a_v = Vector{T}(a_v)
    σ²_v = Vector{T}(σ²_v)

    ncomp = length(ω_v)
    length(a_v) == ncomp ||
        throw(DimensionMismatchError("oscillator damping factors `a`", ncomp, length(a_v)))
    length(σ²_v) == ncomp ||
        throw(DimensionMismatchError("oscillator variances `σ²`", ncomp, length(σ²_v)))
    all(>(zero(T)), σ²_v) ||
        throw(ArgumentError("oscillator variances `σ²` must be strictly positive"))

    D = 2 * ncomp
    A = _build_oscillator_A!(Matrix{T}(undef, D, D), a_v, ω_v)
    Q = _build_blockdiag_isotropic!(Matrix{T}(undef, D, D), σ²_v)
    b = zeros(T, D)

    x0_v = x0 === nothing ? zeros(T, D) : Vector{T}(collect(x0))
    length(x0_v) == ncomp * 2 ||
        throw(DimensionMismatchError("initial state `x0`", D, length(x0_v)))

    P0_m = if P0 === nothing
        copy(Q)
    else
        P0_c = Matrix{T}(P0)
        _check_blockdiag_isotropic(P0_c, ncomp, "P0")
        P0_c
    end

    # No dynamics inputs — see the type docstring.
    B_m = zeros(T, D, 0)

    return OscillatorStateModel{T,Matrix{T},Vector{T}}(
        a_v,
        ω_v,
        σ²_v,
        A,
        Q,
        b,
        x0_v,
        P0_m,
        B_m,
        fs === nothing ? nothing : T(fs),
        _expand_priors(VMPrior{T}, ω_prior, ncomp),
        _expand_priors(IGPrior{T}, σ²_prior, ncomp),
    )
end

"""
    _check_blockdiag_isotropic(M, ncomp, name)

Verify that `M` is block-diagonal with 2×2 isotropic blocks, i.e. that it has the form
`blockdiag(cᵢ · I₂)`. Throws if not, since the oscillator M-step would silently discard
any other structure.
"""
function _check_blockdiag_isotropic(
    M::AbstractMatrix{T}, ncomp::Int, name::AbstractString
) where {T<:Real}
    D = 2 * ncomp
    size(M) == (D, D) || throw(DimensionMismatchError(name, (D, D), size(M)))
    tol = sqrt(eps(float(real(T)))) * max(one(T), maximum(abs, M))
    for i in 1:D, j in 1:D
        # Only the diagonal may be nonzero, and within a block the two diagonal
        # entries must be equal — that is exactly `blockdiag(cᵢ·I₂)`.
        expected = i == j ? M[2 * ((i - 1) ÷ 2) + 1, 2 * ((i - 1) ÷ 2) + 1] : zero(T)
        abs(M[i, j] - expected) <= tol || throw(
            ArgumentError(
                "$name must be block-diagonal with isotropic 2×2 blocks " *
                "(blockdiag(cᵢ·I₂)) to match the oscillator structure; " *
                "entry [$i, $j] = $(M[i, j]) violates this",
            ),
        )
    end
    return nothing
end

"""
    GaussianStateModel(osc::OscillatorStateModel)

Drop the oscillator structure, returning a plain [`GaussianStateModel`](@ref) with the
same `A`, `Q`, `b`, `x0`, `P0`. Useful for comparing a constrained fit against an
unconstrained one: the returned model's M-step is free to move `A` and `Q` anywhere.
"""
function GaussianStateModel(osc::OscillatorStateModel{T}) where {T}
    return GaussianStateModel{T,Matrix{T},Vector{T}}(;
        A=copy(osc.A),
        Q=copy(osc.Q),
        b=copy(osc.b),
        x0=copy(osc.x0),
        P0=copy(osc.P0),
        B=copy(osc.B),
    )
end

"""
    LinearDynamicalSystem(
        osc::OscillatorStateModel;
        R=1.0,
        C=nothing,
        d=nothing,
        fit_C=false,
        fit_bool=nothing
    )

Wrap an [`OscillatorStateModel`](@ref) in a [`LinearDynamicalSystem`](@ref) with Gaussian
observations.

By default the observation matrix is the canonical Matsuda readout
`C = [1 0 1 0 … 1 0]` — a single channel observing the sum of the oscillators' real
parts — and `C` is held fixed during fitting (`fit_bool[5] = false`), since the
oscillator decomposition is only identified once the readout is pinned.

# Keywords
- `R`: observation noise. Scalar (single channel) or an `obs_dim × obs_dim` matrix.
- `C`: observation matrix, if you want something other than the canonical readout
    (e.g. a multichannel mixing matrix for oscillator component analysis).
- `d`: observation bias. Defaults to zeros.
- `fit_C`: set `true` to let the M-step fit `C` and `d`. Leave `false` unless `C` is
    genuinely unknown — fitting both `C` and the oscillator parameters is only identified
    up to a per-component rotation and scale.
- `fit_bool`: override the whole 6-element fit mask
    `[x0, P0, A&b&B, Q, C&d&D, R]` directly.
"""
function LinearDynamicalSystem(
    osc::OscillatorStateModel{T};
    R=one(T),
    C=nothing,
    d=nothing,
    fit_C::Bool=false,
    fit_bool::Union{Nothing,Vector{Bool}}=nothing,
) where {T}
    return _structured_lds(osc; R=R, C=C, d=d, fit_C=fit_C, fit_bool=fit_bool)
end

# Canonical Matsuda readout: the real part of every oscillator, summed.
function _default_readout_row(osc::OscillatorStateModel{T}) where {T}
    row = zeros(T, 1, 2 * ncomps(osc))
    for i in 1:ncomps(osc)
        row[1, 2i - 1] = one(T)
    end
    return row
end

supports_block_mstep(::OscillatorStateModel) = true

#=============================================================================
M-step

Sufficient statistics, in the notation of somata's `osc.py` (which follows
Shumway & Stoffer):

    A_ss = Σ_t E[x_{t-1} x_{t-1}']   = suf.dyn_xx[1:D, 1:D]
    B_ss = Σ_t E[x_t x_{t-1}']       = transpose(suf.dyn_xy[1:D, 1:D])
    C_ss = Σ_t E[x_t x_t']           = suf.dyn_yy

Note the transpose on `B_ss`: `suf.dyn_xy[p, q] = Σ_t E[x_{t-1}[p] · x_t[q]]`, so
`B_ss[u, v] = suf.dyn_xy[v, u]`.

For a 2×2 block, only two scalar contractions of each statistic matter — the trace and
the antisymmetric off-diagonal difference:

    tr(M) = M₁₁ + M₂₂
    rt(M) = M₂₁ - M₁₂

because the Q-function's dependence on `(a, ω)` for one oscillator collapses to

    (a/σ²)·(cos ω · tr(B_ss) + sin ω · rt(B_ss)) - (a²/2σ²)·tr(A_ss) + const
=============================================================================#

"""
    _osc_block_stats(suf, i, offset) -> (trA, trB, rtB, trC)

The four scalar contractions of the dynamics sufficient statistics needed by oscillator
`i`'s M-step. See the block comment above for the correspondence with somata's
`A`/`B`/`C` and for why only these four numbers are needed.

`offset` is the number of latent coordinates preceding this model in the enclosing state
space — zero for a standalone model, the component's offset inside a
[`CompositeStateModel`](@ref) otherwise.
"""
@inline function _osc_block_stats(
    suf::SufficientStatistics{T}, i::Int, offset::Int
) where {T<:Real}
    p1 = offset + 2i - 1
    p2 = offset + 2i
    dyn_xx = suf.dyn_xx[].mat
    dyn_xy = suf.dyn_xy
    dyn_yy = suf.dyn_yy[].mat

    trA = dyn_xx[p1, p1] + dyn_xx[p2, p2]
    # B_ss[u, v] = dyn_xy[v, u]  ⟹  tr(B) = dyn_xy[p1,p1] + dyn_xy[p2,p2]
    #                                rt(B) = B[2,1] - B[1,2] = dyn_xy[p1,p2] - dyn_xy[p2,p1]
    trB = dyn_xy[p1, p1] + dyn_xy[p2, p2]
    rtB = dyn_xy[p1, p2] - dyn_xy[p2, p1]
    trC = dyn_yy[p1, p1] + dyn_yy[p2, p2]
    return (trA, trB, rtB, trC)
end

"""
    update_A_b!(lds, suf, sws)

Constrained M-step for an [`OscillatorStateModel`](@ref)'s transition matrix.

For each oscillator independently, maximizes the Q-function over `(aᵢ, ωᵢ)` in closed
form. The frequency comes first because the damping update depends on it:

```math
ωᵢ = atan(rt(B),  tr(B))                              (MLE)
ωᵢ = atan(rt(B) + κ sin μ,  tr(B) + κ cos μ)          (MAP under a VMPrior)
aᵢ = (cos ωᵢ · tr(B) + sin ωᵢ · rt(B)) / tr(A)
```

Then rebuilds `A = blockdiag(aᵢ·R(ωᵢ))`. The bias `b` is identically zero for this model
and is not updated. Gated by `lds.fit_bool[3]`.

!!! note "Damping is not clamped"
    `aᵢ` is the unconstrained maximizer, so it may land at or above 1 (a non-stationary
    oscillator) or even go negative. This matches somata, which also leaves it free.

    A negative `aᵢ` arises when a strong [`VMPrior`](@ref) forces `ωᵢ` far from the angle
    the data prefer, making the projection `cos ωᵢ·tr(B) + sin ωᵢ·rt(B)` negative. Since
    `a·R(ω) = |a|·R(ω + π)`, the block is still a valid damped rotation — but at
    `ω + π`, not at the `ωᵢ` stored in the model, so `ωᵢ` no longer reads as the
    component's frequency. Treat a negative `aᵢ` as a signal that the prior and the data
    are in conflict, and either relax `κ` or re-target `μ`.
"""
function update_A_b!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:OscillatorStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[3] || return nothing
    sm = lds.state_model
    _assert_no_dynamics_inputs(sm)
    _update_A_block!(sm, suf, 0)
    return nothing
end

# Offset-aware kernel; see the "Block M-step interface" section of `Somata.jl`.
function _update_A_block!(
    sm::OscillatorStateModel{T}, suf::SufficientStatistics{T}, offset::Int
) where {T<:Real}
    for i in 1:ncomps(sm)
        trA, trB, rtB, _ = _osc_block_stats(suf, i, offset)

        # Rotation frequency: MLE, or MAP by adding the von Mises prior's resultant
        # vector to the data's before taking the angle.
        ω_new = vm_map_angle(sm.ω_prior[i], rtB, trB)

        # Damping given the new frequency. `trA` is a sum of smoothed second moments,
        # so it is zero only in the degenerate case of an identically-zero latent path.
        proj = cos(ω_new) * trB + sin(ω_new) * rtB
        a_new = iszero(trA) ? zero(T) : proj / trA

        sm.ω[i] = ω_new
        sm.a[i] = a_new
    end

    _build_oscillator_A!(sm.A, sm.a, sm.ω)
    return nothing
end

"""
    update_Q!(lds, suf, sws)

Constrained M-step for an [`OscillatorStateModel`](@ref)'s process-noise covariance.

Each oscillator's noise is isotropic over its two coordinates, so the residual sum of
squares is pooled across the real and imaginary parts and the effective sample size is
`2·dyn_n`:

```math
ss  = tr(C) - 2aᵢ(cos ωᵢ · tr(B) + sin ωᵢ · rt(B)) + aᵢ² · tr(A)
σ²ᵢ = ss / (2·dyn_n)                    (MLE)
σ²ᵢ = ig_map(prior, ss, 2·dyn_n)        (MAP under an IGPrior)
```

Then rebuilds `Q = blockdiag(σ²ᵢ·I₂)`. Must run *after* [`update_A_b!`](@ref), which
`mstep!` guarantees — the residual is evaluated at the updated `(aᵢ, ωᵢ)`.
Gated by `lds.fit_bool[4]`.
"""
function update_Q!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:OscillatorStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[4] || return nothing
    _update_Q_block!(lds.state_model, suf, 0)
    return nothing
end

# Offset-aware kernel; see the "Block M-step interface" section of `Somata.jl`.
function _update_Q_block!(
    sm::OscillatorStateModel{T}, suf::SufficientStatistics{T}, offset::Int
) where {T<:Real}
    # Doubled because the two coordinates of each oscillator share one variance.
    n_eff = T(2) * suf.dyn_n

    for i in 1:ncomps(sm)
        trA, trB, rtB, trC = _osc_block_stats(suf, i, offset)
        a_i = sm.a[i]
        ω_i = sm.ω[i]

        ss = trC - T(2) * a_i * (cos(ω_i) * trB + sin(ω_i) * rtB) + a_i^2 * trA
        ss = max(ss, zero(T))   # guard against tiny negative values from cancellation

        prior = sm.σ²_prior[i]
        sm.σ²[i] = prior === nothing ? ss / n_eff : ig_map(prior, ss, n_eff)
    end

    _build_blockdiag_isotropic!(sm.Q, sm.σ²)
    return nothing
end

"""
    update_initial_state_covariance!(lds, suf, sws)

Constrained M-step for an [`OscillatorStateModel`](@ref)'s initial covariance.

`P0` inherits the same block-diagonal isotropic structure as `Q`, so the initial-state
scatter is pooled over each oscillator's two coordinates:

```math
S    = Σₙ E[x₁x₁'] - μ x₀' - x₀ μ' + N x₀x₀',   μ = Σₙ E[x₁]
σ²ᵢ  = tr(S[block i]) / (2N)
P0   = blockdiag(σ²ᵢ·I₂)
```

Only `S`'s diagonal is ever needed — the pooling is a trace — so it is evaluated
entrywise rather than as a full `D × D` scatter. Gated by `lds.fit_bool[2]`.
"""
function update_initial_state_covariance!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:OscillatorStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[2] || return nothing
    _update_P0_block!(lds.state_model, suf, 0)
    return nothing
end

# Offset-aware kernel; see the "Block M-step interface" section of `Somata.jl`.
function _update_P0_block!(
    sm::OscillatorStateModel{T}, suf::SufficientStatistics{T}, offset::Int
) where {T<:Real}
    N = suf.init_n
    # `init_yy` is a raw `Ref{Matrix}`, not a PDMat — a zero-weight regime makes it the
    # zero matrix, which would fail the Cholesky a PDMat wrapper requires.
    init_yy = suf.init_yy[]

    # Diagonal of the initial-state scatter `init_yy - μ x0' - x0 μ' + N x0 x0'`, at the
    # component's own coordinates. Pool each 2×2 block into a single variance, then
    # rebuild block-diagonally; zeroing first keeps the off-diagonal blocks exactly zero
    # across iterations.
    denom = T(2) * N
    fill!(sm.P0, zero(T))
    for i in 1:ncomps(sm)
        σ²_i = zero(T)
        for k in (2i - 1):(2i)
            g = offset + k
            x0_k = sm.x0[k]
            σ²_i += init_yy[g, g] - T(2) * x0_k * suf.init_xy[1, g] + N * x0_k^2
        end
        σ²_i /= denom
        sm.P0[2i - 1, 2i - 1] = σ²_i
        sm.P0[2i, 2i] = σ²_i
    end
    return nothing
end

# The oscillator's `x0` is unconstrained, so the standalone model inherits the generic
# `update_initial_state_mean!`. This kernel is the same update restricted to the
# component's own coordinates, for use inside a `CompositeStateModel`.
function _update_x0_block!(
    sm::OscillatorStateModel{T}, suf::SufficientStatistics{T}, offset::Int
) where {T<:Real}
    inv_n = inv(suf.init_n)
    for k in eachindex(sm.x0)
        sm.x0[k] = suf.init_xy[1, offset + k] * inv_n
    end
    return nothing
end

"""
    _state_logprior(lds, suf, sws)

Log-prior contribution of an [`OscillatorStateModel`](@ref): the von Mises term for each
oscillator's frequency plus the inverse-gamma term for each variance. Keeps the ELBO
equal to the MAP objective the M-step maximizes, so it stays monotone under priors.
"""
function _state_logprior(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:OscillatorStateModel{T},O<:AbstractObservationModel{T}}
    return _state_logprior_block(lds.state_model, suf)
end

function _state_logprior_block(
    sm::OscillatorStateModel{T}, suf::SufficientStatistics{T}
) where {T<:Real}
    # Same effective sample size `update_Q!` uses, so the reported prior term matches
    # the objective the M-step maximized.
    n_eff = T(2) * suf.dyn_n
    total = zero(T)
    for i in 1:ncomps(sm)
        ωp = sm.ω_prior[i]
        if ωp !== nothing
            total += vm_logprior_term(sm.ω[i], ωp)
        end
        σp = sm.σ²_prior[i]
        if σp !== nothing
            total += ig_logprior_term(sm.σ²[i], σp, n_eff)
        end
    end
    return total
end

#=============================================================================
Theoretical spectra (Matsuda & Komaki 2017, §3)

Each Matsuda oscillator has a closed-form power spectral density, which is far cheaper
and less noisy than estimating one from a simulated realization. Used for model
inspection: overlay these on a multitaper estimate of the data to see which band each
component captured.
=============================================================================#

"""
    _matsuda_spectral_coeffs(a, ω, σ²) -> (v, bcoef)

Intermediate coefficients of the Matsuda oscillator's closed-form spectrum. The
oscillator's real part is an ARMA(2,1) process; `bcoef` is its MA coefficient and `v` the
corresponding innovation variance, so that the PSD is

```math
h(z) = 2v · |1 + bcoef·z|² / |1 - 2a cos ω·z + a²z²|²,   z = exp(i·2πf/fs)
```
"""
function _matsuda_spectral_coeffs(a::T, ω::T, σ²::T) where {T<:Real}
    cosω = cos(ω)
    # Guard the degenerate cases where the ARMA(2,1) reduction is singular:
    # a = 0 (no dynamics), a = 1 (undamped), or cos ω = 0 (exactly Nyquist/4).
    denom = a * (a^2 - one(T)) * cosω
    iszero(denom) && return (σ², zero(T))

    α = (one(T) - T(2) * a^2 * cosω^2 + a^4 * cos(T(2) * ω)) / denom
    disc = (α - T(2) * a * cosω)^2 - T(4)
    # `disc < 0` means no real spectral factorization; fall back to the pure AR(2) form.
    disc < zero(T) && return (σ², zero(T))

    bcoef = (α - T(2) * a * cosω + sqrt(disc)) / T(2)
    iszero(bcoef) && return (σ², zero(T))
    v = -σ² * a * cosω / bcoef
    return (v, bcoef)
end

"""
    theoretical_spectrum(osc; fs=nothing, nfreq=4097) -> (f_hz, h)

Closed-form one-sided power spectral density of each oscillator in `osc`
(Matsuda & Komaki 2017).

Returns the frequency grid `f_hz` (length `nfreq`, spanning 0 Hz to the Nyquist
frequency `fs/2`) and a `nfreq × ncomp` matrix `h` whose column `i` is oscillator `i`'s
PSD. Sum the columns for the total latent spectrum; add `2R` for the observed spectrum
including observation noise.

Spectra are normalized per time point but *not* by the sampling frequency, matching
somata's convention so the values line up with its multitaper estimates.

# Keywords
- `fs`: sampling frequency in Hz. Defaults to `osc.fs`; if that is also unset, falls back
    to `1.0` and **warns**, because the grid is then in cycles/sample (Nyquist `0.5`)
    rather than in hertz. Pass `fs` explicitly to silence it — including `fs=1.0` when a
    normalized-frequency axis is what you want.
- `nfreq`: number of points on the frequency grid.

# Example
```julia
osc = OscillatorStateModel(; a=[0.99], freq=[10.0], σ²=[1.0], fs=100.0)
f, h = theoretical_spectrum(osc)
f[argmax(h[:, 1])]   # ≈ 10.0 Hz
```
"""
function theoretical_spectrum(
    osc::OscillatorStateModel{T}; fs=nothing, nfreq::Int=4097
) where {T}
    nfreq > 1 || throw(ArgumentError("`nfreq` must be at least 2, got $nfreq"))

    # `fs` defaults to the model's, then to 1.0. The `fs === nothing` test — rather than
    # checking the resolved value against 1.0 — is what keeps the warning off callers who
    # deliberately passed a sampling frequency (including `fs=1.0`) for an `fs`-less model.
    if fs === nothing && osc.fs === nothing
        @warn "`OscillatorStateModel` has no `fs`, so `theoretical_spectrum` is using " *
            "fs = 1.0: the returned grid is in cycles/sample (Nyquist 0.5), not hertz. " *
            "Pass `fs=` to set the sampling frequency, or `fs=1.0` to silence this."
    end
    fs_T = T(something(fs, osc.fs, 1.0))

    f_hz = collect(range(zero(T), fs_T / 2; length=nfreq))
    # Per-oscillator coefficients as rows, so broadcasting them against the length-`nfreq`
    # column `z` fills the whole `nfreq × ncomp` result in one fused pass.
    v, bcoef, two_a_cos, a² = _matsuda_spectral_rows(osc)
    z = cis.(T(2) * T(π) .* f_hz ./ fs_T)

    h = @. T(2) * v * abs2(one(T) + bcoef * z) / abs2(one(T) - two_a_cos * z + a² * z^2)
    return f_hz, h
end

"""
    _matsuda_spectral_rows(osc) -> (v, bcoef, two_a_cos, a²)

The per-oscillator spectral coefficients of `osc`, each shaped `1 × ncomp`.

Row vectors so that broadcasting against a length-`nfreq` frequency column produces the
`nfreq × ncomp` spectrum (or phase) matrix directly, without a nested loop.
"""
function _matsuda_spectral_rows(osc::OscillatorStateModel{T}) where {T}
    coeffs = _matsuda_spectral_coeffs.(osc.a, osc.ω, osc.σ²)
    v = permutedims(first.(coeffs))
    bcoef = permutedims(last.(coeffs))
    two_a_cos = permutedims(T(2) .* osc.a .* cos.(osc.ω))
    a² = permutedims(osc.a .^ 2)
    return v, bcoef, two_a_cos, a²
end

"""
    theoretical_phase(osc; nfreq=4097) -> (rads, phase)

Phase response of each oscillator's spectral factor, evaluated on `nfreq` points over
`[-π, π]` in radians per sample.

Returns the angular grid `rads` and a `nfreq × ncomp` matrix of phases in radians. The
phase of the complex spectral factor
`(1 + bcoef·z) / (1 - 2a cos ω·z + a²z²)` at `z = exp(-i·rad)`.
"""
function theoretical_phase(osc::OscillatorStateModel{T}; nfreq::Int=4097) where {T}
    nfreq > 1 || throw(ArgumentError("`nfreq` must be at least 2, got $nfreq"))
    rads = collect(range(-T(π), T(π); length=nfreq))
    _, bcoef, two_a_cos, a² = _matsuda_spectral_rows(osc)
    z = cis.(.-rads)

    # `angle` is `atan(imag, real)` applied to a single value, so the complex quotient
    # fuses into one pass and never materialises an `nfreq × ncomp` complex array.
    phase = @. angle((one(T) + bcoef * z) / (one(T) - two_a_cos * z + a² * z^2))
    return rads, phase
end

#=============================================================================
Display
=============================================================================#

function Base.show(io::IO, osc::OscillatorStateModel; gap="")
    ncomp = length(osc.a)

    println(io, gap, "Oscillator State Model:")
    println(io, gap, "-----------------------")
    println(io, gap, " Oscillators: $ncomp  (latent_dim = $(2 * ncomp))")

    if ncomp > 4
        println(io, gap, " Oscillator Parameters:")
        println(io, gap, "  size(a)  = ($ncomp,)")
        println(io, gap, "  size(ω)  = ($ncomp,)")
        println(io, gap, "  size(σ²) = ($ncomp,)")
    else
        println(io, gap, " Oscillator Parameters:")
        println(io, gap, "  a  = $(round.(osc.a, sigdigits=4))")
        if osc.fs === nothing
            println(io, gap, "  ω  = $(round.(osc.ω, sigdigits=3))   # rad/sample")
        else
            println(io, gap, "  ω  = $(round.(osc.ω, sigdigits=3))   # rad/sample")
            println(
                io, gap, "  f  = $(round.(rad_to_hz.(osc.ω, osc.fs), sigdigits=3))   # Hz"
            )
        end
        println(io, gap, "  σ² = $(round.(osc.σ², sigdigits=3))")
    end

    println(io, gap, "  fs = $(osc.fs === nothing ? "not set" : round(osc.fs, digits=3))")

    println(io, gap, " Initial State:")
    if ncomp > 4
        println(io, gap, "  size(x0) = ($(length(osc.x0)),)")
        println(io, gap, "  size(P0) = ($(size(osc.P0,1)), $(size(osc.P0,2)))")
    else
        println(io, gap, "  x0 = $(round.(osc.x0, digits=2))")
        println(io, gap, "  P0 = $(round.(diag(osc.P0), sigdigits=3))   # diagonal")
    end

    nvm = count(!isnothing, osc.ω_prior)
    nig = count(!isnothing, osc.σ²_prior)
    if nvm > 0 || nig > 0
        println(io, gap, " Priors:")
        nvm > 0 && println(io, gap, "  VMPrior on ω  for $nvm/$ncomp oscillator(s)")
        nig > 0 && println(io, gap, "  IGPrior on σ² for $nig/$ncomp oscillator(s)")
    end

    println(io, gap, " Dynamics input:")
    println(io, gap, "  size(B)  = ($(size(osc.B,1)), $(size(osc.B,2)))")

    return nothing
end
