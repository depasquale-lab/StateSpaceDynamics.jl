#=============================================================================
Autoregressive (AR) state model.

A structured `AbstractLinearGaussianStateModel` in which each component is a univariate
AR(p) process written in companion (state-space) form. For a single AR(p) component with
coefficients `φ = (φ₁, …, φ_p)` and innovation variance `σ²`:

    A = [φ₁ φ₂ ⋯ φ_p ]      Q = [σ²  0 ⋯ 0]
        [ 1  0  ⋯  0  ]          [ 0  0 ⋯ 0]
        [ 0  1  ⋯  0  ]          [ ⋮        ]
        [       ⋱     ]          [ 0  0 ⋯ 0]

so that `xₜ[1] = Σⱼ φⱼ·xₜ₋₁[j] + εₜ` and the remaining coordinates are a shift register
holding the lagged values. Multiple components of possibly different orders are stacked
block-diagonally. Ported from `somata/basic_models/arn.py`.

!!! warning "Q is regularized"
    The companion form's `Q` is rank 1 per component — only the innovation coordinate is
    stochastic, the shift register being deterministic. The package's information-form
    smoother Cholesky-factorizes `Q`, so a singular `Q` cannot be used directly (unlike
    somata, whose covariance-form Kalman filter tolerates it). This model therefore keeps
    a small positive floor `q_floor` on the deterministic diagonal entries; see
    [`AutoRegressiveStateModel`](@ref). The same applies to `P0`.
=============================================================================#

"""
    AutoRegressiveStateModel{T<:Real, M<:AbstractMatrix{T}, V<:AbstractVector{T}}

State model for a bank of independent univariate AR(p) processes in companion form — a
structured special case of [`GaussianStateModel`](@ref).

Component `i` has order `pᵢ` and occupies `pᵢ` consecutive latent dimensions, so
`latent_dim = Σᵢ pᵢ`. The first coordinate of each block is the process value; the rest
are its lags. The bias `b` is identically zero and never fit.

Because this is an `AbstractLinearGaussianStateModel`, it reuses the package's
block-tridiagonal smoother, sufficient statistics, ELBO and `fit!` unchanged; only the
`A`, `Q`, `x0` and `P0` M-step updates are specialized to preserve the companion
structure.

# Autoregressive parameters
- `order::Vector{Int}`: AR order of each component.
- `coeff::Vector{V}`: AR coefficients of each component; `coeff[i]` has length
    `order[i]`, ordered from lag 1 to lag `pᵢ`.
- `σ²::V`: innovation variance of each component (length `ncomp`).

# Linear-Gaussian fields (derived from the parameters above; kept in sync by the M-step)
- `A::M`: transition matrix (`latent_dim × latent_dim`), block-diagonal companion form.
- `Q::M`: process noise covariance. `σ²ᵢ` on each component's innovation coordinate and
    `q_floor` on the deterministic shift-register coordinates.
- `b::V`: bias, identically `zeros(latent_dim)`.
- `x0::V`: initial state mean. Only each component's leading coordinate is fit; the
    lag coordinates stay zero.
- `P0::M`: initial state covariance, diagonal with the fitted variance on each
    component's leading coordinate and `q_floor` elsewhere.
- `B::M`: always a zero-column `latent_dim × 0` matrix. Dynamics inputs are not supported
    for this model — see the note below.

# Regularization
- `q_floor::T`: strictly positive value placed on the deterministic diagonal entries of
    `Q` and `P0` so both stay positive definite for the information-form smoother.
    Defaults to `1e-4 · min(σ²)` as set at construction. This is a *deviation from
    somata*, which permits a singular `Q`.

    The floor does **not** meaningfully perturb the fit: sweeping it from `1e-10` to
    `1e-2` on an AR(2) recovery problem leaves the estimated coefficients, `σ²` and `R`
    unchanged to four decimal places. What it does control is the *conditioning* of
    `Q`, and hence of the reported ELBO. The lag coordinates' residual is
    analytically zero, so the ELBO's `tr(Q⁻¹S)` term divides smoother round-off by
    `q_floor`: at `1e-8` that amplification makes the ELBO visibly non-monotone
    (relative dips of ~1e-2), while at `1e-4` it is monotone to ~1e-7. Keep
    `q_floor` around `1e-4·σ²`; shrink it only if you need the transition matrix to be
    a closer match to the exact companion form and can tolerate a noisier ELBO.

# Priors
- `σ²_prior::Vector{Union{Nothing,IGPrior{T}}}`: optional per-component inverse-gamma
    prior on the innovation variance. There is no prior on the AR coefficients — the
    coefficient update is an unregularized least-squares solve, matching somata.

!!! note "Dynamics inputs are not supported"
    `B` is always zero-column. The closed-form M-step derives the coefficients and `σ²`
    from a residual that assumes `b ≡ 0` and `B ≡ 0`; with a nonzero `B u` term those
    updates would no longer maximize the Q-function and the ELBO would stop being
    monotone. somata has no input support either. If you need exogenous drive, use a
    plain [`GaussianStateModel`](@ref) (optionally initialized via
    `GaussianStateModel(ar)`), which fits `[A b B]` jointly.

# Examples
```julia
using StateSpaceDynamics, StateSpaceDynamics.Somata

# A single AR(2) process
ar = AutoRegressiveStateModel(; coeff=[0.5, -0.3], σ²=1.0)

# Two components: an AR(2) and an AR(1)
ar = AutoRegressiveStateModel(; coeff=[[0.5, -0.3], [0.9]], σ²=[1.0, 2.0])

lds = LinearDynamicalSystem(ar; R=0.1)
x, y = rand(lds, 2000)
elbos = fit!(lds, y)
```

See also [`OscillatorStateModel`](@ref), [`IGPrior`](@ref).
"""
mutable struct AutoRegressiveStateModel{
    T<:Real,M<:AbstractMatrix{T},V<:AbstractVector{T}
} <: AbstractLinearGaussianStateModel{T}
    order::Vector{Int}
    coeff::Vector{V}
    σ²::V
    A::M
    Q::M
    b::V
    x0::V
    P0::M
    B::M
    q_floor::T
    σ²_prior::Vector{Union{Nothing,IGPrior{T}}}
end

ncomps(sm::AutoRegressiveStateModel) = length(sm.order)

# One companion block of `A` per component, with `Q` diagonal, so `Q⁻¹A` is
# block-diagonal with the components' orders as block sizes.
state_block_sizes(sm::AutoRegressiveStateModel) = collect(Int, sm.order)

"""
    _ar_block_range(order, i) -> UnitRange{Int}

Latent-state indices occupied by AR component `i`.
"""
@inline function _ar_block_range(order::AbstractVector{Int}, i::Int)
    offset = 0
    for k in 1:(i - 1)
        offset += order[k]
    end
    return (offset + 1):(offset + order[i])
end

"""
    _build_ar_A!(A, order, coeff)

Overwrite `A` with the block-diagonal companion matrix: each block has the component's
coefficients along its first row and a shifted identity below.
"""
function _build_ar_A!(
    A::AbstractMatrix{T},
    order::AbstractVector{Int},
    coeff::AbstractVector{<:AbstractVector{T}},
) where {T<:Real}
    fill!(A, zero(T))
    for i in eachindex(order)
        r = _ar_block_range(order, i)
        p = order[i]
        φ = coeff[i]
        for j in 1:p
            A[r[1], r[j]] = φ[j]
        end
        # Shift register: x_t[k] = x_{t-1}[k-1] for k = 2..p
        for k in 2:p
            A[r[k], r[k - 1]] = one(T)
        end
    end
    return A
end

"""
    _build_ar_Q!(Q, order, σ², q_floor)

Overwrite `Q` with the regularized companion noise covariance: `σ²ᵢ` on each component's
innovation coordinate and `q_floor` on the deterministic lag coordinates.
"""
function _build_ar_Q!(
    Q::AbstractMatrix{T}, order::AbstractVector{Int}, σ²::AbstractVector{T}, q_floor::T
) where {T<:Real}
    fill!(Q, zero(T))
    for i in eachindex(order)
        r = _ar_block_range(order, i)
        Q[r[1], r[1]] = σ²[i]
        for k in 2:order[i]
            Q[r[k], r[k]] = q_floor
        end
    end
    return Q
end

"""
    AutoRegressiveStateModel(;
        coeff,
        σ²,
        x0=nothing,
        P0=nothing,
        q_floor=nothing,
        σ²_prior=nothing
    )

Construct an [`AutoRegressiveStateModel`](@ref) from AR parameters.

# Keywords
- `coeff`: AR coefficients. Either a flat vector of numbers (a single component, whose
    order is the vector's length) or a vector of vectors (one per component, orders may
    differ). Ordered from lag 1 upward.
- `σ²`: innovation variance(s). Scalar or vector; must match the number of components.
- `x0`: initial state mean (length `Σ orderᵢ`). Defaults to zeros.
- `P0`: initial state covariance. Defaults to `Q`. Must be diagonal to be consistent
    with the constrained M-step; this is checked.
- `q_floor`: positive floor on the deterministic diagonal entries of `Q` and `P0`, needed
    to keep both positive definite. Defaults to `1e-4 · min(σ²)`, which keeps `Q`
    well conditioned without perturbing the fit. See the type docstring for the
    trade-off.
- `σ²_prior`: `nothing`, a single [`IGPrior`](@ref) applied to every component, or a
    per-component vector (entries may be `nothing`).
"""
function AutoRegressiveStateModel(;
    coeff, σ², x0=nothing, P0=nothing, q_floor=nothing, σ²_prior=nothing
)
    _license_notice_once()
    coeff_list = _as_coeff_list(coeff)
    isempty(coeff_list) &&
        throw(ArgumentError("`coeff` must specify at least one AR component"))
    σ²_raw = collect(float.(_aslist(σ²)))
    T = promote_type(eltype(σ²_raw), eltype(eltype(coeff_list)), _param_eltype(q_floor))

    coeff_v = [Vector{T}(c) for c in coeff_list]
    σ²_v = Vector{T}(σ²_raw)
    order = [length(c) for c in coeff_v]

    ncomp = length(coeff_v)
    length(σ²_v) == ncomp ||
        throw(DimensionMismatchError("innovation variances `σ²`", ncomp, length(σ²_v)))
    all(>(0), order) || throw(ArgumentError("every AR component must have order ≥ 1"))
    all(>(zero(T)), σ²_v) ||
        throw(ArgumentError("innovation variances `σ²` must be strictly positive"))

    # Scale the SPD floor to the smallest innovation variance so `cond(Q) ≈ 1e4`
    # regardless of the units the data happen to be in.
    q_floor_T = q_floor === nothing ? T(1e-4) * minimum(σ²_v) : T(q_floor)
    q_floor_T > zero(T) || throw(
        ArgumentError(
            "`q_floor` must be strictly positive so Q and P0 stay positive definite " *
            "for the information-form smoother; got $q_floor",
        ),
    )

    D = sum(order)
    A = _build_ar_A!(Matrix{T}(undef, D, D), order, coeff_v)
    Q = _build_ar_Q!(Matrix{T}(undef, D, D), order, σ²_v, q_floor_T)
    b = zeros(T, D)

    x0_v = x0 === nothing ? zeros(T, D) : Vector{T}(collect(x0))
    length(x0_v) == D ||
        throw(DimensionMismatchError("initial state `x0`", D, length(x0_v)))

    P0_m = if P0 === nothing
        copy(Q)
    else
        P0_c = Matrix{T}(P0)
        size(P0_c) == (D, D) || throw(DimensionMismatchError("P0", (D, D), size(P0_c)))
        isdiag(P0_c) || throw(
            ArgumentError(
                "P0 must be diagonal to match the autoregressive structure " *
                "(the constrained M-step only fits one variance per component)",
            ),
        )
        P0_c
    end

    # No dynamics inputs — see the type docstring.
    B_m = zeros(T, D, 0)

    return AutoRegressiveStateModel{T,Matrix{T},Vector{T}}(
        order,
        coeff_v,
        σ²_v,
        A,
        Q,
        b,
        x0_v,
        P0_m,
        B_m,
        q_floor_T,
        _expand_priors(IGPrior{T}, σ²_prior, ncomp),
    )
end

# `coeff` may be a flat list of numbers (one component) or a list of lists (several).
_as_coeff_list(c::Number) = [[c]]
_as_coeff_list(c::AbstractVector{<:Number}) = [collect(float.(c))]
_as_coeff_list(c) = [collect(float.(ci)) for ci in c]

"""
    GaussianStateModel(ar::AutoRegressiveStateModel)

Drop the autoregressive structure, returning a plain [`GaussianStateModel`](@ref) with
the same `A`, `Q`, `b`, `x0`, `P0`. Note the returned `Q` retains the `q_floor` entries,
since a genuinely singular `Q` cannot be smoothed by this package.
"""
function GaussianStateModel(ar::AutoRegressiveStateModel{T}) where {T}
    return GaussianStateModel{T,Matrix{T},Vector{T}}(;
        A=copy(ar.A),
        Q=copy(ar.Q),
        b=copy(ar.b),
        x0=copy(ar.x0),
        P0=copy(ar.P0),
        B=copy(ar.B),
    )
end

"""
    LinearDynamicalSystem(
        ar::AutoRegressiveStateModel;
        R=1.0,
        C=nothing,
        d=nothing,
        fit_C=false,
        fit_bool=nothing
    )

Wrap an [`AutoRegressiveStateModel`](@ref) in a [`LinearDynamicalSystem`](@ref) with
Gaussian observations.

By default the observation matrix picks out the leading (non-lagged) coordinate of every
component and sums them into a single channel, and is held fixed during fitting
(`fit_bool[5] = false`) — observing a lag coordinate as well would be redundant, and the
decomposition is only identified once the readout is pinned.

# Keywords
- `R`: observation noise. Scalar (single channel) or an `obs_dim × obs_dim` matrix.
- `C`: observation matrix, if you want something other than the default readout.
- `d`: observation bias. Defaults to zeros.
- `fit_C`: set `true` to let the M-step fit `C` and `d`.
- `fit_bool`: override the whole 6-element fit mask
    `[x0, P0, A&b&B, Q, C&d&D, R]` directly.
"""
function LinearDynamicalSystem(
    ar::AutoRegressiveStateModel{T};
    R=one(T),
    C=nothing,
    d=nothing,
    fit_C::Bool=false,
    fit_bool::Union{Nothing,Vector{Bool}}=nothing,
) where {T}
    return _structured_lds(ar; R=R, C=C, d=d, fit_C=fit_C, fit_bool=fit_bool)
end

# Default readout: the leading (non-lagged) coordinate of every component, summed.
function _default_readout_row(ar::AutoRegressiveStateModel{T}) where {T}
    row = zeros(T, 1, sum(ar.order))
    for i in 1:ncomps(ar)
        row[1, first(_ar_block_range(ar.order, i))] = one(T)
    end
    return row
end

supports_block_mstep(::AutoRegressiveStateModel) = true

#=============================================================================
M-step

Using the same sufficient-statistic correspondence documented in
`oscillator_state.jl`:

    A_ss = Σ_t E[x_{t-1} x_{t-1}']   = suf.dyn_xx[1:D, 1:D]
    B_ss = Σ_t E[x_t x_{t-1}']       = transpose(suf.dyn_xy[1:D, 1:D])
    C_ss = Σ_t E[x_t x_t']           = suf.dyn_yy

For an AR component only the *first* row of `B_ss` and `C_ss` is needed, because the
shift-register rows of `A` are fixed constants and contribute nothing to maximize.
=============================================================================#

"""
    update_A_b!(lds, suf, sws)

Constrained M-step for an [`AutoRegressiveStateModel`](@ref)'s transition matrix.

For each component independently, the AR coefficients are the least-squares solution of
the Yule–Walker-style normal equations built from the smoothed second moments:

```math
φᵢ = A_ss[block]⁻¹ · B_ss[block][1, :]
```

solved via Cholesky (falling back to a pivoted QR if the smoothed moment matrix is
numerically singular, which can happen early in EM at high order). Then rebuilds the
companion `A`. There is no prior on the coefficients, matching somata. The bias `b` is
identically zero for this model and is not updated. Gated by `lds.fit_bool[3]`.
"""
function update_A_b!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:AutoRegressiveStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[3] || return nothing
    sm = lds.state_model
    _assert_no_dynamics_inputs(sm)
    _update_A_block!(sm, suf, 0)
    return nothing
end

# Offset-aware kernel; see the "Block M-step interface" section of `Somata.jl`.
function _update_A_block!(
    sm::AutoRegressiveStateModel{T}, suf::SufficientStatistics{T}, offset::Int
) where {T<:Real}
    dyn_xx = suf.dyn_xx[].mat
    dyn_xy = suf.dyn_xy

    for i in 1:ncomps(sm)
        r = offset .+ _ar_block_range(sm.order, i)
        # A_ss for this block, and the RHS B_ss[1, :]. Recall
        # `B_ss[u, v] = dyn_xy[v, u]`, so `B_ss[1, :] = dyn_xy[r, r[1]]`.
        Ablk = Symmetric(dyn_xx[r, r])
        rhs = dyn_xy[r, r[1]]

        F = cholesky(Ablk; check=false)
        sm.coeff[i] .= issuccess(F) ? (F \ rhs) : (qr(Matrix(Ablk), ColumnNorm()) \ rhs)
    end

    _build_ar_A!(sm.A, sm.order, sm.coeff)
    return nothing
end

"""
    update_Q!(lds, suf, sws)

Constrained M-step for an [`AutoRegressiveStateModel`](@ref)'s innovation variances.

Each component has a single scalar innovation variance, whose residual sum of squares is

```math
ss  = C_ss[1,1] - 2·B_ss[1,:]ᵀφᵢ + φᵢᵀ A_ss φᵢ
σ²ᵢ = ss / dyn_n                  (MLE)
σ²ᵢ = ig_map(prior, ss, dyn_n)    (MAP under an IGPrior)
```

Unlike the oscillator there is no factor of two — an AR component drives a single noise
process, not a pair. Then rebuilds `Q`, restoring `q_floor` on the deterministic lag
coordinates. Must run *after* [`update_A_b!`](@ref), which `mstep!` guarantees.
Gated by `lds.fit_bool[4]`.
"""
function update_Q!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:AutoRegressiveStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[4] || return nothing
    _update_Q_block!(lds.state_model, suf, 0)
    return nothing
end

# Offset-aware kernel; see the "Block M-step interface" section of `Somata.jl`.
function _update_Q_block!(
    sm::AutoRegressiveStateModel{T}, suf::SufficientStatistics{T}, offset::Int
) where {T<:Real}
    dyn_xx = suf.dyn_xx[].mat
    dyn_xy = suf.dyn_xy
    dyn_yy = suf.dyn_yy[].mat
    n = suf.dyn_n

    for i in 1:ncomps(sm)
        r = offset .+ _ar_block_range(sm.order, i)
        φ = sm.coeff[i]
        Ablk = view(dyn_xx, r, r)
        rhs = view(dyn_xy, r, r[1])

        ss = dyn_yy[r[1], r[1]] - T(2) * dot(rhs, φ) + dot(φ, Ablk, φ)
        ss = max(ss, zero(T))   # guard against tiny negative values from cancellation

        prior = sm.σ²_prior[i]
        sm.σ²[i] = prior === nothing ? ss / n : ig_map(prior, ss, n)
    end

    _build_ar_Q!(sm.Q, sm.order, sm.σ², sm.q_floor)
    return nothing
end

"""
    update_initial_state_mean!(lds, suf)

Constrained M-step for an [`AutoRegressiveStateModel`](@ref)'s initial state mean.

Only the leading coordinate of each component carries an independent mean; the lag
coordinates are, by construction, earlier values of the same process and are pinned to
zero (matching somata's `_m_update_mu0`). Gated by `lds.fit_bool[1]`.
"""
function update_initial_state_mean!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}
) where {T<:Real,S<:AutoRegressiveStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[1] || return nothing
    _update_x0_block!(lds.state_model, suf, 0)
    return nothing
end

# Offset-aware kernel; see the "Block M-step interface" section of `Somata.jl`.
function _update_x0_block!(
    sm::AutoRegressiveStateModel{T}, suf::SufficientStatistics{T}, offset::Int
) where {T<:Real}
    inv_n = inv(suf.init_n)

    fill!(sm.x0, zero(T))
    for i in 1:ncomps(sm)
        lead = first(_ar_block_range(sm.order, i))
        sm.x0[lead] = suf.init_xy[1, offset + lead] * inv_n
    end
    return nothing
end

"""
    update_initial_state_covariance!(lds, suf, sws)

Constrained M-step for an [`AutoRegressiveStateModel`](@ref)'s initial covariance.

Mirrors [`update_initial_state_mean!`](@ref): one variance is fit per component, on its
leading coordinate, from that coordinate's initial-state scatter

```math
S[k,k] = Σₙ E[x₁[k]²] - 2·x₀[k]·Σₙ E[x₁[k]] + N·x₀[k]²
```

The remaining diagonal entries are held at `q_floor` so `P0` stays positive definite, and
all off-diagonal entries are zero. Gated by `lds.fit_bool[2]`.
"""
function update_initial_state_covariance!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:AutoRegressiveStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[2] || return nothing
    _update_P0_block!(lds.state_model, suf, 0)
    return nothing
end

# Offset-aware kernel; see the "Block M-step interface" section of `Somata.jl`.
function _update_P0_block!(
    sm::AutoRegressiveStateModel{T}, suf::SufficientStatistics{T}, offset::Int
) where {T<:Real}
    N = suf.init_n
    # Raw `Ref{Matrix}`, not a PDMat; see `_update_P0_block!` in `oscillator_state.jl`.
    init_yy = suf.init_yy[]

    fill!(sm.P0, zero(T))
    for i in 1:ncomps(sm)
        r = _ar_block_range(sm.order, i)
        lead = first(r)
        g = offset + lead
        x0_k = sm.x0[lead]
        μ_k = suf.init_xy[1, g]
        s = init_yy[g, g] - T(2) * x0_k * μ_k + N * x0_k^2
        sm.P0[lead, lead] = max(s / N, sm.q_floor)
        for k in 2:length(r)
            sm.P0[r[k], r[k]] = sm.q_floor
        end
    end
    return nothing
end

"""
    _state_logprior(lds, suf, sws)

Log-prior contribution of an [`AutoRegressiveStateModel`](@ref): the inverse-gamma term
for each component's innovation variance. There is no prior on the AR coefficients, so
that is the only contribution.
"""
function _state_logprior(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:AutoRegressiveStateModel{T},O<:AbstractObservationModel{T}}
    return _state_logprior_block(lds.state_model, suf)
end

function _state_logprior_block(
    sm::AutoRegressiveStateModel{T}, suf::SufficientStatistics{T}
) where {T<:Real}
    total = zero(T)
    for i in 1:ncomps(sm)
        prior = sm.σ²_prior[i]
        if prior !== nothing
            total += ig_logprior_term(sm.σ²[i], prior, suf.dyn_n)
        end
    end
    return total
end

#=============================================================================
Display
=============================================================================#

function Base.show(io::IO, ar::AutoRegressiveStateModel; gap="")
    ncomp = length(ar.order)

    println(io, gap, "Autoregressive State Model:")
    println(io, gap, "---------------------------")
    println(io, gap, " Components: $ncomp  (latent_dim = $(sum(ar.order)))")
    println(io, gap, " Autoregressive Parameters:")
    println(io, gap, "  order = $(ar.order)")

    if ncomp > 4
        println(io, gap, "  size(coeff) = ($ncomp,) of lengths $(ar.order)")
        println(io, gap, "  size(σ²)    = ($ncomp,)")
    else
        for i in 1:ncomp
            println(io, gap, "  coeff[$i] = $(round.(ar.coeff[i], sigdigits=3))")
        end
        println(io, gap, "  σ²    = $(round.(ar.σ², sigdigits=3))")
    end

    println(io, gap, " Initial State:")
    if sum(ar.order) > 4
        println(io, gap, "  size(x0) = ($(length(ar.x0)),)")
        println(io, gap, "  size(P0) = ($(size(ar.P0,1)), $(size(ar.P0,2)))")
    else
        println(io, gap, "  x0 = $(round.(ar.x0, digits=2))")
        println(io, gap, "  P0 = $(round.(diag(ar.P0), sigdigits=3))   # diagonal")
    end

    println(io, gap, " Regularization:")
    println(io, gap, "  q_floor = $(ar.q_floor)   # SPD floor on lag coordinates")

    nig = count(!isnothing, ar.σ²_prior)
    if nig > 0
        println(io, gap, " Priors:")
        println(io, gap, "  IGPrior on σ² for $nig/$ncomp component(s)")
    end

    println(io, gap, " Dynamics input:")
    println(io, gap, "  size(B)  = ($(size(ar.B,1)), $(size(ar.B,2)))")

    return nothing
end
