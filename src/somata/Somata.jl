"""
    StateSpaceDynamics.Somata

Structured latent-state models ported from [somata](https://github.com/mh105/somata), the
Python state-space toolbox from the Purdon lab at Stanford University:

- [`OscillatorStateModel`](@ref) — a bank of Matsuda oscillators, from
    `somata/basic_models/osc.py`.
- [`AutoRegressiveStateModel`](@ref) — univariate AR(p) processes in companion form, from
    `somata/basic_models/arn.py`.
- [`CompositeStateModel`](@ref) — an additive stack of the two, for decomposing a signal
    into rhythmic oscillator components *plus* a broadband autoregressive background:
    `osc + ar`.

Both structured models are constrained special cases of
[`GaussianStateModel`](@ref StateSpaceDynamics.GaussianStateModel): they subtype
[`AbstractLinearGaussianStateModel`](@ref StateSpaceDynamics.AbstractLinearGaussianStateModel),
so they inherit the parent package's block-tridiagonal smoother, sufficient-statistic
aggregation, ELBO and `fit!` untouched. What they add is a *constrained M-step* — closed-form
updates that keep `A` and `Q` inside the model's structural family instead of letting EM
move them freely.

This submodule is **opt-in**: `using StateSpaceDynamics` exports only the name `Somata`,
not its contents, so names like `ncomps`, `hz_to_rad` and `theoretical_spectrum` stay out
of the namespace of users who never touch these models. Reach them either qualified,

```julia
using StateSpaceDynamics
osc = Somata.OscillatorStateModel(; a=[0.99], freq=[10.0], σ²=[1.0], fs=100.0)
```

or by importing the submodule as well:

```julia
using StateSpaceDynamics          # LinearDynamicalSystem, fit!, smooth, IGPrior, ...
using StateSpaceDynamics.Somata   # OscillatorStateModel, theoretical_spectrum, ...
```

Both `using` lines are needed for a full workflow: the model *types* live here, but
`LinearDynamicalSystem`, `fit!`, `smooth`, `loglikelihood` and the priors
([`IGPrior`](@ref StateSpaceDynamics.IGPrior),
[`VMPrior`](@ref StateSpaceDynamics.VMPrior)) are all exported by the parent.

The scalar priors these models use, [`IGPrior`](@ref StateSpaceDynamics.IGPrior) and
[`VMPrior`](@ref StateSpaceDynamics.VMPrior), live in the parent's `stats/priors.jl`
next to `IWPrior` and `MNPrior` so that all priors stay discoverable in one place.

# Provenance
Matsuda, T. & Komaki, F. (2017). "Time Series Decomposition into Oscillation Components
and Phase Estimation." *Neural Computation* 29(2), 332–367.
https://doi.org/10.1162/NECO_a_00916

# License notice
This code is a port of software under a different license from the rest of the package
(BSD 3-Clause Clear, Copyright (c) 2024 Patrick L. Purdon — full text in
`src/somata/LICENSE`), so an attribution notice is logged with `@info` the first time
anything here is used, once per session. Silence it with

```julia
ENV["SSD_SOMATA_QUIET"] = "1"
```

which is read at print time, so it can be set any time before first use. See
`_license_notice_once` for why the notice is tied to first use rather than module load.
"""
module Somata

using LinearAlgebra
using Statistics: mean, var, std
using Distributions: Chisq, Normal, ccdf, cdf
using DSP: DSP

# Parent types and prior helpers we consume.
using ..StateSpaceDynamics:
    AbstractLinearGaussianStateModel,
    AbstractObservationModel,
    GaussianObservationModel,
    SufficientStatistics,
    SmoothWorkspace,
    DimensionMismatchError,
    IGPrior,
    IWPrior,
    VMPrior,
    Symmetrize!,
    fit!,
    ig_map,
    ig_logprior_term,
    loglikelihood,
    vm_map_angle,
    vm_logprior_term

# Parent functions we add constrained methods to.
import ..StateSpaceDynamics:
    GaussianStateModel,
    LinearDynamicalSystem,
    state_block_sizes,
    update_A_b!,
    update_Q!,
    update_initial_state_mean!,
    update_initial_state_covariance!,
    _state_logprior

export OscillatorStateModel, AutoRegressiveStateModel, CompositeStateModel
export ncomps, oscillator_frequencies
export hz_to_rad, rad_to_hz
export theoretical_spectrum, theoretical_phase

# Decomposed Oscillator Search (dOsc) and residual diagnostics.
export dosc, DecomposedOscillatorModel, OscillatorSpec, selected_model
export estimate_r, initialize_allosc, fit_ar, innovations, ebic, find_knee
export durbin_watson, ljung_box, breusch_godfrey_lm, dagostino_pearson
export anderson_darling, diagnose_residuals

#=============================================================================
Upstream attribution notice

The models here are ported from somata, which is under a different license from the rest
of the package, so using them emits a one-time `@info` notice crediting the upstream
project.

The notice fires on *first use* rather than on module load. Julia runs a submodule's
`__init__` when the containing package is loaded and offers no hook for
`using StateSpaceDynamics.Somata`, so a load-time notice would print for every
`using StateSpaceDynamics` — including code that never touches these models, which
would defeat the point of keeping the submodule opt-in. Instead the submodule's entry
points call `_license_notice_once`.
=============================================================================#

const _SOMATA_LICENSE_NOTICE = """
StateSpaceDynamics.Somata: oscillator and AR(p) models ported from somata
(https://github.com/mh105/somata) — BSD 3-Clause Clear License, Copyright (c) 2024
Patrick L. Purdon. Full text: src/somata/LICENSE.
Silence this notice with ENV["SSD_SOMATA_QUIET"] = "1"."""

# 0 = not yet printed, 1 = printed. Atomic so that two threads constructing models at
# the same time cannot both win the race and print the notice twice.
const _NOTICE_PRINTED = Threads.Atomic{Int}(0)

"""
    _notice_silenced() -> Bool

Whether the user has opted out of the attribution notice via
`ENV["SSD_SOMATA_QUIET"]` (`"1"`, `"true"` or `"yes"`, case- and space-insensitive).
Read at print time rather than at load, so the variable can be set at any point before
first use.
"""
_notice_silenced() =
    lowercase(strip(get(ENV, "SSD_SOMATA_QUIET", ""))) in ("1", "true", "yes")

"""
    _license_notice_once()

Emit the upstream attribution notice as an `@info` message, at most once per session,
unless silenced by [`_notice_silenced`](@ref). Going through the logging system rather
than a bare `print` gets the notice colored and boxed in the REPL, so it stands out from
ordinary model output, and lets callers capture or suppress it with a logger.

Called from this submodule's entry points — the [`OscillatorStateModel`](@ref),
[`AutoRegressiveStateModel`](@ref) and [`CompositeStateModel`](@ref) constructors and
[`dosc`](@ref) — rather than from an `__init__`; see the comment block above this
function for why.
"""
function _license_notice_once()
    _notice_silenced() && return nothing
    iszero(Threads.atomic_cas!(_NOTICE_PRINTED, 0, 1)) || return nothing
    @info _SOMATA_LICENSE_NOTICE
    return nothing
end

"""
    ncomps(sm) -> Int

Number of independent components in a structured state model: oscillators for an
[`OscillatorStateModel`](@ref), autoregressive processes for an
[`AutoRegressiveStateModel`](@ref), and the total over all sub-models for a
[`CompositeStateModel`](@ref) (whose sub-models are `sm.components`).
"""
function ncomps end

"""
    _latent_dim(sm) -> Int

Number of latent dimensions a structured state model occupies, read off its transition
matrix. Used by [`CompositeStateModel`](@ref) to lay components out side by side.
"""
@inline _latent_dim(sm::AbstractLinearGaussianStateModel) = size(sm.A, 1)

"""
    _assert_no_dynamics_inputs(sm)

Throw if `sm.B` has any columns.

Every model in this submodule derives its closed-form M-step from a residual that
assumes `b ≡ 0` and `B ≡ 0`, and constructs `B` zero-column to enforce it. The structs
are mutable, though, so `B` could have been replaced afterwards — which would silently
invalidate those updates. Checked at the top of each `update_A_b!`.
"""
function _assert_no_dynamics_inputs(sm::AbstractLinearGaussianStateModel)
    size(sm.B, 2) == 0 || throw(
        ArgumentError(
            "$(nameof(typeof(sm))) does not support dynamics inputs, but `B` has " *
            "$(size(sm.B, 2)) column(s). The constrained M-step assumes `b ≡ 0` and " *
            "`B ≡ 0`; use a GaussianStateModel if you need exogenous inputs.",
        ),
    )
    return nothing
end

"""
    _aslist(x)

Treat a scalar as a one-element component list, leaving collections alone. Lets the
constructors accept `a=0.99` as well as `a=[0.99, 0.95]`.
"""
_aslist(x::Number) = (x,)
_aslist(x) = x

"""
    _param_eltype(x)

Float element type of a constructor parameter, for use inside `promote_type` when
deciding a model's element type. Returns `Bool` for an omitted (`nothing`) parameter,
which is the identity for `promote_type` over reals and so contributes nothing.
"""
_param_eltype(::Nothing) = Bool
_param_eltype(x::Number) = typeof(float(x))
_param_eltype(x) = eltype(float.(collect(x)))

"""
    _expand_priors(P, p, n) -> Vector{Union{Nothing,P}}

Normalize a prior specification into one entry per component. `p` may be `nothing`
(no prior anywhere), a single prior of type `P` (broadcast to all `n` components), or
an `n`-element collection of `Union{Nothing,P}` for per-component control.
"""
function _expand_priors(::Type{P}, p, n::Int) where {P}
    out = Vector{Union{Nothing,P}}(undef, n)
    if p === nothing
        fill!(out, nothing)
    elseif p isa P
        fill!(out, p)
    else
        length(p) == n || throw(
            ArgumentError(
                "expected $n priors (one per component) or a single prior, got $(length(p))",
            ),
        )
        for i in 1:n
            out[i] = p[i]
        end
    end
    return out
end

#=============================================================================
Block M-step interface

The models here are all block-diagonal stacks of dynamically independent components, so
the Q-function separates into one term per block, each depending only on its own
sub-block of the sufficient statistics. That is what makes additive composition
(`osc + ar`, see `CompositeStateModel`) sound: a component's closed-form update is
unchanged by what sits in the other blocks, it only needs to know *where* its block
starts.

Each model therefore exposes offset-aware kernels alongside the public `update_*!`
methods, which are thin wrappers around them at `offset = 0`. A new structured state
model becomes composable by implementing these five functions plus
`_default_readout_row` and opting in via `supports_block_mstep`.
=============================================================================#

"""
    _update_A_block!(sm, suf, offset)
    _update_Q_block!(sm, suf, offset)
    _update_x0_block!(sm, suf, offset)
    _update_P0_block!(sm, suf, offset)
    _state_logprior_block(sm, suf) -> T

Constrained M-step of a structured state model, applied to the latent coordinates
`offset .+ (1:_latent_dim(sm))` of the sufficient statistics `suf`.

Each kernel updates the model's *own* structural parameters and its own `A`/`Q`/`x0`/`P0`
(which are sized for the component alone, not for the enclosing state space).
[`CompositeStateModel`](@ref) calls them at each component's offset and then copies the
resulting blocks into its assembled matrices; the standalone `update_*!` methods call
them at `offset = 0`.

`_state_logprior_block` takes no offset — a model's priors are on its own parameters, not
on the sufficient statistics.
"""
function _update_A_block! end
function _update_Q_block! end
function _update_x0_block! end
function _update_P0_block! end
function _state_logprior_block end

"""
    _default_readout_row(sm) -> 1 × _latent_dim(sm) Matrix

The canonical single-channel readout of a structured state model: the row of `C` that
observes the component's contribution to the signal. `[1 0]` per oscillator (its real
part) and `[1 0 … 0]` per autoregressive block (its leading, non-lagged coordinate).

[`CompositeStateModel`](@ref) concatenates its components' rows, so the default readout
of a composite observes the *sum* of all components — the additive decomposition these
models are for.
"""
function _default_readout_row end

"""
    supports_block_mstep(sm) -> Bool

Whether a state model implements the offset-aware block M-step kernels above and can
therefore be a component of a [`CompositeStateModel`](@ref). `false` by default, so an
unsupported model (notably the unconstrained
[`GaussianStateModel`](@ref StateSpaceDynamics.GaussianStateModel), whose M-step is a
joint regression over the whole state space rather than per block) is rejected at
construction instead of being silently mis-fit.
"""
supports_block_mstep(::AbstractLinearGaussianStateModel) = false

"""
    _structured_lds(sm; R, C, d, fit_C, fit_bool) -> LinearDynamicalSystem

Shared body of the `LinearDynamicalSystem` constructors for this submodule's state
models: resolve `C` (defaulting to [`_default_readout_row`](@ref)), `R` and `d`, then
wrap `sm` with Gaussian observations. See the per-model constructors for the keyword
semantics.
"""
function _structured_lds(
    sm::AbstractLinearGaussianStateModel{T};
    R=one(T),
    C=nothing,
    d=nothing,
    fit_C::Bool=false,
    fit_bool::Union{Nothing,Vector{Bool}}=nothing,
) where {T}
    D = _latent_dim(sm)
    C_m = C === nothing ? _default_readout_row(sm) : Matrix{T}(C)
    size(C_m, 2) == D ||
        throw(DimensionMismatchError("observation matrix `C` columns", D, size(C_m, 2)))

    obs_dim = size(C_m, 1)
    R_m = R isa AbstractMatrix ? Matrix{T}(R) : fill(T(R), 1, 1)
    size(R_m) == (obs_dim, obs_dim) || throw(
        DimensionMismatchError("observation noise `R`", (obs_dim, obs_dim), size(R_m))
    )
    d_v = d === nothing ? zeros(T, obs_dim) : Vector{T}(collect(d))

    obs = GaussianObservationModel(C_m, R_m, d_v)
    mask = fit_bool === nothing ? [true, true, true, true, fit_C, true] : fit_bool
    return LinearDynamicalSystem(sm, obs; fit_bool=mask)
end

include("oscillator_state.jl")
include("autoregressive_state.jl")
include("composite_state.jl")
include("oscillator_search.jl")
include("residual_diagnostics.jl")

end # module Somata
