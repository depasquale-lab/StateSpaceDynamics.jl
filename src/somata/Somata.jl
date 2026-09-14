"""
    StateSpaceDynamics.Somata

Structured latent-state models ported from [somata](https://github.com/mh105/somata), the
Python state-space toolbox from the Purdon lab at Stanford University:

- [`OscillatorStateModel`](@ref) — a bank of Matsuda oscillators, from
    `somata/basic_models/osc.py`.
- [`AutoRegressiveStateModel`](@ref) — univariate AR(p) processes in companion form, from
    `somata/basic_models/arn.py`.

Both are constrained special cases of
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

export OscillatorStateModel, AutoRegressiveStateModel
export ncomps, oscillator_frequencies
export hz_to_rad, rad_to_hz
export theoretical_spectrum, theoretical_phase

# Decomposed Oscillator Search (dOsc) and residual diagnostics.
export dosc, DecomposedOscillatorModel, OscillatorSpec, selected_model
export estimate_r, initialize_allosc, fit_ar, innovations, ebic, find_knee
export durbin_watson, ljung_box, breusch_godfrey_lm, dagostino_pearson
export anderson_darling, diagnose_residuals

"""
    ncomps(sm) -> Int

Number of independent components in a structured state model: oscillators for an
[`OscillatorStateModel`](@ref), autoregressive processes for an
[`AutoRegressiveStateModel`](@ref).
"""
function ncomps end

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

include("oscillator_state.jl")
include("autoregressive_state.jl")
include("oscillator_search.jl")
include("residual_diagnostics.jl")

end # module Somata
