# API Reference

This page collects the public API of StateSpaceDynamics.jl in one place. The model
pages ([Linear Dynamical Systems](LinearDynamicalSystems.md) and
[Switching Linear Dynamical Systems](SLDS.md)) intersperse the same docstrings with
theory and usage notes.

```@index
Pages = ["api.md"]
```

## Models

```@docs; canonical = false
LinearDynamicalSystem
SLDS
GaussianStateModel
GaussianObservationModel
PoissonObservationModel
```

```@docs
ProbabilisticPCA
AbstractStateModel
AbstractLinearGaussianStateModel
AbstractObservationModel
```

## Structured state models (Somata)

Constrained linear-Gaussian state models ported from
[somata](https://github.com/mh105/somata): banks of Matsuda oscillators, AR(p)
processes in companion form, and additive combinations of the two. They share the
package's smoother, ELBO and `fit!`, and differ only in keeping `A` and `Q` inside
their structural family during the M-step, so the fitted parameters stay readable as
frequencies, damping factors and innovation variances.

The submodule is opt-in: `using StateSpaceDynamics` brings in only the name `Somata`,
so a full workflow needs both `using StateSpaceDynamics` (for
[`LinearDynamicalSystem`](@ref), [`fit!`](@ref), [`smooth`](@ref) and the priors) and
`using StateSpaceDynamics.Somata` (for the models below).

```@docs
Somata
```

### State models

```@docs
Somata.OscillatorStateModel
Somata.AutoRegressiveStateModel
Somata.CompositeStateModel
Somata.ncomps
Somata.supports_block_mstep
```

### Oscillator parameters and spectra

```@docs
Somata.oscillator_frequencies
Somata.hz_to_rad
Somata.rad_to_hz
Somata.theoretical_spectrum
Somata.theoretical_phase
```

### Decomposed Oscillator Search (dOsc)

```@docs
Somata.dosc
Somata.DecomposedOscillatorModel
Somata.selected_model
Somata.OscillatorSpec
Somata.initialize_allosc
Somata.estimate_r
Somata.fit_ar
Somata.innovations
Somata.ebic
Somata.find_knee
```

### Residual diagnostics

```@docs
Somata.diagnose_residuals
Somata.durbin_watson
Somata.ljung_box
Somata.breusch_godfrey_lm
Somata.dagostino_pearson
Somata.anderson_darling
```

## Priors

```@docs; canonical = false
IWPrior
```

```@docs
MNPrior
IGPrior
VMPrior
```

```@docs
x0_mean_prior
```

## Sampling

```@docs; canonical = false
Random.rand(rng::AbstractRNG, lds::LinearDynamicalSystem{T,S,O}, tsteps::Integer) where {T<:Real,S<:AbstractLinearGaussianStateModel{T},O<:AbstractObservationModel{T}}
Random.rand(rng::AbstractRNG, slds::SLDS{T,S,O}, tsteps::Integer) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
```

```@docs
Random.rand(rng::AbstractRNG, ppca::ProbabilisticPCA, n::Int)
```

## Smoothing and fitting

```@docs; canonical = false
smooth
fit!(lds::LinearDynamicalSystem{T,S,O}, y::StateSpaceDynamics.Observations{T}; max_iter::Int=100, tol::Float64=1e-6, progress::Bool=true) where {T<:Real,S<:AbstractLinearGaussianStateModel{T},O<:GaussianObservationModel{T}}
fit!(slds::SLDS{T,S,O}, y::StateSpaceDynamics.Observations{T}; max_iter::Int=50, progress::Bool=true) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
```

```@docs
fit!(plds::LinearDynamicalSystem{T,S,O}, y::StateSpaceDynamics.Observations{T}) where {T<:Real,S<:AbstractLinearGaussianStateModel{T},O<:PoissonObservationModel{T}}
fit!(ppca::ProbabilisticPCA, X::AbstractMatrix{T}, max_iters::Int=100, tol::Float64=1e-6) where {T<:Real}
```

## Likelihoods and ELBO

`elbo` is the public, allocating entry point (all three models); the `elbo!`
variants are the workspace-based internals it wraps.

```@docs
elbo
loglikelihood(lds::LinearDynamicalSystem{T,SM,OM}, y::StateSpaceDynamics.Observations{T}) where {T<:Real,SM<:AbstractLinearGaussianStateModel{T},OM<:GaussianObservationModel{T}}
loglikelihood(plds::LinearDynamicalSystem{T,S,O}, y) where {T<:Real,S<:AbstractLinearGaussianStateModel{T},O<:PoissonObservationModel{T}}
loglikelihood(slds::SLDS, y)
loglikelihood(ppca::ProbabilisticPCA, X::AbstractMatrix{T}) where {T<:Real}
elbo!(lds::LinearDynamicalSystem{T,S,O}, suf::StateSpaceDynamics.SufficientStatistics{T}, sws::StateSpaceDynamics.SmoothWorkspace{T}, total_entropy::T) where {T<:Real,S<:AbstractLinearGaussianStateModel{T},O<:GaussianObservationModel{T}}
elbo!(plds::LinearDynamicalSystem{T,S,O}, suf::StateSpaceDynamics.SufficientStatistics{T}, tfs::StateSpaceDynamics.TrialFilterSmooth{T}, data::StateSpaceDynamics.Data{T}, sws_pool::Vector{StateSpaceDynamics.SmoothWorkspace{T}}) where {T<:Real,S<:AbstractLinearGaussianStateModel{T},O<:PoissonObservationModel{T}}
elbo!(slds::SLDS{T,S,O}, tfs::StateSpaceDynamics.TrialFilterSmooth{T}, fb_storage::StateSpaceDynamics.HMMs.ForwardBackwardStorage, y::AbstractVector{<:AbstractMatrix{T}}, slds_ws::StateSpaceDynamics.SLDSSmoothWorkspace{T}) where {T<:Real,S<:AbstractStateModel,O<:AbstractObservationModel}
```

## Model comparison

Latent-free baselines to score a fitted model against, plus the StatsAPI
methods built on them.

```@docs
AffineNullModel
fit!(null::StateSpaceDynamics.AffineNullModel, y)
loglikelihood(null::StateSpaceDynamics.AffineNullModel, y)
r2(lds::LinearDynamicalSystem{T,SM,OM}, y, variant::Symbol) where {T<:Real,SM<:GaussianStateModel{T},OM<:GaussianObservationModel{T}}
nullloglikelihood(lds::LinearDynamicalSystem{T,SM,OM}, y) where {T<:Real,SM<:GaussianStateModel{T},OM<:GaussianObservationModel{T}}
nobs(lds::LinearDynamicalSystem{T}, y) where {T<:Real}
```

## Validation

```@docs
validate_LDS
validate_SLDS
validate_probvec
DimensionMismatchError
NotPositiveDefiniteError
NotSymmetricError
InvalidProbabilityVectorError
NumericalStabilityError
```

## Utilities

```@docs
random_rotation_matrix
gaussian_entropy
valid_Σ
block_tridgm
print_full
info_update!
CovUpdateCache
```

## Internals

Documented internal methods, listed here for completeness. These are not part
of the public API and may change between releases.

```@docs
fit!(dl::StateSpaceDynamics.SLDSDiscreteLayer{T}, fb_storage::StateSpaceDynamics.HMMs.ForwardBackwardStorage, obs_seq::AbstractVector) where {T<:Real}
```

The scalar-prior helpers behind [`IGPrior`](@ref) and [`VMPrior`](@ref): the
closed-form MAP updates the structured M-steps call, and the log-prior terms that
keep the reported ELBO equal to the MAP objective those updates maximize.

```@docs
StateSpaceDynamics.ig_map
StateSpaceDynamics.ig_logprior_term
StateSpaceDynamics.vm_map_angle
StateSpaceDynamics.vm_logprior_term
```
