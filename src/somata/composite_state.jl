#=============================================================================
Additive composition of structured state models.

A `CompositeStateModel` stacks several structured state models side by side in one latent
state space, so the observation reads their *sum*:

    A = blockdiag(A₁, A₂, …),   Q = blockdiag(Q₁, Q₂, …),   C = [C₁ C₂ …]

The canonical use is decomposing a signal into rhythmic components plus a broadband
background: a bank of Matsuda oscillators for the rhythms and a low-order AR(p) process
for the 1/f-ish remainder.

Why this is sound rather than an approximation: each component is already a
block-diagonal stack of *dynamically independent* blocks, so the EM Q-function separates
into one term per block, each depending only on its own sub-block of the sufficient
statistics. A component's closed-form M-step is therefore unchanged by what sits in the
other blocks — it only needs to know where its block starts. That is exactly the
`offset` argument of the block kernels (`_update_A_block!` and friends, documented in
`Somata.jl`), and it is why the ELBO stays monotone under composition.

The components own the parameters. `CompositeStateModel` keeps assembled `A`, `Q`, `b`,
`x0`, `P0` for the shared inference machinery to read, and re-assembles them from the
components after every M-step — so inspect a fit through `cm.components[k]`
(`osc.a`, `ar.coeff`, `theoretical_spectrum(osc)`, …), and change parameters there too.
=============================================================================#

"""
    CompositeStateModel{T<:Real, M<:AbstractMatrix{T}, V<:AbstractVector{T}, C<:Tuple}

An additive stack of structured state models: independent latent components whose
contributions sum in the observation.

Built from any mix of [`OscillatorStateModel`](@ref) and
[`AutoRegressiveStateModel`](@ref) — most naturally with `+`:

```julia
using StateSpaceDynamics, StateSpaceDynamics.Somata

# A 10 Hz rhythm on top of an AR(2) broadband background, sampled at 100 Hz
osc = OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=100.0)
ar  = AutoRegressiveStateModel(; coeff=[0.6, -0.2], σ²=[0.5])
cm  = osc + ar                      # === CompositeStateModel(osc, ar)

lds = LinearDynamicalSystem(cm; R=0.1)   # C = [1 0 | 1 0] observes the sum
x, y = rand(lds, 2000)
elbos = fit!(lds, y)

cm.components[1].a                  # fitted oscillator damping
oscillator_frequencies(cm.components[1])
cm.components[2].coeff[1]           # fitted AR coefficients
```

`latent_dim` is the sum of the components' latent dimensions, laid out in the order
given: `cm.components[k]` occupies the `k`-th consecutive block of coordinates.

# Fields
- `components::C`: the component state models, as a tuple. **Authoritative** — these hold
    the structural parameters, and the M-step updates them in place. Nested composites
    are flattened at construction, so this is always a flat tuple of leaf models.
- `A::M`, `Q::M`, `P0::M`: block-diagonal assemblies of the components' matrices.
- `b::V`: identically zero (every component's bias is).
- `x0::V`: concatenation of the components' initial means.
- `B::M`: always a zero-column matrix — dynamics inputs are not supported, exactly as for
    the individual components.

!!! warning "Oscillators and AR components compete for the same spectral peaks"
    An AR(2) with complex roots *is* a damped oscillator, and a Matsuda oscillator's real
    part is an ARMA(2,1) process. So an AR component and an oscillator can both claim a
    given peak, and the likelihood has near-symmetries that let them trade power during
    EM. The fit will run and the ELBO will be monotone; what you lose is the
    *interpretation* of the decomposition.

    In practice:
    - Keep the AR component low-order and treat it as the broadband background; use
      oscillators for anything you want to read as a rhythm.
    - Pin oscillators to their bands with a [`VMPrior`](@ref StateSpaceDynamics.VMPrior)
      on `ω`, and keep components from collapsing with an
      [`IGPrior`](@ref StateSpaceDynamics.IGPrior) on `σ²`.
    - Initialize deliberately — e.g. [`dosc`](@ref) for the oscillators, then
      [`fit_ar`](@ref) on the residual for the background — rather than from arbitrary
      starting values.

!!! note "Which models can be components"
    A component must implement this submodule's offset-aware block M-step kernels, which
    [`supports_block_mstep`](@ref) reports. The unconstrained
    [`GaussianStateModel`](@ref StateSpaceDynamics.GaussianStateModel) does not: its
    M-step is a joint regression over the whole state space, not a per-block update, so
    it is rejected at construction rather than silently mis-fit.

See also [`OscillatorStateModel`](@ref), [`AutoRegressiveStateModel`](@ref).
"""
mutable struct CompositeStateModel{
    T<:Real,
    M<:AbstractMatrix{T},
    V<:AbstractVector{T},
    C<:Tuple{Vararg{AbstractLinearGaussianStateModel{T}}},
} <: AbstractLinearGaussianStateModel{T}
    components::C
    A::M
    Q::M
    b::V
    x0::V
    P0::M
    B::M
end

"""
    _model_eltype(sm) -> Type

A state model's float element type, read off its type parameter (so it is a compile-time
constant rather than a scan of `A`).
"""
_model_eltype(::AbstractLinearGaussianStateModel{T}) where {T} = T

# Nested composites are spliced, so `components` is always flat. Recursive splatting
# keeps the result a concrete tuple type.
_component_tuple(sm::CompositeStateModel) = sm.components
_component_tuple(sm::AbstractLinearGaussianStateModel) = (sm,)

_flatten_components() = ()
function _flatten_components(c, rest...)
    return (_component_tuple(c)..., _flatten_components(rest...)...)
end

"""
    CompositeStateModel(components...)

Stack `components` into one additive [`CompositeStateModel`](@ref). Equivalent to
`components[1] + components[2] + …`.

Components are stored by reference, not copied, so the originals are the handles to the
fitted parameters afterwards. Nested composites are flattened. Every component must be a
model that supports the block M-step (see [`supports_block_mstep`](@ref)), share the same
element type, and appear only once — passing the same object twice would give two blocks
that alias one parameter set, which is silently wrong rather than merely useless, so it
throws. Use `deepcopy` for two components with identical starting values.
"""
function CompositeStateModel(components::AbstractLinearGaussianStateModel...)
    _license_notice_once()
    comps = _flatten_components(components...)

    isempty(comps) &&
        throw(ArgumentError("`CompositeStateModel` needs at least one component"))

    T = _model_eltype(first(comps))
    all(c -> _model_eltype(c) === T, comps) || throw(
        ArgumentError(
            "every component must share one element type; got " *
            "$(map(_model_eltype, comps)). Rebuild the components at a common type.",
        ),
    )

    for c in comps
        supports_block_mstep(c) || throw(
            ArgumentError(
                "$(nameof(typeof(c))) cannot be a component of a CompositeStateModel: " *
                "it does not implement the block M-step kernels, so its parameters " *
                "could not be updated from its own block alone. Composable models are " *
                "OscillatorStateModel and AutoRegressiveStateModel.",
            ),
        )
        _assert_no_dynamics_inputs(c)
    end

    allunique(map(objectid, comps)) || throw(
        ArgumentError(
            "the same component object was passed more than once; the two blocks would " *
            "alias one set of parameters. Pass `deepcopy(component)` for a second, " *
            "independently fitted copy.",
        ),
    )

    D = sum(_latent_dim, comps)
    sm = CompositeStateModel{T,Matrix{T},Vector{T},typeof(comps)}(
        comps,
        zeros(T, D, D),     # A
        zeros(T, D, D),     # Q
        zeros(T, D),        # b
        zeros(T, D),        # x0
        zeros(T, D, D),     # P0
        zeros(T, D, 0),     # B — no dynamics inputs, as for every component
    )
    return _assemble!(sm)
end

"""
    +(sm1, sm2)

Additively compose two structured state models into a [`CompositeStateModel`](@ref):
independent latent components whose contributions sum in the observation. Associative, so
`osc + ar + osc2` stacks all three in order (composites are flattened, not nested).
"""
function Base.:+(
    sm1::AbstractLinearGaussianStateModel, sm2::AbstractLinearGaussianStateModel
)
    return CompositeStateModel(sm1, sm2)
end

ncomps(sm::CompositeStateModel) = sum(ncomps, sm.components)

# The components' blocks are dynamically independent of each other *and* internally
# block-diagonal, so the composite's blocks are just theirs, concatenated.
function state_block_sizes(sm::CompositeStateModel)
    sizes = Int[]
    for c in sm.components
        bs = state_block_sizes(c)
        if bs === nothing
            push!(sizes, _latent_dim(c))
        else
            append!(sizes, bs)
        end
    end
    return sizes
end

#=============================================================================
Assembly: components → the composite's dense matrices
=============================================================================#

"""
    _assemble_blocks!(dest, components, field)

Write each component's `field` into its own diagonal block of `dest` (matrix `dest`) or
its own stretch of coordinates (vector `dest`). Matrices are zeroed first, so
off-diagonal blocks stay exactly zero across M-step iterations.
"""
function _assemble_blocks!(dest::AbstractMatrix{T}, components::Tuple, field) where {T}
    fill!(dest, zero(T))
    offset = 0
    for c in components
        d = _latent_dim(c)
        r = (offset + 1):(offset + d)
        copyto!(view(dest, r, r), field(c))
        offset += d
    end
    return dest
end

function _assemble_blocks!(dest::AbstractVector{T}, components::Tuple, field) where {T}
    offset = 0
    for c in components
        d = _latent_dim(c)
        copyto!(view(dest, (offset + 1):(offset + d)), field(c))
        offset += d
    end
    return dest
end

_assemble_A!(sm::CompositeStateModel) = _assemble_blocks!(sm.A, sm.components, c -> c.A)
_assemble_Q!(sm::CompositeStateModel) = _assemble_blocks!(sm.Q, sm.components, c -> c.Q)
_assemble_P0!(sm::CompositeStateModel) = _assemble_blocks!(sm.P0, sm.components, c -> c.P0)
_assemble_x0!(sm::CompositeStateModel) = _assemble_blocks!(sm.x0, sm.components, c -> c.x0)

"""
    _assemble!(cm) -> cm

Refresh every assembled field of a [`CompositeStateModel`](@ref) from its components.
Called once at construction; the M-step refreshes only the field it just updated.
"""
function _assemble!(sm::CompositeStateModel)
    _assemble_A!(sm)
    _assemble_Q!(sm)
    _assemble_P0!(sm)
    _assemble_x0!(sm)
    _assemble_blocks!(sm.b, sm.components, c -> c.b)
    return sm
end

"""
    GaussianStateModel(cm::CompositeStateModel)

Drop the composite structure, returning a plain
[`GaussianStateModel`](@ref StateSpaceDynamics.GaussianStateModel) with the same
assembled `A`, `Q`, `b`, `x0`, `P0`. Useful as an unconstrained baseline: its M-step is
free to move `A` and `Q` off the block diagonal, so its converged ELBO upper-bounds the
composite's.
"""
function GaussianStateModel(cm::CompositeStateModel{T}) where {T}
    return GaussianStateModel{T,Matrix{T},Vector{T}}(;
        A=copy(cm.A),
        Q=copy(cm.Q),
        b=copy(cm.b),
        x0=copy(cm.x0),
        P0=copy(cm.P0),
        B=copy(cm.B),
    )
end

"""
    LinearDynamicalSystem(
        cm::CompositeStateModel;
        R=1.0,
        C=nothing,
        d=nothing,
        fit_C=false,
        fit_bool=nothing
    )

Wrap a [`CompositeStateModel`](@ref) in a [`LinearDynamicalSystem`](@ref) with Gaussian
observations.

The default observation matrix is the horizontal concatenation of the components' own
canonical readouts — `[1 0]` per oscillator, `[1 0 … 0]` per AR block — i.e. a single
channel observing the **sum** of all components, which is the additive decomposition this
model is for. As with the individual models, `C` is held fixed during fitting
(`fit_bool[5] = false`): the decomposition is only identified once the readout is pinned.

# Keywords
- `R`: observation noise. Scalar (single channel) or an `obs_dim × obs_dim` matrix.
- `C`: observation matrix, if you want something other than the summed readout (e.g. a
    multichannel mixing matrix).
- `d`: observation bias. Defaults to zeros.
- `fit_C`: set `true` to let the M-step fit `C` and `d`. Leave `false` unless `C` is
    genuinely unknown — with a composite, fitting `C` as well lets components trade both
    scale and identity.
- `fit_bool`: override the whole 6-element fit mask `[x0, P0, A&b&B, Q, C&d&D, R]`.
"""
function LinearDynamicalSystem(
    cm::CompositeStateModel{T};
    R=one(T),
    C=nothing,
    d=nothing,
    fit_C::Bool=false,
    fit_bool::Union{Nothing,Vector{Bool}}=nothing,
) where {T}
    return _structured_lds(cm; R=R, C=C, d=d, fit_C=fit_C, fit_bool=fit_bool)
end

# One channel observing the sum of the components.
function _default_readout_row(cm::CompositeStateModel{T}) where {T}
    row = zeros(T, 1, _latent_dim(cm))
    offset = 0
    for c in cm.components
        d = _latent_dim(c)
        copyto!(view(row, :, (offset + 1):(offset + d)), _default_readout_row(c))
        offset += d
    end
    return row
end

#=============================================================================
M-step

Each update delegates to the components' block kernels at their own offsets, then
refreshes the assembled matrix the shared machinery reads. No update mixes information
across components — that separability is what makes the composition exact; see the file
header.
=============================================================================#

"""
    update_A_b!(lds, suf, sws)

Constrained M-step for a [`CompositeStateModel`](@ref)'s transition matrix: each
component's own closed-form update, applied to its own block of the sufficient
statistics, followed by re-assembly of the block-diagonal `A`. The bias `b` is
identically zero and is not updated. Gated by `lds.fit_bool[3]`.
"""
function update_A_b!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:CompositeStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[3] || return nothing
    sm = lds.state_model
    _assert_no_dynamics_inputs(sm)

    offset = 0
    for c in sm.components
        _update_A_block!(c, suf, offset)
        offset += _latent_dim(c)
    end
    _assemble_A!(sm)
    return nothing
end

"""
    update_Q!(lds, suf, sws)

Constrained M-step for a [`CompositeStateModel`](@ref)'s process-noise covariance: each
component's own variance update on its own block, then re-assembly of the block-diagonal
`Q`. Must run *after* [`update_A_b!`](@ref), which `mstep!` guarantees — every
component's residual is evaluated at its updated transition parameters. Gated by
`lds.fit_bool[4]`.
"""
function update_Q!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:CompositeStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[4] || return nothing
    sm = lds.state_model

    offset = 0
    for c in sm.components
        _update_Q_block!(c, suf, offset)
        offset += _latent_dim(c)
    end
    _assemble_Q!(sm)
    return nothing
end

"""
    update_initial_state_mean!(lds, suf)

Constrained M-step for a [`CompositeStateModel`](@ref)'s initial state mean. Each
component applies its own rule — free per coordinate for an oscillator, leading
coordinate only for an AR block, whose lag coordinates are pinned to zero. Gated by
`lds.fit_bool[1]`.
"""
function update_initial_state_mean!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}
) where {T<:Real,S<:CompositeStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[1] || return nothing
    sm = lds.state_model

    offset = 0
    for c in sm.components
        _update_x0_block!(c, suf, offset)
        offset += _latent_dim(c)
    end
    _assemble_x0!(sm)
    return nothing
end

"""
    update_initial_state_covariance!(lds, suf, sws)

Constrained M-step for a [`CompositeStateModel`](@ref)'s initial covariance: each
component's own structured `P0` update on its own block — isotropic per 2×2 block for an
oscillator, one fitted variance plus `q_floor` for an AR block — then re-assembly. Gated
by `lds.fit_bool[2]`.
"""
function update_initial_state_covariance!(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:CompositeStateModel{T},O<:AbstractObservationModel{T}}
    lds.fit_bool[2] || return nothing
    sm = lds.state_model

    offset = 0
    for c in sm.components
        _update_P0_block!(c, suf, offset)
        offset += _latent_dim(c)
    end
    _assemble_P0!(sm)
    return nothing
end

"""
    _state_logprior(lds, suf, sws)

Log-prior contribution of a [`CompositeStateModel`](@ref): the sum of its components'
own log-prior terms (von Mises on oscillator frequencies, inverse-gamma on variances).
Keeps the ELBO equal to the MAP objective the composite M-step maximizes.
"""
function _state_logprior(
    lds::LinearDynamicalSystem{T,S,O}, suf::SufficientStatistics{T}, sws::SmoothWorkspace{T}
) where {T<:Real,S<:CompositeStateModel{T},O<:AbstractObservationModel{T}}
    total = zero(T)
    for c in lds.state_model.components
        total += _state_logprior_block(c, suf)
    end
    return total
end

#=============================================================================
Display
=============================================================================#

function Base.show(io::IO, cm::CompositeStateModel; gap="")
    println(io, gap, "Composite State Model:")
    println(io, gap, "----------------------")
    println(
        io, gap, " Components: $(length(cm.components))  (latent_dim = $(_latent_dim(cm)))"
    )
    println(io, gap, " Block sizes: $(state_block_sizes(cm))")

    offset = 0
    for (k, c) in enumerate(cm.components)
        d = _latent_dim(c)
        println(io, gap, " [$k] latent coordinates $(offset + 1):$(offset + d)")
        show(io, c; gap=gap * "   ")
        offset += d
    end
    return nothing
end
