export OscInstance, ARInstance, OscParams, ARParams
export init_params, perturb, build_data, stable_ar_coeffs

"""
    OscInstance(; ncomp, seq_length, fs)

One oscillator benchmark problem: `ncomp` Matsuda oscillators (latent dim `2·ncomp`)
observed on a single channel for `seq_length` samples at `fs` Hz.
"""
@kwdef struct OscInstance
    ncomp::Int
    seq_length::Int
    fs::Float64 = 100.0
end

"""
    ARInstance(; ncomp, order, seq_length)

One autoregressive benchmark problem: `ncomp` independent AR(`order`) components
(latent dim `ncomp·order`) observed on a single channel for `seq_length` samples.
"""
@kwdef struct ARInstance
    ncomp::Int
    order::Int
    seq_length::Int
end

latent_dim(i::OscInstance) = 2 * i.ncomp
latent_dim(i::ARInstance) = i.ncomp * i.order

@kwdef struct OscParams
    a::Vector{Float64}
    ω::Vector{Float64}
    σ²::Vector{Float64}
    R::Float64
    fs::Float64
end

@kwdef struct ARParams
    coeff::Vector{Vector{Float64}}
    σ²::Vector{Float64}
    R::Float64
end

"""
    init_params(rng, instance) -> params

Ground-truth parameters for an instance. Oscillator frequencies are spread evenly over
0.5–30 Hz (a plausible EEG band) so the components are identifiable and EM has a
well-posed problem to solve rather than a degenerate one.
"""
function init_params(rng::AbstractRNG, instance::OscInstance)
    (; ncomp, fs) = instance
    freqs = ncomp == 1 ? [10.0] : collect(range(1.0, 30.0; length=ncomp))
    return OscParams(;
        a=[0.94 + 0.05 * rand(rng) for _ in 1:ncomp],
        ω=[2π * f / fs for f in freqs],
        σ²=ones(ncomp),
        R=1.0,
        fs=fs,
    )
end

function init_params(rng::AbstractRNG, instance::ARInstance)
    (; ncomp, order) = instance
    return ARParams(;
        coeff=[stable_ar_coeffs(rng, order) for _ in 1:ncomp], σ²=ones(ncomp), R=1.0
    )
end

"""
    stable_ar_coeffs(rng, p) -> Vector{Float64}

Draw coefficients of a *stationary* AR(`p`) process, by picking `p` real roots inside
the unit circle and expanding `∏(1 - rᵢz) = 1 - c₁z - … - c_pz^p`. Drawing the `cᵢ`
directly would usually give an explosive process, whose simulated data overflows and
makes the benchmark meaningless.
"""
function stable_ar_coeffs(rng::AbstractRNG, p::Int)
    roots = 0.9 .* (2 .* rand(rng, p) .- 1)
    poly = [1.0]
    for r in roots
        # Multiply the polynomial by (1 - r·z).
        poly = vcat(poly, 0.0) .- vcat(0.0, r .* poly)
    end
    return -poly[2:end]
end

"""
    perturb(rng, params; scale=0.1) -> params

Move parameters off the truth to give EM something to do. Both libraries are then
started from this *same* point, so each EM iteration is solving an identical problem
and the timings are comparable.

Damping factors are kept in `(0, 1)` and AR coefficients are re-drawn from the
stationary construction rather than jittered, since jittering can push an AR process
outside the stationary region.
"""
function perturb(rng::AbstractRNG, p::OscParams; scale::Float64=0.1)
    return OscParams(;
        a=clamp.(p.a .- scale .* 0.05, 0.5, 0.999),
        ω=abs.(p.ω .* (1 + scale)),
        σ²=p.σ² .* (1 + scale),
        R=p.R * (1 + scale),
        fs=p.fs,
    )
end

function perturb(rng::AbstractRNG, p::ARParams; scale::Float64=0.1)
    return ARParams(;
        coeff=[stable_ar_coeffs(rng, length(c)) for c in p.coeff],
        σ²=p.σ² .* (1 + scale),
        R=p.R * (1 + scale),
    )
end

"""
    build_data(rng, instance, params) -> y

Simulate a single trial of `instance.seq_length` observations from the ground-truth
model, returned as a `1 × seq_length` matrix (the layout both libraries expect:
`(obs_dim, ntime)`).
"""
function build_data(rng::AbstractRNG, instance, params)
    truth = build_model(SSDImplem(), instance, params)
    _, y = rand(rng, truth, [instance.seq_length])
    return Matrix{Float64}(y[1])
end
