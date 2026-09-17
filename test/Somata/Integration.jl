# Integration tests for the `Somata` structured state models against the rest of the
# package: the switching (SLDS) framework, Poisson observations, the smoother, type
# preservation, and the prior accessors.
#
# The point of these is the *architecture* claim: because `OscillatorStateModel` and
# `AutoRegressiveStateModel` subtype `AbstractLinearGaussianStateModel`, everything built
# on that supertype should accept them with no special-casing, while their constrained
# M-steps keep `A`/`Q` inside their structural families. Each test below pins one place
# where a generic code path meets a structured model.
#
# `loglikelihood(lds, y)` — the Kalman marginal likelihood — is covered here too; it is
# a covariance-form filter reading only the shared dynamics fields, so it applies to
# every `AbstractLinearGaussianStateModel`.

# ---------------------------------------------------------------------------
# Switching framework (SLDS)
# ---------------------------------------------------------------------------

"Build a 2-regime oscillator SLDS with well-separated regime frequencies."
function _osc_slds(; a=[0.99, 0.97], freqs=[8.0, 25.0], fs=100.0, R=0.05, κ=nothing)
    lds = map(zip(a, freqs)) do (aᵢ, fᵢ)
        pr = κ === nothing ? nothing : VMPrior(; μ=hz_to_rad(fᵢ, fs), κ=κ)
        osc = OscillatorStateModel(; a=[aᵢ], freq=[fᵢ], σ²=[1.0], fs=fs, ω_prior=pr)
        LinearDynamicalSystem(osc; R=R)
    end
    return SLDS(; A=[0.99 0.01; 0.01 0.99], πₖ=[0.5, 0.5], LDSs=collect(lds))
end

function test_slds_osc_construction()
    slds = _osc_slds()

    @test length(slds.LDSs) == 2
    # The state-model type parameter is carried through, not widened to the abstract type.
    @test slds isa SLDS{Float64,<:OscillatorStateModel{Float64}}
    @test all(l -> l.state_model isa OscillatorStateModel, slds.LDSs)
    @test all(l -> l.latent_dim == 2, slds.LDSs)
    # The generic SLDS validator accepts a structured state model unchanged.
    @test validate_SLDS(slds) === nothing
    return nothing
end

function test_slds_osc_sampling()
    slds = _osc_slds()
    out = rand(MersenneTwister(3101), slds, 500)

    # rand returns (z, x, y) for an SLDS
    z, x, y = out
    @test size(z) == (500,)
    @test size(x) == (2, 500)
    @test size(y) == (1, 500)
    @test all(zi -> zi in (1, 2), z)
    @test all(isfinite, x)
    @test all(isfinite, y)
    return nothing
end

"""
An SLDS whose regimes are oscillators must (a) run, (b) keep every regime's `A` an exact
damped rotation and `Q` isotropic-block-diagonal, and (c) actually separate the two
regime frequencies. This is the main proof that the constrained M-step dispatches
correctly through the SLDS weighted M-step, which calls the same `update_*!` functions.
"""
function test_slds_osc_fit()
    fs = 100.0
    truth = _osc_slds(; a=[0.99, 0.97], freqs=[8.0, 25.0], fs=fs, R=0.05)
    _, _, y = rand(MersenneTwister(3102), truth, 1200)

    slds = _osc_slds(; a=[0.95, 0.95], freqs=[10.0, 20.0], fs=fs, R=0.1)
    slds.A .= [0.9 0.1; 0.1 0.9]
    fit!(slds, y; max_iter=15, progress=false)

    for l in slds.LDSs
        sm = l.state_model
        # Structure survives the weighted M-step.
        @test sm.A ≈ StateSpaceDynamics.Somata._rot_block(sm.a[1], sm.ω[1])
        @test sm.Q ≈ sm.σ²[1] * I(2)
        @test isdiag(sm.P0)
        @test sm.P0[1, 1] ≈ sm.P0[2, 2]
        @test sm.b == zeros(2)
        @test all(isfinite, sm.A)
    end

    # The two regimes stay distinguishable and land near the truth.
    f = sort([oscillator_frequencies(l.state_model)[1] for l in slds.LDSs])
    @test f[1] ≈ 8.0 atol = 1.5
    @test f[2] ≈ 25.0 atol = 1.5
    @test f[2] - f[1] > 5.0

    # Discrete layer stays a valid HMM.
    @test all(≈(1.0), sum(slds.A; dims=2))
    @test sum(slds.πₖ) ≈ 1.0
    return nothing
end

"A VM prior on each regime pins that regime's frequency through the SLDS M-step too."
function test_slds_osc_fit_with_priors()
    fs = 100.0
    truth = _osc_slds(; a=[0.99, 0.95], freqs=[8.0, 25.0], fs=fs, R=0.1)
    _, _, y = rand(MersenneTwister(3103), truth, 600)

    slds = _osc_slds(; a=[0.99, 0.95], freqs=[8.0, 25.0], fs=fs, R=0.1, κ=1e6)
    fit!(slds, y; max_iter=8, progress=false)

    f = [oscillator_frequencies(l.state_model)[1] for l in slds.LDSs]
    @test f[1] ≈ 8.0 atol = 0.1
    @test f[2] ≈ 25.0 atol = 0.1
    return nothing
end

function test_slds_ar_fit()
    a1 = AutoRegressiveStateModel(; coeff=[0.9, -0.2], σ²=1.0)
    a2 = AutoRegressiveStateModel(; coeff=[0.2, 0.1], σ²=1.0)
    truth = SLDS(;
        A=[0.95 0.05; 0.05 0.95],
        πₖ=[0.5, 0.5],
        LDSs=[LinearDynamicalSystem(a1; R=0.1), LinearDynamicalSystem(a2; R=0.1)],
    )
    _, _, y = rand(MersenneTwister(3104), truth, 800)

    b1 = AutoRegressiveStateModel(; coeff=[0.5, 0.0], σ²=1.0)
    b2 = AutoRegressiveStateModel(; coeff=[0.1, 0.0], σ²=1.0)
    slds = SLDS(;
        A=[0.9 0.1; 0.1 0.9],
        πₖ=[0.5, 0.5],
        LDSs=[LinearDynamicalSystem(b1; R=0.1), LinearDynamicalSystem(b2; R=0.1)],
    )
    @test slds isa SLDS{Float64,<:AutoRegressiveStateModel{Float64}}
    fit!(slds, y; max_iter=10, progress=false)

    for l in slds.LDSs
        sm = l.state_model
        # Companion structure survives: fixed shift row, floor retained, diagonal Q.
        @test sm.A[2, :] == [1.0, 0.0]
        @test sm.Q[2, 2] == sm.q_floor
        @test isdiag(sm.Q)
        @test isposdef(sm.Q)
        @test sm.x0[2] == 0.0
        @test sm.b == zeros(2)
        @test all(isfinite, sm.coeff[1])
    end
    return nothing
end

"""
`SLDS{T,S,O}` carries a *single* state-model type parameter, so every regime must share
one state-model type. Mixing an oscillator regime with an AR regime is therefore not
expressible — a pre-existing constraint of the SLDS type, not of these models. Pinned
here so the limitation is explicit rather than surprising.
"""
function test_slds_regimes_must_share_state_model_type()
    osc = OscillatorStateModel(; a=[0.99], freq=[8.0], σ²=[1.0], fs=100.0)
    ar = AutoRegressiveStateModel(; coeff=[0.9, -0.2], σ²=1.0)
    mixed = [LinearDynamicalSystem(osc; R=0.1), LinearDynamicalSystem(ar; R=0.1)]

    @test_throws MethodError SLDS(; A=[0.9 0.1; 0.1 0.9], πₖ=[0.5, 0.5], LDSs=mixed)

    # Two oscillators of *different* sizes are also not mixable, for the same reason
    # the latent dimension must agree across regimes.
    o1 = OscillatorStateModel(; a=[0.99], freq=[8.0], σ²=[1.0], fs=100.0)
    o2 = OscillatorStateModel(; a=[0.99, 0.95], freq=[8.0, 20.0], σ²=[1.0, 1.0], fs=100.0)
    bad = SLDS(;
        A=[0.9 0.1; 0.1 0.9],
        πₖ=[0.5, 0.5],
        LDSs=[LinearDynamicalSystem(o1; R=0.1), LinearDynamicalSystem(o2; R=0.1)],
    )
    @test_throws StateSpaceDynamics.DimensionMismatchError validate_SLDS(bad)
    return nothing
end

# ---------------------------------------------------------------------------
# Poisson observations over a structured latent
# ---------------------------------------------------------------------------

"""
A structured state model paired with `PoissonObservationModel` goes down the Laplace-EM
path (`fit_PLDS.jl`), which is a different ELBO and M-step orchestration from the
Gaussian one. It reads state-side priors through `_state_logprior`; before that hook
existed it touched `state_model.Q_prior` directly and threw a `FieldError` for any state
model not declaring that field.
"""
function test_poisson_obs_with_oscillator_latent()
    fs = 100.0
    osc = OscillatorStateModel(; a=[0.99], freq=[10.0], σ²=[1.0], fs=fs)
    C = [0.8 0.0; 0.5 0.0; -0.6 0.0]
    pom = PoissonObservationModel(C, [1.0, 0.8, 1.2])
    lds = LinearDynamicalSystem(osc, pom; fit_bool=[true, true, true, true, false])

    @test lds.latent_dim == 2
    @test lds.obs_dim == 3

    x, y = rand(MersenneTwister(3201), lds, 600)
    @test all(>=(0), y)
    @test all(isinteger, y)

    elbos = fit!(lds, y; max_iter=8, progress=false)
    sm = lds.state_model

    @test length(elbos) == 8
    @test all(isfinite, elbos)
    @test sm.A ≈ StateSpaceDynamics.Somata._rot_block(sm.a[1], sm.ω[1])
    @test sm.Q ≈ sm.σ²[1] * I(2)
    @test isdiag(sm.P0)
    @test sm.P0[1, 1] ≈ sm.P0[2, 2]
    @test lds.obs_model.C == C          # fit_bool[5] = false, so C is untouched
    return nothing
end

function test_poisson_obs_with_ar_latent()
    ar = AutoRegressiveStateModel(; coeff=[0.7, -0.2], σ²=1.0)
    pom = PoissonObservationModel([0.9 0.0; 0.6 0.0], [1.0, 0.8])
    lds = LinearDynamicalSystem(ar, pom; fit_bool=[true, true, true, true, false])

    x, y = rand(MersenneTwister(3202), lds, 500)
    elbos = fit!(lds, y; max_iter=6, progress=false)
    sm = lds.state_model

    @test all(isfinite, elbos)
    @test sm.A[2, :] == [1.0, 0.0]
    @test sm.Q[2, 2] == sm.q_floor
    @test isposdef(sm.Q)
    @test sm.x0[2] == 0.0
    return nothing
end

"The Poisson ELBO must pick up the structured models' own priors, not IW ones."
function test_poisson_obs_state_prior_contributes()
    fs = 100.0
    mk =
        pr -> begin
            osc = OscillatorStateModel(; a=[0.99], freq=[10.0], σ²=[1.0], fs=fs, σ²_prior=pr)
            pom = PoissonObservationModel([0.8 0.0; 0.5 0.0], [1.0, 0.8])
            LinearDynamicalSystem(osc, pom; fit_bool=[true, true, true, true, false])
        end
    _, y = rand(MersenneTwister(3203), mk(nothing), 400)

    # A strong IG prior on σ² must move the fit toward its mode and still run.
    free = mk(nothing)
    fit!(free, y; max_iter=10, progress=false)
    pinned = mk(IGPrior(; mode=6.0, hyperparameter=20.0))
    fit!(pinned, y; max_iter=10, progress=false)

    @test pinned.state_model.σ²[1] > free.state_model.σ²[1]
    @test pinned.state_model.σ²[1] ≈ 6.0 atol = 1.5
    return nothing
end

# ---------------------------------------------------------------------------
# Smoother, ragged trials, workspaces
# ---------------------------------------------------------------------------

function test_structured_smooth()
    fs = 100.0
    for lds in (
        LinearDynamicalSystem(
            OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=fs); R=0.1
        ),
        LinearDynamicalSystem(AutoRegressiveStateModel(; coeff=[0.6, -0.3], σ²=1.0); R=0.1),
    )
        x, y = rand(MersenneTwister(3301), lds, 400)
        xs, ps = smooth(lds, y)
        @test size(xs) == (lds.latent_dim, 400)
        @test size(ps) == (lds.latent_dim, lds.latent_dim, 400)
        @test all(isfinite, xs)
        @test all(isfinite, ps)
        # Smoothed covariances are symmetric PSD.
        for t in (1, 200, 400)
            @test ps[:, :, t] ≈ ps[:, :, t]'
            @test all(>=(-1e-10), eigvals(Symmetric(ps[:, :, t])))
        end
    end
    return nothing
end

"""
`loglikelihood` reads only `(A, Q, b, x0, P0, C, R, d)`, so a structured model and a
plain `GaussianStateModel` holding the *same* matrices must produce the bitwise-identical
number. This is the decisive check that extending it to the structured models changes
nothing about what is computed — it is the same code path on the same values.
"""
function test_structured_loglikelihood_matches_gaussian_equivalent()
    fs = 100.0
    for sm in (
        OscillatorStateModel(; a=[0.97, 0.93], freq=[9.0, 23.0], σ²=[1.0, 0.7], fs=fs),
        AutoRegressiveStateModel(; coeff=[0.6, -0.35], σ²=1.0),
    )
        lds = LinearDynamicalSystem(sm; R=0.2)
        _, y = rand(MersenneTwister(3601), lds, 800)

        equiv = LinearDynamicalSystem(
            GaussianStateModel(sm),
            GaussianObservationModel(
                copy(lds.obs_model.C), copy(lds.obs_model.R), copy(lds.obs_model.d)
            ),
        )
        # Bitwise equality, not just ≈ — identical inputs through identical code.
        @test loglikelihood(lds, y) == loglikelihood(equiv, y)
        @test isfinite(loglikelihood(lds, y))
    end
    return nothing
end

"""
For a linear-Gaussian model the variational posterior is *exact*, so there is no
ELBO gap: at EM convergence the ELBO must equal the Kalman marginal log-likelihood.
Agreement between two independently implemented quantities (information-form smoother
ELBO vs covariance-form Kalman filter) is a strong correctness check on both.
"""
function test_structured_converged_elbo_equals_marginal_loglikelihood()
    fs = 100.0
    osc = OscillatorStateModel(; a=[0.97, 0.93], freq=[9.0, 23.0], σ²=[1.0, 0.7], fs=fs)
    _, y = rand(MersenneTwister(3602), LinearDynamicalSystem(osc; R=0.2), 800)

    for start in (
        OscillatorStateModel(; a=[0.9, 0.9], freq=[12.0, 20.0], σ²=[1.0, 1.0], fs=fs),
        AutoRegressiveStateModel(; coeff=[0.1, 0.1], σ²=2.0),
    )
        lds = LinearDynamicalSystem(start; R=0.3)
        elbos = fit!(lds, y; max_iter=400, tol=1e-11, progress=false)
        ll = loglikelihood(lds, y)
        @test elbos[end] ≈ ll rtol = 1e-5
    end
    return nothing
end

"EM must not decrease the marginal likelihood, the quantity it ultimately maximizes."
function test_structured_loglikelihood_increases_over_em()
    fs = 100.0
    osc = OscillatorStateModel(; a=[0.97, 0.93], freq=[9.0, 23.0], σ²=[1.0, 0.7], fs=fs)
    _, y = rand(MersenneTwister(3603), LinearDynamicalSystem(osc; R=0.2), 800)

    lds = LinearDynamicalSystem(
        OscillatorStateModel(; a=[0.9, 0.9], freq=[12.0, 20.0], σ²=[1.0, 1.0], fs=fs); R=0.3
    )
    lls = map(1:30) do _
        fit!(lds, y; max_iter=1, progress=false)
        loglikelihood(lds, y)
    end
    @test all(diff(lls) .> -1e-8)
    @test lls[end] > lls[1]
    return nothing
end

"""
All three accepted observation shapes must agree, and `marginal_loglikelihood(lds, y)`
must reach the structured models too — its `(lds, y)` wrappers are untyped on the state
model and forward straight to `loglikelihood`, so before the relaxation they raised a
`MethodError` even though `marginal_loglikelihood(lds, kws)` already accepted them.
"""
function test_structured_loglikelihood_shapes_and_aliases()
    fs = 100.0
    lds = LinearDynamicalSystem(
        OscillatorStateModel(; a=[0.97], freq=[10.0], σ²=[1.0], fs=fs); R=0.2
    )
    _, y = rand(MersenneTwister(3604), lds, 500)
    ll = loglikelihood(lds, y)

    @test loglikelihood(lds, reshape(y, size(y, 1), size(y, 2), 1)) ≈ ll atol = 1e-9
    @test loglikelihood(lds, [y]) ≈ ll atol = 1e-9
    @test StateSpaceDynamics.marginal_loglikelihood(lds, y) ≈ ll atol = 1e-9
    @test StateSpaceDynamics.marginal_loglikelihood(lds, [y]) ≈ ll atol = 1e-9

    # Multi-trial totals are additive across independent trials.
    _, y2 = rand(MersenneTwister(3605), lds, [300, 300])
    @test loglikelihood(lds, y2) ≈ loglikelihood(lds, y2[1]) + loglikelihood(lds, y2[2]) atol =
        1e-8

    # Element type is preserved.
    o32 = OscillatorStateModel(; a=Float32[0.97], ω=Float32[0.5], σ²=Float32[1.0])
    l32 = LinearDynamicalSystem(o32; R=Float32(0.2))
    _, y32 = rand(MersenneTwister(3606), l32, 300)
    @test loglikelihood(l32, y32) isa Float32
    return nothing
end

function test_structured_ragged_multitrial()
    fs = 100.0
    lengths = [150, 260, 80]
    for lds in (
        LinearDynamicalSystem(
            OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=fs); R=0.1
        ),
        LinearDynamicalSystem(AutoRegressiveStateModel(; coeff=[0.6, -0.3], σ²=1.0); R=0.1),
    )
        x, y = rand(MersenneTwister(3302), lds, lengths)
        @test length(y) == 3
        @test [size(yt, 2) for yt in y] == lengths
        elbos = fit!(lds, y; max_iter=15, progress=false)
        @test all(diff(elbos) .> -1e-6)
    end
    return nothing
end

"""
The ELBO reads the state model's IW/MN priors. It must do so through
`_state_logprior` — which dispatches on the state-model type — rather than touching
`state_model.Q_prior` and friends directly, so it stays evaluable for state models that
declare no such fields.

(This previously asserted the same property of the `KalmanWorkspace` constructor, which
was the prior-reading site before that path was retired.)
"""
function test_elbo_evaluable_for_structured()
    fs = 100.0
    for sm in (
        OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=fs),
        AutoRegressiveStateModel(; coeff=[0.6, -0.3], σ²=1.0),
    )
        lds = LinearDynamicalSystem(sm; R=0.1)
        _, y = rand(MersenneTwister(4130), lds, 200)
        val = elbo(lds, y)
        @test val isa Float64
        @test isfinite(val)
    end
    return nothing
end

function test_state_prior_accessors()
    osc = OscillatorStateModel(; a=[0.9], ω=[0.5], σ²=[1.0])
    ar = AutoRegressiveStateModel(; coeff=[0.5], σ²=1.0)

    # Structured models declare no IW/MN priors; the accessors must say so rather
    # than throwing a FieldError.
    for sm in (osc, ar)
        @test StateSpaceDynamics._q_prior(sm) === nothing
        @test StateSpaceDynamics._p0_prior(sm) === nothing
        @test StateSpaceDynamics._ab_prior(sm) === nothing
        # `OscillatorStateModel` does not override `update_initial_state_mean!`, so the
        # generic update runs for it and reads this accessor.
        @test StateSpaceDynamics._x0_prior(sm) === nothing
    end

    # A GaussianStateModel reports whatever it was given.
    g = GaussianStateModel(osc)
    @test StateSpaceDynamics._q_prior(g) === nothing

    gq = GaussianStateModel(;
        A=copy(g.A),
        Q=copy(g.Q),
        b=copy(g.b),
        x0=copy(g.x0),
        P0=copy(g.P0),
        Q_prior=IWPrior(; Ψ=Matrix{Float64}(I, 2, 2), ν=5.0),
    )
    @test StateSpaceDynamics._q_prior(gq) isa IWPrior
    @test StateSpaceDynamics._p0_prior(gq) === nothing
    return nothing
end

# ---------------------------------------------------------------------------
# Type preservation
# ---------------------------------------------------------------------------

"""
Float32 models must stay Float32 all the way through `rand` and `fit!` — the constructors
promote only across the parameters actually supplied, so a Float32 request is not
silently widened to Float64.
"""
function test_structured_type_preservation()
    osc32 = OscillatorStateModel(; a=Float32[0.98], ω=Float32[0.6], σ²=Float32[1.0])
    @test osc32 isa OscillatorStateModel{Float32}
    @test eltype(osc32.A) === Float32
    @test eltype(osc32.Q) === Float32
    @test eltype(osc32.a) === Float32
    @test eltype(osc32.P0) === Float32

    ar32 = AutoRegressiveStateModel(; coeff=Float32[0.5, -0.3], σ²=Float32(1.0))
    @test ar32 isa AutoRegressiveStateModel{Float32}
    @test eltype(ar32.A) === Float32
    @test ar32.q_floor isa Float32

    # Float64 remains the default for plain literals, and integers widen to Float64.
    @test OscillatorStateModel(; a=[0.98], ω=[0.6], σ²=[1.0]) isa
        OscillatorStateModel{Float64}
    @test OscillatorStateModel(; a=1, ω=1, σ²=1) isa OscillatorStateModel{Float64}
    @test AutoRegressiveStateModel(; coeff=[1, 0], σ²=1) isa
        AutoRegressiveStateModel{Float64}

    # End-to-end: sampling and fitting a Float32 model yields Float32 throughout.
    for sm in (osc32, ar32)
        lds = LinearDynamicalSystem(sm; R=Float32(0.1))
        x, y = rand(MersenneTwister(3401), lds, 400)
        @test eltype(x) === Float32
        @test eltype(y) === Float32
        elbos = fit!(lds, y; max_iter=10, progress=false)
        @test eltype(elbos) === Float32
        @test eltype(lds.state_model.A) === Float32
        @test eltype(lds.obs_model.R) === Float32
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Dynamics inputs are refused rather than silently mishandled
# ---------------------------------------------------------------------------

"""
The constrained M-steps derive their closed forms from a residual that assumes `b ≡ 0`
and `B ≡ 0`. Inputs are therefore unsupported: `B` is not a constructor keyword, and if
it is set by mutating the (mutable) struct afterwards, the M-step refuses rather than
silently returning updates that no longer maximize the Q-function.
"""
function test_structured_inputs_refused()
    fs = 100.0
    # `B` is not an accepted keyword on either constructor.
    @test_throws MethodError OscillatorStateModel(;
        a=[0.98], freq=[10.0], σ²=[1.0], fs=fs, B=reshape([1.0, 0.5], 2, 1)
    )
    @test_throws MethodError AutoRegressiveStateModel(;
        coeff=[0.6, -0.3], σ²=1.0, B=reshape([1.0, 0.0], 2, 1)
    )

    # Models are built with a zero-column B.
    osc = OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=fs)
    ar = AutoRegressiveStateModel(; coeff=[0.6, -0.3], σ²=1.0)
    @test size(osc.B) == (2, 0)
    @test size(ar.B) == (2, 0)

    # Mutating B afterwards trips the M-step guard with an actionable message.
    for sm in (osc, ar)
        sm.B = reshape([1.0, 0.5], 2, 1)
        lds = LinearDynamicalSystem(sm; R=0.1)
        u = [randn(MersenneTwister(3501), 1, 200)]
        yv = [randn(MersenneTwister(3502), 1, 200)]
        err = try
            fit!(lds, yv; ux=u, max_iter=2, progress=false)
            nothing
        catch e
            e
        end
        @test err isa ArgumentError
        @test occursin("does not support dynamics inputs", sprint(showerror, err))
    end
    return nothing
end

# ---------------------------------------------------------------------------
# Structured off-diagonal blocks and the steady-state smoother
# ---------------------------------------------------------------------------

"""
    test_structured_state_block_sizes()

The smoother takes `state_block_sizes` on trust to skip structurally-zero work, so the
claim has to actually hold: `A`, `Q` and `Q⁻¹A` must all be block-diagonal with the
advertised block sizes, for both structured families — and a plain `GaussianStateModel`
must advertise no structure at all.
"""
function test_structured_state_block_sizes()
    fs = 100.0
    cases = Any[
        Somata.OscillatorStateModel(; a=[0.98, 0.95, 0.9], freq=[5.0, 12.0, 25.0], σ²=[1.0, 2.0, 0.5], fs=fs) => [
            2, 2, 2
        ],
        Somata.AutoRegressiveStateModel(; coeff=[[0.5, -0.2], [0.9, -0.3, 0.1]], σ²=[1.0, 2.0]) => [
            2, 3
        ],
    ]

    for (sm, expected) in cases
        bs = SSD.state_block_sizes(sm)
        @test bs == expected
        @test sum(bs) == size(sm.A, 1)
        @test SSD.is_block_diagonal(sm.A, bs; atol=0)
        @test SSD.is_block_diagonal(sm.Q, bs; atol=0)
        # The off-diagonal precision blocks are ∓Q⁻¹A; this is the structure the
        # smoother actually exploits.
        @test SSD.is_block_diagonal(sm.Q \ sm.A, bs; atol=1e-10)
    end

    # No structure claimed for the unstructured model.
    gsm = GaussianStateModel(;
        A=[0.9 0.1; 0.0 0.8],
        Q=Matrix(0.5I, 2, 2),
        b=zeros(2),
        x0=zeros(2),
        P0=Matrix(1.0I, 2, 2),
    )
    @test SSD.state_block_sizes(gsm) === nothing
    return nothing
end

"""
    test_structured_steady_state_fit()

`fit!(...; steady_state_tol=τ)` must track the exact fit closely on an oscillator model,
and must leave the Newton step (hence `x_smooth`) untouched — the fast path only replaces
the covariance/log-det pass.
"""
function test_structured_steady_state_fit()
    rng = MersenneTwister(4242)
    fs = 100.0
    osc = Somata.OscillatorStateModel(;
        a=[0.99, 0.97], freq=[8.0, 22.0], σ²=[1.0, 1.0], fs=fs
    )
    lds = LinearDynamicalSystem(osc; R=0.5)
    _, y = rand(rng, lds, [1500])

    guess = LinearDynamicalSystem(
        Somata.OscillatorStateModel(;
            a=[0.95, 0.93], freq=[6.0, 25.0], σ²=[1.5, 1.5], fs=fs
        );
        R=0.8,
    )

    e_exact = StateSpaceDynamics.fit!(
        deepcopy(guess), y; max_iter=20, tol=0.0, progress=false
    )
    e_steady = StateSpaceDynamics.fit!(
        deepcopy(guess), y; max_iter=20, tol=0.0, progress=false, steady_state_tol=1e-12
    )

    @test length(e_exact) == length(e_steady) == 20
    @test isapprox(last(e_steady), last(e_exact); rtol=1e-6)
    # Monotone ELBO is the property that matters downstream; the fast path must keep it.
    @test all(diff(e_steady) .>= -1e-6 * abs(last(e_steady)))

    # A single smoothing pass: the Newton step is computed from the solve, which the
    # steady-state path does not touch, so the smoothed means must be bit-identical.
    tsteps = size(y[1], 2)
    D, p = guess.latent_dim, guess.obs_dim
    fs_ex = SSD.initialize_FilterSmooth(guess, tsteps)
    ws_ex = SSD.SmoothWorkspace(Float64, D, p, tsteps; sparse_hessian=false)
    SSD.smooth!(guess, fs_ex, y[1], ws_ex)

    fs_st = SSD.initialize_FilterSmooth(guess, tsteps)
    ws_st = SSD.SmoothWorkspace(
        Float64, D, p, tsteps; sparse_hessian=false, steady_state_tol=1e-12
    )
    SSD.smooth!(guess, fs_st, y[1], ws_st)

    @test fs_st.x_smooth == fs_ex.x_smooth
    @test isapprox(fs_st.p_smooth, fs_ex.p_smooth; rtol=1e-8, atol=1e-14)
    @test isapprox(fs_st.entropy, fs_ex.entropy; rtol=1e-8)
    return nothing
end

# ---------------------------------------------------------------------------
# Upstream attribution notice
# ---------------------------------------------------------------------------

"""
    test_somata_license_notice()

The ported models credit somata with a one-time `@info` notice. Pinned here because
all three properties are easy to break silently: the notice must name the upstream
project and its license, must be emitted only once per session, and must be
suppressible.

Deliberately tied to *first use*, not module load: a submodule's `__init__` runs when the
whole package is loaded, which would print for every `using StateSpaceDynamics`.
"""
function test_somata_license_notice()
    SOM = SSD.Somata
    notice = SOM._SOMATA_LICENSE_NOTICE
    for s in (
        "somata",
        "BSD 3-Clause Clear",
        "Patrick L. Purdon",
        "src/somata/LICENSE",
        "SSD_SOMATA_QUIET",
    )
        @test occursin(s, notice)
    end

    flag = SOM._NOTICE_PRINTED
    flag0 = flag[]
    env0 = get(ENV, "SSD_SOMATA_QUIET", nothing)
    # Records emitted by one call to `_license_notice_once`, captured rather than let
    # through to `stderr`.
    emitted() = first(Test.collect_test_logs(SOM._license_notice_once))
    try
        delete!(ENV, "SSD_SOMATA_QUIET")

        # Emitted on the first call, at `@info` level so it is colored and boxed ...
        flag[] = 0
        logs = emitted()
        @test length(logs) == 1
        @test logs[1].level == Logging.Info
        @test logs[1].message == notice
        # ... and never again in the same session.
        @test isempty(emitted())

        # Opting out silences it, in any of the accepted spellings.
        flag[] = 0
        for v in ("1", "true", "YES", " true ")
            ENV["SSD_SOMATA_QUIET"] = v
            @test SOM._notice_silenced()
            @test isempty(emitted())
        end

        # The variable is read at emit time, so clearing it restores the notice —
        # being silenced must not have consumed the once-per-session flag.
        ENV["SSD_SOMATA_QUIET"] = "0"
        @test !SOM._notice_silenced()
        logs = emitted()
        @test length(logs) == 1
        @test logs[1].message == notice

        # Every entry point is wired up: each one consumes the flag on first use.
        # (Checked via the flag rather than by inspecting the captured records.)
        entry_points = (
            () -> OscillatorStateModel(; a=[0.9], freq=[10.0], σ²=[1.0], fs=100.0),
            () -> AutoRegressiveStateModel(; coeff=[0.5], σ²=[1.0]),
            () -> CompositeStateModel(
                OscillatorStateModel(; a=[0.9], freq=[10.0], σ²=[1.0], fs=100.0)
            ),
            () ->
                dosc(randn(MersenneTwister(3601), 200); fs=100.0, osc_range=1, em_iters=2),
        )
        for f in entry_points
            flag[] = 0
            Test.collect_test_logs() do
                redirect_stdout(devnull) do
                    f()
                end
            end
            @test flag[] == 1
        end
    finally
        flag[] = flag0
        if env0 === nothing
            delete!(ENV, "SSD_SOMATA_QUIET")
        else
            (ENV["SSD_SOMATA_QUIET"] = env0)
        end
    end
    return nothing
end
