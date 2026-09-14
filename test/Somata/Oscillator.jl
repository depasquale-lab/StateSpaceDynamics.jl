# Tests for StateSpaceDynamics.Somata.OscillatorStateModel — the Matsuda oscillator
# state model ported from somata/basic_models/osc.py.

const SOM = StateSpaceDynamics.Somata

# ---------------------------------------------------------------------------
# Construction and structure
# ---------------------------------------------------------------------------

function test_osc_construction_from_omega()
    osc = OscillatorStateModel(; a=[0.9, 0.8], ω=[0.5, 1.0], σ²=[1.0, 2.0])

    @test ncomps(osc) == 2
    @test size(osc.A) == (4, 4)
    @test size(osc.Q) == (4, 4)
    @test osc.b == zeros(4)
    @test osc.x0 == zeros(4)
    @test size(osc.B) == (4, 0)
    @test osc.fs === nothing

    # A is blockdiag(aᵢ·R(ωᵢ))
    for (i, (a, ω)) in enumerate(zip([0.9, 0.8], [0.5, 1.0]))
        r = (2i - 1):(2i)
        @test osc.A[r, r] ≈ a * [cos(ω) -sin(ω); sin(ω) cos(ω)]
    end
    # Off-diagonal blocks are exactly zero — components are independent.
    @test all(iszero, osc.A[1:2, 3:4])
    @test all(iszero, osc.A[3:4, 1:2])

    # Q is blockdiag(σ²ᵢ·I₂)
    @test osc.Q ≈ Diagonal([1.0, 1.0, 2.0, 2.0])
    # P0 defaults to Q
    @test osc.P0 ≈ osc.Q
    return nothing
end

function test_osc_construction_from_hz()
    fs = 100.0
    osc = OscillatorStateModel(; a=0.99, freq=10.0, σ²=1.0, fs=fs)

    @test ncomps(osc) == 1
    @test osc.ω[1] ≈ 2π * 10.0 / fs
    @test oscillator_frequencies(osc)[1] ≈ 10.0

    # hz_to_rad / rad_to_hz round-trip
    @test rad_to_hz(hz_to_rad(7.5, fs), fs) ≈ 7.5
    @test hz_to_rad(fs / 2, fs) ≈ π          # Nyquist maps to π rad/sample

    # freq and ω agreeing is fine; disagreeing is an error
    @test OscillatorStateModel(; a=0.9, freq=10.0, ω=hz_to_rad(10.0, fs), σ²=1.0, fs=fs).ω[1] ≈
        hz_to_rad(10.0, fs)
    @test_throws ArgumentError OscillatorStateModel(;
        a=0.9, freq=10.0, ω=0.1, σ²=1.0, fs=fs
    )
    # freq without fs cannot be converted
    @test_throws ArgumentError OscillatorStateModel(; a=0.9, freq=10.0, σ²=1.0)
    # neither ω nor freq pins the frequency down
    @test_throws ArgumentError OscillatorStateModel(; a=0.9, σ²=1.0)
    return nothing
end

function test_osc_construction_validation()
    # Mismatched parameter lengths
    @test_throws StateSpaceDynamics.DimensionMismatchError OscillatorStateModel(;
        a=[0.9], ω=[0.5, 1.0], σ²=[1.0, 1.0]
    )
    @test_throws StateSpaceDynamics.DimensionMismatchError OscillatorStateModel(;
        a=[0.9, 0.9], ω=[0.5, 1.0], σ²=[1.0]
    )
    # Non-positive variance
    @test_throws ArgumentError OscillatorStateModel(; a=[0.9], ω=[0.5], σ²=[0.0])
    @test_throws ArgumentError OscillatorStateModel(; a=[0.9], ω=[0.5], σ²=[-1.0])
    # x0 of the wrong length
    @test_throws StateSpaceDynamics.DimensionMismatchError OscillatorStateModel(;
        a=[0.9], ω=[0.5], σ²=[1.0], x0=zeros(3)
    )
    # P0 must be block-diagonal with isotropic 2×2 blocks
    @test_throws ArgumentError OscillatorStateModel(;
        a=[0.9],
        ω=[0.5],
        σ²=[1.0],
        P0=[1.0 0.0; 0.0 2.0],      # anisotropic
    )
    @test_throws ArgumentError OscillatorStateModel(;
        a=[0.9],
        ω=[0.5],
        σ²=[1.0],
        P0=[1.0 0.3; 0.3 1.0],      # off-diagonal
    )
    @test_throws StateSpaceDynamics.DimensionMismatchError OscillatorStateModel(;
        a=[0.9], ω=[0.5], σ²=[1.0], P0=Matrix{Float64}(I, 3, 3)
    )
    # An isotropic P0 is accepted
    @test OscillatorStateModel(; a=[0.9], ω=[0.5], σ²=[1.0], P0=[4.0 0.0; 0.0 4.0]).P0 ≈
        [4.0 0.0; 0.0 4.0]
    return nothing
end

function test_osc_rotation_helpers()
    # _rot_block and _rot_params are inverses
    for a in (0.1, 0.5, 0.99), ω in (-2.0, -0.3, 0.0, 0.7, 3.0)
        F = SOM._rot_block(a, ω)
        a_rec, ω_rec = SOM._rot_params(F)
        @test a_rec ≈ a
        @test ω_rec ≈ ω
    end
    # A rotation block times its transpose is a²·I
    F = SOM._rot_block(0.8, 0.4)
    @test F * F' ≈ 0.8^2 * I(2)
    return nothing
end

function test_osc_lds_wrapper()
    osc = OscillatorStateModel(; a=[0.99, 0.95], ω=[0.3, 0.9], σ²=[1.0, 1.0])
    lds = LinearDynamicalSystem(osc; R=0.5)

    @test lds.latent_dim == 4
    @test lds.obs_dim == 1
    # Canonical Matsuda readout: real part of each oscillator, summed
    @test lds.obs_model.C == [1.0 0.0 1.0 0.0]
    @test lds.obs_model.R == fill(0.5, 1, 1)
    @test lds.obs_model.d == zeros(1)
    # C is held fixed by default
    @test lds.fit_bool == [true, true, true, true, false, true]

    # fit_C=true opens up the emission update
    @test LinearDynamicalSystem(osc; R=0.5, fit_C=true).fit_bool[5] == true
    # explicit fit_bool wins
    @test LinearDynamicalSystem(osc; R=0.5, fit_bool=fill(false, 6)).fit_bool ==
        fill(false, 6)

    # Custom multichannel C (oscillator component analysis style)
    C = [1.0 0.0 0.0 0.0; 0.0 0.0 1.0 0.0; 0.5 0.0 0.5 0.0]
    lds3 = LinearDynamicalSystem(osc; C=C, R=Matrix{Float64}(0.1I, 3, 3))
    @test lds3.obs_dim == 3
    @test lds3.obs_model.C == C

    # Shape errors
    @test_throws StateSpaceDynamics.DimensionMismatchError LinearDynamicalSystem(
        osc; C=zeros(1, 3)
    )
    @test_throws StateSpaceDynamics.DimensionMismatchError LinearDynamicalSystem(
        osc; C=C, R=0.1
    )
    return nothing
end

function test_osc_to_gaussian_state_model()
    osc = OscillatorStateModel(; a=[0.9], ω=[0.5], σ²=[1.0])
    gsm = GaussianStateModel(osc)

    @test gsm isa GaussianStateModel
    @test gsm.A == osc.A
    @test gsm.Q == osc.Q
    @test gsm.b == osc.b
    @test gsm.x0 == osc.x0
    @test gsm.P0 == osc.P0
    # A copy, not a view — mutating the plain model must not touch the oscillator
    gsm.A[1, 1] = 99.0
    @test osc.A[1, 1] != 99.0
    return nothing
end

# ---------------------------------------------------------------------------
# M-step correctness
# ---------------------------------------------------------------------------

"""
Build an LDS, smooth one dataset, and return the aggregated sufficient statistics
plus a workspace — the inputs the `update_*!` functions consume.
"""
function _osc_suff_stats(lds, y)
    tsteps = [size(yt, 2) for yt in y]
    tfs = StateSpaceDynamics.initialize_FilterSmooth(lds, tsteps)
    sws = StateSpaceDynamics.SmoothWorkspace(
        Float64, lds.latent_dim, lds.obs_dim, maximum(tsteps); ntrials=length(y)
    )
    pool = [sws]
    empty_u = [zeros(Float64, 0, t) for t in tsteps]
    suf = StateSpaceDynamics._initialize_td_sufficient_statistics(Float64, lds, tsteps)
    StateSpaceDynamics._td_init_const_blocks!(sws, lds, tsteps, y, empty_u, empty_u)
    StateSpaceDynamics.estep!(lds, suf, tfs, y, empty_u, empty_u, pool)
    return suf, sws
end

"""
The oscillator M-step maximizes the Q-function over `(a, ω, σ²)` in closed form. Verify
that against a brute-force numerical maximization of the same Q-function, which is the
only independent check that the closed form (and the sufficient-statistic index mapping
it relies on) is correct.
"""
function test_osc_mstep_matches_numerical_optimum()
    fs = 100.0
    truth = OscillatorStateModel(; a=[0.97], freq=[11.0], σ²=[1.0], fs=fs)
    _, y = rand(MersenneTwister(202), LinearDynamicalSystem(truth; R=0.05), 1200)

    lds = LinearDynamicalSystem(
        OscillatorStateModel(; a=[0.9], freq=[15.0], σ²=[2.0], fs=fs); R=0.1
    )
    suf, sws = _osc_suff_stats(lds, [y])

    # Closed-form updates (A first, then Q — the order `mstep!` uses).
    StateSpaceDynamics.update_A_b!(lds, suf, sws)
    StateSpaceDynamics.update_Q!(lds, suf, sws)
    a_cf, ω_cf, σ²_cf = lds.state_model.a[1], lds.state_model.ω[1], lds.state_model.σ²[1]

    # The Q-function for one oscillator, up to constants, in terms of the four scalar
    # contractions of the dynamics sufficient statistics.
    trA, trB, rtB, trC = SOM._osc_block_stats(suf, 1, 0)
    n = 2 * suf.dyn_n
    function negQ(p)
        a, ω, logσ² = p[1], p[2], p[3]
        σ² = exp(logσ²)
        ss = trC - 2a * (cos(ω) * trB + sin(ω) * rtB) + a^2 * trA
        return 0.5 * (n * logσ² + ss / σ²)
    end

    res = Optim.optimize(
        negQ,
        [a_cf, ω_cf, log(σ²_cf)],
        Optim.NelderMead(),
        Optim.Options(; g_tol=1e-14, iterations=20_000),
    )
    a_num, ω_num, σ²_num = Optim.minimizer(res)[1],
    Optim.minimizer(res)[2],
    exp(Optim.minimizer(res)[3])

    @test a_cf ≈ a_num rtol = 1e-4
    @test ω_cf ≈ ω_num rtol = 1e-4
    @test σ²_cf ≈ σ²_num rtol = 1e-4
    # The closed form must be at least as good as what the optimizer found.
    @test negQ([a_cf, ω_cf, log(σ²_cf)]) <= negQ(Optim.minimizer(res)) + 1e-8
    return nothing
end

"The M-step must leave A, Q and P0 inside the oscillator's structural family."
function test_osc_mstep_preserves_structure()
    fs = 100.0
    truth = OscillatorStateModel(; a=[0.98, 0.93], freq=[7.0, 19.0], σ²=[1.0, 0.5], fs=fs)
    _, y = rand(MersenneTwister(303), LinearDynamicalSystem(truth; R=0.05), [400, 400])

    lds = LinearDynamicalSystem(
        OscillatorStateModel(; a=[0.9, 0.9], freq=[10.0, 16.0], σ²=[1.0, 1.0], fs=fs); R=0.1
    )
    fit!(lds, y; max_iter=25, progress=false)
    sm = lds.state_model

    # A: exactly block-diagonal, each block exactly a damped rotation
    @test all(iszero, sm.A[1:2, 3:4])
    @test all(iszero, sm.A[3:4, 1:2])
    for i in 1:2
        r = (2i - 1):(2i)
        @test sm.A[r, r] ≈ SOM._rot_block(sm.a[i], sm.ω[i])
    end
    # Q and P0: block-diagonal, isotropic within each block
    @test sm.Q ≈ Diagonal([sm.σ²[1], sm.σ²[1], sm.σ²[2], sm.σ²[2]])
    @test isdiag(sm.P0)
    @test sm.P0[1, 1] ≈ sm.P0[2, 2]
    @test sm.P0[3, 3] ≈ sm.P0[4, 4]
    # b stays identically zero — the oscillator has no bias
    @test sm.b == zeros(4)
    # C was not fit
    @test lds.obs_model.C == [1.0 0.0 1.0 0.0]
    return nothing
end

function test_osc_fit_bool_gating()
    fs = 100.0
    lds = LinearDynamicalSystem(
        OscillatorStateModel(; a=[0.9], freq=[10.0], σ²=[1.0], fs=fs);
        R=0.1,
        fit_bool=[false, false, false, false, false, false],
    )
    _, y = rand(MersenneTwister(404), lds, 300)

    before = (
        a=copy(lds.state_model.a),
        ω=copy(lds.state_model.ω),
        σ²=copy(lds.state_model.σ²),
        x0=copy(lds.state_model.x0),
        P0=copy(lds.state_model.P0),
        R=copy(lds.obs_model.R),
    )
    fit!(lds, y; max_iter=5, progress=false)

    @test lds.state_model.a == before.a
    @test lds.state_model.ω == before.ω
    @test lds.state_model.σ² == before.σ²
    @test lds.state_model.x0 == before.x0
    @test lds.state_model.P0 == before.P0
    @test lds.obs_model.R == before.R
    return nothing
end

# ---------------------------------------------------------------------------
# EM behaviour
# ---------------------------------------------------------------------------

function test_osc_em_recovers_parameters()
    fs = 100.0
    truth = OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=fs)
    _, y = rand(MersenneTwister(505), LinearDynamicalSystem(truth; R=0.1), 4000)

    lds = LinearDynamicalSystem(
        OscillatorStateModel(; a=[0.9], freq=[13.0], σ²=[2.0], fs=fs); R=0.2
    )
    elbos = fit!(lds, y; max_iter=200, tol=1e-9, progress=false)
    sm = lds.state_model

    @test all(diff(elbos) .> -1e-6)                       # monotone ELBO
    @test sm.a[1] ≈ 0.98 atol = 0.02
    @test oscillator_frequencies(sm)[1] ≈ 10.0 atol = 0.2
    @test sm.σ²[1] ≈ 1.0 atol = 0.15
    @test lds.obs_model.R[1] ≈ 0.1 atol = 0.05
    return nothing
end

function test_osc_em_multi_component_multi_trial()
    fs = 100.0
    truth = OscillatorStateModel(; a=[0.99, 0.96], freq=[6.0, 22.0], σ²=[1.0, 0.6], fs=fs)
    _, y = rand(MersenneTwister(606), LinearDynamicalSystem(truth; R=0.05), fill(1500, 3))

    lds = LinearDynamicalSystem(
        OscillatorStateModel(; a=[0.95, 0.95], freq=[8.0, 18.0], σ²=[1.0, 1.0], fs=fs);
        R=0.1,
    )
    elbos = fit!(lds, y; max_iter=300, tol=1e-9, progress=false)
    sm = lds.state_model

    @test all(diff(elbos) .> -1e-6)
    @test sm.a ≈ [0.99, 0.96] atol = 0.03
    @test oscillator_frequencies(sm) ≈ [6.0, 22.0] atol = 0.3
    @test sm.σ² ≈ [1.0, 0.6] atol = 0.2
    return nothing
end

"""
`P0` is only identified by the *initial* timestep of each trial, so recovering it needs
many trials. With 400 short trials it should land on the truth.
"""
function test_osc_em_recovers_P0()
    fs = 100.0
    truth = OscillatorStateModel(;
        a=[0.97], freq=[12.0], σ²=[1.0], fs=fs, P0=[4.0 0.0; 0.0 4.0]
    )
    _, y = rand(MersenneTwister(707), LinearDynamicalSystem(truth; R=0.05), fill(60, 400))

    lds = LinearDynamicalSystem(
        OscillatorStateModel(;
            a=[0.93], freq=[15.0], σ²=[2.0], fs=fs, P0=[1.0 0.0; 0.0 1.0]
        );
        R=0.1,
    )
    elbos = fit!(lds, y; max_iter=400, tol=1e-10, progress=false)

    @test all(diff(elbos) .> -1e-6)
    @test lds.state_model.P0[1, 1] ≈ 4.0 atol = 0.6
    @test lds.state_model.P0[1, 1] ≈ lds.state_model.P0[2, 2]
    return nothing
end

"""
The oscillator is a strict submodel of an unconstrained `GaussianStateModel`, so on the
same data the unconstrained fit can never achieve a *lower* final ELBO. This catches a
constrained M-step that is subtly not a maximizer.
"""
function test_osc_constrained_elbo_below_unconstrained()
    fs = 100.0
    truth = OscillatorStateModel(; a=[0.97], freq=[12.0], σ²=[1.0], fs=fs)
    _, y = rand(MersenneTwister(808), LinearDynamicalSystem(truth; R=0.05), fill(60, 200))

    start = () -> OscillatorStateModel(; a=[0.93], freq=[15.0], σ²=[2.0], fs=fs)
    con = LinearDynamicalSystem(start(); R=0.1)
    e_con = fit!(con, y; max_iter=300, tol=1e-10, progress=false)

    unc = LinearDynamicalSystem(
        GaussianStateModel(start()),
        GaussianObservationModel(copy(con.obs_model.C), fill(0.1, 1, 1), zeros(1));
        fit_bool=[true, true, true, true, false, true],
    )
    e_unc = fit!(unc, y; max_iter=300, tol=1e-10, progress=false)

    @test e_unc[end] >= e_con[end] - 1e-6

    # The free A should still land close to a damped rotation, since the truth is one.
    a_u, ω_u = SOM._rot_params(unc.state_model.A)
    @test maximum(abs, unc.state_model.A - SOM._rot_block(a_u, ω_u)) < 0.1
    @test rad_to_hz(ω_u, fs) ≈ 12.0 atol = 1.0
    return nothing
end

# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

function test_osc_vm_prior_pulls_frequency()
    fs = 100.0
    truth = OscillatorStateModel(; a=[0.97], freq=[12.0], σ²=[1.0], fs=fs)
    _, y = rand(MersenneTwister(909), LinearDynamicalSystem(truth; R=0.05), 4000)

    target = 30.0   # far from the truth, so a strong prior must visibly drag ω
    fits = map((nothing, 1e2, 1e4, 1e7)) do κ
        pr = κ === nothing ? nothing : VMPrior(; μ=hz_to_rad(target, fs), κ=κ)
        lds = LinearDynamicalSystem(
            OscillatorStateModel(; a=[0.9], freq=[20.0], σ²=[1.0], fs=fs, ω_prior=pr);
            R=0.1,
        )
        elbos = fit!(lds, y; max_iter=250, tol=1e-10, progress=false)
        @test all(diff(elbos) .> -1e-6)     # monotone with the prior term included
        oscillator_frequencies(lds.state_model)[1]
    end

    @test fits[1] ≈ 12.0 atol = 0.5          # no prior -> the data win
    @test fits[4] ≈ target atol = 0.5        # overwhelming prior -> the prior wins
    @test issorted(fits)                     # stronger κ moves monotonically toward 30 Hz
    return nothing
end

function test_osc_ig_prior_shrinks_variance()
    fs = 100.0
    truth = OscillatorStateModel(; a=[0.97], freq=[12.0], σ²=[1.0], fs=fs)
    _, y = rand(MersenneTwister(111), LinearDynamicalSystem(truth; R=0.05), 4000)

    mode = 10.0     # well above the true σ² of 1.0
    fits = map((nothing, 0.1, 2.0, 50.0)) do hp
        pr = hp === nothing ? nothing : IGPrior(; mode=mode, hyperparameter=hp)
        lds = LinearDynamicalSystem(
            OscillatorStateModel(; a=[0.9], freq=[12.0], σ²=[1.0], fs=fs, σ²_prior=pr);
            R=0.1,
        )
        elbos = fit!(lds, y; max_iter=250, tol=1e-10, progress=false)
        @test all(diff(elbos) .> -1e-6)
        lds.state_model.σ²[1]
    end

    @test fits[1] ≈ 1.0 atol = 0.15          # no prior -> the data win
    @test fits[4] ≈ mode atol = 0.5          # overwhelming prior -> shrink to the mode
    @test issorted(fits)
    return nothing
end

function test_osc_per_component_priors()
    fs = 100.0
    truth = OscillatorStateModel(; a=[0.98, 0.96], freq=[8.0, 20.0], σ²=[1.0, 1.0], fs=fs)
    _, y = rand(MersenneTwister(222), LinearDynamicalSystem(truth; R=0.05), 4000)

    # Pin only the second oscillator; leave the first free.
    lds = LinearDynamicalSystem(
        OscillatorStateModel(;
            a=[0.95, 0.95],
            freq=[8.0, 20.0],
            σ²=[1.0, 1.0],
            fs=fs,
            ω_prior=[nothing, VMPrior(; μ=hz_to_rad(35.0, fs), κ=1e7)],
        );
        R=0.1,
    )
    elbos = fit!(lds, y; max_iter=250, tol=1e-10, progress=false)
    f = oscillator_frequencies(lds.state_model)

    @test all(diff(elbos) .> -1e-6)
    @test f[1] ≈ 8.0 atol = 0.5              # free component tracks the data
    @test f[2] ≈ 35.0 atol = 0.5             # pinned component tracks the prior
    return nothing
end

function test_osc_prior_expansion()
    # A single prior broadcasts to every component
    osc = OscillatorStateModel(;
        a=[0.9, 0.9, 0.9],
        ω=[0.2, 0.5, 0.9],
        σ²=[1.0, 1.0, 1.0],
        ω_prior=VMPrior(; μ=0.5, κ=100.0),
        σ²_prior=IGPrior(; mode=2.0),
    )
    @test length(osc.ω_prior) == 3
    @test all(p -> p isa VMPrior, osc.ω_prior)
    @test length(osc.σ²_prior) == 3
    @test all(p -> p isa IGPrior, osc.σ²_prior)

    # No prior -> all `nothing`
    osc0 = OscillatorStateModel(; a=[0.9, 0.9], ω=[0.2, 0.5], σ²=[1.0, 1.0])
    @test all(isnothing, osc0.ω_prior)
    @test all(isnothing, osc0.σ²_prior)

    # Wrong-length prior vector is rejected
    @test_throws ArgumentError OscillatorStateModel(;
        a=[0.9, 0.9],
        ω=[0.2, 0.5],
        σ²=[1.0, 1.0],
        ω_prior=[VMPrior(; μ=0.5), VMPrior(; μ=0.5), VMPrior(; μ=0.5)],
    )
    return nothing
end

function test_osc_prior_helpers()
    ss, n = 10.0, 20.0
    # At hyperparameter = 0 the somata parameterization leaves a weak residual prior
    # (α = 0 but β = mode), so the update is NOT the MLE — see the `ig_map` docstring.
    @test StateSpaceDynamics.ig_map(IGPrior(; mode=3.0, hyperparameter=0.0), ss, n) ≈
        (3.0 + ss / 2) / (n / 2 + 1)
    @test StateSpaceDynamics.ig_map(IGPrior(; mode=3.0, hyperparameter=0.0), ss, n) !=
        ss / n
    # The MLE is approached as n -> ∞ with a small hyperparameter — but only when `ss` is
    # scaled with `n`, since it is a sum of squares over `n` samples. Holding `ss` fixed
    # while growing `n` instead drives the per-sample variance to zero.
    s = 0.5                      # per-sample residual variance
    errs = map((1e3, 1e5, 1e7)) do n_big
        est = StateSpaceDynamics.ig_map(
            IGPrior(; mode=3.0, hyperparameter=1e-8), n_big * s, n_big
        )
        abs(est - s)
    end
    @test issorted(errs; rev=true)          # error shrinks as O(1/n)
    @test errs[end] < 1e-6                  # and is negligible by n = 1e7
    # With a non-negligible hyperparameter the large-n limit is the weighted blend
    # (mode·hp + s)/(1 + hp), not the MLE.
    let n_big = 1e7, hp = 0.25, mode = 3.0
        @test StateSpaceDynamics.ig_map(
            IGPrior(; mode=mode, hyperparameter=hp), n_big * s, n_big
        ) ≈ (mode * hp + s) / (1 + hp) rtol = 1e-4
    end
    # ...and the prior mode as the hyperparameter -> ∞
    @test StateSpaceDynamics.ig_map(IGPrior(; mode=3.0, hyperparameter=1e10), ss, n) ≈ 3.0 rtol =
        1e-6
    # Monotone in the hyperparameter: stronger prior moves σ² toward the mode
    seq = [
        StateSpaceDynamics.ig_map(IGPrior(; mode=3.0, hyperparameter=hp), ss, n) for
        hp in (0.0, 0.1, 1.0, 10.0, 1e6)
    ]
    @test issorted(seq)          # mode 3.0 is above the MLE 0.5, so the sequence rises
    @test seq[end] ≈ 3.0 rtol = 1e-4

    # vm_map_angle with no prior is the plain MLE angle
    @test StateSpaceDynamics.vm_map_angle(nothing, 1.0, 2.0) ≈ atan(1.0, 2.0)
    # κ = 0 is a uniform prior, so it must agree with the MLE
    @test StateSpaceDynamics.vm_map_angle(VMPrior(; μ=1.0, κ=0.0), 1.0, 2.0) ≈
        atan(1.0, 2.0)
    # Overwhelming κ pins the angle to μ
    @test StateSpaceDynamics.vm_map_angle(VMPrior(; μ=0.7, κ=1e12), 1.0, 2.0) ≈ 0.7 rtol =
        1e-6

    # vm_logprior_term is maximal at ω = μ
    @test StateSpaceDynamics.vm_logprior_term(0.7, VMPrior(; μ=0.7, κ=5.0)) ≈ 5.0
    @test StateSpaceDynamics.vm_logprior_term(0.7 + 0.3, VMPrior(; μ=0.7, κ=5.0)) < 5.0

    # Constructor validation
    @test_throws ArgumentError IGPrior(; mode=0.0)
    @test_throws ArgumentError IGPrior(; mode=-1.0)
    @test_throws ArgumentError IGPrior(; mode=1.0, hyperparameter=-0.1)
    @test_throws ArgumentError VMPrior(; μ=0.0, κ=-1.0)
    return nothing
end

# ---------------------------------------------------------------------------
# Theoretical spectra
# ---------------------------------------------------------------------------

function test_osc_theoretical_spectrum()
    fs = 100.0
    osc = OscillatorStateModel(; a=[0.99, 0.97], freq=[6.0, 22.0], σ²=[1.0, 0.5], fs=fs)
    f, h = theoretical_spectrum(osc)

    @test length(f) == 4097
    @test size(h) == (4097, 2)
    @test first(f) == 0.0
    @test last(f) ≈ fs / 2
    @test all(isfinite, h)
    @test all(>=(0), h)

    # Each component's PSD peaks at its own frequency.
    @test f[argmax(h[:, 1])] ≈ 6.0 atol = 0.3
    @test f[argmax(h[:, 2])] ≈ 22.0 atol = 0.3

    # nfreq is honoured, and fs can be supplied explicitly
    f2, h2 = theoretical_spectrum(osc; nfreq=256)
    @test length(f2) == 256 && size(h2) == (256, 2)
    @test theoretical_spectrum(osc; fs=fs)[1] ≈ f

    # Higher damping -> sharper peak (larger peak-to-median ratio)
    sharp = OscillatorStateModel(; a=[0.995], freq=[10.0], σ²=[1.0], fs=fs)
    broad = OscillatorStateModel(; a=[0.85], freq=[10.0], σ²=[1.0], fs=fs)
    _, hs = theoretical_spectrum(sharp)
    _, hb = theoretical_spectrum(broad)
    @test maximum(hs) / median(hs) > maximum(hb) / median(hb)

    # A model with no `fs` warns about the units rather than erroring, and falls back to
    # fs = 1.0 — so the grid runs 0 to the normalized Nyquist of 0.5 cycles/sample.
    osc_nofs = OscillatorStateModel(; a=[0.9], ω=[0.5], σ²=[1.0])
    f_norm, h_norm = @test_logs (:warn,) match_mode = :any theoretical_spectrum(osc_nofs)
    @test first(f_norm) == 0.0
    @test last(f_norm) ≈ 0.5
    @test size(h_norm) == (4097, 1)
    @test all(isfinite, h_norm)

    # Supplying `fs` explicitly is the documented fix and must stay quiet — including
    # `fs=1.0`, which is a deliberate request for the normalized axis.
    @test_logs theoretical_spectrum(osc_nofs; fs=fs)
    @test_logs theoretical_spectrum(osc_nofs; fs=1.0)
    @test theoretical_spectrum(osc_nofs; fs=1.0)[1] ≈ f_norm

    # Errors
    @test_throws ArgumentError theoretical_spectrum(osc; nfreq=1)
    return nothing
end

function test_osc_theoretical_phase()
    fs = 100.0
    osc = OscillatorStateModel(; a=[0.99], freq=[10.0], σ²=[1.0], fs=fs)
    rads, phase = theoretical_phase(osc)

    @test length(rads) == 4097
    @test size(phase) == (4097, 1)
    @test first(rads) ≈ -π
    @test last(rads) ≈ π
    @test all(isfinite, phase)
    @test all(p -> -π <= p <= π, phase)

    @test size(theoretical_phase(osc; nfreq=64)[2]) == (64, 1)
    @test_throws ArgumentError theoretical_phase(osc; nfreq=1)
    return nothing
end

function test_osc_spectral_coeff_degenerate_cases()
    # The ARMA(2,1) reduction is singular at a = 0, a = 1 and cos ω = 0; each must fall
    # back to a finite value rather than producing NaN/Inf.
    for (a, ω) in ((0.0, 0.5), (1.0, 0.5), (0.9, π / 2))
        v, b = SOM._matsuda_spectral_coeffs(a, ω, 1.0)
        @test isfinite(v)
        @test isfinite(b)
    end
    osc = OscillatorStateModel(; a=[1.0], freq=[25.0], σ²=[1.0], fs=100.0)
    _, h = theoretical_spectrum(osc; nfreq=128)
    @test all(isfinite, h)
    return nothing
end

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

function test_osc_show()
    fs = 100.0
    osc = OscillatorStateModel(; a=[0.99], freq=[10.0], σ²=[1.0], fs=fs)
    s = sprint(show, osc)
    @test occursin("Oscillator State Model", s)
    @test occursin("Oscillators: 1", s)
    @test occursin("latent_dim = 2", s)
    @test occursin("Hz", s)

    # Without fs the Hz line is omitted and fs reads "not set"
    s_nofs = sprint(show, OscillatorStateModel(; a=[0.9], ω=[0.5], σ²=[1.0]))
    @test occursin("not set", s_nofs)

    # Prior summary appears only when priors are set
    s_pr = sprint(
        show,
        OscillatorStateModel(;
            a=[0.9],
            ω=[0.5],
            σ²=[1.0],
            ω_prior=VMPrior(; μ=0.5),
            σ²_prior=IGPrior(; mode=1.0),
        ),
    )
    @test occursin("VMPrior on ω", s_pr)
    @test occursin("IGPrior on σ²", s_pr)
    @test !occursin("Priors:", s_nofs)

    # Many components switch to the compact summary form
    n = 6
    s_big = sprint(
        show,
        OscillatorStateModel(;
            a=fill(0.9, n), ω=range(0.1, 1.0; length=n), σ²=fill(1.0, n)
        ),
    )
    @test occursin("size(a)", s_big)

    # The LDS wrapper nests the oscillator's own display
    s_lds = sprint(show, LinearDynamicalSystem(osc; R=0.1))
    @test occursin("Linear Dynamical System", s_lds)
    @test occursin("Oscillator State Model", s_lds)
    return nothing
end
