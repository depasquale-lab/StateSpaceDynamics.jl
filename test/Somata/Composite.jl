# Tests for StateSpaceDynamics.Somata.CompositeStateModel — additive composition of the
# structured state models (oscillators + AR(p) background) into one latent state space.
#
# The architectural claim under test: because each component's blocks are dynamically
# independent, its closed-form M-step depends only on its own sub-block of the sufficient
# statistics, so stacking components is exact rather than approximate. Everything below
# pins one consequence of that — with the `offset` bookkeeping being the part that can
# actually go wrong (a component reading another's statistics), hence the numerical-
# optimum, permutation and single-component-equivalence tests.

"Sufficient statistics and workspace for one E-step at the model's current parameters."
function _cm_suff_stats(lds, y)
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

"A 10 Hz oscillator plus an AR(2) broadband background — the canonical composite."
function _osc_plus_ar(;
    a=0.98,
    freq=10.0,
    σ²_osc=1.0,
    coeff=[0.6, -0.2],
    σ²_ar=0.5,
    fs=100.0,
    q_floor=1e-4,
    ω_prior=nothing,
    σ²_prior=nothing,
)
    osc = OscillatorStateModel(; a=[a], freq=[freq], σ²=[σ²_osc], fs=fs, ω_prior=ω_prior)
    ar = AutoRegressiveStateModel(;
        coeff=coeff, σ²=[σ²_ar], q_floor=q_floor, σ²_prior=σ²_prior
    )
    return CompositeStateModel(osc, ar)
end

# ---------------------------------------------------------------------------
# Construction and structure
# ---------------------------------------------------------------------------

function test_composite_construction()
    osc = OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=100.0)
    ar = AutoRegressiveStateModel(; coeff=[0.6, -0.2], σ²=[0.5])
    cm = CompositeStateModel(osc, ar)

    # Components are stored by reference and in order — they are the handles to the
    # fitted parameters afterwards.
    @test length(cm.components) == 2
    @test cm.components[1] === osc
    @test cm.components[2] === ar
    @test ncomps(cm) == 2                        # one oscillator + one AR process
    @test size(cm.A) == (4, 4)
    @test SSD.state_block_sizes(cm) == [2, 2]

    # Block-diagonal assembly: each component's matrices sit in its own block, and the
    # off-diagonal blocks are exactly (not approximately) zero.
    @test cm.A[1:2, 1:2] == osc.A
    @test cm.A[3:4, 3:4] == ar.A
    @test cm.A[1:2, 3:4] == zeros(2, 2)
    @test cm.A[3:4, 1:2] == zeros(2, 2)
    @test cm.Q[1:2, 1:2] == osc.Q
    @test cm.Q[3:4, 3:4] == ar.Q
    @test cm.P0[1:2, 1:2] == osc.P0
    @test cm.P0[3:4, 3:4] == ar.P0
    @test cm.x0 == vcat(osc.x0, ar.x0)

    @test cm.b == zeros(4)
    @test size(cm.B) == (4, 0)
    @test isposdef(cm.Q)
    @test isposdef(cm.P0)
    return nothing
end

"`+` is the public spelling of composition, and it flattens rather than nesting."
function test_composite_plus_flattens()
    fs = 100.0
    osc1 = OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=fs)
    ar = AutoRegressiveStateModel(; coeff=[0.6, -0.2], σ²=[0.5])
    osc2 = OscillatorStateModel(; a=[0.95], freq=[25.0], σ²=[0.5], fs=fs)

    cm = osc1 + ar
    @test cm isa CompositeStateModel{Float64}
    @test cm.components === (osc1, ar)

    # Nested composites are spliced, so `components` is always a flat tuple of leaves,
    # and association does not matter.
    left = (osc1 + ar) + osc2
    right = osc1 + (ar + osc2)
    @test left.components === (osc1, ar, osc2)
    @test right.components === (osc1, ar, osc2)
    @test left.A == right.A
    @test SSD.state_block_sizes(left) == [2, 2, 2]
    @test size(left.A) == (6, 6)

    # A single-component composite is legal (useful for uniform code paths).
    solo = CompositeStateModel(osc1)
    @test solo.components === (osc1,)
    @test solo.A == osc1.A
    return nothing
end

function test_composite_construction_validation()
    osc = OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=100.0)
    ar = AutoRegressiveStateModel(; coeff=[0.6, -0.2], σ²=[0.5])

    @test_throws ArgumentError CompositeStateModel()

    # Passing the same object twice would alias one parameter set across two blocks.
    @test_throws ArgumentError CompositeStateModel(osc, osc)
    # ... whereas a copy is the legitimate way to ask for two like-initialized blocks.
    cm = CompositeStateModel(osc, deepcopy(osc))
    @test cm.components[1] !== cm.components[2]
    @test cm.A[1:2, 1:2] == cm.A[3:4, 3:4]

    # The unconstrained GaussianStateModel has no per-block M-step, so it is refused
    # rather than silently mis-fit.
    gsm = GaussianStateModel(;
        A=fill(0.9, 1, 1), Q=fill(0.1, 1, 1), b=zeros(1), x0=zeros(1), P0=fill(1.0, 1, 1)
    )
    @test SSD.Somata.supports_block_mstep(gsm) == false
    @test SSD.Somata.supports_block_mstep(osc) == true
    @test SSD.Somata.supports_block_mstep(ar) == true
    @test_throws ArgumentError CompositeStateModel(osc, gsm)

    # Mixed element types would make the assembled matrices ambiguous.
    osc32 = OscillatorStateModel(; a=[0.98f0], freq=[10.0f0], σ²=[1.0f0], fs=100.0f0)
    @test_throws ArgumentError CompositeStateModel(osc32, ar)
    return nothing
end

function test_composite_lds_wrapper()
    cm = _osc_plus_ar()
    lds = LinearDynamicalSystem(cm; R=0.1)

    # Default readout: one channel observing the *sum* of the components — the
    # oscillator's real part plus the AR process's leading coordinate.
    @test lds.obs_model.C == [1.0 0.0 1.0 0.0]
    @test lds.obs_model.R == fill(0.1, 1, 1)
    @test lds.obs_model.d == zeros(1)
    @test lds.latent_dim == 4
    @test lds.obs_dim == 1
    @test lds.state_input_dim == 0
    # C is pinned by default; the decomposition is only identified once it is.
    @test lds.fit_bool == [true, true, true, true, false, true]
    @test LinearDynamicalSystem(cm; R=0.1, fit_C=true).fit_bool[5] == true

    # A custom multichannel readout, and an explicit bias.
    C = [1.0 0.0 1.0 0.0; 0.0 1.0 0.0 0.0]
    lds2 = LinearDynamicalSystem(cm; C=C, R=Matrix(0.2I, 2, 2), d=[0.5, -0.5])
    @test lds2.obs_model.C == C
    @test lds2.obs_dim == 2
    @test lds2.obs_model.d == [0.5, -0.5]

    @test_throws SSD.DimensionMismatchError LinearDynamicalSystem(cm; C=ones(1, 3))
    @test_throws SSD.DimensionMismatchError LinearDynamicalSystem(cm; C=ones(2, 4), R=0.1)
    return nothing
end

function test_composite_to_gaussian_state_model()
    cm = _osc_plus_ar()
    gsm = GaussianStateModel(cm)

    @test gsm isa GaussianStateModel{Float64}
    @test gsm.A == cm.A
    @test gsm.Q == cm.Q
    @test gsm.b == cm.b
    @test gsm.x0 == cm.x0
    @test gsm.P0 == cm.P0
    @test size(gsm.B) == (4, 0)
    # A copy, not a view — refitting the unconstrained model must not touch the composite.
    @test gsm.A !== cm.A
    @test SSD.state_block_sizes(gsm) === nothing
    return nothing
end

# ---------------------------------------------------------------------------
# M-step
# ---------------------------------------------------------------------------

"""
The composite M-step is the components' closed forms applied at their own offsets. Check
it against a brute-force maximization of the *joint* Q-function over all six free
parameters at once. This is the test that would fail if a component read the wrong block
of the sufficient statistics: the closed form would then not be a maximizer of the joint
objective.
"""
function test_composite_mstep_matches_numerical_optimum()
    fs = 100.0
    q_floor = 1e-4
    truth = _osc_plus_ar(; a=0.97, freq=11.0, coeff=[0.5, -0.3], σ²_ar=0.7, fs=fs)
    _, y = rand(MersenneTwister(4101), LinearDynamicalSystem(truth; R=0.05), 1500)

    cm = _osc_plus_ar(;
        a=0.9, freq=15.0, σ²_osc=2.0, coeff=[0.1, 0.1], σ²_ar=1.0, fs=fs, q_floor=q_floor
    )
    lds = LinearDynamicalSystem(cm; R=0.1)
    suf, sws = _cm_suff_stats(lds, [y])

    # Closed-form updates, in the order `mstep!` uses.
    SSD.update_A_b!(lds, suf, sws)
    SSD.update_Q!(lds, suf, sws)
    osc, ar = cm.components
    p_cf = [
        osc.a[1], osc.ω[1], log(osc.σ²[1]), ar.coeff[1][1], ar.coeff[1][2], log(ar.σ²[1])
    ]

    # The joint Q-function of the dynamics, up to constants:
    #   -0.5 (n logdet Q + tr(Q⁻¹ S)),  S = C_ss - B_ss A' - A B_ss' + A A_ss A'
    D = lds.latent_dim
    A_ss = suf.dyn_xx[].mat[1:D, 1:D]
    B_ss = permutedims(suf.dyn_xy[1:D, 1:D])
    C_ss = suf.dyn_yy[].mat[1:D, 1:D]
    n = suf.dyn_n
    function negQ(p)
        trial = CompositeStateModel(
            OscillatorStateModel(; a=[p[1]], ω=[p[2]], σ²=[exp(p[3])], fs=fs),
            AutoRegressiveStateModel(; coeff=[p[4], p[5]], σ²=exp(p[6]), q_floor=q_floor),
        )
        A, Q = trial.A, trial.Q
        S = C_ss - B_ss * A' - A * B_ss' + A * A_ss * A'
        return 0.5 * (n * logdet(Q) + tr(Q \ S))
    end

    res = Optim.optimize(
        negQ, p_cf, Optim.NelderMead(), Optim.Options(; g_tol=1e-14, iterations=50_000)
    )
    p_num = Optim.minimizer(res)

    @test p_cf[1] ≈ p_num[1] rtol = 1e-3          # oscillator damping
    @test p_cf[2] ≈ p_num[2] rtol = 1e-3          # oscillator frequency
    @test exp(p_cf[3]) ≈ exp(p_num[3]) rtol = 1e-3   # oscillator variance
    @test p_cf[4] ≈ p_num[4] rtol = 1e-3          # AR φ₁
    @test p_cf[5] ≈ p_num[5] rtol = 1e-3          # AR φ₂
    @test exp(p_cf[6]) ≈ exp(p_num[6]) rtol = 1e-3   # AR innovation variance
    # And the closed form is at least as good as anything the optimizer found.
    @test negQ(p_cf) <= negQ(p_num) + 1e-8
    return nothing
end

"The M-step must leave every block inside its own component's structural family."
function test_composite_mstep_preserves_structure()
    fs = 100.0
    truth = _osc_plus_ar(; a=0.98, freq=9.0, coeff=[0.5, -0.3], fs=fs)
    _, y = rand(MersenneTwister(4202), LinearDynamicalSystem(truth; R=0.05), [800, 800])

    cm = _osc_plus_ar(; a=0.9, freq=14.0, σ²_osc=2.0, coeff=[0.1, 0.1], fs=fs)
    lds = LinearDynamicalSystem(cm; R=0.1)
    fit!(lds, y; max_iter=20, progress=false)
    osc, ar = cm.components
    bs = SSD.state_block_sizes(cm)

    # Block structure, exactly (the smoother takes `state_block_sizes` on trust).
    @test SSD.is_block_diagonal(cm.A, bs; atol=0)
    @test SSD.is_block_diagonal(cm.Q, bs; atol=0)
    @test SSD.is_block_diagonal(cm.Q \ cm.A, bs; atol=1e-10)

    # Each component keeps its own family: damped rotation + isotropic noise for the
    # oscillator, companion form + one innovation variance for the AR block.
    @test cm.A[1:2, 1:2] ≈ SSD.Somata._rot_block(osc.a[1], osc.ω[1])
    @test cm.Q[1:2, 1:2] ≈ osc.σ²[1] * I(2)
    @test cm.A[3:4, 3:4] ≈ [ar.coeff[1][1] ar.coeff[1][2]; 1.0 0.0]
    @test cm.Q[3, 3] ≈ ar.σ²[1]
    @test cm.Q[4, 4] == ar.q_floor

    # P0: isotropic over the oscillator's pair, fitted-then-floored for the AR block.
    @test isdiag(cm.P0)
    @test cm.P0[1, 1] ≈ cm.P0[2, 2]
    @test cm.P0[4, 4] == ar.q_floor
    # The AR block's lag coordinate carries no independent initial mean.
    @test cm.x0[4] == 0.0
    @test cm.b == zeros(4)

    # The assembled matrices stay in sync with the components that own them.
    @test cm.A[1:2, 1:2] == osc.A
    @test cm.A[3:4, 3:4] == ar.A
    @test cm.Q[1:2, 1:2] == osc.Q
    @test cm.Q[3:4, 3:4] == ar.Q
    @test cm.P0[1:2, 1:2] == osc.P0
    @test cm.P0[3:4, 3:4] == ar.P0
    @test cm.x0 == vcat(osc.x0, ar.x0)
    return nothing
end

"Every `fit_bool` entry must gate the corresponding composite update."
function test_composite_fit_bool_gating()
    fs = 100.0
    cm = _osc_plus_ar(; a=0.9, freq=14.0, fs=fs)
    _, y = rand(MersenneTwister(4303), LinearDynamicalSystem(cm; R=0.1), 600)

    frozen = _osc_plus_ar(; a=0.9, freq=14.0, fs=fs)
    lds = LinearDynamicalSystem(
        frozen; R=0.1, fit_bool=[false, false, false, false, false, true]
    )
    A0, Q0, x00, P00 = copy(frozen.A), copy(frozen.Q), copy(frozen.x0), copy(frozen.P0)
    osc, ar = frozen.components
    a0, ω0, σ²0, coeff0 = copy(osc.a), copy(osc.ω), copy(osc.σ²), copy(ar.coeff[1])

    fit!(lds, y; max_iter=5, progress=false)

    @test frozen.A == A0
    @test frozen.Q == Q0
    @test frozen.x0 == x00
    @test frozen.P0 == P00
    @test osc.a == a0 && osc.ω == ω0 && osc.σ² == σ²0
    @test ar.coeff[1] == coeff0
    @test lds.obs_model.R != fill(0.1, 1, 1)   # R was the one thing left free
    return nothing
end

# ---------------------------------------------------------------------------
# EM
# ---------------------------------------------------------------------------

"""
A one-component composite must fit *identically* to the standalone model — same ELBO
trajectory, same parameters. This is the tightest available check that composition adds
no bias: at `offset = 0` the kernels are the standalone M-step.
"""
function test_composite_single_component_matches_standalone()
    fs = 100.0
    truth = OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=fs)
    _, y = rand(MersenneTwister(4404), LinearDynamicalSystem(truth; R=0.05), 2000)

    start_osc = () -> OscillatorStateModel(; a=[0.9], freq=[14.0], σ²=[2.0], fs=fs)
    solo = start_osc()
    wrapped = start_osc()
    e_solo = fit!(LinearDynamicalSystem(solo; R=0.1), y; max_iter=30, progress=false)
    e_comp = fit!(
        LinearDynamicalSystem(CompositeStateModel(wrapped); R=0.1),
        y;
        max_iter=30,
        progress=false,
    )

    @test e_solo == e_comp
    @test solo.a == wrapped.a
    @test solo.ω == wrapped.ω
    @test solo.σ² == wrapped.σ²
    @test solo.x0 == wrapped.x0
    @test solo.P0 == wrapped.P0

    # Same for an AR component, whose x0/P0 updates are the constrained ones.
    truth_ar = AutoRegressiveStateModel(; coeff=[0.6, -0.35], σ²=1.0)
    _, y2 = rand(MersenneTwister(4405), LinearDynamicalSystem(truth_ar; R=0.05), 2000)
    start_ar = () -> AutoRegressiveStateModel(; coeff=[0.1, 0.1], σ²=2.0)
    solo_ar = start_ar()
    wrapped_ar = start_ar()
    e_solo_ar = fit!(LinearDynamicalSystem(solo_ar; R=0.1), y2; max_iter=30, progress=false)
    e_comp_ar = fit!(
        LinearDynamicalSystem(CompositeStateModel(wrapped_ar); R=0.1),
        y2;
        max_iter=30,
        progress=false,
    )

    @test e_solo_ar == e_comp_ar
    @test solo_ar.coeff[1] == wrapped_ar.coeff[1]
    @test solo_ar.σ² == wrapped_ar.σ²
    @test solo_ar.x0 == wrapped_ar.x0
    @test solo_ar.P0 == wrapped_ar.P0
    return nothing
end

"""
EM on a composite must recover both families at once: the oscillator's frequency,
damping and power, and the AR background's coefficients — with a monotone ELBO.
"""
function test_composite_em_recovers_parameters()
    fs = 100.0
    truth = _osc_plus_ar(;
        a=0.98, freq=10.0, σ²_osc=1.0, coeff=[0.6, -0.2], σ²_ar=0.5, fs=fs
    )
    _, y = rand(MersenneTwister(4506), LinearDynamicalSystem(truth; R=0.05), 5000)

    cm = _osc_plus_ar(; a=0.9, freq=14.0, σ²_osc=2.0, coeff=[0.1, 0.0], σ²_ar=1.0, fs=fs)
    lds = LinearDynamicalSystem(cm; R=0.1)
    elbos = fit!(lds, y; max_iter=200, tol=1e-9, progress=false)
    osc, ar = cm.components

    @test all(diff(elbos) .> -1e-6)
    @test osc.a[1] ≈ 0.98 atol = 0.03
    @test oscillator_frequencies(osc)[1] ≈ 10.0 atol = 0.5
    @test osc.σ²[1] ≈ 1.0 atol = 0.25
    @test ar.coeff[1] ≈ [0.6, -0.2] atol = 0.15
    @test all(isfinite, ar.σ²)
    return nothing
end

"""
Composition is order-free: the same components stacked in the opposite order describe the
same model, so EM must reach the same parameters. Only the `offset` arithmetic differs
between the two runs, which is exactly what this pins.
"""
function test_composite_order_invariance()
    fs = 100.0
    truth = _osc_plus_ar(; a=0.97, freq=11.0, coeff=[0.5, -0.3], fs=fs)
    _, y = rand(MersenneTwister(4607), LinearDynamicalSystem(truth; R=0.05), 2500)

    start_osc = () -> OscillatorStateModel(; a=[0.9], freq=[14.0], σ²=[2.0], fs=fs)
    start_ar = () -> AutoRegressiveStateModel(; coeff=[0.1, 0.1], σ²=1.0, q_floor=1e-4)

    osc_a, ar_a = start_osc(), start_ar()
    osc_b, ar_b = start_osc(), start_ar()
    # `C` must follow the state layout, so build each with its own default readout.
    e_fwd = fit!(
        LinearDynamicalSystem(CompositeStateModel(osc_a, ar_a); R=0.1),
        y;
        max_iter=40,
        progress=false,
    )
    e_rev = fit!(
        LinearDynamicalSystem(CompositeStateModel(ar_b, osc_b); R=0.1),
        y;
        max_iter=40,
        progress=false,
    )

    @test e_fwd ≈ e_rev rtol = 1e-6
    @test osc_a.a ≈ osc_b.a rtol = 1e-6
    @test osc_a.ω ≈ osc_b.ω rtol = 1e-6
    @test osc_a.σ² ≈ osc_b.σ² rtol = 1e-6
    @test ar_a.coeff[1] ≈ ar_b.coeff[1] rtol = 1e-6
    @test ar_a.σ² ≈ ar_b.σ² rtol = 1e-6
    return nothing
end

"The constrained composite can never beat the unconstrained model it is nested in."
function test_composite_elbo_below_unconstrained()
    fs = 100.0
    truth = _osc_plus_ar(; a=0.97, freq=11.0, coeff=[0.5, -0.3], fs=fs)
    _, y = rand(MersenneTwister(4708), LinearDynamicalSystem(truth; R=0.05), fill(150, 40))

    start = () -> _osc_plus_ar(; a=0.9, freq=14.0, σ²_osc=2.0, coeff=[0.1, 0.1], fs=fs)
    con = LinearDynamicalSystem(start(); R=0.1)
    e_con = fit!(con, y; max_iter=100, tol=1e-10, progress=false)

    unc = LinearDynamicalSystem(
        GaussianStateModel(start()),
        GaussianObservationModel(copy(con.obs_model.C), fill(0.1, 1, 1), zeros(1));
        fit_bool=[true, true, true, true, false, true],
    )
    e_unc = fit!(unc, y; max_iter=100, tol=1e-10, progress=false)

    @test e_unc[end] >= e_con[end] - 1e-6
    return nothing
end

# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

"""
A composite's log-prior is the sum of its components', which is what keeps the ELBO equal
to the MAP objective the M-step maximizes (and hence monotone under priors).
"""
function test_composite_priors_contribute()
    fs = 100.0
    ωp = VMPrior(; μ=hz_to_rad(10.0, fs), κ=200.0)
    σp = IGPrior(; mode=0.5, hyperparameter=1.0)
    cm = _osc_plus_ar(; a=0.95, freq=12.0, fs=fs, ω_prior=ωp, σ²_prior=σp)
    lds = LinearDynamicalSystem(cm; R=0.1)

    truth = _osc_plus_ar(; a=0.98, freq=10.0, coeff=[0.6, -0.2], fs=fs)
    _, y = rand(MersenneTwister(4809), LinearDynamicalSystem(truth; R=0.05), 3000)
    suf, sws = _cm_suff_stats(lds, [y])

    osc, ar = cm.components
    total = SSD._state_logprior(lds, suf, sws)
    parts =
        SSD.Somata._state_logprior_block(osc, suf) +
        SSD.Somata._state_logprior_block(ar, suf)
    @test total ≈ parts
    @test total != 0.0

    # And the prior-augmented ELBO is still monotone, with the von Mises prior visibly
    # pulling the oscillator toward its target band.
    elbos = fit!(lds, y; max_iter=60, tol=1e-10, progress=false)
    @test all(diff(elbos) .> -1e-6)
    @test oscillator_frequencies(osc)[1] ≈ 10.0 atol = 0.5

    free = _osc_plus_ar(; a=0.95, freq=12.0, fs=fs)
    lds_free = LinearDynamicalSystem(free; R=0.1)
    @test SSD._state_logprior(lds_free, suf, sws) == 0.0
    return nothing
end

# ---------------------------------------------------------------------------
# Generic machinery: smoothing, likelihood, types, unsupported inputs
# ---------------------------------------------------------------------------

"""
The composite is an `AbstractLinearGaussianStateModel` like any other, so the smoother,
the Kalman marginal likelihood and multi-trial fitting must accept it unchanged.
"""
function test_composite_generic_paths()
    fs = 100.0
    cm = _osc_plus_ar(; fs=fs)
    lds = LinearDynamicalSystem(cm; R=0.1)
    x, y = rand(MersenneTwister(4910), lds, 400)

    @test size(x) == (4, 400)
    @test size(y) == (1, 400)

    xs, ps = smooth(lds, y)
    @test size(xs) == (4, 400)
    @test size(ps) == (4, 4, 400)
    @test all(isfinite, xs)
    @test all(isfinite, ps)

    ll = loglikelihood(lds, y)
    @test isfinite(ll)

    # Ragged multi-trial fitting.
    _, y_multi = rand(MersenneTwister(4911), lds, [200, 350, 120])
    cm2 = _osc_plus_ar(; a=0.9, freq=14.0, fs=fs, coeff=[0.1, 0.1])
    elbos = fit!(LinearDynamicalSystem(cm2; R=0.1), y_multi; max_iter=15, progress=false)
    @test all(diff(elbos) .> -1e-6)
    @test all(isfinite, elbos)
    return nothing
end

function test_composite_type_preservation()
    fs = 100.0f0
    osc = OscillatorStateModel(; a=[0.98f0], freq=[10.0f0], σ²=[1.0f0], fs=fs)
    ar = AutoRegressiveStateModel(; coeff=Float32[0.6, -0.2], σ²=[0.5f0])
    cm = osc + ar

    @test cm isa CompositeStateModel{Float32}
    @test eltype(cm.A) == Float32
    @test eltype(cm.Q) == Float32
    @test eltype(cm.x0) == Float32

    lds = LinearDynamicalSystem(cm; R=0.1f0)
    @test eltype(lds.obs_model.C) == Float32
    x, y = rand(MersenneTwister(5012), lds, 300)
    @test eltype(x) == Float32
    @test eltype(y) == Float32

    elbos = fit!(lds, y; max_iter=5, progress=false)
    @test eltype(elbos) == Float32
    @test eltype(cm.A) == Float32
    @test eltype(osc.a) == Float32
    return nothing
end

"""
Dynamics inputs are unsupported for every model in this submodule, composite included —
the closed forms assume `b ≡ 0` and `B ≡ 0`. Since the structs are mutable, a `B` set
after construction must be caught rather than silently invalidating the M-step.
"""
function test_composite_inputs_refused()
    fs = 100.0
    cm = _osc_plus_ar(; fs=fs)
    @test size(cm.B) == (4, 0)

    # Mutating B afterwards trips the M-step guard with an actionable message.
    cm.B = reshape([1.0, 0.5, 0.0, 0.0], 4, 1)
    lds = LinearDynamicalSystem(cm; R=0.1)
    u = [randn(MersenneTwister(5113), 1, 200)]
    yv = [randn(MersenneTwister(5114), 1, 200)]
    err = try
        fit!(lds, yv; latent_inputs=u, max_iter=2, progress=false)
        nothing
    catch e
        e
    end
    @test err isa ArgumentError
    @test occursin("does not support dynamics inputs", sprint(showerror, err))

    # A component carrying inputs is refused at construction time.
    osc = OscillatorStateModel(; a=[0.98], freq=[10.0], σ²=[1.0], fs=fs)
    osc.B = zeros(2, 1)
    @test_throws ArgumentError CompositeStateModel(osc, _osc_plus_ar().components[2])
    return nothing
end

# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

function test_composite_show()
    cm = _osc_plus_ar()
    out = sprint(show, cm)

    @test occursin("Composite State Model", out)
    @test occursin("Components: 2", out)
    @test occursin("latent_dim = 4", out)
    @test occursin("Block sizes: [2, 2]", out)
    # Each component renders itself, indented, with its own coordinate range labelled.
    @test occursin("[1] latent coordinates 1:2", out)
    @test occursin("[2] latent coordinates 3:4", out)
    @test occursin("Oscillator State Model", out)
    @test occursin("Autoregressive State Model", out)

    # And the composite renders inside an LDS.
    lds_out = sprint(show, LinearDynamicalSystem(cm; R=0.1))
    @test occursin("Composite State Model", lds_out)
    return nothing
end
