# Tests for StateSpaceDynamics.Somata.AutoRegressiveStateModel — AR(p) processes in
# companion form, ported from somata/basic_models/arn.py.

# ---------------------------------------------------------------------------
# Construction and structure
# ---------------------------------------------------------------------------

function test_ar_construction_single()
    ar = AutoRegressiveStateModel(; coeff=[0.5, -0.3], σ²=1.0)

    @test ncomps(ar) == 1
    @test ar.order == [2]
    @test ar.coeff[1] == [0.5, -0.3]
    @test ar.σ² == [1.0]
    @test ar.b == zeros(2)
    @test ar.x0 == zeros(2)
    @test size(ar.B) == (2, 0)

    # Companion form: coefficients on the first row, shifted identity below
    @test ar.A == [0.5 -0.3; 1.0 0.0]
    # Q: σ² on the innovation coordinate, q_floor on the deterministic lag
    @test ar.Q[1, 1] == 1.0
    @test ar.Q[2, 2] == ar.q_floor
    @test ar.Q[1, 2] == 0.0 && ar.Q[2, 1] == 0.0
    # Default floor is 1e-4·min(σ²), which keeps Q well conditioned
    @test ar.q_floor ≈ 1e-4
    @test isposdef(ar.Q)
    @test ar.P0 ≈ ar.Q
    return nothing
end

function test_ar_construction_scalar_coeff()
    # An AR(1) specified with a bare scalar
    ar = AutoRegressiveStateModel(; coeff=0.9, σ²=2.0)
    @test ar.order == [1]
    @test ar.coeff[1] == [0.9]
    @test ar.A == fill(0.9, 1, 1)
    @test ar.Q == fill(2.0, 1, 1)
    @test isposdef(ar.Q)
    return nothing
end

function test_ar_construction_multi_component()
    ar = AutoRegressiveStateModel(; coeff=[[0.5, -0.3], [0.85]], σ²=[1.0, 0.5])

    @test ncomps(ar) == 2
    @test ar.order == [2, 1]
    @test ar.coeff[1] == [0.5, -0.3]
    @test ar.coeff[2] == [0.85]
    @test size(ar.A) == (3, 3)

    # Block-diagonal: component 1 occupies 1:2, component 2 occupies 3:3
    @test ar.A == [0.5 -0.3 0.0; 1.0 0.0 0.0; 0.0 0.0 0.85]
    @test ar.Q[1, 1] == 1.0
    @test ar.Q[3, 3] == 0.5
    @test ar.Q[2, 2] == ar.q_floor
    @test ar.q_floor ≈ 1e-4 * 0.5           # scales to the smallest σ²
    @test isposdef(ar.Q)

    # Three components of orders 3, 1, 2
    ar3 = AutoRegressiveStateModel(;
        coeff=[[0.1, 0.2, 0.3], [0.4], [0.5, 0.6]], σ²=[1.0, 1.0, 1.0]
    )
    @test ar3.order == [3, 1, 2]
    @test size(ar3.A) == (6, 6)
    @test StateSpaceDynamics.Somata._ar_block_range(ar3.order, 1) == 1:3
    @test StateSpaceDynamics.Somata._ar_block_range(ar3.order, 2) == 4:4
    @test StateSpaceDynamics.Somata._ar_block_range(ar3.order, 3) == 5:6
    return nothing
end

function test_ar_construction_validation()
    # σ² count must match the number of components
    @test_throws StateSpaceDynamics.DimensionMismatchError AutoRegressiveStateModel(;
        coeff=[[0.5], [0.5]], σ²=[1.0]
    )
    # Non-positive variance
    @test_throws ArgumentError AutoRegressiveStateModel(; coeff=[0.5], σ²=0.0)
    @test_throws ArgumentError AutoRegressiveStateModel(; coeff=[0.5], σ²=-1.0)
    # q_floor must be strictly positive, else Q is singular and the smoother fails
    @test_throws ArgumentError AutoRegressiveStateModel(;
        coeff=[0.5, -0.3], σ²=1.0, q_floor=0.0
    )
    @test_throws ArgumentError AutoRegressiveStateModel(;
        coeff=[0.5, -0.3], σ²=1.0, q_floor=-1e-8
    )
    # x0 of the wrong length
    @test_throws StateSpaceDynamics.DimensionMismatchError AutoRegressiveStateModel(;
        coeff=[0.5, -0.3], σ²=1.0, x0=zeros(3)
    )
    # P0 must be diagonal
    @test_throws ArgumentError AutoRegressiveStateModel(;
        coeff=[0.5, -0.3], σ²=1.0, P0=[1.0 0.2; 0.2 1.0]
    )
    @test_throws StateSpaceDynamics.DimensionMismatchError AutoRegressiveStateModel(;
        coeff=[0.5, -0.3], σ²=1.0, P0=Matrix{Float64}(I, 3, 3)
    )
    # An explicit q_floor is respected
    @test AutoRegressiveStateModel(; coeff=[0.5, -0.3], σ²=1.0, q_floor=1e-6).q_floor ==
        1e-6
    return nothing
end

function test_ar_lds_wrapper()
    ar = AutoRegressiveStateModel(; coeff=[[0.5, -0.3], [0.85]], σ²=[1.0, 0.5])
    lds = LinearDynamicalSystem(ar; R=0.2)

    @test lds.latent_dim == 3
    @test lds.obs_dim == 1
    # Default readout picks the leading (non-lagged) coordinate of each component
    @test lds.obs_model.C == [1.0 0.0 1.0]
    @test lds.obs_model.R == fill(0.2, 1, 1)
    @test lds.fit_bool == [true, true, true, true, false, true]

    @test LinearDynamicalSystem(ar; R=0.2, fit_C=true).fit_bool[5] == true
    @test_throws StateSpaceDynamics.DimensionMismatchError LinearDynamicalSystem(
        ar; C=zeros(1, 2)
    )
    return nothing
end

function test_ar_to_gaussian_state_model()
    ar = AutoRegressiveStateModel(; coeff=[0.5, -0.3], σ²=1.0)
    gsm = GaussianStateModel(ar)

    @test gsm isa GaussianStateModel
    @test gsm.A == ar.A
    @test gsm.Q == ar.Q
    @test isposdef(gsm.Q)      # retains the floor, so it is still smoothable
    gsm.A[1, 1] = 99.0
    @test ar.A[1, 1] != 99.0   # a copy, not a view
    return nothing
end

# ---------------------------------------------------------------------------
# M-step correctness
# ---------------------------------------------------------------------------

function _ar_suff_stats(lds, y)
    tsteps = [size(yt, 2) for yt in y]
    tfs = StateSpaceDynamics.initialize_FilterSmooth(lds, tsteps)
    sws = StateSpaceDynamics.SmoothWorkspace(
        Float64, lds.latent_dim, lds.obs_dim, maximum(tsteps); ntrials=length(y)
    )
    empty_u = [zeros(Float64, 0, t) for t in tsteps]
    suf = StateSpaceDynamics._initialize_td_sufficient_statistics(Float64, lds, tsteps)
    StateSpaceDynamics._td_init_const_blocks!(sws, lds, tsteps, y, empty_u, empty_u)
    StateSpaceDynamics.estep!(lds, suf, tfs, y, empty_u, empty_u, [sws])
    return suf, sws
end

"""
The AR coefficient update is the solution of the normal equations built from smoothed
second moments. Check it against an explicit solve, and the variance update against a
numerical maximization of the same Q-function.
"""
function test_ar_mstep_matches_numerical_optimum()
    truth = AutoRegressiveStateModel(; coeff=[0.6, -0.35], σ²=1.0)
    _, y = rand(MersenneTwister(1202), LinearDynamicalSystem(truth; R=0.05), 2000)

    lds = LinearDynamicalSystem(AutoRegressiveStateModel(; coeff=[0.1, 0.1], σ²=2.0); R=0.1)
    suf, sws = _ar_suff_stats(lds, [y])

    # Sufficient statistics in somata's notation, for the one component (indices 1:2).
    r = 1:2
    A_ss = suf.dyn_xx[].mat[r, r]
    B_ss_row1 = suf.dyn_xy[r, 1]     # B_ss[u,v] = dyn_xy[v,u] ⟹ B_ss[1,:] = dyn_xy[r,1]
    C11 = suf.dyn_yy[].mat[1, 1]
    n = suf.dyn_n

    StateSpaceDynamics.update_A_b!(lds, suf, sws)
    StateSpaceDynamics.update_Q!(lds, suf, sws)
    φ_cf = copy(lds.state_model.coeff[1])
    σ²_cf = lds.state_model.σ²[1]

    # Coefficients: independent explicit solve of the normal equations
    @test φ_cf ≈ A_ss \ B_ss_row1 rtol = 1e-10

    # Variance: numerically maximize the same Q-function over (φ, log σ²)
    function negQ(p)
        φ = p[1:2]
        σ² = exp(p[3])
        ss = C11 - 2 * dot(B_ss_row1, φ) + dot(φ, A_ss, φ)
        return 0.5 * (n * p[3] + ss / σ²)
    end
    res = Optim.optimize(
        negQ,
        [φ_cf; log(σ²_cf)],
        Optim.NelderMead(),
        Optim.Options(; g_tol=1e-14, iterations=20_000),
    )
    m = Optim.minimizer(res)
    @test φ_cf ≈ m[1:2] rtol = 1e-3
    @test σ²_cf ≈ exp(m[3]) rtol = 1e-3
    @test negQ([φ_cf; log(σ²_cf)]) <= negQ(m) + 1e-8
    return nothing
end

"The M-step must leave A, Q, x0 and P0 inside the companion structural family."
function test_ar_mstep_preserves_structure()
    truth = AutoRegressiveStateModel(; coeff=[[0.5, -0.3], [0.85]], σ²=[1.0, 0.5])
    _, y = rand(MersenneTwister(1303), LinearDynamicalSystem(truth; R=0.05), [800, 800])

    lds = LinearDynamicalSystem(
        AutoRegressiveStateModel(; coeff=[[0.1, 0.1], [0.5]], σ²=[1.0, 1.0]); R=0.1
    )
    fit!(lds, y; max_iter=30, progress=false)
    sm = lds.state_model
    qf = sm.q_floor

    # Companion rows are untouched constants
    @test sm.A[2, :] == [1.0, 0.0, 0.0]
    # Off-block entries stay exactly zero
    @test sm.A[1:2, 3] == [0.0, 0.0]
    @test sm.A[3, 1:2] == [0.0, 0.0]
    # First row of each block holds that block's coefficients
    @test sm.A[1, 1:2] == sm.coeff[1]
    @test sm.A[3, 3] == sm.coeff[2][1]

    # Q: σ² on innovation coordinates, q_floor on the lag coordinate, nothing else
    @test sm.Q[1, 1] == sm.σ²[1]
    @test sm.Q[3, 3] == sm.σ²[2]
    @test sm.Q[2, 2] == qf
    @test isdiag(sm.Q)
    @test isposdef(sm.Q)

    # x0 / P0: only leading coordinates are free; the lag coordinate is pinned
    @test sm.x0[2] == 0.0
    @test isdiag(sm.P0)
    @test sm.P0[2, 2] == qf
    @test isposdef(sm.P0)

    @test sm.b == zeros(3)
    @test lds.obs_model.C == [1.0 0.0 1.0]
    return nothing
end

function test_ar_fit_bool_gating()
    lds = LinearDynamicalSystem(
        AutoRegressiveStateModel(; coeff=[0.5, -0.3], σ²=1.0);
        R=0.1,
        fit_bool=[false, false, false, false, false, false],
    )
    _, y = rand(MersenneTwister(1404), lds, 300)

    before = (
        coeff=deepcopy(lds.state_model.coeff),
        σ²=copy(lds.state_model.σ²),
        x0=copy(lds.state_model.x0),
        P0=copy(lds.state_model.P0),
        R=copy(lds.obs_model.R),
    )
    fit!(lds, y; max_iter=5, progress=false)

    @test lds.state_model.coeff == before.coeff
    @test lds.state_model.σ² == before.σ²
    @test lds.state_model.x0 == before.x0
    @test lds.state_model.P0 == before.P0
    @test lds.obs_model.R == before.R
    return nothing
end

# ---------------------------------------------------------------------------
# EM behaviour
# ---------------------------------------------------------------------------

function test_ar_em_recovers_parameters()
    truth = AutoRegressiveStateModel(; coeff=[0.6, -0.35], σ²=1.0)
    _, y = rand(MersenneTwister(1505), LinearDynamicalSystem(truth; R=0.05), 6000)

    lds = LinearDynamicalSystem(AutoRegressiveStateModel(; coeff=[0.1, 0.1], σ²=2.0); R=0.1)
    elbos = fit!(lds, y; max_iter=300, tol=1e-9, progress=false)

    @test all(diff(elbos) .> -1e-6)
    @test lds.state_model.coeff[1] ≈ [0.6, -0.35] atol = 0.06
    @test lds.state_model.σ²[1] ≈ 1.0 atol = 0.12
    return nothing
end

function test_ar_em_ar1()
    truth = AutoRegressiveStateModel(; coeff=0.85, σ²=1.0)
    _, y = rand(MersenneTwister(1606), LinearDynamicalSystem(truth; R=0.05), 5000)

    lds = LinearDynamicalSystem(AutoRegressiveStateModel(; coeff=0.2, σ²=2.0); R=0.1)
    elbos = fit!(lds, y; max_iter=300, tol=1e-9, progress=false)

    @test all(diff(elbos) .> -1e-6)
    @test lds.state_model.coeff[1][1] ≈ 0.85 atol = 0.06
    @test lds.state_model.σ²[1] ≈ 1.0 atol = 0.15
    return nothing
end

function test_ar_em_mixed_orders()
    truth = AutoRegressiveStateModel(; coeff=[[0.5, -0.3], [0.85]], σ²=[1.0, 0.5])
    _, y = rand(MersenneTwister(1707), LinearDynamicalSystem(truth; R=0.05), fill(2000, 2))

    lds = LinearDynamicalSystem(
        AutoRegressiveStateModel(; coeff=[[0.1, 0.1], [0.4]], σ²=[1.0, 1.0]); R=0.1
    )
    elbos = fit!(lds, y; max_iter=200, tol=1e-9, progress=false)

    @test all(diff(elbos) .> -1e-6)
    @test lds.state_model.order == [2, 1]       # orders are structural, never refit
    @test length(lds.state_model.coeff[1]) == 2
    @test length(lds.state_model.coeff[2]) == 1
    @test all(isfinite, lds.state_model.σ²)
    return nothing
end

"""
`q_floor` should not change the estimates — only the conditioning of the reported ELBO.
Sweeping it over four orders of magnitude must leave the fit essentially identical, and
the larger floors must give a monotone ELBO.
"""
function test_ar_q_floor_does_not_perturb_fit()
    truth = AutoRegressiveStateModel(; coeff=[0.6, -0.35], σ²=1.0)
    _, y = rand(MersenneTwister(1808), LinearDynamicalSystem(truth; R=0.05), 4000)

    results = map((1e-8, 1e-6, 1e-4, 1e-2)) do qf
        lds = LinearDynamicalSystem(
            AutoRegressiveStateModel(; coeff=[0.1, 0.1], σ²=2.0, q_floor=qf); R=0.1
        )
        elbos = fit!(lds, y; max_iter=200, tol=1e-10, progress=false)
        (coeff=copy(lds.state_model.coeff[1]), σ²=lds.state_model.σ²[1], elbos=elbos)
    end

    # Estimates agree across the whole sweep. The tolerance is 5e-3 rather than 1e-3
    # because the widest floor (1e-2) is 1% of σ², which does leave a ~0.1% imprint on
    # the fitted variance — proportionate, and four orders of magnitude smaller than the
    # ELBO conditioning effect the floor exists to control.
    for r in results[2:end]
        @test r.coeff ≈ results[1].coeff atol = 5e-3
        @test r.σ² ≈ results[1].σ² atol = 5e-3
    end
    # The default-scale floor and above give a monotone ELBO; 1e-8 need not.
    @test all(diff(results[3].elbos) .> -1e-6)
    @test all(diff(results[4].elbos) .> -1e-6)
    return nothing
end

"""
The AR model is a strict submodel of an unconstrained `GaussianStateModel`, so the
unconstrained fit cannot end below the constrained one.
"""
function test_ar_constrained_elbo_below_unconstrained()
    truth = AutoRegressiveStateModel(; coeff=[0.6, -0.35], σ²=1.0)
    _, y = rand(MersenneTwister(1909), LinearDynamicalSystem(truth; R=0.05), fill(100, 100))

    start = () -> AutoRegressiveStateModel(; coeff=[0.1, 0.1], σ²=2.0)
    con = LinearDynamicalSystem(start(); R=0.1)
    e_con = fit!(con, y; max_iter=200, tol=1e-10, progress=false)

    unc = LinearDynamicalSystem(
        GaussianStateModel(start()),
        GaussianObservationModel(copy(con.obs_model.C), fill(0.1, 1, 1), zeros(1));
        fit_bool=[true, true, true, true, false, true],
    )
    e_unc = fit!(unc, y; max_iter=200, tol=1e-10, progress=false)

    @test e_unc[end] >= e_con[end] - 1e-6
    return nothing
end

# ---------------------------------------------------------------------------
# Priors
# ---------------------------------------------------------------------------

function test_ar_ig_prior_shrinks_variance()
    truth = AutoRegressiveStateModel(; coeff=[0.6, -0.35], σ²=1.0)
    _, y = rand(MersenneTwister(2010), LinearDynamicalSystem(truth; R=0.05), 4000)

    mode = 8.0
    fits = map((nothing, 0.1, 1.0, 50.0)) do hp
        pr = hp === nothing ? nothing : IGPrior(; mode=mode, hyperparameter=hp)
        lds = LinearDynamicalSystem(
            AutoRegressiveStateModel(; coeff=[0.1, 0.1], σ²=1.0, σ²_prior=pr); R=0.1
        )
        elbos = fit!(lds, y; max_iter=250, tol=1e-10, progress=false)
        @test all(diff(elbos) .> -1e-6)
        lds.state_model.σ²[1]
    end

    @test fits[1] ≈ 1.0 atol = 0.15
    @test fits[4] ≈ mode atol = 0.5
    @test issorted(fits)
    return nothing
end

function test_ar_per_component_priors()
    ar = AutoRegressiveStateModel(;
        coeff=[[0.5, -0.3], [0.85]],
        σ²=[1.0, 1.0],
        σ²_prior=[nothing, IGPrior(; mode=5.0, hyperparameter=1.0)],
    )
    @test length(ar.σ²_prior) == 2
    @test ar.σ²_prior[1] === nothing
    @test ar.σ²_prior[2] isa IGPrior

    # A single prior broadcasts to both components
    ar2 = AutoRegressiveStateModel(;
        coeff=[[0.5, -0.3], [0.85]], σ²=[1.0, 1.0], σ²_prior=IGPrior(; mode=2.0)
    )
    @test all(p -> p isa IGPrior, ar2.σ²_prior)

    @test_throws ArgumentError AutoRegressiveStateModel(;
        coeff=[[0.5], [0.85]],
        σ²=[1.0, 1.0],
        σ²_prior=[IGPrior(; mode=1.0), IGPrior(; mode=1.0), IGPrior(; mode=1.0)],
    )
    return nothing
end

# ---------------------------------------------------------------------------
# Display
# ---------------------------------------------------------------------------

function test_ar_show()
    ar = AutoRegressiveStateModel(; coeff=[0.5, -0.3], σ²=1.0)
    s = sprint(show, ar)
    @test occursin("Autoregressive State Model", s)
    @test occursin("Components: 1", s)
    @test occursin("latent_dim = 2", s)
    @test occursin("order = [2]", s)
    @test occursin("q_floor", s)
    @test !occursin("Priors:", s)

    s_pr = sprint(
        show, AutoRegressiveStateModel(; coeff=[0.5], σ²=1.0, σ²_prior=IGPrior(; mode=1.0))
    )
    @test occursin("IGPrior on σ²", s_pr)

    # Many components switch to the compact summary form
    n = 6
    s_big = sprint(
        show, AutoRegressiveStateModel(; coeff=[fill(0.1, 2) for _ in 1:n], σ²=fill(1.0, n))
    )
    @test occursin("size(coeff)", s_big)

    s_lds = sprint(show, LinearDynamicalSystem(ar; R=0.1))
    @test occursin("Linear Dynamical System", s_lds)
    @test occursin("Autoregressive State Model", s_lds)
    return nothing
end
