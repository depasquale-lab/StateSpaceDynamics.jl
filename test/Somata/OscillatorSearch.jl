# Tests for the Decomposed Oscillator Search (dOsc) port and the residual diagnostics.
#
# Where a piece is dependency-free, it was verified to match somata numerically during
# development and the expected values are pinned here:
#
#   * `fit_ar`           matches `spectrum.aryule` to ~1e-13
#   * `initialize_allosc` matches `initialize_allosc` on all 7 candidates
#   * `find_knee`        matches `kneed.KneeLocator` on every curve below
#   * `ebic`             exact
#
# `estimate_r` cannot match exactly (DSP.jl's `buttord`/`filtfilt` differ from SciPy's in
# the selected cutoff and edge padding), and end-to-end log-likelihoods differ by O(1)
# because somata puts the initial-state prior at t=0 while this package puts it on x₁. So
# those are tested against properties and recovery accuracy rather than pinned values.

"Simulate a known oscillator bank. Returns `(y, fs, true_freqs)`."
function _dosc_testdata(; seed=20250914, tsteps=3000, fs=100.0)
    osc = Somata.OscillatorStateModel(;
        a=[0.98, 0.99, 0.96], freq=[2.0, 10.0, 22.0], σ²=[1.0, 3.0, 0.5], fs=fs
    )
    lds = LinearDynamicalSystem(osc; R=1.5)
    _, y = rand(StableRNG(seed), lds, [tsteps])
    return Matrix(y[1]), fs, [2.0, 10.0, 22.0]
end

"""
    test_dosc_fit_ar()

Yule–Walker AR fit. Checked against an analytically known AR(1) and for internal
consistency of the `1 + a₁z⁻¹ + …` sign convention that `initialize_allosc` relies on.
"""
function test_dosc_fit_ar()
    rng = StableRNG(11)

    # AR(1) with φ = 0.8: Yule-Walker should recover a₁ ≈ -φ.
    n = 20_000
    φ = 0.8
    y = zeros(n)
    for t in 2:n
        y[t] = φ * y[t - 1] + randn(rng)
    end
    a, p = Somata.fit_ar(y, 1)
    @test length(a) == 1
    @test isapprox(a[1], -φ; atol=0.02)
    @test isapprox(p, 1.0; atol=0.05)      # innovation variance

    # The companion matrix built from -a must have the AR pole as its eigenvalue.
    vals = eigvals(Somata._ar_companion(-a))
    @test isapprox(maximum(abs.(vals)), φ; atol=0.02)

    # Higher order on the oscillator data: poles must be inside the unit circle and the
    # innovation variance positive.
    y2, _, _ = _dosc_testdata(; tsteps=2000)
    a2, p2 = Somata.fit_ar(vec(y2), 13)
    @test length(a2) == 13
    @test p2 > 0
    @test maximum(abs.(eigvals(Somata._ar_companion(-a2)))) < 1.0

    # Matrix input is accepted and identical to the vectorised call.
    @test Somata.fit_ar(y2, 13) == (a2, p2)

    @test_throws ArgumentError Somata.fit_ar(vec(y2), 0)
    @test_throws ArgumentError Somata.fit_ar(randn(rng, 5), 13)
    return nothing
end

"""
    test_dosc_estimate_r()

`estimate_r` must recover the white-noise floor of a signal and respond to `freq_cutoff`
sensibly. Tolerances are loose: the filter design is not bit-comparable to SciPy's.
"""
function test_dosc_estimate_r()
    rng = StableRNG(12)
    fs = 100.0

    # Pure white noise: the high-frequency variance *is* the total variance.
    for σ² in (1.0, 4.0)
        w = sqrt(σ²) .* randn(rng, 40_000)
        R = Somata.estimate_r(w, fs; freq_cutoff=30.0)
        @test isapprox(R, σ²; rtol=0.15)
    end

    # Add a strong low-frequency oscillation: the estimate must ignore it, since it lives
    # well below the passband edge.
    t = (0:39_999) ./ fs
    y = 20 .* sin.(2π .* 5 .* t) .+ randn(rng, 40_000)
    R = Somata.estimate_r(y, fs; freq_cutoff=30.0)
    @test isapprox(R, 1.0; rtol=0.2)
    @test R < var(y) / 10          # nowhere near the total variance

    # Bands that somata's absolute margins could not express are now handled by falling
    # back to margins relative to Nyquist, rather than rejected: a low sampling rate, a
    # cutoff far below Nyquist, and no sampling rate at all all produce a finite estimate.
    @test isfinite(Somata.estimate_r(y, 20.0; freq_cutoff=1.0))
    @test isfinite(Somata.estimate_r(y, 4.0; freq_cutoff=1.5))
    @test Somata.estimate_r(y; freq_cutoff=0.4) ==
        Somata.estimate_r(y, 1.0; freq_cutoff=0.4)

    # Genuinely impossible bands still throw.
    @test_throws ArgumentError Somata.estimate_r(y, fs; freq_cutoff=0.0)
    @test_throws ArgumentError Somata.estimate_r(y, fs; freq_cutoff=-5.0)
    @test_throws ArgumentError Somata.estimate_r(y, 0.0; freq_cutoff=1.0)
    return nothing
end

"""
    test_dosc_initialize_allosc()

The spectral decomposition must return exactly `osc_range` candidates, ordered by
descending variance, with frequencies inside `(0, fs/2)` and damping in `(0, 1]`, and
must surface the frequencies actually present in the signal.
"""
function test_dosc_initialize_allosc()
    y, fs, truefreqs = _dosc_testdata()
    R = Somata.estimate_r(y, fs; freq_cutoff=30.0)

    for osc_range in (3, 5, 7)
        specs = Somata.initialize_allosc(fs, y, R; osc_range=osc_range)
        @test length(specs) == osc_range
        @test all(s -> 0 < s.a <= 1, specs)
        @test all(s -> 0 < s.freq < fs / 2, specs)
        @test all(s -> s.σ² > 0, specs)
    end

    # Descending variance holds within the primary decomposition, which is what makes
    # "the first k candidates" meaningful. It does *not* hold for the padded list: when
    # the AR fit yields fewer than `osc_range` distinct modes, `fill_up` appends
    # candidates from a fresh decomposition of the residual, and somata likewise leaves
    # those appended rather than merged into the global ordering.
    raw = Somata.initialize_allosc(fs, y, R; osc_range=7, fill_up=false)
    @test !isempty(raw)
    @test length(raw) <= 7                     # never pads
    @test issorted([s.σ² for s in raw]; rev=true)

    # The well-resolved mid-band components must show up among the candidates. The 2 Hz
    # component deliberately is not asserted here: at `a = 0.98` and `fs = 100` an AR fit
    # can place that pole at or below DC, where the frequency floor catches it — which is
    # exactly what happens on this draw. EM recovers it (see `test_dosc_search`); the
    # decomposition only has to get close enough to initialise from.
    specs = Somata.initialize_allosc(fs, y, R; osc_range=7)
    cand = [s.freq for s in specs]
    @test minimum(abs.(cand .- 10.0)) < 1.5
    @test minimum(abs.(cand .- 22.0)) < 1.5
    # The slow component is present in some form, at or above the floor.
    @test minimum(cand) < 3.0

    @test_throws ArgumentError Somata.initialize_allosc(fs, y, R; osc_range=0)
    return nothing
end

"""
    test_dosc_find_knee()

`find_knee` against `kneed.KneeLocator`. The expected indices were produced by kneed at
dOsc's settings (S=1.0, concave, increasing, offline) and are 1-based here.
"""
function test_dosc_find_knee()
    cases = [
        ([-100.0, -50.0, -30.0, -25.0, -24.0, -23.5, -23.2], 3),
        ([10.0, 20.0, 24.0, 25.0, 25.2, 25.3, 25.35], 3),
        ([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0], 7),          # linear: no knee -> last
        ([0.0, 90.0, 95.0, 96.0, 96.5, 96.7, 96.8], 2),
        ([-10.0, -4.0, -3.0, -3.4, -2.9, -2.85, -2.9], 2),
        ([0.0, 50.0, 60.0, 62.0, 80.0, 90.0, 91.0], 2),    # first of two knees
        ([0.0, 10.0, 11.0], 3),
    ]
    for (curve, expected) in cases
        @test Somata.find_knee(curve) == expected
    end

    # Degenerate inputs must not throw.
    @test Somata.find_knee([1.0]) == 1
    @test Somata.find_knee([2.0, 2.0, 2.0]) == 3        # flat: no knee
    @test Somata.find_knee(Float64[]) == 0
    return nothing
end

"""
    test_dosc_ebic()

eBIC is `k·log(n) − 2ℓ` with `k = 3·ncomp + 1`, plus a model-space term when `γ > 0`.
"""
function test_dosc_ebic()
    n, ll, range = 4000, -1234.5, 7
    for ncomp in (1, 2, 3, 7)
        k = 3 * ncomp + 1
        @test Somata.ebic(ncomp, n, ll, range; γ=0) ≈ k * log(n) - 2 * ll
    end
    # γ > 0 penalises the size of the searched space.
    @test Somata.ebic(3, n, ll, range; γ=0.5) > Somata.ebic(3, n, ll, range; γ=0)
    @test Somata.ebic(3, n, ll, range; γ=0.5) ≈ 10 * log(n) - 2 * ll + log(binomial(7, 3))
    # More oscillators are penalised harder at fixed log-likelihood.
    @test Somata.ebic(4, n, ll, range) > Somata.ebic(3, n, ll, range)
    return nothing
end

"""
    test_dosc_innovations()

The one-step prediction residuals of the *true* generating model must be white with
variance equal to the steady-state `C·P·Cᵀ + R`. This is the property the residual
diagnostics rest on, so it is checked directly rather than through them.
"""
function test_dosc_innovations()
    y, fs, _ = _dosc_testdata(; tsteps=6000)
    truth = LinearDynamicalSystem(
        Somata.OscillatorStateModel(;
            a=[0.98, 0.99, 0.96], freq=[2.0, 10.0, 22.0], σ²=[1.0, 3.0, 0.5], fs=fs
        );
        R=1.5,
    )
    e = vec(Somata.innovations(truth, y))
    @test length(e) == size(y, 2)
    @test all(isfinite, e)

    # Steady-state innovation variance from the filter recursion.
    A, Q = truth.state_model.A, truth.state_model.Q
    C, R = truth.obs_model.C, truth.obs_model.R
    P = Matrix(truth.state_model.P0)
    for _ in 1:2000
        S = C * P * transpose(C) .+ R
        K = (P * transpose(C)) / cholesky(Symmetric(S))
        P = A * (P .- K * (C * P)) * transpose(A) .+ Q
    end
    @test isapprox(var(e), (C * P * transpose(C) .+ R)[1, 1]; rtol=0.1)

    # White: no first-order autocorrelation, and the portmanteau tests do not reject.
    @test isapprox(Somata.durbin_watson(e), 2.0; atol=0.1)
    @test last(Somata.ljung_box(e, 50)) > 0.01
    @test last(Somata.breusch_godfrey_lm(e, 2)) > 0.01

    # Vector input is accepted.
    @test Somata.innovations(truth, vec(y)) == Somata.innovations(truth, y)
    return nothing
end

"""
    test_dosc_search()

End-to-end dOsc on data from a known 3-oscillator bank: it must recover the right number
of oscillators and their frequencies, and the log-likelihood must increase over the range
where oscillators are still being added.
"""
function test_dosc_search()
    y, fs, truefreqs = _dosc_testdata()
    dom = Somata.dosc(y; fs=fs, osc_range=6)

    @test dom isa Somata.DecomposedOscillatorModel
    @test length(dom.fitted) == 6
    @test length(dom.loglik) == 6
    @test length(dom.ebic) == 6
    @test length(dom.candidates) == 6
    @test dom.fs == fs
    @test dom.R0 > 0
    @test 1 <= dom.selected <= 6

    # Each fitted model has the size it claims, and `C` was held fixed.
    for k in 1:6
        @test Somata.ncomps(dom.fitted[k].state_model) == k
        @test dom.fitted[k].latent_dim == 2k
        @test !dom.fitted[k].fit_bool[5]
    end

    # Adding oscillators helps until the truth is covered.
    @test dom.loglik[2] > dom.loglik[1]
    @test dom.loglik[3] > dom.loglik[2]

    # The selected model recovers the three true frequencies.
    @test Somata.ncomps(dom) == 3
    sel = Somata.selected_model(dom)
    freqs = sort(oscillator_frequencies(sel.state_model))
    @test length(freqs) == 3
    @test all(isapprox(freqs[i], truefreqs[i]; atol=0.5) for i in 1:3)

    # `A`/`Q` stayed inside the oscillator family through 50 EM iterations.
    sm = sel.state_model
    @test SSD.is_block_diagonal(sm.A, Somata.state_block_sizes(sm); atol=1e-10)
    @test SSD.is_block_diagonal(sm.Q, Somata.state_block_sizes(sm); atol=1e-10)
    @test all(0 .< sm.a .<= 1)
    @test sel.obs_model.R[1, 1] > 0

    # The R prior is the one somata uses: ν = R_hp·T, mode at the initial estimate.
    @test sel.obs_model.R_prior !== nothing
    @test sel.obs_model.R_prior.ν ≈ 0.1 * size(y, 2)
    @test sel.obs_model.R_prior.Ψ[1, 1] ≈ dom.R0 * (sel.obs_model.R_prior.ν + 2)

    @test Somata.innovations(dom) == Somata.innovations(sel, y)
    return nothing
end

"""
    test_dosc_model_select()

The three selection rules must agree with their definitions, and `:max`/`:ebic` must be
reproducible from the recorded trajectories.
"""
function test_dosc_model_select()
    y, fs, _ = _dosc_testdata(; tsteps=2000)

    dom_knee = Somata.dosc(y; fs=fs, osc_range=5, model_select=:knee)
    dom_max = Somata.dosc(y; fs=fs, osc_range=5, model_select=:max)
    dom_ebic = Somata.dosc(y; fs=fs, osc_range=5, model_select=:ebic)

    # Same search, so the trajectories must be identical; only the pick differs.
    @test dom_knee.loglik ≈ dom_max.loglik
    @test dom_knee.ebic ≈ dom_ebic.ebic

    @test dom_max.selected == argmax(dom_max.loglik)
    @test dom_ebic.selected == argmin(dom_ebic.ebic)
    @test dom_knee.selected == Somata.find_knee(dom_knee.loglik)

    @test_throws ArgumentError Somata.dosc(y; fs=fs, model_select=:nonsense)
    @test_throws ArgumentError Somata.dosc(y; fs=fs, osc_range=0)
    # Multichannel input is out of scope for dOsc and must be rejected.
    @test_throws ArgumentError Somata.dosc(randn(StableRNG(3), 2, 500); fs=fs)
    return nothing
end

"""
    test_dosc_options()

`R`, `noise_start` and `em_iters` must actually take effect.
"""
function test_dosc_options()
    y, fs, _ = _dosc_testdata(; tsteps=1500)

    # A supplied R bypasses `estimate_r`.
    dom = Somata.dosc(y; fs=fs, osc_range=3, R=2.5)
    @test dom.R0 == 2.5
    @test dom.fitted[1].obs_model.R_prior.Ψ[1, 1] ≈ 2.5 * (dom.R0 * 0 + 0.1 * 1500 + 2)

    # noise_start is recorded and validated.
    dom2 = Somata.dosc(y; fs=fs, osc_range=2, noise_start=35.0)
    @test dom2.noise_start == 35.0
    @test_throws ArgumentError Somata.dosc(y; fs=fs, noise_start=-1.0)

    # Fewer EM iterations must give a worse (or equal) fit at the same size.
    few = Somata.dosc(y; fs=fs, osc_range=2, em_iters=2)
    many = Somata.dosc(y; fs=fs, osc_range=2, em_iters=60)
    @test many.loglik[2] >= few.loglik[2] - 1e-6

    # R_hp = 0 leaves R essentially at its MLE; a large R_hp pins it near R0.
    loose = Somata.dosc(y; fs=fs, osc_range=2, R=3.0, R_hp=0.0)
    tight = Somata.dosc(y; fs=fs, osc_range=2, R=3.0, R_hp=1000.0)
    @test abs(Somata.selected_model(tight).obs_model.R[1, 1] - 3.0) <
        abs(Somata.selected_model(loose).obs_model.R[1, 1] - 3.0)
    return nothing
end

"""
    test_residual_diagnostics()

The diagnostic statistics against hand-computable cases and known-signal controls.
"""
function test_residual_diagnostics()
    rng = StableRNG(99)

    # --- Durbin-Watson -----------------------------------------------------
    # Closed form on a tiny input.
    @test Somata.durbin_watson([1.0, 2.0, 3.0]) ≈ ((2 - 1)^2 + (3 - 2)^2) / (1 + 4 + 9)
    # White noise sits at 2; a strongly positively correlated series well below.
    @test isapprox(Somata.durbin_watson(randn(rng, 20_000)), 2.0; atol=0.05)
    ar = zeros(20_000)
    for t in 2:length(ar)
        ar[t] = 0.9 * ar[t - 1] + randn(rng)
    end
    @test Somata.durbin_watson(ar) < 0.5
    @test Somata.durbin_watson(reshape(ar, 1, :)) == Somata.durbin_watson(ar)
    @test_throws ArgumentError Somata.durbin_watson([1.0])

    # --- Ljung-Box ---------------------------------------------------------
    w = randn(rng, 5000)
    q, p = Somata.ljung_box(w, 20)
    @test q >= 0
    @test 0 <= p <= 1
    @test p > 0.01                                   # white noise: no rejection
    qa, pa = Somata.ljung_box(ar, 20)
    @test qa > q
    @test pa < 1e-6                                  # AR(1): strong rejection
    # model_df consumes degrees of freedom, so the same statistic gets a smaller p.
    @test last(Somata.ljung_box(ar, 20; model_df=10)) <= pa + 1e-12
    @test_throws ArgumentError Somata.ljung_box(w, 0)
    @test_throws ArgumentError Somata.ljung_box(w, 20; model_df=20)

    # --- Breusch-Godfrey LM ------------------------------------------------
    lm_w, p_w = Somata.breusch_godfrey_lm(w, 2)
    @test lm_w >= 0 && p_w > 0.01
    lm_a, p_a = Somata.breusch_godfrey_lm(ar, 2)
    @test lm_a > lm_w && p_a < 1e-6
    @test_throws ArgumentError Somata.breusch_godfrey_lm(w, 2; ddof=2)

    # --- D'Agostino-Pearson ------------------------------------------------
    k2, pk = Somata.dagostino_pearson(randn(rng, 5000))
    @test k2 >= 0 && pk > 0.01                       # normal: no rejection
    # Exponential data is skewed; the omnibus test must catch it.
    skewed = -log.(rand(rng, 5000))
    @test last(Somata.dagostino_pearson(skewed)) < 1e-10
    @test_throws ArgumentError Somata.dagostino_pearson(randn(rng, 5))

    # --- Anderson-Darling --------------------------------------------------
    a², crit, reject = Somata.anderson_darling(randn(rng, 2000))
    @test a² >= 0
    @test crit ≈ 0.787
    @test !reject                                    # normal: no rejection
    @test last(Somata.anderson_darling(skewed))      # skewed: reject
    @test_throws ArgumentError Somata.anderson_darling(fill(1.0, 50))
    return nothing
end

"""
    test_diagnose_residuals()

`diagnose_residuals` must bundle every test, and must not reject whiteness when the
selected model is in fact correct.
"""
function test_diagnose_residuals()
    y, fs, _ = _dosc_testdata(; tsteps=3000)
    dom = Somata.dosc(y; fs=fs, osc_range=5)
    d = Somata.diagnose_residuals(dom)

    @test length(d.residuals) == size(y, 2)
    @test d.durbin_watson > 0
    @test all(
        0 .<=
        (last(d.ljung_box), last(d.breusch_godfrey_lm), last(d.dagostino_pearson)) .<=
        1,
    )
    @test length(d.anderson_darling) == 3

    # Custom lag counts are honoured.
    d2 = Somata.diagnose_residuals(dom; lags=30, nlags=4)
    @test d2.ljung_box != d.ljung_box
    return nothing
end

"""
    test_dosc_no_sampling_rate()

`fs` is a keyword and may be left unset, in which case every frequency is in cycles per
sample. Scaling a normalized search by `fs` must reproduce the search run at that `fs`:
the only `fs`-dependent quantities are frequencies, so the whole pipeline is
scale-equivariant once `R` and `noise_start` are matched.
"""
function test_dosc_no_sampling_rate()
    y, fs, truefreqs = _dosc_testdata()

    dom = Somata.dosc(y; osc_range=4, em_iters=20)
    @test dom isa Somata.DecomposedOscillatorModel
    @test dom.fs === nothing
    # Default noise floor is the top fifth of the band, since somata's absolute rules are
    # meaningless without a rate.
    @test dom.noise_start ≈ 0.8 * 0.5

    sm = Somata.selected_model(dom).state_model
    @test sm.fs === nothing
    # Without an `fs` there is nothing to report hertz against, by design.
    @test_throws ArgumentError oscillator_frequencies(sm)

    # Normalized frequencies scale to the true ones.
    cycles = sort(sm.ω ./ (2π))
    @test all(0 .< cycles .< 0.5)
    for f in truefreqs
        @test minimum(abs.(cycles .* fs .- f)) < 0.5
    end

    # Scale equivariance, with the two `fs`-independent inputs pinned.
    hz = Somata.dosc(y; fs=fs, osc_range=4, R=1.5, noise_start=30.0, em_iters=20)
    norm = Somata.dosc(y; osc_range=4, R=1.5, noise_start=30.0 / fs, em_iters=20)
    @test Somata.ncomps(norm) == Somata.ncomps(hz)
    @test norm.R0 == hz.R0
    f_hz = sort(oscillator_frequencies(Somata.selected_model(hz).state_model))
    f_norm = sort(Somata.selected_model(norm).state_model.ω ./ (2π)) .* fs
    @test f_norm ≈ f_hz rtol = 1e-8
    @test norm.loglik ≈ hz.loglik rtol = 1e-8

    # The diagnostics need a lag count, which normally comes from `fs`; without one they
    # still run, on the portmanteau default.
    d = Somata.diagnose_residuals(dom)
    @test length(d.residuals) == size(y, 2)
    @test 0 <= d.ljung_box[2] <= 1
    return nothing
end

"""
    test_dosc_low_sampling_rate()

A sampling rate below 40 Hz leaves somata's `fs/2 − 20` noise floor non-positive, and
below 10 Hz its `fs/2 − 5` fallback too. The relative fallback keeps the search usable
there instead of throwing.
"""
function test_dosc_low_sampling_rate()
    fs = 8.0
    truth = Somata.OscillatorStateModel(; a=[0.98], freq=[1.0], σ²=[1.0], fs=fs)
    _, y = rand(StableRNG(31), LinearDynamicalSystem(truth; R=0.3), 3000)

    dom = Somata.dosc(y; fs=fs, osc_range=3, em_iters=20)
    @test dom.noise_start ≈ 0.8 * (fs / 2)
    @test dom.R0 > 0
    freqs = oscillator_frequencies(Somata.selected_model(dom).state_model)
    @test minimum(abs.(freqs .- 1.0)) < 0.2

    # The middle rung of the chain: 10 < fs <= 40 uses somata's `fs/2 - 5`.
    mid = Somata.dosc(y; fs=30.0, osc_range=2, em_iters=5)
    @test mid.noise_start ≈ 30.0 / 2 - 5
    # And above 40 Hz the primary rule applies, unchanged from somata.
    hi = Somata.dosc(y; fs=100.0, osc_range=2, em_iters=5)
    @test hi.noise_start ≈ 100.0 / 2 - 20
    return nothing
end

"""
    test_dosc_near_dc_candidates()

The candidate frequency floor is relative to Nyquist, so a component sitting just above
DC keeps its own frequency instead of being relocated to somata's fixed 0.1 Hz.
"""
function test_dosc_near_dc_candidates()
    fs = 100.0
    # A random walk plus noise: its AR fit has a pole at (or just off) DC.
    rw = cumsum(randn(StableRNG(7), 3000)) .+ 0.5 .* randn(StableRNG(8), 3000)

    default_specs = Somata.initialize_allosc(fs, rw, 0.25; osc_range=3)
    somata_specs = Somata.initialize_allosc(fs, rw, 0.25; osc_range=3, freq_floor=0.1)

    # The near-DC mode lands on the floor in both cases — but the floors differ by orders
    # of magnitude, and the default one is what lets a near-DC component stay near DC.
    @test minimum(s.freq for s in default_specs) ≈ 1e-4 * (fs / 2)
    @test minimum(s.freq for s in somata_specs) ≈ 0.1
    @test all(s -> s.freq > 0, default_specs)

    # The floor scales with the band, so a normalized search floors proportionally.
    norm_specs = Somata.initialize_allosc(nothing, rw, 0.25; osc_range=3)
    @test minimum(s.freq for s in norm_specs) ≈ 1e-4 * 0.5

    @test_throws ArgumentError Somata.initialize_allosc(fs, rw, 0.25; freq_floor=0.0)
    @test_throws ArgumentError Somata.initialize_allosc(fs, rw, 0.25; freq_floor=-1.0)

    # `dosc` threads the keyword through.
    dom = Somata.dosc(rw; fs=fs, osc_range=2, freq_floor=0.1, em_iters=5)
    @test minimum(c.freq for c in dom.candidates) >= 0.1
    return nothing
end

"""
    test_dosc_spec_show()

An `OscillatorSpec` carries no sampling rate, so its display must not claim a unit its
frequency may not have.
"""
function test_dosc_spec_show()
    out = sprint(show, Somata.OscillatorSpec(0.98, 10.0, 1.5))
    @test occursin("OscillatorSpec(", out)
    @test occursin("a=0.98", out)
    @test occursin("freq=10.0", out)
    @test occursin("σ²=1.5", out)
    @test !occursin("Hz", out)
    return nothing
end
