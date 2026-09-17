#=============================================================================
Decomposed Oscillator Search (dOsc).

Ported from `somata/oscillator_search/decomp_osc.py` (Beck & He). Given a single
observed channel, dOsc proposes a bank of candidate oscillators by decomposing a
high-order autoregressive fit into its eigenmodes, then fits models with 1, 2, …,
`osc_range` of those oscillators by EM and selects a model size.

The pipeline:

  1. Estimate the observation noise `R` from the high-frequency tail of the signal
     ([`estimate_r`](@ref)).
  2. Fit an AR(2·osc_range − 1) model by Yule–Walker and split it into per-eigenmode
     oscillators, ordered by their share of the innovation variance
     ([`initialize_allosc`](@ref)).
  3. For k = 1 … osc_range, fit the first k candidates by EM with an inverse-gamma
     prior pinning `R` near its initial estimate, and record the marginal
     log-likelihood and eBIC.
  4. Select k by the knee of the log-likelihood curve, its maximum, or minimum eBIC.

!!! note "Wider defaults than somata"
    Two of somata's defaults are absolute frequencies in hertz, which restricts the
    sampling rates and frequency ranges the search accepts. Both are now relative, so
    any rate works — including none at all, i.e. frequencies in cycles per sample:

    - the noise-floor start (`noise_start`) falls back to `0.8·(fs/2)` when somata's
      `fs/2 − 20` and `fs/2 − 5` are not positive, and [`estimate_r`](@ref)'s filter
      margins degrade the same way;
    - the candidate frequency floor (`freq_floor`) defaults to `1e-4·(fs/2)` rather than
      a fixed `0.1` Hz, so a component just above DC stays where the decomposition put
      it instead of being relocated to 0.1 Hz.

    For `fs > 50` with a component above `0.1` Hz — every case somata was written for —
    the defaults coincide and results are unchanged.

!!! note "Where this differs from somata"
    somata places the initial-state prior at `t = 0` and predicts into `t = 1`
    (`x_{1|0} = F·mu0`), whereas this package's `x0`/`P0` *are* the prior on `x₁`. The
    two therefore differ by one transition at the boundary, an `O(1)` effect on the
    log-likelihood that vanishes relative to `T`. Log-likelihoods and fitted parameters
    track somata's closely but are not expected to match to machine precision; the
    dependency-free pieces ([`initialize_allosc`](@ref), [`ebic`](@ref),
    [`find_knee`](@ref), the Yule–Walker fit) do match.
=============================================================================#

"""
    OscillatorSpec{T}

Initial parameters for one candidate oscillator produced by the spectral decomposition:
damping `a`, frequency `freq`, and process-noise variance `σ²`. `freq` is in hertz when
the search was given a sampling rate, and in cycles per sample otherwise.
"""
struct OscillatorSpec{T<:Real}
    a::T
    freq::T
    σ²::T
end

# No unit on `freq`: a spec carries no `fs`, so it cannot know whether its frequency is
# in hertz or in cycles per sample. See the type docstring.
function Base.show(io::IO, s::OscillatorSpec)
    return print(io, "OscillatorSpec(a=", s.a, ", freq=", s.freq, ", σ²=", s.σ², ")")
end

# ---------------------------------------------------------------------------
# Yule-Walker AR fit
# ---------------------------------------------------------------------------

"""
    _levinson(r, order) -> (a, p)

Levinson–Durbin recursion on the autocovariance sequence `r` (`r[k+1]` is lag `k`).

Returns the AR coefficients `a` in the `A(z) = 1 + a₁z⁻¹ + … + a_pz⁻ᵖ` convention — so
`yₜ = −Σ aᵢ yₜ₋ᵢ + eₜ`, i.e. `a` is the *negative* of the usual `φ` — and the final
prediction-error variance `p`. This matches `spectrum.aryule`, whose output `somata`
consumes with that same sign convention.
"""
function _levinson(r::AbstractVector{T}, order::Int) where {T<:Real}
    a = zeros(T, order)
    p = r[1]
    (order == 0 || iszero(p)) && return a, p

    prev = zeros(T, order)
    @inbounds for m in 1:order
        acc = r[m + 1]
        for i in 1:(m - 1)
            acc += a[i] * r[m - i + 1]
        end
        k = -acc / p
        copyto!(prev, a)
        for i in 1:(m - 1)
            a[i] = prev[i] + k * prev[m - i]
        end
        a[m] = k
        p *= (one(T) - k * k)
    end
    return a, p
end

"""
    fit_ar(y, order) -> (a, p)

Fit an AR(`order`) model to `y` by the Yule–Walker method, returning coefficients in the
`1 + a₁z⁻¹ + …` convention and the innovation variance.

Uses the **biased** autocovariance estimate (divide by `N`, not `N − k`), matching
`spectrum.aryule`'s default and hence somata.
"""
function fit_ar(y::AbstractVector{T}, order::Int) where {T<:Real}
    order >= 1 || throw(ArgumentError("AR order must be at least 1, got $order"))
    n = length(y)
    n > order || throw(ArgumentError("need more than `order` = $order samples, got $n"))

    r = zeros(T, order + 1)
    @inbounds for k in 0:order
        s = zero(T)
        @simd for i in 1:(n - k)
            s += y[i + k] * y[i]
        end
        r[k + 1] = s / n
    end
    return _levinson(r, order)
end

fit_ar(y::AbstractMatrix, order::Int) = fit_ar(vec(y), order)

"""
    _ar_companion(φ) -> Matrix

Companion matrix of an AR process with coefficients `φ` (so `yₜ = Σ φᵢ yₜ₋ᵢ + eₜ`): `φ`
along the top row and a shifted identity beneath. Its eigenvalues are the process's
poles.
"""
function _ar_companion(φ::AbstractVector{T}) where {T<:Real}
    p = length(φ)
    F = zeros(T, p, p)
    @inbounds for j in 1:p
        F[1, j] = φ[j]
    end
    @inbounds for i in 2:p
        F[i, i - 1] = one(T)
    end
    return F
end

# ---------------------------------------------------------------------------
# Observation-noise estimate
# ---------------------------------------------------------------------------

"""
    estimate_r(y, fs=nothing; freq_cutoff) -> R

Estimate the observation-noise variance from the high-frequency tail of `y`, assuming
everything above `freq_cutoff` is white noise.

Highpass-filters `y` with a Butterworth filter (1 dB passband ripple, 50 dB stopband
attenuation), then rescales the filtered variance by `(fs/2) / (fs/2 − wp)` to undo the
fraction of the band that was removed.

`fs` may be omitted (or `nothing`), in which case frequencies — including `freq_cutoff`
— are in cycles per sample and Nyquist is `0.5`.

# Band edges
somata puts the passband edge at `min(fs/2 − 10, freq_cutoff)` and the stopband edge
2 Hz below it. Both margins are absolute, so they go non-positive for small `fs` (or for
normalized frequencies), which used to make this function throw. Each now degrades
instead of failing:

- the passband cap becomes `0.8·(fs/2)` — the same fraction of Nyquist that `fs/2 − 10`
    is at `fs = 100` — when `fs/2 − 10` is not positive;
- the stopband margin is `min(2, wp/2)`, so it stays strictly inside `(0, wp)` however
    low the passband edge lands.

At `fs = 100` Hz, somata's design point, both fall back to the absolute values, so `R`
is unchanged there. Only inputs somata could not handle at all behave differently.

Ported from `somata.utils.estimate_r`. The filter is designed and applied with DSP.jl,
whose `buttord` and zero-phase `filtfilt` differ slightly from SciPy's in the selected
cutoff and in edge padding, so `R` agrees with somata's to a fraction of a percent
rather than exactly.

!!! note "A very low `freq_cutoff` is expensive"
    The transition band is `[ws, wp]`, so pushing `freq_cutoff` close to zero makes it
    narrow in relative terms and `buttord` answers with a high filter order. This is
    allowed — it is what lets a signal whose content sits just above DC be handled — but
    expect the filter design to cost more there.
"""
function estimate_r(
    y::AbstractVecOrMat{T}, fs::Union{Nothing,Real}=nothing; freq_cutoff::Real
) where {T<:Real}
    fs_eff = fs === nothing ? 1.0 : float(fs)
    fs_eff > 0 || throw(ArgumentError("`fs` must be positive, got $fs"))
    freq_cutoff > 0 ||
        throw(ArgumentError("`freq_cutoff` must be positive, got $freq_cutoff"))
    fs_nq = fs_eff / 2

    cap = fs_nq - 10
    cap > 0 || (cap = 0.8 * fs_nq)
    wp = min(cap, float(freq_cutoff))
    # Defensive: `freq_cutoff > 0` and `cap > 0` already guarantee this.
    wp > 0 || throw(
        ArgumentError("passband edge is $wp; `freq_cutoff` and `fs` must put it above 0"),
    )
    ws = wp - min(2, wp / 2)

    n, Wn = DSP.buttord(wp / fs_nq, ws / fs_nq, 1, 50)
    # Second-order sections, not the raw zero-pole-gain form: the transition band here is
    # narrow enough that `buttord` routinely returns order 30-50, where a direct-form
    # realisation loses accuracy. SciPy's `estimate_r` uses `output='sos'` for the same
    # reason.
    sos = DSP.SecondOrderSections(DSP.digitalfilter(DSP.Highpass(Wn), DSP.Butterworth(n)))
    yfilt = DSP.filtfilt(sos, collect(float.(vec(y))))
    return T(var(yfilt) * fs_nq / (fs_nq - wp))
end

# ---------------------------------------------------------------------------
# Spectral decomposition into candidate oscillators
# ---------------------------------------------------------------------------

"""
    initialize_allosc(fs, y, R; osc_range=7, fill_up=true, freq_floor=nothing)
        -> Vector{OscillatorSpec}

Propose `osc_range` candidate oscillators by decomposing an AR(`2·osc_range − 1`) fit of
`y` into its eigenmodes.

Each complex-conjugate pole pair becomes one oscillator: its frequency is the pole angle
converted to hertz — or to cycles per sample when `fs` is `nothing` — and folded to
`[0, fs/2)`, its damping the pole radius, and its process-noise
variance that mode's share of the AR innovation variance, obtained from the
eigendecomposition of the companion matrix as `p·|c|²` with
`c = V[1, :] .* inv(V)[:, 1]`. Candidates are returned in descending order of variance,
so taking the first `k` gives the `k` strongest components.

`fs` may be `nothing`, in which case frequencies are in cycles per sample.

When the decomposition yields fewer than `osc_range` distinct frequencies, `fill_up`
recurses on the one-step prediction residual of the model built from what it has so far,
appending candidates until the count is reached.

# Frequency floor
Candidate frequencies are floored just above DC, because a mode at exactly 0 makes an
oscillator's two latent coordinates redundant. `freq_floor` sets that floor and defaults
to `1e-4·(fs/2)` — low enough to keep a genuinely near-DC component near where the
decomposition put it, rather than relocating it.

somata instead floors at a fixed `0.1` Hz, which discards any distinction between
components below that; pass `freq_floor=0.1` to reproduce it. The fixed floor is also
meaningless at low sampling rates and for normalized frequencies, where `0.1` can be a
large fraction of the band, which is why the default is relative.

Ported from `somata.oscillator_search.helper_functions.initialize_allosc`.
"""
function initialize_allosc(
    fs::Union{Nothing,Real},
    y::AbstractVecOrMat{T},
    R::Real;
    osc_range::Int=7,
    fill_up::Bool=true,
    freq_floor::Union{Nothing,Real}=nothing,
) where {T<:Real}
    osc_range >= 1 || throw(ArgumentError("`osc_range` must be at least 1"))
    yv = collect(float.(vec(y)))
    Tf = eltype(yv)
    fsf = fs === nothing ? one(Tf) : Tf(fs)

    floor_f = freq_floor === nothing ? Tf(1e-4) * (fsf / 2) : Tf(freq_floor)
    floor_f > 0 || throw(ArgumentError("`freq_floor` must be positive, got $freq_floor"))

    a, p = fit_ar(yv, 2 * osc_range - 1)
    vals, vecs = eigen(_ar_companion(-a))

    # Pole angle -> hertz, folded onto [0, fs/2): `abs` maps a conjugate pair onto one
    # positive frequency, and `mod` sends a pole at Nyquist to DC (somata's convention).
    root_freqs = @. mod(abs(atan(imag(vals), real(vals)) * fsf / (2 * Tf(π))), fsf / 2)
    root_radii = abs.(vals)

    # Per-mode share of the innovation variance: the variance each mode would show if
    # observed alone. `c` sums to 1 across modes.
    c = vec(vecs[1, :]) .* vec(inv(vecs)[:, 1])
    root_σ² = @. real(p * c * conj(c))

    # `sort` is required, not incidental: numpy's `unique` returns sorted values, and the
    # grouping below relies on matching that order.
    ufreqs = sort(unique(root_freqs))
    uσ² = [sum(root_σ²[root_freqs .== f]) for f in ufreqs]

    # Order by raw variance *before* flooring, then use the floored values — somata
    # clamps after taking the sort permutation, and the two differ when a mode's
    # variance estimate comes out non-positive.
    add_indices = sortperm(uσ²; rev=true)
    uσ²_floored = map(v -> v <= 0 ? eps(Tf) : v, uσ²)

    specs = OscillatorSpec{Tf}[]
    for idx in add_indices
        f = ufreqs[idx]
        radius = maximum(root_radii[root_freqs .== f])
        push!(specs, OscillatorSpec{Tf}(radius, max(f, floor_f), uσ²_floored[idx]))
    end

    if fill_up
        while length(specs) < osc_range
            lds = _build_osc_lds(specs, fsf, Tf(R))
            resid = innovations(lds, reshape(yv, 1, :))
            more = initialize_allosc(
                fsf, resid, R; osc_range=osc_range, fill_up=false, freq_floor=floor_f
            )
            isempty(more) && break
            for i in 1:min(osc_range - length(specs), length(more))
                push!(specs, more[i])
            end
        end
        length(specs) == osc_range || throw(
            ErrorException(
                "decomposition produced $(length(specs)) oscillators, expected $osc_range",
            ),
        )
    end
    return specs
end

"""
    _build_osc_lds(specs, fs, R; R_prior=nothing) -> LinearDynamicalSystem

Assemble the oscillator LDS for a list of candidate specs: the canonical single-channel
Matsuda readout, `R` as given, and `C` held fixed during fitting.

`fs` may be `nothing`, meaning the specs' frequencies are in cycles per sample. The
frequencies are converted to radians per sample here rather than passed as `freq=`,
which would require an `fs` the caller may not have.
"""
function _build_osc_lds(
    specs::AbstractVector{OscillatorSpec{T}}, fs::Union{Nothing,T}, R::T; R_prior=nothing
) where {T<:Real}
    fs_eff = fs === nothing ? one(T) : fs
    osc = OscillatorStateModel(;
        a=[s.a for s in specs],
        ω=[hz_to_rad(s.freq, fs_eff) for s in specs],
        σ²=[s.σ² for s in specs],
        fs=fs,
    )
    lds = LinearDynamicalSystem(osc; R=R)
    lds.obs_model.R_prior = R_prior
    return lds
end

# ---------------------------------------------------------------------------
# One-step prediction residuals
# ---------------------------------------------------------------------------

"""
    innovations(lds, y) -> Matrix

One-step prediction residuals `yₜ − C·x_{t|t−1} − d` from a covariance-form Kalman
filter, shaped like `y`.

This is the quantity somata calls the residual or innovation: white residuals indicate
the oscillator bank has captured the structure in the signal. Note the boundary
convention — `x_{1|0}` is `lds.state_model.x0`, this package's prior on `x₁`, where
somata would use `F·mu0`.
"""
function innovations(
    lds::LinearDynamicalSystem{T,S,O}, y::AbstractMatrix{T}
) where {T<:Real,S<:AbstractLinearGaussianStateModel{T},O<:GaussianObservationModel{T}}
    A, Q, b = lds.state_model.A, lds.state_model.Q, lds.state_model.b
    C, R, d = lds.obs_model.C, lds.obs_model.R, lds.obs_model.d
    tsteps = size(y, 2)

    x_pred = copy(lds.state_model.x0)
    P_pred = Matrix{T}(lds.state_model.P0)
    resid = similar(y)

    D = lds.latent_dim
    x_filt = similar(x_pred)
    PCt = Matrix{T}(undef, D, size(C, 1))
    K = Matrix{T}(undef, D, size(C, 1))
    P_filt = Matrix{T}(undef, D, D)

    @views for t in 1:tsteps
        # Innovation and its covariance.
        e = y[:, t] .- C * x_pred .- d
        resid[:, t] .= e
        mul!(PCt, P_pred, transpose(C))
        Sinnov = Symmetric(C * PCt .+ R)

        # Filter, then predict one step ahead.
        K .= PCt / cholesky(Sinnov)
        x_filt .= x_pred .+ K * e
        mul!(P_filt, K, C * P_pred)
        P_filt .= P_pred .- P_filt
        Symmetrize!(P_filt)

        x_pred = A * x_filt .+ b
        P_pred = A * P_filt * transpose(A) .+ Q
        Symmetrize!(P_pred)
    end
    return resid
end

function innovations(lds::LinearDynamicalSystem, y::AbstractVector)
    return innovations(lds, reshape(y, 1, :))
end

# ---------------------------------------------------------------------------
# Model-size selection
# ---------------------------------------------------------------------------

"""
    ebic(ncomp, ntime, loglik, osc_range; γ=0) -> Real

Extended Bayesian Information Criterion for an `ncomp`-oscillator model.

`k = 3·ncomp + 1` free parameters (damping, frequency and process variance per
oscillator, plus the observation variance), so

    eBIC = k·log(ntime) − 2·loglik + 2γ·log(binomial(osc_range, ncomp))

`γ = 0` — dOsc's setting — reduces this to ordinary BIC. Larger `γ` penalises having
searched a big model space.

Chen, J. & Chen, Z. (2008). "Extended Bayesian information criteria for model selection
with large model spaces." *Biometrika* 95(3), 759–771.
"""
function ebic(ncomp::Int, ntime::Int, loglik::Real, osc_range::Int; γ::Real=0)
    k = 3 * ncomp + 1
    penalty = iszero(γ) ? 0.0 : 2 * γ * log(binomial(osc_range, ncomp))
    return k * log(ntime) - 2 * loglik + penalty
end

"""
    find_knee(v) -> Int

Index of the knee of the increasing, concave curve `v` — the point past which adding
another oscillator stops buying much log-likelihood. Returns `lastindex(v)` when no knee
is found.

Port of the `kneed` package's `KneeLocator` at dOsc's settings (`S=1.0`,
`curve="concave"`, `direction="increasing"`, `online=False`, no smoothing): normalise
both axes to `[0, 1]`, take the difference curve `ŷ − x̂`, and walk its local maxima,
returning the first one the curve then drops more than `S·mean(diff(x̂))` below.

Satopää, V. et al. (2011). "Finding a 'Kneedle' in a Haystack."
*ICDCS Workshops*, 166–171.
"""
function find_knee(v::AbstractVector{<:Real})
    n = length(v)
    n >= 2 || return lastindex(v)

    y = collect(float.(v))
    x = collect(float.(0:(n - 1)))
    yspan = maximum(y) - minimum(y)
    xspan = maximum(x) - minimum(x)
    # A flat curve has no knee.
    (iszero(yspan) || iszero(xspan)) && return lastindex(v)

    xn = (x .- minimum(x)) ./ xspan
    yn = (y .- minimum(y)) ./ yspan
    # concave + increasing leaves `y` untransformed in kneed's `transform_y`.
    yd = yn .- xn

    maxima = _relextrema(yd, >=)
    isempty(maxima) && return lastindex(v)
    minima = _relextrema(yd, <=)

    Tmx = yd[maxima] .- 1.0 * mean(abs.(diff(xn)))

    threshold = 0.0
    threshold_index = 0
    mx_i = 0
    for i in maxima[1]:(n - 1)
        if i in maxima
            mx_i += 1
            threshold = Tmx[mx_i]
            threshold_index = i
        end
        if i in minima
            threshold = 0.0
        end
        if yd[i + 1] < threshold
            return threshold_index
        end
    end
    return lastindex(v)
end

"""
    _relextrema(v, cmp) -> Vector{Int}

Indices of relative extrema of `v` under `cmp`, matching
`scipy.signal.argrelextrema(v, cmp, order=1, mode="clip")`: an index qualifies when it
compares true against both neighbours, with out-of-range neighbours clipped back to the
index itself (so endpoints can qualify).
"""
function _relextrema(v::AbstractVector, cmp)
    n = length(v)
    idx = Int[]
    for i in 1:n
        lo = max(i - 1, 1)
        hi = min(i + 1, n)
        cmp(v[i], v[lo]) && cmp(v[i], v[hi]) && push!(idx, i)
    end
    return idx
end

# ---------------------------------------------------------------------------
# dOsc
# ---------------------------------------------------------------------------

"""
    DecomposedOscillatorModel{T,L}

Result of a [`dosc`](@ref) search: the candidate oscillators, the model fitted at each
size, the log-likelihood and eBIC trajectories, and the selected index.

# Fields
- `y`, `fs`: the data and sampling frequency the search ran on. `fs === nothing` means
    the search ran in cycles per sample, so every frequency here is normalized.
- `noise_start`: frequency above which white noise was assumed for `R`.
- `osc_range`: largest model size tried.
- `R0`: the initial [`estimate_r`](@ref) value, also the mode of the `R` prior.
- `candidates`: the `osc_range` proposed oscillators, strongest first.
- `fitted`: `fitted[k]` is the EM fit using `candidates[1:k]`.
- `loglik`, `ebic`: per-size marginal log-likelihood and eBIC.
- `selected`: index into `fitted` chosen by the selection rule.

Use [`selected_model`](@ref) for the chosen fit.
"""
struct DecomposedOscillatorModel{T<:Real,L}
    y::Matrix{T}
    fs::Union{Nothing,T}
    noise_start::T
    osc_range::Int
    R0::T
    candidates::Vector{OscillatorSpec{T}}
    fitted::Vector{L}
    loglik::Vector{T}
    ebic::Vector{T}
    selected::Int
end

"""
    selected_model(dom) -> LinearDynamicalSystem

The fit at `dom.selected`.
"""
selected_model(dom::DecomposedOscillatorModel) = dom.fitted[dom.selected]

"""
    ncomps(dom) -> Int

Number of oscillators in the selected model.
"""
ncomps(dom::DecomposedOscillatorModel) = dom.selected

"""
    innovations(dom) -> Matrix

One-step prediction residuals of the selected model on the search data.
"""
innovations(dom::DecomposedOscillatorModel) = innovations(selected_model(dom), dom.y)

function Base.show(io::IO, dom::DecomposedOscillatorModel)
    return print(
        io,
        "DecomposedOscillatorModel(",
        length(dom.fitted),
        " sizes tried, selected ",
        dom.selected,
        " oscillator",
        dom.selected == 1 ? "" : "s",
        ")",
    )
end

"""
    dosc(y; fs=nothing, kwargs...) -> DecomposedOscillatorModel

Decomposed Oscillator Search: propose candidate oscillators by decomposing a high-order
AR fit of `y`, fit models of increasing size by EM, and select one.

`y` is a single observed channel, as a vector or a `1 × T` matrix — the only positional
argument.

# Keywords
- `fs=nothing`: sampling frequency. Given one, every frequency here — `noise_start`,
    `freq_floor`, the candidates' `freq` and the fitted models' — is in hertz. Leave it
    unset to work in **cycles per sample**, where Nyquist is `0.5`; the fitted models then
    carry `fs = nothing` too, so read their frequencies from `osc.ω` (radians per sample)
    rather than via [`oscillator_frequencies`](@ref), which needs an `fs`.
- `osc_range=7`: largest number of oscillators to try.
- `noise_start=nothing`: frequency above which the signal is taken to be white noise, for
    the `R` estimate. Defaults to somata's rule, `fs/2 − 20`, falling back to `fs/2 − 5`
    when that is not positive and then to `0.8·(fs/2)` when neither is — so a low
    sampling rate, or none at all, no longer rules the search out. The absolute rules win
    for any `fs > 50`, which covers every rate somata targets.
- `freq_floor=nothing`: floor on candidate frequencies, defaulting to `1e-4·(fs/2)`. See
    [`initialize_allosc`](@ref); pass `0.1` for somata's fixed floor.
- `R=nothing`: observation-noise variance. Defaults to [`estimate_r`](@ref) at
    `noise_start`.
- `R_hp=0.1`: weight of the inverse-gamma prior that holds `R` near its initial estimate,
    relative to the data. Enters as `ν = R_hp·T` prior observations, so `R_hp = 0` is
    (almost) pure MLE and larger values pin `R` harder.
- `em_iters=50`: EM iterations per model size. Fixed count, no convergence test —
    somata's behaviour.
- `model_select=:knee`: `:knee` for the log-likelihood knee ([`find_knee`](@ref)), `:max`
    for the largest log-likelihood, `:ebic` for the smallest [`ebic`](@ref).
- `γ=0`: eBIC model-space penalty, only used by `model_select=:ebic`.
- `progress=false`: show EM progress bars.

# Examples
```julia
using StateSpaceDynamics, StateSpaceDynamics.Somata

dom = dosc(y; fs=100.0, osc_range=7)
osc = selected_model(dom).state_model
oscillator_frequencies(osc)        # the recovered peak frequencies, in Hz

# No sampling rate: frequencies come back in cycles/sample
dom = dosc(y; osc_range=7)
osc = selected_model(dom).state_model
osc.ω ./ (2π)                      # cycles per sample
```

See also [`initialize_allosc`](@ref), [`estimate_r`](@ref), [`selected_model`](@ref).
"""
function dosc(
    y::AbstractVecOrMat{<:Real};
    fs::Union{Nothing,Real}=nothing,
    osc_range::Int=7,
    noise_start::Union{Nothing,Real}=nothing,
    freq_floor::Union{Nothing,Real}=nothing,
    R::Union{Nothing,Real}=nothing,
    R_hp::Real=0.1,
    em_iters::Int=50,
    model_select::Symbol=:knee,
    γ::Real=0,
    progress::Bool=false,
)
    _license_notice_once()
    model_select in (:knee, :max, :ebic) || throw(
        ArgumentError("`model_select` must be :knee, :max or :ebic, got :$model_select")
    )
    osc_range >= 1 || throw(ArgumentError("`osc_range` must be at least 1"))

    ymat = y isa AbstractMatrix ? collect(float.(y)) : reshape(collect(float.(y)), 1, :)
    size(ymat, 1) == 1 ||
        throw(ArgumentError("dOsc expects a single channel; got $(size(ymat, 1)) rows"))
    T = eltype(ymat)
    # `fsT` is what the fitted models carry (possibly `nothing`); `fs_eff` is the rate the
    # frequency arithmetic uses, which is 1 cycle/sample when no rate was given.
    fsT = fs === nothing ? nothing : T(fs)
    fs_eff = fsT === nothing ? one(T) : fsT
    fs_eff > 0 || throw(ArgumentError("`fs` must be positive, got $fs"))
    nyq = fs_eff / 2
    ntime = size(ymat, 2)

    # somata's default: 20 Hz below Nyquist, then 5 Hz below when that band is too narrow.
    # Both are absolute and go non-positive once `fs` drops to 40 / 10 — and for
    # normalized frequencies, where Nyquist is 0.5 — so the last resort is the top fifth
    # of the band, which is well defined at any rate. For `fs > 50` the first rule always
    # wins, leaving somata's behaviour untouched wherever somata applies.
    ns = if noise_start === nothing
        c20 = nyq - 20
        c5 = nyq - 5
        c20 > 0 ? c20 : (c5 > 0 ? c5 : T(0.8) * nyq)
    else
        T(noise_start)
    end
    ns > 0 || throw(ArgumentError("`noise_start` must be positive, got $ns"))

    R0 = R === nothing ? estimate_r(ymat, fs_eff; freq_cutoff=ns) : T(R)
    candidates = initialize_allosc(
        fs_eff, ymat, R0; osc_range=osc_range, freq_floor=freq_floor
    )

    # somata holds R near its initial estimate with an inverse-gamma MAP,
    #     R = (β + S/2) / (α + T/2 + 1),   α = T·R_hp/2,  β = R₀(α + 1),
    # which is exactly this package's `IWPrior` at p = 1 under
    # `iw_map(Ψ, ν, S, n, d) = (Ψ + S)/(ν + n + d + 1)` with
    #     ν = T·R_hp,   Ψ = R₀(ν + 2).
    ν = T(R_hp) * T(ntime)
    R_prior = IWPrior(; Ψ=fill(R0 * (ν + 2), 1, 1), ν=ν)

    first_lds = _build_osc_lds(candidates[1:1], fsT, R0; R_prior=R_prior)
    L = typeof(first_lds)
    fitted = Vector{L}(undef, osc_range)
    loglik = Vector{T}(undef, osc_range)
    ebic_vals = Vector{T}(undef, osc_range)

    for k in 1:osc_range
        lds = k == 1 ? first_lds : _build_osc_lds(candidates[1:k], fsT, R0; R_prior=R_prior)
        # Fixed iteration count with the convergence test disabled, matching somata's
        # `for _ in range(50)`.
        fit!(lds, ymat; max_iter=em_iters, tol=0.0, progress=progress)
        fitted[k] = lds
        loglik[k] = loglikelihood(lds, ymat)
        ebic_vals[k] = ebic(k, ntime, loglik[k], osc_range; γ=γ)
    end

    selected = if model_select === :knee
        find_knee(loglik)
    elseif model_select === :max
        argmax(loglik)
    else
        argmin(ebic_vals)
    end

    return DecomposedOscillatorModel{T,L}(
        ymat, fsT, ns, osc_range, R0, candidates, fitted, loglik, ebic_vals, selected
    )
end
