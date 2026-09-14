#=============================================================================
Residual diagnostics for a fitted oscillator bank.

dOsc's model-selection rule picks a number of oscillators; these tests ask the follow-up
question — are the one-step prediction residuals actually white? Two families, matching
`decomp_osc.py`'s `diagnose_residual_acf` and `diagnose_residual_norm`:

  * Leftover autocorrelation: Durbin–Watson, Ljung–Box, and a Breusch–Godfrey
    Lagrange-multiplier test. Structure here means the bank has missed a component.
  * Departure from normality: D'Agostino–Pearson and Anderson–Darling.

!!! note "Not ported from somata"
    somata also runs Shapiro–Wilk, Cramér–von Mises and the Brock–Dechert–Scheinkman
    test, all via SciPy/statsmodels. Those are omitted here: Shapiro–Wilk needs
    Royston's AS R94 polynomial coefficient tables, and BDS needs its own
    correlation-integral machinery — each a substantial port whose value over the tests
    above is marginal for this purpose. The tests that *are* here cover both questions
    (serial dependence and non-normality) and are computed exactly, not approximated.
=============================================================================#

"""
    durbin_watson(e) -> Real

Durbin–Watson statistic `Σ(eₜ − eₜ₋₁)² / Σeₜ²` for first-order serial correlation.

Ranges over `[0, 4]`: `≈ 2` indicates no first-order autocorrelation, `< 2` positive,
`> 2` negative. Reported as a bare statistic — as in somata — because its null
distribution depends on the regressor matrix and has no closed form.
"""
function durbin_watson(e::AbstractVector{<:Real})
    length(e) >= 2 || throw(ArgumentError("need at least 2 residuals"))
    num = zero(float(eltype(e)))
    @inbounds for t in 2:length(e)
        num += (e[t] - e[t - 1])^2
    end
    den = sum(abs2, e)
    return iszero(den) ? zero(num) : num / den
end

durbin_watson(e::AbstractMatrix{<:Real}) = durbin_watson(vec(e))

"""
    ljung_box(e, lags; model_df=0) -> (statistic, pvalue)

Ljung–Box portmanteau test for autocorrelation in `e` up to `lags`:

    Q = n(n+2) Σ_{k=1..lags} ρ̂ₖ² / (n − k)

compared against `χ²(lags − model_df)`. `model_df` is the number of fitted parameters
that the residuals already absorbed; somata passes `3·ncomp` for an `ncomp`-oscillator
bank. A small p-value says autocorrelation remains, i.e. the bank is under-fitting.
"""
function ljung_box(e::AbstractVector{<:Real}, lags::Int; model_df::Int=0)
    n = length(e)
    lags >= 1 || throw(ArgumentError("`lags` must be at least 1, got $lags"))
    lags < n || throw(ArgumentError("`lags` = $lags must be below the length $n"))
    df = lags - model_df
    df >= 1 || throw(
        ArgumentError("`lags - model_df` = $df must be at least 1 for a χ² reference")
    )

    x = collect(float.(e))
    x .-= mean(x)
    denom = sum(abs2, x)
    iszero(denom) && return (zero(eltype(x)), one(eltype(x)))

    Q = zero(eltype(x))
    @inbounds for k in 1:lags
        acc = zero(eltype(x))
        @simd for t in 1:(n - k)
            acc += x[t] * x[t + k]
        end
        ρ = acc / denom
        Q += ρ^2 / (n - k)
    end
    Q *= n * (n + 2)
    return (Q, ccdf(Chisq(df), Q))
end

function ljung_box(e::AbstractMatrix{<:Real}, lags::Int; kwargs...)
    return ljung_box(vec(e), lags; kwargs...)
end

"""
    breusch_godfrey_lm(e, nlags; ddof=0) -> (statistic, pvalue)

Lagrange-multiplier test for serial correlation up to `nlags`: regress `e` on its own
first `nlags` lags (with an intercept) and refer `LM = n·R²` to `χ²(nlags − ddof)`.

`ddof` discounts parameters the residuals already absorbed, as `model_df` does for
[`ljung_box`](@ref). This is the test somata reaches through
`statsmodels.stats.diagnostic.acorr_lm`.
"""
function breusch_godfrey_lm(e::AbstractVector{<:Real}, nlags::Int; ddof::Int=0)
    n = length(e)
    nlags >= 1 || throw(ArgumentError("`nlags` must be at least 1, got $nlags"))
    n > nlags + 1 || throw(ArgumentError("need more than $(nlags + 1) residuals, got $n"))
    df = nlags - ddof
    df >= 1 ||
        throw(ArgumentError("`nlags - ddof` = $df must be at least 1 for a χ² reference"))

    x = collect(float.(e))
    Tf = eltype(x)
    m = n - nlags
    # Design: intercept plus `nlags` lagged residuals.
    X = ones(Tf, m, nlags + 1)
    @inbounds for k in 1:nlags, i in 1:m
        X[i, k + 1] = x[i + nlags - k]
    end
    yv = @view x[(nlags + 1):n]

    β = X \ yv
    fitted = X * β
    resid = yv .- fitted
    centred = yv .- mean(yv)
    tss = sum(abs2, centred)
    iszero(tss) && return (zero(Tf), one(Tf))
    r2 = one(Tf) - sum(abs2, resid) / tss
    lm = m * r2
    return (lm, ccdf(Chisq(df), lm))
end

function breusch_godfrey_lm(e::AbstractMatrix{<:Real}, nlags::Int; kwargs...)
    return breusch_godfrey_lm(vec(e), nlags; kwargs...)
end

"""
    dagostino_pearson(e) -> (statistic, pvalue)

D'Agostino–Pearson omnibus normality test: combines the standardised sample skewness and
kurtosis into `K² = Z(√b₁)² + Z(b₂)²`, referred to `χ²(2)`.

Follows the transformations `scipy.stats.normaltest` uses — D'Agostino's `skewtest` and
Anscombe–Glynn `kurtosistest` — so the statistic matches SciPy's. Needs `n ≥ 20` for the
kurtosis transformation to be trustworthy.
"""
function dagostino_pearson(e::AbstractVector{<:Real})
    n = length(e)
    n >= 8 || throw(ArgumentError("need at least 8 residuals for a skewness test, got $n"))

    x = collect(float.(e))
    μ = mean(x)
    m2 = sum(xi -> (xi - μ)^2, x) / n
    m3 = sum(xi -> (xi - μ)^3, x) / n
    m4 = sum(xi -> (xi - μ)^4, x) / n
    iszero(m2) && throw(ArgumentError("residuals are constant; normality is undefined"))

    # --- skewness, D'Agostino (1970) ---
    b1 = m3 / m2^1.5
    y = b1 * sqrt((n + 1) * (n + 3) / (6 * (n - 2)))
    β2 = 3 * (n^2 + 27n - 70) * (n + 1) * (n + 3) / ((n - 2) * (n + 5) * (n + 7) * (n + 9))
    w2 = -1 + sqrt(2 * (β2 - 1))
    δ = 1 / sqrt(log(sqrt(w2)))
    α = sqrt(2 / (w2 - 1))
    yy = iszero(y) ? one(y) : y
    Zs = δ * log(yy / α + sqrt((yy / α)^2 + 1))

    # --- kurtosis, Anscombe & Glynn (1983) ---
    b2 = m4 / m2^2
    E = 3 * (n - 1) / (n + 1)
    varb2 = 24n * (n - 2) * (n - 3) / ((n + 1)^2 * (n + 3) * (n + 5))
    xk = (b2 - E) / sqrt(varb2)
    sqrtβ1 =
        6 * (n^2 - 5n + 2) / ((n + 7) * (n + 9)) *
        sqrt(6 * (n + 3) * (n + 5) / (n * (n - 2) * (n - 3)))
    A = 6 + 8 / sqrtβ1 * (2 / sqrtβ1 + sqrt(1 + 4 / sqrtβ1^2))
    term1 = 1 - 2 / (9A)
    denom = 1 + xk * sqrt(2 / (A - 4))
    term2 = sign(denom) * (abs((1 - 2 / A) / abs(denom)))^(1 / 3)
    Zk = (term1 - term2) / sqrt(2 / (9A))

    K2 = Zs^2 + Zk^2
    return (K2, ccdf(Chisq(2), K2))
end

dagostino_pearson(e::AbstractMatrix{<:Real}) = dagostino_pearson(vec(e))

"""
    anderson_darling(e) -> (statistic, critical_5pct, reject_at_5pct)

Anderson–Darling test for normality with mean and variance estimated from the data.

Returns the `A²` statistic, the 5% critical value, and whether normality is rejected
there. somata compares against the same 5% level. The critical values are the standard
case-3 (both parameters estimated) table from Stephens (1974), applied to the
sample-size-adjusted statistic `A²(1 + 4/n − 25/n²)`.
"""
function anderson_darling(e::AbstractVector{<:Real})
    n = length(e)
    n >= 8 || throw(ArgumentError("need at least 8 residuals, got $n"))

    x = sort(collect(float.(e)))
    μ = mean(x)
    s = std(x)                       # n-1 denominator, matching SciPy's `anderson`
    iszero(s) && throw(ArgumentError("residuals are constant; normality is undefined"))

    z = (x .- μ) ./ s
    d = Normal()
    acc = zero(eltype(z))
    @inbounds for i in 1:n
        lo = cdf(d, z[i])
        hi = cdf(d, z[n + 1 - i])
        # Guard the tails: log(0) would poison the sum for an extreme outlier.
        lo = clamp(lo, eps(eltype(z)), one(eltype(z)) - eps(eltype(z)))
        hi = clamp(hi, eps(eltype(z)), one(eltype(z)) - eps(eltype(z)))
        acc += (2i - 1) * (log(lo) + log1p(-hi))
    end
    A² = -n - acc / n
    # Stephens' small-sample adjustment, as in SciPy.
    A²_adj = A² * (1 + 4 / n - 25 / n^2)
    crit_5 = 0.787
    return (A²_adj, crit_5, A²_adj >= crit_5)
end

anderson_darling(e::AbstractMatrix{<:Real}) = anderson_darling(vec(e))

"""
    diagnose_residuals(dom; lags=nothing, nlags=2) -> NamedTuple

Run every residual diagnostic on the selected model's one-step prediction residuals.

`lags` defaults to `round(Int, fs)` — one second of lags, somata's choice — or to `20`
when the search ran without a sampling rate (`dom.fs === nothing`), where a second has no
meaning. Either way it is at least `3·ncomp + 1`, since `model_df`/`ddof` default to
`3·ncomp`, the number of oscillator parameters the residuals have already absorbed.

Returns a `NamedTuple` with `durbin_watson`, `ljung_box`, `breusch_godfrey_lm`,
`dagostino_pearson` and `anderson_darling` entries, plus the `residuals` themselves.
Small p-values indicate the residuals are *not* white / not normal, i.e. the selected
oscillator bank has left structure behind.
"""
function diagnose_residuals(
    dom::DecomposedOscillatorModel; lags::Union{Nothing,Int}=nothing, nlags::Int=2
)
    e = vec(innovations(dom))
    ncomp = dom.selected
    dfree = 3 * ncomp
    # One second of lags, somata's choice — which needs a sampling rate. Without one
    # there is no "second", so fall back to 20 lags, the usual portmanteau default.
    lb_lags = if lags !== nothing
        lags
    elseif dom.fs === nothing
        max(20, dfree + 1)
    else
        max(round(Int, dom.fs), dfree + 1)
    end

    return (
        residuals=e,
        durbin_watson=durbin_watson(e),
        ljung_box=ljung_box(e, lb_lags; model_df=dfree),
        breusch_godfrey_lm=breusch_godfrey_lm(e, max(nlags, 1)),
        dagostino_pearson=dagostino_pearson(e),
        anderson_darling=anderson_darling(e),
    )
end
