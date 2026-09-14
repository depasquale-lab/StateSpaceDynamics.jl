# # Oscillators and AR(p) Components
#
# The `Somata` submodule provides *structured* state models: linear-Gaussian
# dynamics whose transition matrix is constrained to a parametric family
# instead of being fit freely. They are ports of
# [somata](https://github.com/mh105/somata), the Python state-space toolbox
# from the Purdon lab, and they are aimed at decomposing a time series into
# interpretable rhythmic and broadband parts.
#
# Two families are available, plus their additive combination:
#
# | model | dynamics | reads as |
# |:--|:--|:--|
# | `OscillatorStateModel` | damped rotations `aᵢ·R(ωᵢ)` | a bank of rhythms |
# | `AutoRegressiveStateModel` | AR(p) companion form | broadband background |
# | `CompositeStateModel` | both, stacked | rhythms *plus* background |
#
# All three subtype `AbstractLinearGaussianStateModel`, so they reuse the
# package's smoother, ELBO and [`fit!`](@ref) unchanged. What they add is a
# constrained M-step: closed-form updates that keep `A` and `Q` inside the
# structural family, so the fitted parameters stay interpretable as
# frequencies, damping factors and innovation variances.
#
# The submodule is opt-in — `using StateSpaceDynamics` exports only the name
# `Somata` — so a full workflow needs both `using` lines below.
#
# The ported code keeps the license it came with — BSD 3-Clause Clear, Copyright (c)
# 2024 Patrick L. Purdon, reproduced in full in `src/somata/LICENSE` — and credits it
# with a one-time notice on `stdout` the first time you build one of these models. This
# page opts out of that notice to keep the output below focused; drop the first line to
# see it.

ENV["SSD_SOMATA_QUIET"] = "1"

using StateSpaceDynamics
using StateSpaceDynamics.Somata
using LinearAlgebra
using Printf
using Plots
using LaTeXStrings
using StableRNGs

rng = StableRNG(2718);

ssd_palette = ["#2a78d6", "#1baf7a", "#eda100", "#4a3aa7", "#e34948", "#e87ba4"] # hide
default(; # hide
    palette=ssd_palette, framestyle=:box, grid=true, gridalpha=0.12, # hide
    linewidth=2, size=(760, 420), titlefontsize=12, guidefontsize=10, # hide
    legendfontsize=9, foreground_color_legend=nothing, # hide
) # hide

# ## Matsuda oscillators
#
# Each oscillator owns two latent coordinates — the real and imaginary parts
# of an analytic signal — which rotate by ``\omega`` radians per sample and
# decay by ``a`` per sample:
#
# ```math
# A = \mathrm{blockdiag}\big(a_i R(\omega_i)\big), \qquad
# R(\omega) = \begin{bmatrix} \cos\omega & -\sin\omega \\ \sin\omega & \cos\omega \end{bmatrix},
# \qquad Q = \mathrm{blockdiag}(\sigma_i^2 I_2).
# ```
#
# Frequencies can be given in radians per sample (`ω`) or, with a sampling
# frequency, in hertz (`freq`). Here we build an alpha-band (10 Hz) and a
# beta-band (25 Hz) oscillator sampled at 100 Hz.

fs = 100.0

osc_true = OscillatorStateModel(;
    a=[0.99, 0.95], freq=[10.0, 25.0], σ²=[1.0, 0.5], fs=fs
)

# The damping factors sit just inside the unit circle, so both components are
# stationary but ring for many cycles. `A` is block-diagonal by construction:

round.(osc_true.A; digits=3)

# Wrapping the state model in a [`LinearDynamicalSystem`](@ref) attaches the
# canonical Matsuda readout `C = [1 0 1 0]` — a single channel observing the
# **sum** of the oscillators' real parts — and holds `C` fixed during fitting,
# since the decomposition is only identified once the readout is pinned.

lds_true = LinearDynamicalSystem(osc_true; R=0.5)
lds_true.obs_model.C

# ## Simulation
#
# [`rand`](@ref) returns the latent trajectory and the observed channel.

tsteps = 2000
latents, observations = rand(rng, lds_true, tsteps);

# Coordinates `1` and `3` are the two oscillators' real parts: the observed
# signal is their sum plus observation noise.

p_signal = let
    t = (1:400) ./ fs
    p = plot(; layout=(2, 1), size=(800, 480), link=:x)
    plot!(p, t, observations[1, 1:400];
        subplot=1, color=:black, linewidth=1.2, label="",
        title="Observed channel", ylabel=L"y_t")
    plot!(p, t, latents[1, 1:400];
        subplot=2, label="10 Hz component", title="Latent components")
    plot!(p, t, latents[3, 1:400];
        subplot=2, label="25 Hz component", xlabel="time (s)", ylabel=L"x_t")
end

# ## Theoretical spectra
#
# Each Matsuda oscillator has a closed-form power spectral density, which is
# far cheaper and less noisy than estimating one from a realization. Summing
# the per-component spectra and adding `2R` gives the spectrum of the observed
# channel.

freqs, h = theoretical_spectrum(osc_true)

p_spectrum = let
    p = plot(; xlabel="frequency (Hz)", ylabel="power", yscale=:log10,
        title="Closed-form spectra", xlims=(0, 40))
    plot!(p, freqs, h[:, 1]; label="10 Hz component")
    plot!(p, freqs, h[:, 2]; label="25 Hz component")
    plot!(p, freqs, vec(sum(h; dims=2)) .+ 2 * lds_true.obs_model.R[1, 1];
        color=:black, linestyle=:dash, label="total + noise")
    vline!(p, [10.0, 25.0]; color="#898781", alpha=0.5, linewidth=1, label="")
end

# ## Fitting with EM
#
# Start from a deliberately wrong model — both damping factors too small, both
# frequencies off by several hertz — and let EM find the rest. The constrained
# M-step updates ``(a_i, \omega_i, \sigma_i^2)`` in closed form, so every
# iterate is still a bank of oscillators.

osc_fit = OscillatorStateModel(;
    a=[0.90, 0.90], freq=[6.0, 18.0], σ²=[2.0, 2.0], fs=fs
)
lds_fit = LinearDynamicalSystem(osc_fit; R=1.0)

elbos = fit!(lds_fit, observations; max_iter=200, tol=1e-8);

# The recovered frequencies, damping factors and powers line up with the
# truth. Note that `osc_fit` is updated in place, so it *is* the fitted model.

for (i, (f_true, a_t, σ_t)) in enumerate(zip([10.0, 25.0], osc_true.a, osc_true.σ²))
    @printf(
        "component %d:  f = %5.2f Hz (true %5.2f)   a = %.3f (true %.3f)   σ² = %.3f (true %.3f)\n",
        i, oscillator_frequencies(osc_fit)[i], f_true,
        osc_fit.a[i], a_t, osc_fit.σ²[i], σ_t
    )
end

# EM is exactly monotone here: the E-step is a closed-form Gaussian smoother
# and the constrained M-step maximizes the same Q-function.

p_elbo = plot(elbos; xlabel="iteration", ylabel="ELBO", legend=false,
    color="#2a78d6", title="EM convergence")

# The fitted `A` is still an exact block-diagonal stack of damped rotations,
# and `Q` is still isotropic within each block — the structure is preserved to
# machine precision, not approximately. An unconstrained `GaussianStateModel`
# would have drifted off that family on the first M-step.

rotation(a, ω) = a * [cos(ω) -sin(ω); sin(ω) cos(ω)]

(
    A_is_rotation=osc_fit.A[1:2, 1:2] ≈ rotation(osc_fit.a[1], osc_fit.ω[1]),
    Q_is_isotropic=osc_fit.Q ≈ Diagonal(repeat(osc_fit.σ²; inner=2)),
)

# ## Pinning a component to a band
#
# Components can collide: two oscillators chase the same peak while a real
# rhythm goes unmodelled. The starkest case is a *degenerate* start, where two
# components begin with identical parameters — the posterior is then symmetric
# under swapping them, so the closed-form M-step updates both identically and
# they stay locked together forever.
#
# A von Mises prior on `ω` breaks the tie. It pulls a component toward a target
# frequency `μ` with a strength set by `κ`, which is the main tool for holding
# an oscillator in a known band.

degenerate = OscillatorStateModel(;
    a=[0.95, 0.95], freq=[15.0, 15.0], σ²=[1.0, 1.0], fs=fs
)
fit!(LinearDynamicalSystem(degenerate; R=1.0), observations; max_iter=100, tol=1e-8)

pinned = OscillatorStateModel(;
    a=[0.95, 0.95], freq=[15.0, 15.0], σ²=[1.0, 1.0], fs=fs,
    ω_prior=[VMPrior(; μ=hz_to_rad(10.0, fs), κ=5_000.0), nothing],
)
fit!(LinearDynamicalSystem(pinned; R=1.0), observations; max_iter=100, tol=1e-8)

@printf("free:   %s Hz\n", round.(oscillator_frequencies(degenerate); digits=2))
@printf("pinned: %s Hz\n", round.(oscillator_frequencies(pinned); digits=2))

# Left free, both components settle on the stronger alpha rhythm and the beta
# rhythm is lost. Pinning only the *first* component to 10 Hz is enough to free
# the second one to find 25 Hz on its own.
#
# An `IGPrior` plays the same role for the variances, keeping a component's
# power from collapsing to zero.

# ## An AR(p) background
#
# The second family writes a univariate AR(p) process in companion form: the
# first coordinate of each block is the process value, the rest is a shift
# register of its lags.

ar_true = AutoRegressiveStateModel(; coeff=[1.2, -0.35], σ²=[0.5])
round.(ar_true.A; digits=3)

# These coefficients put both poles on the positive real axis (at `0.7` and
# `0.5`), which makes this component a low-pass, broadband process rather than
# a rhythm — the role an AR term should play alongside oscillators. An AR(2)
# with *complex* poles would instead be a damped oscillator in disguise, which
# is the confound to avoid when combining the two families below.

# Because the companion form's `Q` is rank-1 per component, this model keeps a
# small positive floor `q_floor` on the deterministic lag coordinates — the
# information-form smoother factorizes `Q`, so it must stay positive definite.
# The floor does not perturb the fit, only the conditioning of the ELBO.

round.(diag(ar_true.Q); sigdigits=3)

# ## Composing a rhythm with a background
#
# Real recordings are rarely a pure sum of rhythms: there is usually broadband
# structure underneath. `+` stacks components additively into a
# `CompositeStateModel`, whose observation reads their sum — rhythms from the
# oscillators, everything else from a low-order AR process.

osc_part = OscillatorStateModel(; a=[0.99], freq=[10.0], σ²=[1.0], fs=fs)
cm_true = osc_part + ar_true

lds_cm = LinearDynamicalSystem(cm_true; R=0.15)
lds_cm.obs_model.C

# The default readout concatenates the components' own canonical readouts, so
# it observes the oscillator's real part plus the AR process's leading
# coordinate. Simulate a channel from it:

x_cm, y_cm = rand(StableRNG(99), lds_cm, tsteps);

# Fitting a composite is the same call as before. The caution flagged above
# applies here: since an AR component can imitate an oscillator, the two
# families can compete for the same spectral peak and trade power during EM.
# The fit still runs and the ELBO is still monotone — what you lose is the
# interpretation of the decomposition. Keeping the AR term low-order and
# pinning the rhythm with a `VMPrior`, as below, is the practical remedy.

osc_start = OscillatorStateModel(;
    a=[0.95], freq=[11.0], σ²=[1.0], fs=fs,
    ω_prior=VMPrior(; μ=hz_to_rad(10.0, fs), κ=5_000.0),
)
ar_start = AutoRegressiveStateModel(; coeff=[0.1, 0.0], σ²=[1.0])
cm_fit = osc_start + ar_start

lds_cm_fit = LinearDynamicalSystem(cm_fit; R=0.3)
elbos_cm = fit!(lds_cm_fit, y_cm; max_iter=200, tol=1e-8);

# Both families come back at once — the rhythm's frequency and damping, and the
# background's autoregressive coefficients:

@printf("oscillator: f = %.2f Hz (true 10.00),  a = %.3f (true %.3f)\n",
    oscillator_frequencies(osc_start)[1], osc_start.a[1], osc_part.a[1])
@printf("AR:         φ = %s (true %s)\n",
    round.(ar_start.coeff[1]; digits=2), ar_true.coeff[1])

# The components remain the handles to their own parameters: `cm_fit.components`
# is the tuple `(osc_start, ar_start)`, and the composite's `A` is their
# block-diagonal assembly.

cm_fit.components === (osc_start, ar_start)

# Smoothing splits the single observed channel back into its parts. Latent
# coordinate 1 is the oscillator's contribution and coordinate 3 the AR
# background's, so the smoother gives a decomposition of the signal it never
# saw separately.

xs_cm, _ = smooth(lds_cm_fit, y_cm);

p_decomp = let
    t = (1:400) ./ fs
    p = plot(; layout=(3, 1), size=(800, 620), link=:x)
    plot!(p, t, y_cm[1, 1:400];
        subplot=1, color=:black, linewidth=1.2, label="",
        title="Observed channel (rhythm + background)", ylabel=L"y_t")
    plot!(p, t, x_cm[1, 1:400];
        subplot=2, color=:black, alpha=0.6, label="true")
    plot!(p, t, xs_cm[1, 1:400];
        subplot=2, label="smoothed", title="10 Hz oscillator component")
    plot!(p, t, x_cm[3, 1:400];
        subplot=3, color=:black, alpha=0.6, label="true")
    plot!(p, t, xs_cm[3, 1:400];
        subplot=3, label="smoothed", title="AR(2) background component",
        xlabel="time (s)")
end

# ## Choosing the number of oscillators: dOsc
#
# In practice the number of rhythms is unknown. Decomposed Oscillator Search
# (`dosc`) proposes candidate oscillators by decomposing a high-order AR fit,
# fits models of increasing size by EM, and selects one at the knee of the
# log-likelihood curve. Here we run it on a three-oscillator signal.
#
# The signal is the only positional argument; `fs` is an optional keyword. Leave
# it out and the search works in cycles per sample instead of hertz, which is
# also what lets it handle rates and frequency ranges — including components
# just above DC — that a hertz-denominated noise floor cannot express.

osc_3 = OscillatorStateModel(;
    a=[0.98, 0.99, 0.96], freq=[2.0, 10.0, 22.0], σ²=[1.0, 3.0, 0.5], fs=fs
)
_, y_search = rand(StableRNG(20250914), LinearDynamicalSystem(osc_3; R=1.5), tsteps);

dom = dosc(y_search; fs=fs, osc_range=5)

# The search recovers the three true frequencies, and `selected_model` returns
# the chosen fit — an ordinary `LinearDynamicalSystem` you can smooth, score or
# refit like any other.

selected = selected_model(dom)
round.(sort(oscillator_frequencies(selected.state_model)); digits=2)

# The log-likelihood climbs steeply while oscillators are still missing, then
# flattens once the signal is covered; the knee is the selected size.

p_search = let
    p = plot(1:dom.osc_range, dom.loglik;
        marker=:circle, xlabel="number of oscillators",
        ylabel="log-likelihood", label="", title="dOsc model selection",
        xticks=1:dom.osc_range)
    vline!(p, [dom.selected]; color="#e34948", linestyle=:dash,
        label="selected ($(ncomps(dom)) oscillators)")
end

# ## Checking what is left over
#
# A decomposition is only as good as its residuals. `diagnose_residuals` runs
# the one-step prediction residuals of the selected model through the battery
# of whiteness and normality tests that somata uses — Durbin–Watson,
# Ljung–Box, Breusch–Godfrey, D'Agostino–Pearson and Anderson–Darling. Small
# p-values mean the oscillator bank has left structure behind and the model is
# missing something.

resid = diagnose_residuals(dom)
(
    durbin_watson=round(resid.durbin_watson; digits=3),
    ljung_box_p=round(resid.ljung_box[2]; sigdigits=3),
    normality_p=round(resid.dagostino_pearson[2]; sigdigits=3),
)

# ## Where to go next
#
# - Both families take priors: `VMPrior` on oscillator frequencies and
#   `IGPrior` on any variance, per component, which is how you encode what you
#   already know about a band.
# - `CompositeStateModel` accepts any number of components in any mix, so
#   several rhythms plus a background is `osc1 + osc2 + ar`.
# - Because these are ordinary `AbstractLinearGaussianStateModel`s, they also
#   drop into the rest of the package: Poisson observations, multi-trial fits,
#   and the switching (`SLDS`) framework with a structured model per regime.

# ## Tests  #src

using SSDTest  #src
using Statistics  #src
using Test  #src

test_em_monotone(elbos)  #src
test_em_monotone(elbos_cm)  #src

## Oscillator recovery.  #src
@test oscillator_frequencies(osc_fit) ≈ [10.0, 25.0] rtol = 0.02  #src
@test osc_fit.a ≈ osc_true.a atol = 0.02  #src
@test osc_fit.σ² ≈ osc_true.σ² atol = 0.2  #src
@test size(latents) == (4, tsteps)  #src
@test size(observations) == (1, tsteps)  #src

## Structure is preserved exactly by the constrained M-step.  #src
@test StateSpaceDynamics.is_block_diagonal(osc_fit.A, [2, 2]; atol=0)  #src
@test osc_fit.Q ≈ Diagonal(repeat(osc_fit.σ²; inner=2))  #src

## The degenerate start collapses both components onto the alpha rhythm, and the  #src
## von Mises prior on the first component is enough to recover both.  #src
@test all(f -> isapprox(f, 10.0; atol=0.5), oscillator_frequencies(degenerate))  #src
@test oscillator_frequencies(pinned)[1] ≈ 10.0 atol = 0.3  #src
@test oscillator_frequencies(pinned)[2] ≈ 25.0 atol = 0.5  #src

## The AR background is low-pass: both poles real and inside the unit circle.  #src
@test all(≈(0.0), imag.(eigvals(ar_true.A)))  #src
@test maximum(abs, eigvals(ar_true.A)) < 1  #src

## Composite: both families recovered, structure intact, decomposition tracks truth.  #src
@test oscillator_frequencies(osc_start)[1] ≈ 10.0 atol = 0.3  #src
@test ar_start.coeff[1] ≈ ar_true.coeff[1] atol = 0.1  #src
@test cm_fit.components === (osc_start, ar_start)  #src
@test cm_fit.A[1:2, 1:2] == osc_start.A  #src
@test cm_fit.A[3:4, 3:4] == ar_start.A  #src
@test StateSpaceDynamics.is_block_diagonal(cm_fit.A, [2, 2]; atol=0)  #src
@test cor(xs_cm[1, :], x_cm[1, :]) > 0.9  #src
@test cor(xs_cm[3, :], x_cm[3, :]) > 0.7  #src

## dOsc selects three oscillators and recovers their frequencies.  #src
@test ncomps(dom) == 3  #src
@test sort(oscillator_frequencies(selected.state_model)) ≈ [2.0, 10.0, 22.0] atol = 0.5  #src

## Residual diagnostics return a p-value per test on the selected model.  #src
@test length(resid.residuals) == tsteps  #src
@test resid.durbin_watson > 0  #src
@test all(0 .<= (resid.ljung_box[2], resid.dagostino_pearson[2]) .<= 1)  #src
