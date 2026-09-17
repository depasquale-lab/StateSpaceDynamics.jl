# StateSpaceDynamics.jl: A Julia package for probabilistic state space models (SSMs)

[![StateSpaceDynamics-CI](https://github.com/depasquale-lab/StateSpaceDynamics.jl/actions/workflows/run_tests.yaml/badge.svg)](https://github.com/depasquale-lab/StateSpaceDynamics.jl/actions/workflows/run_tests.yaml)
[![Benchmarks](https://github.com/depasquale-lab/StateSpaceDynamics.jl/actions/workflows/airspeed.yml/badge.svg)](https://github.com/depasquale-lab/StateSpaceDynamics.jl/actions/workflows/airspeed.yml)
[![codecov](https://codecov.io/github/depasquale-lab/StateSpaceDynamics.jl/graph/badge.svg?token=EQ6B9RJBQ8)](https://codecov.io/github/depasquale-lab/StateSpaceDynamics.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![JET](https://img.shields.io/badge/%F0%9F%9B%A9%EF%B8%8F_tested_with-JET.jl-233f9a)](https://github.com/aviatesk/JET.jl)
[![Code Style: Blue](https://img.shields.io/badge/code%20style-blue-4495d1.svg)](https://github.com/JuliaDiff/BlueStyle)
[![Docs: Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://depasquale-lab.github.io/StateSpaceDynamics.jl/dev/)
[![Docs: Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://depasquale-lab.github.io/StateSpaceDynamics.jl/stable)
[![status](https://joss.theoj.org/papers/0bcb7b5a500055bb4f9fc5aec65c177b/status.svg)](https://joss.theoj.org/papers/0bcb7b5a500055bb4f9fc5aec65c177b)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.17583787.svg)](https://doi.org/10.5281/zenodo.17583787)
[![All Contributors](https://img.shields.io/github/all-contributors/depasquale-lab/StateSpaceDynamics.jl?color=ee8449&style=flat-square)](#contributors)

## Description

StateSpaceDynamics.jl is a fast, self-contained Julia package for linear dynamical systems (LDS) and related latent state-space models. It covers Gaussian and Poisson LDS, Switching LDS (SLDS), and Probabilistic PCA, taking inspiration from [ssm](https://github.com/lindermanlab/ssm) (Linderman Lab) and [Dynamax](https://probml.github.io/dynamax/). It leverages Julia's speed and expressiveness to give researchers and data scientists a powerful, efficient toolkit for latent state-space modeling.

An opt-in [`Somata`](#oscillator-and-autoregressive-models-somata) submodule adds *structured* state models — banks of Matsuda oscillators and autoregressive processes, along with the Decomposed Oscillator Search — ported from [somata](https://github.com/mh105/somata) (Purdon lab).

This package is geared towards applications in neuroscience, so the models incorporate a certain neuroscience flavor (e.g., many of our models are trialized, as is common in experimental paradigms). However, the models are general enough to be used in other fields such as finance, robotics, and many other domains involving sequential data analysis.

We are continuously working to expand our model offerings. If you have suggestions for additional models or features, please open an issue on our GitHub repository.

## Installation

You can install StateSpaceDynamics.jl using Julia's package manager. From the Julia REPL, type `]` to enter the Pkg REPL mode and run:

```julia
pkg> add StateSpaceDynamics
```

## Usage

StateSpaceDynamics.jl is designed to be user friendly with intuitive syntax. Below is an example of how to fit a Poisson Linear Dynamical System (PLDS) to data.

```julia
using StateSpaceDynamics
using LinearAlgebra
using StableRNGs

# Set seed for reproducibility
rng = StableRNG(1234);

# create a toy system
# initial conditions
x0 = [1.0, -1.0] # initial state
P0 = Matrix(Diagonal([0.1, 0.1])) # initial state covariance

# state model parameters
A = 0.95 * [cos(0.1) -sin(0.1); sin(0.1) cos(0.1)] # transition matrix
Q = Matrix(Diagonal([0.01, 0.01])) # process noise

# observation model parameters
C = [1.2 1.2; 1.2 1.2; 1.2 1.2] # observation matrix
d = log.([0.1, 0.1, 0.1])       # baseline log-rates: λ_i = exp(C_i' x + d_i)

# generate data
tsteps = 100
trials = 10

b = zeros(2)                                       # dynamics bias

gaussian_state_model = GaussianStateModel(;A=A, Q=Q, b=b, P0=P0, x0=x0)
poisson_obs_model = PoissonObservationModel(;C=C, d=d)

plds_true = LinearDynamicalSystem(;state_model=gaussian_state_model,
                                   obs_model=poisson_obs_model,
                                   latent_dim=2, obs_dim=3, fit_bool=fill(true, 5))

# Multi-trial sampling: pass per-trial timestep counts as a Vector. Returns
# `Vector{Matrix}` for both latents and observations (one entry per trial).
latents, observations = rand(rng, plds_true, fill(tsteps, trials))

# fit the data to a new naive model
A_init = random_rotation_matrix(2, rng)
Q_init = Matrix(0.1 * I(2))
P0_init = Matrix(0.1 * I(2))
x0_init = zeros(2)
b_init = zeros(2)

C_init = rand(rng, 3, 2)
d_init = zeros(3)

plds_naive = LinearDynamicalSystem(;state_model=GaussianStateModel(;A=A_init, Q=Q_init, b=b_init, P0=P0_init, x0=x0_init), obs_model=PoissonObservationModel(;C=C_init, d=d_init), latent_dim=2, obs_dim=3, fit_bool=fill(true, 5))
elbos = fit!(plds_naive, observations; max_iter=15, tol=1e-3)
```

## Inference

For inference in non-conjugate LDS models (e.g., PoissonLDS), StateSpaceDynamics.jl uses the **Laplace approximation** to estimate the posterior distribution over latent states.

This procedure begins by maximizing the joint log-probability of the latent states and observations (i.e., the complete-data log-likelihood) to obtain a **maximum a posteriori (MAP)** estimate of the latent trajectory. We then approximate the posterior distribution with a Gaussian centered at this MAP estimate, where the covariance is derived from the inverse Hessian of the negative log-joint evaluated at the mode.

This approximation allows us to perform tractable, efficient inference in otherwise intractable models while still capturing uncertainty about the latent states. In the case of Gaussian observations and latents, this is equivalent to the canonical RTS smoothing algorithm.

## Oscillator and autoregressive models (`Somata`)

The `Somata` submodule adds two **structured** Gaussian state models, ported from [somata](https://github.com/mh105/somata), the Python state-space toolbox from the Purdon lab:

- `OscillatorStateModel` — a bank of independent Matsuda oscillators, each contributing a damped rotation `aᵢ · R(ωᵢ)` to `A` and an isotropic `σ²ᵢ · I₂` to `Q`.
- `AutoRegressiveStateModel` — univariate AR(p) processes in companion form.

Both subtype `AbstractLinearGaussianStateModel`, so they reuse the package's block-tridiagonal smoother, sufficient statistics, ELBO and `fit!` unchanged. What they add is a **constrained M-step**: closed-form updates that keep `A` and `Q` inside the model's structural family rather than letting EM move them freely. A fitted oscillator bank is therefore still an oscillator bank, with damping factors, frequencies and per-component noise variances you can read off and interpret directly.

Also included is **Decomposed Oscillator Search** (`dosc`), which chooses the number of oscillators for you: it proposes candidates from the eigenmodes of a high-order autoregressive fit, fits banks of increasing size by EM, and selects a size from the knee of the log-likelihood curve (or by eBIC). `diagnose_residuals` then tests whether the selected bank left structure behind in the one-step prediction residuals.

The submodule is opt-in: `using StateSpaceDynamics` exports only the name `Somata`, so names like `ncomps` and `theoretical_spectrum` stay out of the namespace of users who never touch these models.

```julia
using StateSpaceDynamics
using StateSpaceDynamics.Somata   # opt-in; or reach the names qualified, as `Somata.dosc`
using StableRNGs

fs = 100.0  # sampling rate, Hz

# simulate three Matsuda oscillators (2, 10 and 22 Hz) observed in white noise
osc = OscillatorStateModel(;
    a=[0.98, 0.99, 0.96], freq=[2.0, 10.0, 22.0], σ²=[1.0, 3.0, 0.5], fs=fs
)
lds_true = LinearDynamicalSystem(osc; R=1.5)
_, y = rand(StableRNG(1), lds_true, [3000])

# Decomposed Oscillator Search: how many oscillators, and at what frequencies?
dom = dosc(y[1]; fs=fs, osc_range=7)
ncomps(dom)                                              # 3 oscillators selected
oscillator_frequencies(selected_model(dom).state_model)  # [2.09, 9.99, 22.15] Hz

diagnose_residuals(dom).ljung_box                        # residual whiteness test
```

Or, when the number of components is already known, fit a bank of that size directly and let the constrained EM keep it structured:

```julia
osc_init = OscillatorStateModel(;
    a=[0.9, 0.9, 0.9], freq=[3.0, 11.0, 20.0], σ²=[1.0, 1.0, 1.0], fs=fs
)
lds = LinearDynamicalSystem(osc_init; R=1.0)
elbos = fit!(lds, y[1]; max_iter=100)

oscillator_frequencies(lds.state_model)   # [2.09, 9.99, 22.17] Hz
lds.state_model.a                         # [0.982, 0.990, 0.950]
```

These models are benchmarked directly against the Python package they were ported from, at a median **9.0× speedup** over 30 EM configurations (the gap is widest at small latent dimension and narrows toward the BLAS floor as the state grows). See [`benchmark/somata/README.md`](benchmark/somata/README.md) for the methodology, the full results, and the handful of documented numerical differences between the two implementations.

## Community Guidelines

- Maintain professional, respectful discourse
- Stay focused on `StateSpaceDynamics.jl` development and usage
- Provide reproducible examples for bug reports and feature requests
- Search existing issues before posting

Help us maintain a welcoming environment for researchers and developers.

## Available Models

- [x] Linear Dynamical Systems
  - [x] Gaussian Linear Dynamical Systems (Kalman Filter)
  - [x] Poisson Linear Dynamical Systems (PLDS)
  - [ ] PFLDS
  - [x] Switching Linear Dynamical Systems (SLDS)
  - [ ] Recurrent Switching Linear Dynamical Systems (rSLDS)
- [x] Probabilistic PCA (PPCA)
- [x] Structured state models (`Somata` submodule)
  - [x] Matsuda oscillator banks (`OscillatorStateModel`)
  - [x] Autoregressive processes in companion form (`AutoRegressiveStateModel`)
  - [x] Decomposed Oscillator Search (`dosc`)

## Related Packages

- [HiddenMarkovModels.jl](https://github.com/maxmouchet/HiddenMarkovModels.jl): A Julia package for Hidden Markov Models. We recommend this package if you need HMMs; StateSpaceDynamics.jl uses it internally for SLDS forward-backward.

- [StateSpaceLearning.jl](https://github.com/LAMPSPUC/StateSpaceLearning.jl): A Julia package for time series analysis using state space models.

- [ssm](https://github.com/lindermanlab/ssm): A python package for state space models.

- [dynamax](https://github.com/probml/dynamax): A python package built on JAX for state space modelling (supersedes ssm).

- [StateSpaceAnalysis.jl](https://github.com/harrisonritz/StateSpaceAnalysis.jl): A highly performant Julia package for fitting Gaussian LDS models. Currently being absorbed into this package.

- [somata](https://github.com/mh105/somata): A python package for state-space oscillator modeling of neural time series, from the Purdon lab. The source of our `Somata` submodule.

## Contributing

If you would like to contribute, report a bug, request a new feature, or simply give feedback, please feel free to [open an issue](https://github.com/depasquale-lab/StateSpaceDynamics.jl/issues) and we will get back to you in a timely manner.

## Citing

If you use our software in your research please cite our JOSS paper using the following bibtex citation:

```bibtex
@article{Senne_StateSpaceDynamics_jl_A_Julia_2025,
  author = {Senne, Ryan and Loschinskey, Zachary and Fourie, James and Loughridge, Carson and DePasquale, Brian D.},
  doi = {10.21105/joss.08077},
  journal = {Journal of Open Source Software},
  month = nov,
  number = {115},
  pages = {8077},
  title = {{StateSpaceDynamics.jl: A Julia package for probabilistic state space models (SSMs)}},
  url = {https://joss.theoj.org/papers/10.21105/joss.08077},
  volume = {10},
  year = {2025}
  }
```

## Contributors

Thanks go to these wonderful people ([emoji key](https://allcontributors.org/docs/en/emoji-key)):

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->
<table>
  <tbody>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/rsenne"><img src="https://avatars.githubusercontent.com/u/50930199?v=4?s=100" width="100px;" alt="Ryan Senne"/><br /><sub><b>Ryan Senne</b></sub></a><br /><a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=rsenne" title="Code">💻</a> <a href="#maintenance-rsenne" title="Maintenance">🚧</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=rsenne" title="Tests">⚠️</a> <a href="#ideas-rsenne" title="Ideas, Planning, & Feedback">🤔</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/pulls?q=is%3Apr+reviewed-by%3Arsenne" title="Reviewed Pull Requests">👀</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=rsenne" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://harrisonritz.github.io/"><img src="https://avatars.githubusercontent.com/u/17258911?v=4?s=100" width="100px;" alt="Harrison Ritz"/><br /><sub><b>Harrison Ritz</b></sub></a><br /><a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=harrisonritz" title="Code">💻</a> <a href="#maintenance-harrisonritz" title="Maintenance">🚧</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=harrisonritz" title="Tests">⚠️</a> <a href="#ideas-harrisonritz" title="Ideas, Planning, & Feedback">🤔</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/pulls?q=is%3Apr+reviewed-by%3Aharrisonritz" title="Reviewed Pull Requests">👀</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=harrisonritz" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/ZachLoschin"><img src="https://avatars.githubusercontent.com/u/102312738?v=4?s=100" width="100px;" alt="Zachary Loschinskey"/><br /><sub><b>Zachary Loschinskey</b></sub></a><br /><a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=ZachLoschin" title="Code">💻</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=ZachLoschin" title="Tests">⚠️</a> <a href="#ideas-ZachLoschin" title="Ideas, Planning, & Feedback">🤔</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=ZachLoschin" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://briandepasquale.github.io/"><img src="https://avatars.githubusercontent.com/u/21131199?v=4?s=100" width="100px;" alt="Brian DePasquale"/><br /><sub><b>Brian DePasquale</b></sub></a><br /><a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=briandepasquale" title="Code">💻</a> <a href="#ideas-briandepasquale" title="Ideas, Planning, & Feedback">🤔</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/carsonkui"><img src="https://avatars.githubusercontent.com/u/22718834?v=4?s=100" width="100px;" alt="carsonkui"/><br /><sub><b>carsonkui</b></sub></a><br /><a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=carsonkui" title="Code">💻</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=carsonkui" title="Tests">⚠️</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=carsonkui" title="Documentation">📖</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/jfour1e"><img src="https://avatars.githubusercontent.com/u/146684478?v=4?s=100" width="100px;" alt="James Fourie"/><br /><sub><b>James Fourie</b></sub></a><br /><a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=jfour1e" title="Code">💻</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=jfour1e" title="Documentation">📖</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=jfour1e" title="Tests">⚠️</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://github.com/tomdstone"><img src="https://avatars.githubusercontent.com/u/77251489?v=4?s=100" width="100px;" alt="Tom A.D. Stone"/><br /><sub><b>Tom A.D. Stone</b></sub></a><br /><a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=tomdstone" title="Code">💻</a> <a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=tomdstone" title="Tests">⚠️</a></td>
    </tr>
    <tr>
      <td align="center" valign="top" width="14.28%"><a href="https://gdalle.github.io/"><img src="https://avatars.githubusercontent.com/u/22795598?v=4?s=100" width="100px;" alt="Guillaume Dalle"/><br /><sub><b>Guillaume Dalle</b></sub></a><br /><a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/pulls?q=is%3Apr+reviewed-by%3Agdalle" title="Reviewed Pull Requests">👀</a> <a href="#ideas-gdalle" title="Ideas, Planning, & Feedback">🤔</a></td>
      <td align="center" valign="top" width="14.28%"><a href="https://grantmcconachie.github.io/"><img src="https://avatars.githubusercontent.com/u/39445771?v=4?s=100" width="100px;" alt="Grant McConachie"/><br /><sub><b>Grant McConachie</b></sub></a><br /><a href="https://github.com/depasquale-lab/StateSpaceDynamics.jl/commits?author=GrantMcConachie" title="Code">💻</a></td>
    </tr>
  </tbody>
</table>

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->

This project follows the [all-contributors](https://github.com/all-contributors/all-contributors) specification. Contributions of any kind are welcome!

## References

1. Bishop, C. M. (2006). Pattern recognition and machine learning. Springer.

2. Murphy, K. P. (2012). Machine learning: a probabilistic perspective. MIT press.

3. Sarrka S., Svensson, L. (2023). Bayesian Filtering and Smoothing. Cambridge University Press.

4. Paninski, L. et al. (2010). A new look at state-space models for neural data. Journal of computational neuroscience, 29(1-2), 107-126.

5. Macke, J. H. et al. (2011). Empirical models of spiking in neural populations. Advances in neural information processing systems, 24, 1350-1358.

6. Matsuda, T., Komaki, F. (2017). Time series decomposition into oscillation components and phase estimation. Neural Computation, 29(2), 332-367. [doi:10.1162/NECO_a_00916](https://doi.org/10.1162/NECO_a_00916)
