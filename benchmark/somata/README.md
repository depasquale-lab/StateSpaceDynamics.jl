# SOMATA cross-library benchmark

Benchmarks `StateSpaceDynamics.Somata` against [somata](https://github.com/mh105/somata),
the Python package it was ported from, on the two model families both implement:

| Family | `StateSpaceDynamics.Somata` | `somata` |
|--------|------------------------------|----------|
| Matsuda oscillators | `OscillatorStateModel` | `OscillatorModel` (`basic_models/osc.py`) |
| AR(p), companion form | `AutoRegressiveStateModel` | `AutoRegModel` (`basic_models/arn.py`) |

The unit of work is **a fixed number of EM iterations on identical data from identical
starting parameters**, with early stopping disabled on both sides. Timings are the
median over `N_SAMPLES` repeats, each starting from a fresh copy of the model (EM mutates
in place, so without the copy the second repeat would start from the first one's answer).

## Setup

Requires a `somata` checkout as a sibling of this repository (`../somata`), or
`SOMATA_PATH` pointing at one.

```bash
julia --project=benchmark/somata benchmark/somata/setup.jl          # once
julia --project=benchmark/somata benchmark/somata/run_benchmark.jl  # -> results/*.csv
julia --project=benchmark/somata benchmark/somata/plotting.jl       # -> results/*.svg/png
```

`setup.jl` is the source of truth for the python environment — **`CondaPkg.toml` is a
generated artifact**, written by the `CondaPkg.add` calls in that script. To change a
python dependency, edit `CONDA_DEPS` in `setup.jl` and re-run it; don't hand-edit the
TOML. Re-running is idempotent.

The somata checkout itself is installed with `--no-deps` and `-e`. `--no-deps` because
somata's `requirements-core.txt` pulls mne, cmdstanpy, spectrum and matplotlib for its
`pac`/`multitaper`/`oscillator_search` modules, none of which this benchmark touches —
`basic_models` and `exact_inference` only need numpy, scipy, torch, joblib and tqdm.
(That step uses `pip` directly rather than `CondaPkg.add_pip`, since `CondaPkg.toml` has
no way to express `--no-deps`.) Editable so the benchmark always measures whatever is
currently checked out.

This benchmark deliberately has its own environment rather than joining
`benchmark/comparison/`: that one pins `jax <= 0.5.0` for Dynamax, and somata's
dependencies have no reason to be resolved against it.

## Files

| File | Purpose |
|------|---------|
| `instances.jl` | Problem sizes (`OscInstance`, `ARInstance`), ground-truth parameters, data simulation |
| `implementations.jl` | `SSDImplem` / `PySomataImplem`: `build_model`, `run_benchmark`, `fit_result` |
| `somata_driver.py` | Python side — builds matched `somata` models and times EM; also the standalone CLI the subprocess runs |
| `run_benchmark.jl` | Sweeps configurations, writes the timing and parity CSVs |
| `audit_inprocess.jl` | Fairness check: standalone python vs. PythonCall's embedded interpreter |
| `plotting.jl` | Plots from the timing CSV |

`somata_driver.py` is a real module, not a `pyexec` string, so it can be run directly as
a self-check:

```bash
julia --project=benchmark/somata -e 'using CondaPkg; CondaPkg.withenv() do
    run(`$(CondaPkg.which("python")) benchmark/somata/somata_driver.py`) end'
```

## What is held equal

**The Python side runs in a standalone `python` process, not inside Julia.** The Julia
harness writes the starting parameters and the data to an `.npz`, runs
`python somata_driver.py in.npz out.json <family>` as a subprocess, and reads the timings
back. Timing happens inside that subprocess (`perf_counter` around the EM loop), so
process startup, file IO and the Julia↔Python boundary are all outside the measurement.

This matters, and not only in principle. `audit_inprocess.jl` runs the same
configurations both ways — standalone subprocess vs. PythonCall's embedded interpreter —
and the embedded one is **consistently 5–10% slower** (median ratio 1.074 over 10
configurations, range 1.052–1.102). That bias runs in the direction that flatters the
Julia side, which is exactly the direction a benchmark author should not accept on
trust. Hence the subprocess. Re-run the audit with:

```bash
julia --project=benchmark/somata benchmark/somata/audit_inprocess.jl
```

`PySomataInProcImplem` still exists, but only so that audit can compare against it; it is
not part of the reported results.

Both libraries fit `A`/`F`, `Q` and `R`, and hold fixed:

- the **observation matrix** `C`/`G` — both libraries' default, since the
  oscillator/AR decomposition is only identified once the readout is pinned;
- the **initial state** `x0`/`mu0` and `P0`/`S0` — see below.

Because somata and StateSpaceDynamics default `S0` differently for AR models (somata:
`σ²₁·I`; StateSpaceDynamics: `Q`, which carries a small `q_floor` on the deterministic lag
diagonal), the harness passes the Julia model's `P0` explicitly to somata so both start
from the same point.

Memory and allocation counts are reported for Julia only. BenchmarkTools' counters see
Julia allocations, so reporting them for the Python side would misrepresent it rather
than compare it.

## Known differences between the two implementations

These are real and documented, not measurement noise. They are why `results/somata_parity.csv`
exists.

**1. The initial-state M-step — pinned, but the two libraries actually agree.** The
benchmark holds `x0`/`P0` fixed on both sides. The original reason given here was that
somata used the generic unconstrained Shumway–Stoffer updates while StateSpaceDynamics
constrained them; **that was wrong**. `osc.py` overrides `_m_update_S0` to
`σ²·I₂` per oscillator, and `arn.py` overrides `_m_update_mu0`/`_m_update_S0` to the
leading coordinate only — the same constraints the Julia port applies, differing only by
the `q_floor` noted in (3). Neither family overrides `_m_update_mu0` for oscillators, and
neither does the Julia side, so those match too.

The pinning is therefore unnecessary rather than incorrect: both sides are pinned
identically, and the updates are O(D²) against an O(T·D³) E-step, so the timings are
unaffected. It does mean the parity check exercises slightly less than it could — freeing
`x0`/`P0` on both sides would be a strictly better test.

**2. A one-transition boundary convention (not worked around).** Starting from bit-identical
parameters, one EM iteration leaves the two fits differing by O(1/T): somata's smoother
carries an extra initial state and so sums the dynamics scatter over `T` transitions,
while StateSpaceDynamics sums over the `T-1` transitions between its `T` smoothed states.
Measured on the 2-oscillator problem, `Δσ² · T` is constant to three digits across a 32×
range of `T`:

| T | 250 | 500 | 1000 | 2000 | 4000 | 8000 |
|---|-----|-----|------|------|------|------|
| `Δσ²` | 9.35e-3 | 4.71e-3 | 2.33e-3 | 1.17e-3 | 5.84e-4 | 2.92e-4 |
| `Δσ² · T` | 2.337 | 2.357 | 2.328 | 2.332 | 2.336 | 2.336 |

Both conventions are standard and the estimators agree as `T → ∞`, but it means the
parity columns should be read against a `~1/T` tolerance, not machine precision. The
per-iteration cost is unaffected.

**3. `Q` conditioning for AR models.** somata's AR `Q` is exactly zero off the leading
entry; StateSpaceDynamics floors the deterministic lag diagonal at `q_floor` because its
block-tridiagonal smoother needs a non-singular `Q`. The AR comparison is therefore
between somata's exact-singular model and a slightly regularised one.

## Results

25 EM iterations, median of 3 repeats, Apple Silicon, single-trial data, somata 0.5.6.
Full table in `results/somata_benchmark_results.csv`.

| latent dim | oscillator | autoregressive |
|-----------:|-----------:|---------------:|
| 2  | 27.6× | 28.3× |
| 4  | 15.5× | 15.9× |
| 5  | —     | 11.2× |
| 8  | 7.2×  | 7.4×  |
| 10 | —     | 2.6×  |
| 16 | 2.0×  | —     |
| 20 | —     | 1.7×  |

Median across all 30 configurations: **9.0×**.

The speedup tracks latent dimension, not sequence length — it is flat to within a few
percent across a 20× range of `T` (500 → 10 000), while falling by more than an order of
magnitude from latent dim 2 to 20. At small latent dimensions the Python run is dominated
by per-timestep interpreter overhead that Julia doesn't pay; as the state grows, both
libraries converge on doing the same dense linear algebra and the gap narrows toward the
BLAS floor.

The two AR configurations with the largest spread across `T` (latent dim 10 at 14%, and
latent dim 5 at 8%) are the ones whose absolute margin is smallest, where run-to-run
variance is a larger fraction of the ratio; the other eight stay within 5%.

## Outputs

- `results/somata_benchmark_results.csv` — one row per (family, implementation, size):
  `time_sec`, `memory`, `allocs`, `n_iters`, `objective`
- `results/somata_parity.csv` — per configuration, the largest elementwise gap between
  the two libraries' fitted `A`, `Q`, `R`, `x0`, the structural parameters, and the
  log-likelihood
- `results/somata_inprocess_audit.csv` — the standalone-vs-embedded timing check
- `results/somata_oscillator.{svg,png}`, `results/somata_autoregressive.{svg,png}`,
  `results/somata_speedup.{svg,png}` — figures from `plotting.jl`

The `objective` column is each library's own convergence quantity — the ELBO for
StateSpaceDynamics, the Kalman log-likelihood for somata — so compare it within an
implementation across sizes, not across implementations. `fit_result` reports a directly
comparable `loglik` for both.
