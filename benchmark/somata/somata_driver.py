"""
Python side of the somata cross-library benchmark.

Builds `somata` models that are parameter-for-parameter identical to the
`StateSpaceDynamics.Somata` models on the Julia side, and runs a fixed number of EM
iterations on them. Kept in a .py file (rather than a PythonCall `pyexec` string) so it
stays readable and can be exercised directly:

    python somata_driver.py    # self-check on synthetic data
"""

import copy
import sys

import numpy as np

from somata import AutoRegModel, OscillatorModel
from somata.exact_inference import run_em

# Which parameters EM updates. Matched to the Julia side's
# `fit_bool = [x0, P0, A, Q, C, R] = [false, false, true, true, false, true]`.
#
# - 'G' is held fixed in both libraries by default: the oscillator/AR decomposition is
#   only identified once the readout is pinned.
# - 'mu0'/'S0' are held fixed for the benchmark. NOTE: the original reason given was that
#   somata used the generic unconstrained Shumway-Stoffer updates here while
#   StateSpaceDynamics constrained them -- that was wrong. osc.py overrides
#   _m_update_S0 to sigma2 * I2 per oscillator, and arn.py overrides
#   _m_update_mu0/_m_update_S0 to the leading coordinate only, matching the Julia port
#   (up to the AR q_floor). So pinning these is unnecessary rather than wrong: both sides
#   are pinned identically and the updates are O(D^2) against an O(T*D^3) E-step, so
#   timings are unaffected. Freeing them on both sides would be a slightly stronger
#   parity test.
#
# What remains free -- F, Q, R -- is where the two libraries' M-steps are formula-for-
# formula identical, which is what makes the timings comparable.
M_KWARGS = {"keep_param": ("mu0", "S0", "G")}


def osc_readout(ncomp):
    """Canonical Matsuda readout [1 0 1 0 ... 1 0]: one channel summing the real parts."""
    G = np.zeros((1, 2 * ncomp), dtype=np.float64)
    G[0, 0::2] = 1.0
    return G


def arn_readout(order):
    """Readout picking out the leading (non-lagged) coordinate of every AR component."""
    G = np.zeros((1, int(np.sum(order))), dtype=np.float64)
    G[0, np.cumsum([0] + list(order[:-1]))] = 1.0
    return G


def build_osc(a, w, sigma2, R, fs, S0=None):
    """
    Build an OscillatorModel matching `Somata.OscillatorStateModel`.

    mu0 defaults to zeros and S0 to Q in both libraries, so they are left alone unless
    `S0` is given explicitly.
    """
    a = np.asarray(a, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    sigma2 = np.asarray(sigma2, dtype=np.float64)
    model = OscillatorModel(
        a=a,
        w=w,
        sigma2=sigma2,
        G=osc_readout(a.size),
        R=np.atleast_2d(np.float64(R)),
        Fs=np.float64(fs),
    )
    if S0 is not None:
        model.S0 = np.asarray(S0, dtype=np.float64)
    return model


def build_arn(coeff, sigma2, R, S0=None):
    """
    Build an AutoRegModel matching `Somata.AutoRegressiveStateModel`.

    `coeff` is a sequence of per-component coefficient vectors (lag 1 upward).
    Note somata defaults S0 to `sigma2[0] * I` while StateSpaceDynamics defaults it to
    `Q` (which carries a small `q_floor` on the deterministic lag diagonal), so the
    caller passes `S0` explicitly to keep the two starting points identical.
    """
    coeff = tuple(np.asarray(c, dtype=np.float64) for c in coeff)
    order = np.asarray([c.size for c in coeff])
    model = AutoRegModel(
        coeff=coeff,
        sigma2=np.asarray(sigma2, dtype=np.float64),
        G=arn_readout(order),
        R=np.atleast_2d(np.float64(R)),
    )
    if S0 is not None:
        model.S0 = np.asarray(S0, dtype=np.float64)
    return model


def as_obs(y):
    """
    Coerce observations to somata's row-major (nchannel, ntime) float64 layout.

    PythonCall hands over a Julia `(obs_dim, ntime)` matrix; `np.ascontiguousarray`
    settles the memory layout so neither library is measured doing stride gymnastics.
    """
    y = np.ascontiguousarray(np.asarray(y, dtype=np.float64))
    if y.ndim == 1:
        y = y[None, :]
    return y


def fixed_em(model, y, n_iters):
    """
    Run exactly `n_iters` EM iterations, with no early stopping.

    This is `somata.exact_inference.run_em` with its convergence test disabled
    (`stop_thresh=-inf`), so that both libraries are timed doing the same fixed amount
    of work. run_em asserts that the log-likelihood increases monotonically; if that
    assertion fires we surface it rather than silently timing fewer iterations.

    Returns (em_iter, final_logL).
    """
    logL_list = [-np.inf]
    em_iter, _ = run_em(
        model,
        y=y,
        e_kwargs={"logL_list": logL_list},
        m_kwargs=M_KWARGS,
        max_iter=n_iters,
        stop_thresh=-np.inf,
        ignore_numerr=True,
        show_pbar=False,
    )
    return em_iter, float(logL_list[-1])


def timeit_em(model, y, n_iters, n_samples=5):
    """
    Time `fixed_em` over `n_samples` repeats, returning the median wall time in seconds.

    Each repeat starts from a fresh deepcopy of `model`, since EM mutates it in place —
    without this, repeat 2 would start from repeat 1's fitted parameters and measure a
    different problem. The deepcopy happens outside the timed region, mirroring
    BenchmarkTools' `setup=` on the Julia side.
    """
    from time import perf_counter

    times, em_iters, logLs = [], [], []
    for _ in range(n_samples):
        m = copy.deepcopy(model)
        t0 = perf_counter()
        em_iter, logL = fixed_em(m, y, n_iters)
        times.append(perf_counter() - t0)
        em_iters.append(em_iter)
        logLs.append(logL)
    return {
        "time": float(np.median(times)),
        "em_iter": int(em_iters[-1]),
        "logL": float(logLs[-1]),
    }


def fit_once(model, y, n_iters):
    """Fit a copy of `model` and return the fitted parameters, for the parity check."""
    m = copy.deepcopy(model)
    em_iter, logL = fixed_em(m, y, n_iters)
    out = {"em_iter": em_iter, "logL": logL, "F": m.F, "Q": m.Q, "R": m.R, "mu0": m.mu0, "S0": m.S0}
    if isinstance(m, OscillatorModel):
        out.update({"a": m.a, "w": m.w, "sigma2": m.sigma2})
    else:
        out.update({"coeff": np.concatenate(m.coeff), "sigma2": m.sigma2})
    return out


# ---------------------------------------------------------------------------
# Standalone entry point
# ---------------------------------------------------------------------------
#
# Used so the benchmark can time somata in a *plain python process* with no Julia in it,
# rather than in the CPython embedded by PythonCall. The Julia side writes an .npz of the
# starting parameters and the data, runs
#
#     python somata_driver.py <input.npz> <output.json> <family>
#
# as a subprocess, and reads the timings back. This removes any question of the embedding
# affecting the measurement -- see `audit_inprocess.jl`, which checks the two agree.


def _model_from_spec(d, family):
    """Rebuild the model described by an .npz payload."""
    S0 = d["S0"]
    R = float(d["R"])
    if family == "oscillator":
        return build_osc(a=d["a"], w=d["w"], sigma2=d["sigma2"], R=R, fs=float(d["fs"]), S0=S0)
    if family == "autoregressive":
        # Ragged per-component coefficient vectors are stored flat plus an order vector.
        order = [int(o) for o in d["order"]]
        flat = np.asarray(d["coeff"], dtype=np.float64)
        coeff, at = [], 0
        for o in order:
            coeff.append(flat[at:at + o])
            at += o
        return build_arn(coeff=coeff, sigma2=d["sigma2"], R=R, S0=S0)
    raise ValueError(f"unknown family {family!r}")


def _jsonable(x):
    return x.tolist() if isinstance(x, np.ndarray) else x


def main(argv):
    import json
    import platform

    # family arrives on the command line rather than inside the .npz, because .npz
    # stores only arrays and numbers.
    src, dst, family = argv[1], argv[2], argv[3]
    d = dict(np.load(src, allow_pickle=False))

    model = _model_from_spec(d, family)
    y = as_obs(d["y"])
    n_iters = int(d["n_iters"])
    n_samples = int(d["n_samples"])

    timing = timeit_em(model, y, n_iters, n_samples=n_samples)
    fit = fit_once(model, y, n_iters)

    out = {
        "timing": timing,
        "fit": {k: _jsonable(v) for k, v in fit.items()},
        "env": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            # Recorded so the audit can tell whether the embedded and standalone
            # interpreters were given the same threading environment.
            "blas_threads": _blas_threads(),
        },
    }
    with open(dst, "w") as fh:
        json.dump(out, fh)


def _blas_threads():
    """Best-effort BLAS thread count, for the fairness audit."""
    import os
    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(var):
            return f"{var}={os.environ[var]}"
    return "unset"


if __name__ == "__main__":
    if len(sys.argv) >= 4:
        main(sys.argv)
    else:
        # Self-check on synthetic data.
        rng = np.random.default_rng(0)
        osc = build_osc(a=[0.98, 0.95], w=[0.4, 1.1], sigma2=[1.0, 1.0], R=0.5, fs=100.0)
        y = as_obs(rng.standard_normal((1, 500)))
        print("osc:", timeit_em(osc, y, 20, n_samples=2))

        arn = build_arn(coeff=[[0.9, -0.3], [0.5]], sigma2=[1.0, 1.0], R=0.5)
        print("arn:", timeit_em(arn, y, 20, n_samples=2))
