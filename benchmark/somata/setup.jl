# One-time setup for the somata cross-library benchmark.
#
#   julia --project=benchmark/somata benchmark/somata/setup.jl
#
# Declares the python environment and installs the *local* somata checkout into it.
# This script is the source of truth for the conda dependencies; `CondaPkg.toml` is a
# generated artifact, written by the `CondaPkg.add` calls below. Edit the CONDA_DEPS
# list here rather than that file, and re-run.

using Pkg
Pkg.activate(@__DIR__)

using CondaPkg

"Path to the python somata checkout. Override with the SOMATA_PATH env var."
const SOMATA_PATH = get(ENV, "SOMATA_PATH", abspath(joinpath(@__DIR__, "..", "..", "..", "somata")))

isdir(SOMATA_PATH) || error(
    "no somata checkout at $SOMATA_PATH — clone https://github.com/mh105/somata there, " *
    "or point SOMATA_PATH at it",
)
isfile(joinpath(SOMATA_PATH, "pyproject.toml")) ||
    error("$SOMATA_PATH does not look like the somata package (no pyproject.toml)")

# Only what `somata.basic_models` + `somata.exact_inference` actually import:
# numpy/scipy (osc.py, arn.py, ssm.py), torch (exact_inference/dp_func.py),
# joblib (ssm.py's parallel kalman) and tqdm (exact_inference/em.py).
#
# The rest of somata's requirements-core.txt — mne, cmdstanpy, spectrum, matplotlib,
# statsmodels, kneed, colorcet, codetiming — is needed only by its pac/multitaper/
# oscillator_search modules, which this benchmark never touches. That is why the pip
# install below passes `--no-deps`.
const CONDA_DEPS = [
    ("python", "3.12.*"),
    ("pip", ""),
    ("numpy", ""),
    ("scipy", ""),
    ("joblib", ""),
    ("tqdm", ""),
    ("pytorch", ""),
]

@info "Declaring conda dependencies"
# Regenerate from scratch so the script is idempotent: `CondaPkg.add_channel` appends to
# the channel list without de-duplicating, so re-running would otherwise accumulate
# copies of conda-forge. Safe to delete because this script, not the TOML, is the source
# of truth.
Base.rm(joinpath(@__DIR__, "CondaPkg.toml"); force=true)

# resolve=false on each edit, then resolve once at the end — resolving per-package would
# re-solve the whole environment seven times.
CondaPkg.add_channel("conda-forge"; resolve=false)
for (pkg, version) in CONDA_DEPS
    CondaPkg.add(pkg; version=version, resolve=false)
end

@info "Resolving CondaPkg environment"
CondaPkg.resolve()

# Done with pip rather than `CondaPkg.add_pip` because CondaPkg.toml has no way to
# express `--no-deps`, and without it this pulls somata's whole scientific stack.
# `-e` (editable) means the benchmark always measures whatever is currently checked out
# in SOMATA_PATH, rather than a copy taken at install time.
@info "Installing somata (editable, --no-deps) from $SOMATA_PATH"
CondaPkg.withenv() do
    python = CondaPkg.which("python")
    run(`$python -m pip install --no-deps --no-build-isolation -e $SOMATA_PATH`)
end

@info "Verifying import"
CondaPkg.withenv() do
    python = CondaPkg.which("python")
    run(
        `$python -c "import somata; from somata import OscillatorModel, AutoRegModel; from somata.exact_inference import run_em; print('somata', somata.__version__, 'OK')"`,
    )
end
