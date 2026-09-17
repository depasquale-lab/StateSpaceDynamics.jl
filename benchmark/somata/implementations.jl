export Implementation, SSDImplem, PySomataImplem, PySomataInProcImplem
export build_model, run_benchmark, fit_result, npz_spec

"""
    Implementation

A library under test. Each concrete subtype provides `build_model(impl, instance, params)`
and `run_benchmark(impl, model, y; n_iters, n_samples)`.
"""
abstract type Implementation end

"`StateSpaceDynamics.Somata` — the Julia port."
struct SSDImplem <: Implementation end
Base.string(::SSDImplem) = "StateSpaceDynamics.jl"

"""
    PySomataImplem

`somata`, timed in a **standalone python subprocess** — a plain `python` interpreter with
no Julia in it. This is the implementation the reported results use.

The Julia side writes the starting parameters and the data to an `.npz`, runs
`python somata_driver.py in.npz out.json`, and reads the timings back, so nothing about
the measurement depends on PythonCall's embedded interpreter. Process startup and file
IO sit outside the timed region, which is `perf_counter` around the EM loop inside the
subprocess.
"""
struct PySomataImplem <: Implementation end
Base.string(::PySomataImplem) = "somata (python)"

"""
    PySomataInProcImplem

The same thing timed in PythonCall's **embedded** interpreter. Kept only so
`audit_inprocess.jl` can check it against `PySomataImplem` — if embedding changed the
measurement, the reported numbers would be suspect. Not part of the reported results.
"""
struct PySomataInProcImplem <: Implementation end
Base.string(::PySomataInProcImplem) = "somata (python, in-process)"

# ---------------------------------------------------------------------------
# StateSpaceDynamics.Somata
# ---------------------------------------------------------------------------

"""
    FIT_BOOL

Which parameters EM updates: `[x0, P0, A&b&B, Q, C&d&D, R]`. Mirrored by `M_KWARGS` in
`somata_driver.py` — see the comment there for why the initial-state parameters `x0`/`P0`
are pinned. In short: it is the one place the two libraries deliberately differ
(StateSpaceDynamics constrains those updates to the model's structural family, somata
uses the generic unconstrained ones), and pinning them is what lets the parity check
distinguish a porting bug from that design choice. `A`, `Q` and `R` — where the two
M-steps are formula-identical, and where essentially all the time goes — stay free.
"""
const FIT_BOOL = [false, false, true, true, false, true]

function build_model(::SSDImplem, instance::OscInstance, p::OscParams)
    osc = Somata.OscillatorStateModel(; a=p.a, ω=p.ω, σ²=p.σ², fs=p.fs)
    return LinearDynamicalSystem(osc; R=p.R, fit_bool=copy(FIT_BOOL))
end

function build_model(::SSDImplem, instance::ARInstance, p::ARParams)
    ar = Somata.AutoRegressiveStateModel(; coeff=p.coeff, σ²=p.σ²)
    return LinearDynamicalSystem(ar; R=p.R, fit_bool=copy(FIT_BOOL))
end

"""
    run_benchmark(impl, model, y; n_iters, n_samples)

Time `n_iters` EM iterations, reported as the median over `n_samples` repeats.

Each repeat fits a fresh `deepcopy` of `model` — EM mutates its model in place, so
without this the second repeat would start from the first repeat's fitted parameters and
measure a different (usually easier) problem. The copy is made in `setup`, which
BenchmarkTools excludes from the timing.

`tol=0.0` disables the convergence check (`abs(Δelbo) < 0` is never true), so exactly
`n_iters` iterations run — matching `fixed_em` on the Python side.
"""
function run_benchmark(
    ::SSDImplem, model::LinearDynamicalSystem, y::AbstractMatrix; n_iters::Int, n_samples::Int
)
    # This first full fit does double duty: it forces compilation (so the first timed
    # sample isn't measuring the compiler) and yields the reference ELBO trace.
    elbos = StateSpaceDynamics.fit!(deepcopy(model), y; max_iter=n_iters, tol=0.0, progress=false)

    bench = @benchmark(
        StateSpaceDynamics.fit!(m, $y; max_iter=$n_iters, tol=0.0, progress=false),
        setup = (m = deepcopy($model)),
        samples = n_samples,
        evals = 1,
    )

    return (
        time=median(bench).time / 1e9,
        memory=bench.memory,
        allocs=bench.allocs,
        em_iter=length(elbos),
        objective=last(elbos),
        success=true,
    )
end

"""
    fit_result(impl, model, y; n_iters) -> NamedTuple

Fitted parameters after `n_iters` iterations, for the parity check. Reported in the
libraries' shared parameterisation (`A`/`F`, `Q`, `R`) plus the structural parameters,
so the two can be compared without knowing either's internal layout.
"""
function fit_result(::SSDImplem, model::LinearDynamicalSystem, y::AbstractMatrix; n_iters::Int)
    m = deepcopy(model)
    elbos = StateSpaceDynamics.fit!(m, y; max_iter=n_iters, tol=0.0, progress=false)
    sm = m.state_model
    structural = if sm isa Somata.OscillatorStateModel
        (a=copy(sm.a), ω=copy(sm.ω), σ²=copy(sm.σ²))
    else
        (coeff=reduce(vcat, sm.coeff), σ²=copy(sm.σ²))
    end
    return (;
        A=copy(sm.A),
        Q=copy(sm.Q),
        R=copy(m.obs_model.R),
        x0=copy(sm.x0),
        loglik=loglikelihood(m, y),
        elbo=last(elbos),
        structural...,
    )
end

# ---------------------------------------------------------------------------
# somata (python)
# ---------------------------------------------------------------------------

"The `somata_driver` python module that lives next to this file."
const PYDRIVER = Ref{Py}()

function pydriver()
    if !isassigned(PYDRIVER)
        sys = pyimport("sys")
        dir = @__DIR__
        pycontains(sys.path, dir) || sys.path.insert(0, dir)
        PYDRIVER[] = pyimport("somata_driver")
    end
    return PYDRIVER[]
end

"""
    build_model(PySomataInProcImplem(), instance, params)

Build the `somata` model equivalent to the `StateSpaceDynamics` one.

`S0` is passed explicitly rather than left to somata's default because the two packages
default it differently for AR models (somata: `σ²₁·I`; StateSpaceDynamics: `Q`, which
carries a small `q_floor` on the deterministic lag diagonal). Taking `S0` from the Julia
model guarantees both EM runs start from the same point.
"""
function build_model(::PySomataInProcImplem, instance::OscInstance, p::OscParams)
    drv = pydriver()
    ssd = build_model(SSDImplem(), instance, p)
    # Julia arrays cross as `juliacall` array views; the driver's `np.asarray` calls
    # materialise them as float64 numpy arrays.
    return drv.build_osc(;
        a=Py(p.a),
        w=Py(p.ω),
        sigma2=Py(p.σ²),
        R=p.R,
        fs=p.fs,
        S0=Py(ssd.state_model.P0),
    )
end

function build_model(::PySomataInProcImplem, instance::ARInstance, p::ARParams)
    drv = pydriver()
    ssd = build_model(SSDImplem(), instance, p)
    return drv.build_arn(;
        coeff=pylist([Py(c) for c in p.coeff]),
        sigma2=Py(p.σ²),
        R=p.R,
        S0=Py(ssd.state_model.P0),
    )
end

"""
    run_benchmark(PySomataInProcImplem(), model, y; n_iters, n_samples)

Timed inside Python by `somata_driver.timeit_em`, so the measurement excludes
PythonCall's Julia↔Python crossing and the numpy conversion of `y`, which are artefacts
of the harness rather than of somata. Memory and allocation counts are not reported —
BenchmarkTools' counters only see Julia allocations, so reporting them here would
understate the Python side rather than compare it.
"""
function run_benchmark(::PySomataInProcImplem, model::Py, y::AbstractMatrix; n_iters::Int, n_samples::Int)
    drv = pydriver()
    y_np = drv.as_obs(Py(y))
    @assert pyconvert(Tuple, y_np.shape) == size(y) "y reached python with the wrong shape"

    out = drv.timeit_em(model, y_np, n_iters; n_samples=n_samples)
    return (
        time=pyconvert(Float64, out["time"]),
        memory=missing,
        allocs=missing,
        em_iter=pyconvert(Int, out["em_iter"]),
        objective=pyconvert(Float64, out["logL"]),
        success=true,
    )
end

function fit_result(::PySomataInProcImplem, model::Py, y::AbstractMatrix; n_iters::Int)
    drv = pydriver()
    out = drv.fit_once(model, drv.as_obs(Py(y)), n_iters)
    np(k) = pyconvert(Array, out[k])
    structural = if pycontains(out, "a")
        (a=vec(np("a")), ω=vec(np("w")), σ²=vec(np("sigma2")))
    else
        (coeff=vec(np("coeff")), σ²=vec(np("sigma2")))
    end
    return (;
        A=np("F"),
        Q=np("Q"),
        R=np("R"),
        x0=vec(np("mu0")),
        loglik=pyconvert(Float64, out["logL"]),
        elbo=pyconvert(Float64, out["logL"]),
        structural...,
    )
end

# ---------------------------------------------------------------------------
# somata (python), standalone subprocess — the reported path
# ---------------------------------------------------------------------------

"""
    npz_spec(instance, params; n_iters, n_samples, y) -> Dict

The payload `somata_driver.main` reads: the starting parameters, the observations, and
the iteration/sample counts. `S0` is taken from the Julia model so both libraries start
from the same initial-state covariance (they default it differently for AR — somata uses
`σ²₁·I`, StateSpaceDynamics uses `Q` with its `q_floor` lag diagonal).

AR coefficient vectors may have different lengths per component, which `.npz` cannot
store as a ragged array, so they go as a flat vector plus an `order` vector.
"""
function npz_spec(instance::OscInstance, p::OscParams; n_iters::Int, n_samples::Int, y)
    ssd = build_model(SSDImplem(), instance, p)
    return Dict{String,Any}(
        "family" => "oscillator",
        "a" => p.a,
        "w" => p.ω,
        "sigma2" => p.σ²,
        "R" => p.R,
        "fs" => p.fs,
        "S0" => Matrix(ssd.state_model.P0),
        "y" => Matrix(y),
        "n_iters" => n_iters,
        "n_samples" => n_samples,
    )
end

function npz_spec(instance::ARInstance, p::ARParams; n_iters::Int, n_samples::Int, y)
    ssd = build_model(SSDImplem(), instance, p)
    return Dict{String,Any}(
        "family" => "autoregressive",
        "coeff" => reduce(vcat, p.coeff),
        "order" => [length(c) for c in p.coeff],
        "sigma2" => p.σ²,
        "R" => p.R,
        "S0" => Matrix(ssd.state_model.P0),
        "y" => Matrix(y),
        "n_iters" => n_iters,
        "n_samples" => n_samples,
    )
end

# The subprocess returns both timing and fitted parameters in one run, so
# `run_benchmark` and `fit_result` share a cache rather than paying for it twice.
const SUBPROC_CACHE = Dict{UInt64,Any}()

"""
    _run_subprocess(spec) -> NamedTuple

Run `python somata_driver.py` on `spec` in a standalone interpreter and parse the result.
Uses `CondaPkg.withenv` so the subprocess gets the same python and the same installed
somata as the rest of the harness.
"""
function _run_subprocess(spec::Dict)
    # The key ignores "n_samples": it changes how many repeats are timed, not the fit
    # that comes back. That lets `fit_result` reuse `run_benchmark`'s subprocess run
    # without having to know the sample count it was called with.
    key = hash(filter(kv -> kv[1] != "n_samples", spec))
    haskey(SUBPROC_CACHE, key) && return SUBPROC_CACHE[key]

    # `family` travels as a CLI argument: .npz stores only arrays and numbers.
    family = spec["family"]
    arrays = filter(kv -> kv[1] != "family", spec)

    out = mktempdir() do dir
        npz, json = joinpath(dir, "in.npz"), joinpath(dir, "out.json")
        NPZ.npzwrite(npz, arrays)
        CondaPkg.withenv() do
            python = CondaPkg.which("python")
            script = joinpath(@__DIR__, "somata_driver.py")
            run(pipeline(`$python $script $npz $json $family`; stdout=devnull))
        end
        JSON3.read(read(json, String))
    end
    SUBPROC_CACHE[key] = out
    return out
end

"""
    build_model(PySomataImplem(), instance, params)

Returns the problem description, not a model object: the model itself is constructed
inside the subprocess. `run_benchmark` and `fit_result` turn this plus the data and the
iteration counts into the `.npz` payload.
"""
build_model(::PySomataImplem, instance, p) = (instance=instance, params=p)

function run_benchmark(
    ::PySomataImplem, prob::NamedTuple, y::AbstractMatrix; n_iters::Int, n_samples::Int
)
    spec = npz_spec(prob.instance, prob.params; n_iters=n_iters, n_samples=n_samples, y=y)
    out = _run_subprocess(spec)
    return (
        time=Float64(out.timing.time),
        memory=missing,
        allocs=missing,
        em_iter=Int(out.timing.em_iter),
        objective=Float64(out.timing.logL),
        success=true,
    )
end

function fit_result(
    ::PySomataImplem, prob::NamedTuple, y::AbstractMatrix; n_iters::Int, n_samples::Int=1
)
    # The cache key ignores n_samples, so after run_benchmark this reuses its subprocess
    # run instead of paying for a second one.
    spec = npz_spec(prob.instance, prob.params; n_iters=n_iters, n_samples=n_samples, y=y)
    f = _run_subprocess(spec).fit
    arr(k) = Array{Float64}(f[k])
    mat(k) = permutedims(reduce(hcat, [Vector{Float64}(r) for r in f[k]]))
    structural = if haskey(f, :a)
        (a=arr(:a), ω=arr(:w), σ²=arr(:sigma2))
    else
        (coeff=arr(:coeff), σ²=arr(:sigma2))
    end
    return (;
        A=mat(:F),
        Q=mat(:Q),
        R=mat(:R),
        x0=vec(mat(:mu0)),
        loglik=Float64(f.logL),
        elbo=Float64(f.logL),
        structural...,
    )
end
