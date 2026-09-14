#!/usr/bin/env julia
#
# Cross-library benchmark: StateSpaceDynamics.Somata vs. the python somata package.
#
#   julia --project=benchmark/somata benchmark/somata/setup.jl        # once
#   julia --project=benchmark/somata benchmark/somata/run_benchmark.jl
#
# Writes results/somata_benchmark_results.csv and results/somata_parity.csv.

using Pkg
Pkg.activate(@__DIR__)

include("Somata_Benchmark.jl")
using .Somata_Benchmark

using CSV
using DataFrames
using Printf
using StableRNGs
using Statistics: median

const N_ITERS = 25      # EM iterations per timed run (no early stopping on either side)
const N_SAMPLES = 3     # repeats; the median is reported
const SEED = 1234

const RESULTS = joinpath(@__DIR__, "results")
mkpath(RESULTS)

const IMPLS = [SSDImplem(), PySomataImplem()]

const OSC_CONFIGS = [
    OscInstance(; ncomp=n, seq_length=T) for n in (1, 2, 4, 8) for
    T in (500, 2_000, 10_000)
]

const AR_CONFIGS = [
    ARInstance(; ncomp=n, order=p, seq_length=T) for n in (1, 2, 4) for p in (2, 5) for
    T in (500, 2_000, 10_000)
]

"Largest elementwise gap between the two libraries' fitted values for a shared field."
maxdiff(x::Number, y::Number) = abs(x - y)
maxdiff(::Missing, ::Any) = missing
maxdiff(::Any, ::Missing) = missing
function maxdiff(x, y)
    size(x) == size(y) || return NaN
    return maximum(abs.(vec(x) .- vec(y)); init=0.0)
end

"""
    PARITY_FIELDS

Every field either library's `fit_result` can report, in a fixed order. The parity table
is built against this fixed schema — one `d_<field>` column per entry, `missing` where a
family doesn't have that parameter — rather than from the intersection of whatever keys
the two results happen to share. Deriving the columns per row instead put values under
the wrong headings.
"""
const PARITY_FIELDS = (:loglik, :A, :Q, :R, :x0, :a, :ω, :coeff, :σ²)

"One parity row with a fixed column schema, so every row lines up."
function parity_row(family::String, instance, j::NamedTuple, p::NamedTuple)
    base = (
        family=family,
        ncomp=instance.ncomp,
        order=instance isa ARInstance ? instance.order : missing,
        latent_dim=latent_dim(instance),
        seq_len=instance.seq_length,
    )
    diffs = map(PARITY_FIELDS) do f
        (hasproperty(j, f) && hasproperty(p, f)) ? maxdiff(j[f], p[f]) : missing
    end
    return merge(base, NamedTuple{Symbol.("d_", PARITY_FIELDS)}(diffs))
end

"""
    run_family(family, configs) -> (timings, parity)

Benchmark one model family across `configs`, plus a parity check per config: both
libraries are fitted once from the same starting point and their fitted parameters
compared. A benchmark of two libraries that disagree on the answer is not worth much,
so the parity table is written alongside the timings rather than left implicit.
"""
function run_family(family::String, configs)
    timings = DataFrame()
    parity = DataFrame()

    for instance in configs
        rng = StableRNG(SEED)
        truth = init_params(rng, instance)
        y = build_data(rng, instance, truth)
        guess = perturb(rng, truth)

        tag = if instance isa OscInstance
            @sprintf("ncomp=%d, T=%d", instance.ncomp, instance.seq_length)
        else
            @sprintf(
                "ncomp=%d, p=%d, T=%d", instance.ncomp, instance.order, instance.seq_length
            )
        end
        println("\n→ $family: $tag  (latent_dim=$(latent_dim(instance)))")

        fits = Dict{String,Any}()
        for impl in IMPLS
            name = string(impl)
            print("   $(rpad(name, 24)) ")
            try
                model = build_model(impl, instance, guess)
                r = run_benchmark(impl, model, y; n_iters=N_ITERS, n_samples=N_SAMPLES)
                r.em_iter == N_ITERS || @warn "$name ran $(r.em_iter) iterations, expected $N_ITERS"
                fits[name] = fit_result(impl, model, y; n_iters=N_ITERS)
                @printf("%8.3f s   (objective = %.4f)\n", r.time, r.objective)

                push!(
                    timings,
                    (
                        family=family,
                        implementation=name,
                        ncomp=instance.ncomp,
                        order=instance isa ARInstance ? instance.order : 2,
                        latent_dim=latent_dim(instance),
                        seq_len=instance.seq_length,
                        n_iters=r.em_iter,
                        time_sec=r.time,
                        memory=r.memory,
                        allocs=r.allocs,
                        objective=r.objective,
                        success=true,
                    );
                    promote=true,
                )
            catch e
                println("✗ ", sprint(showerror, e))
                push!(
                    timings,
                    (
                        family=family,
                        implementation=name,
                        ncomp=instance.ncomp,
                        order=instance isa ARInstance ? instance.order : 2,
                        latent_dim=latent_dim(instance),
                        seq_len=instance.seq_length,
                        n_iters=0,
                        time_sec=NaN,
                        memory=missing,
                        allocs=missing,
                        objective=NaN,
                        success=false,
                    );
                    promote=true,
                )
            end
        end

        # Parity: compare the two fits field by field.
        j = get(fits, string(SSDImplem()), nothing)
        p = get(fits, string(PySomataImplem()), nothing)
        if j !== nothing && p !== nothing
            push!(parity, parity_row(family, instance, j, p); promote=true)
            @printf(
                "   parity: Δloglik = %.3e   ΔA = %.3e   ΔQ = %.3e   ΔR = %.3e\n",
                abs(j.loglik - p.loglik),
                maxdiff(j.A, p.A),
                maxdiff(j.Q, p.Q),
                maxdiff(j.R, p.R),
            )
        end
    end

    return timings, parity
end

t_osc, p_osc = run_family("oscillator", OSC_CONFIGS)
t_ar, p_ar = run_family("autoregressive", AR_CONFIGS)

timings = vcat(t_osc, t_ar; cols=:union)
parity = vcat(p_osc, p_ar; cols=:union)

CSV.write(joinpath(RESULTS, "somata_benchmark_results.csv"), timings)
CSV.write(joinpath(RESULTS, "somata_parity.csv"), parity)

println("\n" * "="^72)
println("Speedup (python somata time / StateSpaceDynamics.jl time), higher = Julia faster")
println("="^72)

ok = filter(r -> r.success, timings)
wide = unstack(
    select(ok, [:family, :ncomp, :order, :latent_dim, :seq_len, :implementation, :time_sec]),
    :implementation,
    :time_sec,
)
jl, py = string(SSDImplem()), string(PySomataImplem())
if jl in names(wide) && py in names(wide)
    wide.speedup = wide[!, py] ./ wide[!, jl]
    show(sort(wide, [:family, :ncomp, :order, :seq_len]); allrows=true, allcols=true)
    println()
    @printf("\nmedian speedup: %.2f×\n", median(skipmissing(wide.speedup)))
end

println("\nwrote $(joinpath(RESULTS, "somata_benchmark_results.csv"))")
println("wrote $(joinpath(RESULTS, "somata_parity.csv"))")
