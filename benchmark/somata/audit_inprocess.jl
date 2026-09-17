#!/usr/bin/env julia
#
# Fairness audit: does timing somata inside PythonCall's embedded interpreter give the
# same answer as timing it in a standalone python process?
#
#   julia --project=benchmark/somata benchmark/somata/audit_inprocess.jl
#
# The reported benchmark uses the standalone subprocess (`PySomataImplem`). This script
# exists to show that choice is not doing any work — i.e. that the Julia-hosted number
# would have been the same. If the two columns disagree by more than a few percent,
# something about the embedding *is* affecting the measurement and the in-process path
# should not be trusted for anything.
#
# Writes results/somata_inprocess_audit.csv.

using Pkg
Pkg.activate(@__DIR__)

include("Somata_Benchmark.jl")
using .Somata_Benchmark

using CSV
using DataFrames
using Printf
using StableRNGs
using Statistics: median

const N_ITERS = 25
const N_SAMPLES = 5   # more repeats than the main sweep: this comparison is about noise
const SEED = 1234

const CONFIGS = vcat(
    [OscInstance(; ncomp=n, seq_length=T) for n in (1, 4) for T in (500, 2_000, 10_000)],
    [ARInstance(; ncomp=n, order=2, seq_length=T) for n in (1, 4) for T in (500, 10_000)],
)

df = DataFrame()

@printf("%-34s %12s %12s %8s\n", "configuration", "subprocess", "in-process", "ratio")
println("-"^70)

for instance in CONFIGS
    rng = StableRNG(SEED)
    truth = init_params(rng, instance)
    y = build_data(rng, instance, truth)
    guess = perturb(rng, truth)

    sub = run_benchmark(
        PySomataImplem(),
        build_model(PySomataImplem(), instance, guess),
        y;
        n_iters=N_ITERS,
        n_samples=N_SAMPLES,
    )
    inproc = run_benchmark(
        PySomataInProcImplem(),
        build_model(PySomataInProcImplem(), instance, guess),
        y;
        n_iters=N_ITERS,
        n_samples=N_SAMPLES,
    )

    tag = instance isa OscInstance ?
        @sprintf("osc ncomp=%d T=%d", instance.ncomp, instance.seq_length) :
        @sprintf("ar ncomp=%d p=%d T=%d", instance.ncomp, instance.order, instance.seq_length)

    ratio = inproc.time / sub.time
    @printf("%-34s %12.4f %12.4f %8.3f\n", tag, sub.time, inproc.time, ratio)

    push!(
        df,
        (
            config=tag,
            family=instance isa OscInstance ? "oscillator" : "autoregressive",
            latent_dim=latent_dim(instance),
            seq_len=instance.seq_length,
            subprocess_sec=sub.time,
            inprocess_sec=inproc.time,
            ratio=ratio,
        ),
    )
end

mkpath(joinpath(@__DIR__, "results"))
CSV.write(joinpath(@__DIR__, "results", "somata_inprocess_audit.csv"), df)

println("-"^70)
@printf("median in-process / subprocess ratio: %.3f\n", median(df.ratio))
@printf("range: %.3f - %.3f\n", minimum(df.ratio), maximum(df.ratio))
println("\n1.0 means the embedded interpreter and a standalone python measure the same")
println("thing, so the reported subprocess timings are not an artefact of the harness.")
println("\nwrote results/somata_inprocess_audit.csv")
