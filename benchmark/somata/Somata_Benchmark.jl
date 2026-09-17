"""
    Somata_Benchmark

Cross-library benchmark of `StateSpaceDynamics.Somata` against the reference Python
package [somata](https://github.com/mh105/somata).

Both libraries fit the same two model families by EM — a bank of Matsuda oscillators
and independent AR(p) processes in companion form — from identical starting parameters
on identical simulated data, for a fixed iteration count. See `README.md` for what is
and is not comparable between the two.
"""
module Somata_Benchmark

using BenchmarkTools
using CondaPkg
using JSON3
using LinearAlgebra
using NPZ
using PythonCall
using Random
using StableRNGs
using Statistics
using StateSpaceDynamics
using StateSpaceDynamics: Somata

export Somata, latent_dim

# instances.jl first: its types appear in implementations.jl's method signatures.
include("instances.jl")
include("implementations.jl")

end
