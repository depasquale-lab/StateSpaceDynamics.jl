# Structured block-diagonal matrix for the smoother's off-diagonal Hessian blocks.
#
# The off-diagonal precision blocks of a linear-Gaussian smoother are `∓Q⁻¹A`. When the
# state model's components are dynamically independent — which is exactly the case for
# `Somata.OscillatorStateModel` (2×2 damped-rotation blocks) and
# `Somata.AutoRegressiveStateModel` (one companion block per component) — both `A` and
# `Q` are block-diagonal, so `Q⁻¹A` is too. At 8 oscillators that is a 16×16 matrix
# holding 32 nonzeros out of 256, and the dense `mul!`s inside the block-tridiagonal
# recursions were doing full `O(D³)` work against it.
#
# Note the *diagonal* precision blocks are NOT block-diagonal: they carry `C'R⁻¹C`, and
# the canonical Matsuda readout `C = [1 0 1 0 …]` couples every component. So only the
# off-diagonals get this treatment.

"""
    STRUCTURED_OFFDIAG_MIN_DIM

Latent dimension at or above which the smoother switches its off-diagonal precision
blocks from dense storage to [`BlockDiagonalMatrix`](@ref).

There is a threshold because the structural flop saving is not free: a dense
`mul!` on a small matrix is a single well-tuned BLAS `gemm`, while the structured one is
a loop over blocks too small to vectorize well. Dense wins until the flop ratio
overcomes that. Measured (`mul!(Y, A, X, -1, 1)`, `X` dense, single-threaded, Apple
Silicon), structured time ÷ dense time:

| latent dim | 2×2 blocks | 5×5 blocks |
|-----------:|-----------:|-----------:|
| 16 / 20    | 0.84×      | 0.73×      |
| 32 / 40    | 1.22×      | 1.20×      |
| 64 / 80    | 4.34×      | 2.37×      |
| 128 / 160  | 5.41×      | 4.60×      |

So `32` is the crossover for both block sizes. Below it the dense path is kept, which
also keeps results bit-identical to the unstructured code; above it the saving grows
without bound in the component count.
"""
const STRUCTURED_OFFDIAG_MIN_DIM = 32

"""
    BlockDiagonalMatrix(blocks) <: AbstractMatrix

Square block-diagonal matrix backed by its diagonal blocks, which need not be the same
size. Exists so the block-tridiagonal smoother can skip the structurally-zero work in
`Q⁻¹A` for state models whose components are dynamically independent.

Only the operations the smoother actually performs on an off-diagonal block are given
fast methods — left `mul!` against a matrix or vector, and `copyto!` into a dense
matrix. `getindex` is provided for generic fallbacks (e.g. LAPACK banded packing) but is
not the intended hot path.

See [`block_diagonal_from_dense!`](@ref) to build one by harvesting the block entries of
an existing dense matrix.
"""
struct BlockDiagonalMatrix{T,M<:AbstractMatrix{T}} <: AbstractMatrix{T}
    blocks::Vector{M}
    offsets::Vector{Int}   # offsets[k] = index just before block k's first row/col
    n::Int
end

function BlockDiagonalMatrix(blocks::Vector{M}) where {T,M<:AbstractMatrix{T}}
    offsets = Vector{Int}(undef, length(blocks))
    off = 0
    for (k, Bk) in enumerate(blocks)
        size(Bk, 1) == size(Bk, 2) || throw(
            ArgumentError("block $k is $(size(Bk)), but diagonal blocks must be square")
        )
        offsets[k] = off
        off += size(Bk, 1)
    end
    return BlockDiagonalMatrix{T,M}(blocks, offsets, off)
end

"""
    BlockDiagonalMatrix(::Type{T}, block_sizes)

Allocate a zero block-diagonal matrix with the given square block sizes.
"""
function BlockDiagonalMatrix(::Type{T}, block_sizes::AbstractVector{Int}) where {T<:Real}
    return BlockDiagonalMatrix([zeros(T, b, b) for b in block_sizes])
end

Base.size(A::BlockDiagonalMatrix) = (A.n, A.n)

"Index of the block containing global row/column `i`, or `0` if `i` is out of range."
@inline function _block_index(A::BlockDiagonalMatrix, i::Int)
    # Linear scan: component counts here are small (single digits to low tens), so this
    # beats a branchy binary search and stays allocation-free.
    @inbounds for k in eachindex(A.blocks)
        if i > A.offsets[k] && i <= A.offsets[k] + size(A.blocks[k], 1)
            return k
        end
    end
    return 0
end

Base.@propagate_inbounds function Base.getindex(
    A::BlockDiagonalMatrix{T}, i::Int, j::Int
) where {T}
    @boundscheck checkbounds(A, i, j)
    k = _block_index(A, i)
    off = A.offsets[k]
    Bk = A.blocks[k]
    # Off-block entries are structurally zero.
    (j > off && j <= off + size(Bk, 1)) || return zero(T)
    return Bk[i - off, j - off]
end

# Narrowed to `Matrix` rather than `AbstractMatrix`: the latter is ambiguous with Base's
# `copyto!(::PermutedDimsArray, ::AbstractArray)`. Every caller here passes a plain
# `Matrix` workspace buffer; other array types fall back to Base's generic `copyto!`,
# which is correct via `getindex` (just not specialised).
function Base.copyto!(dest::Matrix{T}, A::BlockDiagonalMatrix{T}) where {T}
    size(dest) == size(A) ||
        throw(DimensionMismatch("dest is $(size(dest)), A is $(size(A))"))
    fill!(dest, zero(T))
    @inbounds for (k, Bk) in enumerate(A.blocks)
        off = A.offsets[k]
        b = size(Bk, 1)
        for j in 1:b, i in 1:b
            dest[off + i, off + j] = Bk[i, j]
        end
    end
    return dest
end

"""
    mul!(Y, A::BlockDiagonalMatrix, X, α, β)

`Y .= α·A·X + β·Y`, touching only the rows each block actually reaches. Cost is
`Σₖ bₖ²·size(X, 2)` rather than `n²·size(X, 2)`.
"""
function LinearAlgebra.mul!(
    Y::AbstractMatrix{T},
    A::BlockDiagonalMatrix{T},
    X::AbstractMatrix{T},
    α::Number,
    β::Number,
) where {T}
    size(Y, 1) == A.n && size(X, 1) == A.n ||
        throw(DimensionMismatch("A is $(size(A)), X is $(size(X)), Y is $(size(Y))"))
    size(Y, 2) == size(X, 2) ||
        throw(DimensionMismatch("Y has $(size(Y, 2)) columns, X has $(size(X, 2))"))

    if iszero(β)
        fill!(Y, zero(T))
    elseif !isone(β)
        rmul!(Y, β)
    end

    # Hand-rolled rather than a per-block `mul!`. The blocks are tiny — 2×2 for
    # oscillators, the AR order otherwise — so one BLAS call per block costs more in
    # dispatch than the whole block's arithmetic. Measured: routing these through
    # `mul!` made the structured path 15-25% *slower* than the dense `gemm` it replaced.
    a = convert(T, α)
    @inbounds for (k, Bk) in enumerate(A.blocks)
        off = A.offsets[k]
        b = size(Bk, 1)
        for j in axes(X, 2)
            for i in 1:b
                acc = zero(T)
                @simd for l in 1:b
                    acc += Bk[i, l] * X[off + l, j]
                end
                Y[off + i, j] += a * acc
            end
        end
    end
    return Y
end

function LinearAlgebra.mul!(
    y::AbstractVector{T},
    A::BlockDiagonalMatrix{T},
    x::AbstractVector{T},
    α::Number,
    β::Number,
) where {T}
    length(y) == A.n && length(x) == A.n ||
        throw(DimensionMismatch("A is $(size(A)), x is $(length(x)), y is $(length(y))"))

    if iszero(β)
        fill!(y, zero(T))
    elseif !isone(β)
        rmul!(y, β)
    end

    a = convert(T, α)
    @inbounds for (k, Bk) in enumerate(A.blocks)
        off = A.offsets[k]
        b = size(Bk, 1)
        for i in 1:b
            acc = zero(T)
            @simd for l in 1:b
                acc += Bk[i, l] * x[off + l]
            end
            y[off + i] += a * acc
        end
    end
    return y
end

function LinearAlgebra.mul!(
    Y::AbstractMatrix{T}, A::BlockDiagonalMatrix{T}, X::AbstractMatrix{T}
) where {T}
    return mul!(Y, A, X, one(T), zero(T))
end
function LinearAlgebra.mul!(
    y::AbstractVector{T}, A::BlockDiagonalMatrix{T}, x::AbstractVector{T}
) where {T}
    return mul!(y, A, x, one(T), zero(T))
end

"""
    block_diagonal_from_dense!(A::BlockDiagonalMatrix, M::AbstractMatrix)

Copy the block-diagonal part of dense `M` into `A`, discarding the rest. Used to harvest
the structured content of a precision block that the generic code computed densely.

This is lossy by design: the caller asserts `M` is block-diagonal with `A`'s block
structure. [`is_block_diagonal`](@ref) checks that assertion.
"""
function block_diagonal_from_dense!(
    A::BlockDiagonalMatrix{T}, M::AbstractMatrix{T}
) where {T}
    size(M) == size(A) || throw(DimensionMismatch("M is $(size(M)), A is $(size(A))"))
    @inbounds for (k, Bk) in enumerate(A.blocks)
        off = A.offsets[k]
        b = size(Bk, 1)
        for j in 1:b, i in 1:b
            Bk[i, j] = M[off + i, off + j]
        end
    end
    return A
end

"""
    is_block_diagonal(M, block_sizes; atol=0) -> Bool

Whether every entry of `M` outside the diagonal blocks given by `block_sizes` is zero to
within `atol`. Used to validate the structural assumption before taking a structured
fast path.
"""
function is_block_diagonal(
    M::AbstractMatrix, block_sizes::AbstractVector{Int}; atol::Real=0
)
    n = size(M, 1)
    (size(M, 2) == n && sum(block_sizes) == n) || return false
    # Mark each index with its block id, then any nonzero across differing ids fails.
    bid = Vector{Int}(undef, n)
    at = 0
    for (k, b) in enumerate(block_sizes)
        bid[(at + 1):(at + b)] .= k
        at += b
    end
    @inbounds for j in 1:n, i in 1:n
        bid[i] == bid[j] && continue
        abs(M[i, j]) <= atol || return false
    end
    return true
end
