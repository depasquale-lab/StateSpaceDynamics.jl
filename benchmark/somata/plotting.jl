#!/usr/bin/env julia
#
# Figures from the somata benchmark CSV.
#
#   julia --project=benchmark/somata benchmark/somata/plotting.jl
#
# Writes, into results/:
#   somata_oscillator.{svg,png}     EM time vs sequence length, faceted by oscillator count
#   somata_autoregressive.{svg,png} same, faceted by (component count, AR order)
#   somata_speedup.{svg,png}        time ratio vs latent dimension, faceted by family
#
# Design notes:
# - In the two timing figures the series carry *identity* (which library), so colour is
#   categorical and assigned in a fixed order, never cycled. The hues are Okabe-Ito steps
#   already used by `benchmark/comparison/plotting.jl`, so StateSpaceDynamics.jl stays
#   orange across every figure in this repo. Validated rather than eyeballed: worst
#   adjacent-pair ΔE (OKLab×100) is 29.2 under protanopia, against a target of 8.
# - Identity is never colour-alone — each library also gets its own marker shape — and
#   with two series a legend is always present. The speedup figure has a single series
#   per panel, which the panel title names, so it carries direct value labels instead.
# - Both axes are log-scaled. Sequence length spans 20× and times span orders of
#   magnitude, so a linear axis would compress every small problem into the corner.

using Pkg
Pkg.activate(@__DIR__)

using CSV
using DataFrames
using Measures
using Plots
using Printf
using Statistics: median

const RESULTS = joinpath(@__DIR__, "results")

const SSD = "StateSpaceDynamics.jl"
const PY = "somata (python)"

# Fixed categorical assignment — order is meaningful, never cycled.
const COLORS = Dict(SSD => "#E69F00", PY => "#0072B2")
const MARKERS = Dict(SSD => :diamond, PY => :circle)
const ORDER = [SSD, PY]

# Recessive axes and grid; ink belongs to the data, not the frame.
const THEME = (
    framestyle=:box,
    grid=true,
    gridalpha=0.12,
    gridlinewidth=0.6,
    minorgrid=false,
    foreground_color_axis="#9a9a97",
    foreground_color_border="#d5d5d2",
    tickfontsize=8,
    guidefontsize=10,
    titlefontsize=10,
    background_color="#fcfcfb",
)

"Log-scale ticks labelled with the actual sequence lengths present in the data."
seq_ticks(xs) = (xs, [string(x) for x in xs])

"""
    facet_panels(df, group_cols, title_fn) -> (panels, xs)

One panel per distinct combination of `group_cols`, each plotting median EM time against
sequence length for both libraries.
"""
function facet_panels(df::DataFrame, group_cols::Vector{Symbol}, title_fn, ncols::Int)
    agg = combine(
        groupby(df, vcat(group_cols, [:implementation, :seq_len])),
        :time_sec => median => :t,
    )
    xs = sort(unique(agg.seq_len))
    ylims = extrema(agg.t)
    keys_ = sort!(unique(select(agg, group_cols)), group_cols)
    nrows = ceil(Int, nrow(keys_) / ncols)

    panels = Plots.Plot[]
    for (idx, k) in enumerate(eachrow(keys_))
        mask = trues(nrow(agg))
        for c in group_cols
            mask .&= agg[!, c] .== k[c]
        end
        panel = agg[mask, :]

        # Label the shared axes only on the edge panels: x on the bottom row, y on the
        # left column. Repeating them on every panel is noise.
        on_bottom = idx > (nrows - 1) * ncols
        on_left = (idx - 1) % ncols == 0

        p = plot(;
            title=title_fn(k),
            xlabel=on_bottom ? "sequence length T" : "",
            ylabel=on_left ? "time for 25 EM iterations (s)" : "",
            xscale=:log10,
            yscale=:log10,
            xticks=seq_ticks(xs),
            ylims=(ylims[1] * 0.6, ylims[2] * 1.7),
            legend=idx == 1 ? :topleft : false,
            legendfontsize=8,
            THEME...,
        )
        for impl in ORDER
            d = panel[panel.implementation .== impl, :]
            isempty(d) && continue
            sort!(d, :seq_len)
            plot!(
                p,
                d.seq_len,
                d.t;
                label=impl,
                color=COLORS[impl],
                linewidth=2,
                marker=MARKERS[impl],
                markersize=6,
                markerstrokewidth=1.2,
                markerstrokecolor="#fcfcfb",  # 2px-ish surface ring so overlaps stay legible
            )
        end
        push!(panels, p)
    end
    return panels, keys_
end

function figure(df::DataFrame, family::String, group_cols::Vector{Symbol}, title_fn, stem::String)
    sub = filter(r -> r.family == family && r.success, df)
    if isempty(sub)
        @warn "no successful rows for $family"
        return nothing
    end
    # Keep panels roughly square: past four facets, wrap onto a second row rather than
    # letting the figure grow into an unreadable strip.
    n = nrow(unique(select(sub, group_cols)))
    ncols = n <= 4 ? n : ceil(Int, n / 2)
    nrows = ceil(Int, n / ncols)

    panels, keys_ = facet_panels(sub, group_cols, title_fn, ncols)
    plt = plot(
        panels...;
        layout=(nrows, ncols),
        size=(340 * ncols, 330 * nrows + 40),
        plot_title="$family: StateSpaceDynamics.Somata vs. somata (python)",
        plot_titlefontsize=12,
        left_margin=8mm,
        right_margin=4mm,
        bottom_margin=9mm,
        top_margin=6mm,
    )
    for ext in ("svg", "png")
        savefig(plt, joinpath(RESULTS, "$stem.$ext"))
    end
    println("wrote $stem.svg / .png  ($(nrow(keys_)) panels)")
    return plt
end

"""
    speedup_figure(df)

Time ratio (python / Julia) against **latent dimension**, one panel per family.

Plotted against latent dimension rather than sequence length because that is what the
ratio actually responds to: across a 20× range of `T` the speedup barely moves, while
across latent dimension it falls by more than an order of magnitude. The spread across
`T` is drawn as a band around each point, so the reader can see that flatness rather than
having to take it on trust.

One series per panel, so there is no legend to collide with the data and no second colour
whose meaning would conflict with the per-library colours used in the other figures.
"""
function speedup_figure(df::DataFrame)
    ok = filter(r -> r.success, df)
    wide = unstack(
        combine(
            groupby(ok, [:family, :ncomp, :order, :latent_dim, :seq_len, :implementation]),
            :time_sec => median => :t,
        ),
        :implementation,
        :t,
    )
    dropmissing!(wide, [SSD, PY])
    wide.speedup = wide[!, PY] ./ wide[!, SSD]

    ylims = (0.8, maximum(wide.speedup) * 1.25)

    panels = Plots.Plot[]
    for (i, family) in enumerate(sort(unique(wide.family)))
        sub = filter(r -> r.family == family, wide)
        # Collapse over T: median, with the min/max across T as the band.
        by_dim = sort(
            combine(
                groupby(sub, :latent_dim),
                :speedup => median => :mid,
                :speedup => minimum => :lo,
                :speedup => maximum => :hi,
            ),
            :latent_dim,
        )
        dims = by_dim.latent_dim

        p = plot(;
            title=family,
            xlabel="latent dimension",
            ylabel=i == 1 ? "speedup (python time / Julia time)" : "",
            xscale=:log10,
            yscale=:log10,
            xticks=(dims, string.(dims)),
            yticks=([1, 2, 5, 10, 20], ["1×", "2×", "5×", "10×", "20×"]),
            xlims=(first(dims) * 0.8, last(dims) * 1.3),
            ylims=ylims,
            legend=false,
            THEME...,
        )
        # Parity: below this line the Julia port would be the slower of the two.
        hline!(p, [1.0]; color="#9a9a97", linestyle=:dash, linewidth=1, label="")
        annotate!(p, first(dims), 0.88, text("parity", 7, "#6b6b68", :left))

        # Spread across sequence lengths, as a band. Narrow == T doesn't matter.
        plot!(
            p,
            dims,
            by_dim.mid;
            ribbon=(by_dim.mid .- by_dim.lo, by_dim.hi .- by_dim.mid),
            fillalpha=0.18,
            color=COLORS[SSD],
            linewidth=2,
            marker=:diamond,
            markersize=6,
            markerstrokewidth=1.2,
            markerstrokecolor="#fcfcfb",
            label="",
        )
        # Direct labels instead of a legend box — nothing to overlap the data.
        for r in eachrow(by_dim)
            annotate!(p, r.latent_dim, r.hi * 1.18, text(@sprintf("%.1f×", r.mid), 7, "#3d3d3a"))
        end
        push!(panels, p)
    end

    plt = plot(
        panels...;
        layout=(1, length(panels)),
        size=(420 * length(panels), 360),
        plot_title="How much faster is the Julia port? (band = spread across T)",
        plot_titlefontsize=12,
        left_margin=6mm,
        bottom_margin=6mm,
        top_margin=4mm,
    )
    for ext in ("svg", "png")
        savefig(plt, joinpath(RESULTS, "somata_speedup.$ext"))
    end
    println("wrote somata_speedup.svg / .png")
    return plt
end

df = CSV.read(joinpath(RESULTS, "somata_benchmark_results.csv"), DataFrame)

figure(df, "oscillator", [:ncomp], k -> "$(k.ncomp) oscillator$(k.ncomp == 1 ? "" : "s")", "somata_oscillator")
figure(df, "autoregressive", [:ncomp, :order], k -> "$(k.ncomp)× AR($(k.order))", "somata_autoregressive")
speedup_figure(df)
