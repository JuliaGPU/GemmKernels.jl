# A bar chart of our best time per problem relative to a baseline, in the style of
# plot_best_configs (wmma-contraction.jl): bars up from 100% where we are faster, down where we
# are slower, coloured by how much, log scale, error bars, the percentage along each bar, and
# the geometric means GM1 (of all ratios) and GM2 (of max(ratio, 100%): the baseline used
# wherever it is faster). Used for the chart against cuTENSOR's own choice of algorithm
# (4 December 2026); needs Plots, StatsBase and LaTeXStrings.
#
#   plot_relative(labels, ours, baseline; ylabel, path, markers = nothing, marker_label = "")
#
# labels: one per problem (the TC numbers); ours, baseline: per problem the sampled times (a
# vector each; empty or infinite for a problem without a result); markers: optional ratios (in
# %) drawn as blue diamonds, with marker_label for their geometric mean. Returns (GM1, GM2).

using Plots, StatsBase, LaTeXStrings

relative_ratio(ours, base) = percentile(base, 0) / percentile(ours, 0)
relative_ratio_lo(ours, base) = percentile(base, 0) / percentile(ours, 75)
relative_ratio_hi(ours, base) = percentile(base, 75) / percentile(ours, 0)

function plot_relative(labels, ours, baseline; ylabel, path, markers = nothing, marker_label = "")
    idx = 1:length(labels)
    valid(t) = !isempty(t) && all(isfinite, t)
    ratios = [valid(o) && valid(b) ? 100 * relative_ratio(o, b) : 0.0 for (o, b) in zip(ours, baseline)]
    ratios_lo = [valid(o) && valid(b) ? 100 * relative_ratio_lo(o, b) : 0.0 for (o, b) in zip(ours, baseline)]
    ratios_hi = [valid(o) && valid(b) ? 100 * relative_ratio_hi(o, b) : 0.0 for (o, b) in zip(ours, baseline)]

    colors = map(ratios) do ratio
        if ratio > 100
            RGBA(0, 1, 0, clamp((ratio - 100) / 25, 0, 1))   # green: 25% faster is full green
        else
            RGBA(1, 0, 0, clamp((100 - ratio) / 75, 0, 1))   # red towards 25% performance
        end
    end

    present_ratios = filter(>=(1e-6), ratios)
    gm1 = geomean(present_ratios)
    gm2 = geomean(max.(present_ratios, 100))
    marker_values = markers === nothing ? Float64[] : filter(r -> isfinite(r) && r > 0, markers)
    gm_markers = isempty(marker_values) ? NaN : geomean(marker_values)

    present(r) = r > 0 ? Float64(r) : NaN
    bars, bars_lo, bars_hi = present.(ratios), present.(ratios_lo), present.(ratios_hi)
    shown = filter(isfinite, vcat(bars, bars_lo, bars_hi, marker_values, [gm1, gm2, 100]))
    ylo, yhi = minimum(shown) / 1.15, maximum(shown) * 1.15

    tick_sets = (
        [10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 175, 200, 250, 300,
         350, 400, 500, 600, 700, 800, 1000, 1250, 1500, 2000, 2500, 3000, 4000, 5000, 7500, 10000],
        [10, 20, 25, 30, 40, 50, 60, 70, 80, 90, 100, 125, 150, 200, 250, 300, 400, 500, 700, 1000,
         1500, 2000, 3000, 5000, 10000],
        [10, 20, 30, 50, 70, 100, 150, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 5000, 7000, 10000],
        [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000])
    in_range(set) = filter(t -> ylo <= t <= yhi, set)
    k = findfirst(set -> length(in_range(set)) <= 16, tick_sets)
    ticks = in_range(tick_sets[something(k, length(tick_sets))])

    p = plot()
    plot!(guidefontsize = 8)
    ylabel!(ylabel)
    bar!(p, idx, legend = false,
         xticks = (idx, labels), xrotation = 90, xtickfont = font(5),
         bars, err = (bars .- bars_lo, bars_hi .- bars), fillto = 100,
         color = colors, yscale = :log10, ylims = (ylo, yhi),
         yticks = (ticks, ["$(t)%" for t in ticks]), ytickfont = font(6),
         grid = :y, gridalpha = 0.3, gridlinewidth = 0.5,
         left_margin = 1Plots.cm, bottom_margin = 1Plots.cm)
    hline!([100], color = :gray, linewidth = 0.8)

    for (x, r) in zip(idx, ratios)
        r > 0 || continue
        annotate!(p, x, 100, text(" $(round(Int, r))% ", 4, rotation = 90, r >= 100 ? :left : :right))
    end

    label_x = min(9, length(idx))
    hline!([gm1], color = :black, linestyle = :dash)
    annotate!(p, label_x, gm1 / 1.01, text(L"\mathrm{GM}_1: %$(round(Int, gm1))\%", 7, rotation = 0, :left, :top, color = :black))
    hline!([gm2], color = :red, linestyle = :dash)
    annotate!(p, label_x, gm2 * 1.01, text(L"\mathrm{GM}_2: %$(round(Int, gm2))\%", 7, rotation = 0, :left, :bottom, color = :red))

    if !isempty(marker_values)
        scatter!(p, idx, [m > 0 ? m : NaN for m in markers], marker = :diamond, markersize = 2.5,
                 markerstrokewidth = 0, color = :blue)
        hline!([gm_markers], color = :blue, linestyle = :dot)
        annotate!(p, max(1, length(idx) ÷ 2), gm_markers * 1.01,
                  text("$marker_label, GM: $(round(Int, gm_markers))%", 7, rotation = 0, :left, :bottom, color = :blue))
    end

    plot!(size = (600, 325))
    savefig(p, path)
    return gm1, gm2
end
