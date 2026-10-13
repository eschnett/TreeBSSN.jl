# SimWatch's thumbnails for `hole_runs.jl` (added 2026-10-11): small dark PNGs
# in `<out>/plots/`, written atomically and listed under `[[images]]`
# (SimWatch's FORMAT.md: at most 512×512, about 400×300, dark background).
# A helper, not a test file: `hole_runs.jl` includes it after loading
# CairoMakie from the stacked environment `test/plots`.
#
#   horizon.png      the horizon's coordinate radius (mean, with the band from
#                    its smallest to its largest) and M_irr − M_irr(Kerr)
#   constraints.png  H in each shell and over the whole mask, against t
#   profiles.png     α, χ (BSSN: e^{−4φ}) and β^x along the x axis, now
#   roughness.png    each group of variables' largest grid-scale roughness
#                    (`variable_shells`), against t: which goes bad first

using Printf: @sprintf
using StaticArrays: SVector

const PLOT_SIZE = (400, 300)

problem_order(::TreeBSSN.BSSNProblem{T,G,q}) where {T,G,q} = q

# One record's worth of what the figures draw, kept by the run.
struct PlotHistory
    t::Vector{Float64}
    r_min::Vector{Float64}
    r_mean::Vector{Float64}
    r_max::Vector{Float64}
    dM::Vector{Float64}
    ham::Vector{Float64}
    shells::Vector{String}
    ham_shell::Vector{Vector{Float64}}
end

PlotHistory(shells) = PlotHistory(Float64[], Float64[], Float64[], Float64[], Float64[],
                                  Float64[], collect(shells), [Float64[] for _ in shells])

nanify(x) = x === nothing ? NaN : Float64(x)

function push_plot_history!(h::PlotHistory, row, ham_by_shell, M_irr_ref)
    push!(h.t, row.t)
    push!(h.r_min, nanify(row.r_min))
    push!(h.r_mean, nanify(row.r_mean))
    push!(h.r_max, nanify(row.r_max))
    push!(h.dM, row.M_irr === nothing ? NaN : row.M_irr - M_irr_ref)
    push!(h.ham, row.ham_l2)
    for (i, s) in enumerate(h.shells)
        push!(h.ham_shell[i], nanify(get(ham_by_shell, s, nothing)))
    end
    return h
end

# Save `fig` as `dir/name` by way of a temporary file and a rename, so that
# SimWatch never reads half a PNG.
function save_atomic(dir, name, fig)
    mkpath(dir)
    tmp = joinpath(dir, "." * name * ".tmp.png")
    CairoMakie.save(tmp, fig; px_per_unit=1)
    mv(tmp, joinpath(dir, name); force=true)
    return nothing
end

dark_figure() = Figure(; size=PLOT_SIZE, backgroundcolor=:black, fontsize=11)

function dark_axis(pos; kw...)
    return Axis(pos; backgroundcolor=:black, xgridcolor=(:white, 0.12),
                ygridcolor=(:white, 0.12), xlabelcolor=:white, ylabelcolor=:white,
                titlecolor=:white, xticklabelcolor=:white, yticklabelcolor=:white,
                leftspinecolor=:gray, bottomspinecolor=:gray, topspinevisible=false,
                rightspinevisible=false, xtickcolor=:gray, ytickcolor=:gray, kw...)
end

dark_legend(pos, ax) = axislegend(ax; position=pos, backgroundcolor=(:black, 0.6),
                                  labelcolor=:white, framecolor=:gray, labelsize=9,
                                  patchsize=(12, 8), rowgap=0)

finite_points(x, y) = (k = findall(i -> isfinite(y[i]), eachindex(y)); (x[k], y[k]))

function plot_horizon(dir, h::PlotHistory)
    fig = dark_figure()
    ax1 = dark_axis(fig[1, 1]; ylabel="r", title="apparent horizon")
    t, rm = finite_points(h.t, h.r_mean)
    if !isempty(t)
        k = findall(i -> isfinite(h.r_mean[i]), eachindex(h.r_mean))
        band!(ax1, h.t[k], h.r_min[k], h.r_max[k]; color=(:orange, 0.35))
        lines!(ax1, t, rm; color=:orange)
    end
    ax2 = dark_axis(fig[2, 1]; xlabel="t / M", ylabel="M_irr − M")
    t2, dm = finite_points(h.t, h.dM)
    isempty(t2) || scatterlines!(ax2, t2, dm; color=:cyan, markersize=4)
    linkxaxes!(ax1, ax2)
    hidexdecorations!(ax1; grid=false)
    save_atomic(dir, "horizon.png", fig)
end

function plot_constraints(dir, h::PlotHistory)
    fig = dark_figure()
    ax = dark_axis(fig[1, 1]; xlabel="t / M", ylabel="H (L2)", yscale=log10,
                   title="Hamiltonian constraint")
    colors = Makie.wong_colors()
    drawn = false
    for (i, s) in enumerate(h.shells)
        t, y = finite_points(h.t, h.ham_shell[i])
        k = findall(>(0), y)
        isempty(k) && continue
        lines!(ax, t[k], y[k]; color=colors[mod1(i, length(colors))], label=s)
        drawn = true
    end
    t, y = finite_points(h.t, h.ham)
    k = findall(>(0), y)
    isempty(k) || (lines!(ax, t[k], y[k]; color=:white, linestyle=:dash, label="all");
                   drawn = true)
    drawn && dark_legend(:rb, ax)
    save_atomic(dir, "constraints.png", fig)
end

# α, χ and β^x along the x axis at time `t`, interpolated from the state.
function plot_profiles(dir, p, u, t, formulation; r_max=6.0, n=241)
    T = eltype(u)
    TreeBSSN.prepare!(p, u, T(t))
    hw = p.case.box[1][2]
    xs = [SVector{3,T}(T(x), zero(T), zero(T)) for x in range(0, min(r_max, hw); length=n)]
    vals = TreeBSSN.bssn_interpolate(p.U, xs; q=problem_order(p),
                                     vars=[1, TreeBSSN.IALPHA, TreeBSSN.OBETA + 1])
    x = Float64[v[1] for v in xs]
    χ = formulation isa Z4c ? Float64.(vals[1, 1, :]) : exp.(-4 .* Float64.(vals[1, 1, :]))
    α = Float64.(vals[2, 1, :])
    βx = Float64.(vals[3, 1, :])
    fig = dark_figure()
    ax = dark_axis(fig[1, 1]; xlabel="x / M", title=@sprintf("on the x axis, t = %.1f M", t))
    lines!(ax, x, α; color=:orange, label="α")
    lines!(ax, x, χ; color=:cyan, label=formulation isa Z4c ? "χ" : "e^{−4φ}")
    lines!(ax, x, βx; color=:lightgreen, label="βˣ")
    dark_legend(:rb, ax)
    save_atomic(dir, "profiles.png", fig)
end

# Each group's largest roughness per record (`variable_shells`).
struct RoughHistory
    t::Vector{Float64}
    names::Vector{String}
    vals::Vector{Vector{Float64}}
end

RoughHistory(names) = RoughHistory(Float64[], collect(names), [Float64[] for _ in names])

function push_rough_history!(h::RoughHistory, t, groups)
    push!(h.t, t)
    for (i, g) in enumerate(groups)
        push!(h.vals[i], g[2])
    end
    return h
end

function plot_roughness(dir, h::RoughHistory)
    fig = dark_figure()
    ax = dark_axis(fig[1, 1]; xlabel="t / M", ylabel="6th difference", yscale=log10,
                   title="grid-scale roughness, largest per group")
    colors = Makie.wong_colors()
    drawn = false
    for (i, name) in enumerate(h.names)
        y = h.vals[i]
        k = findall(v -> isfinite(v) && v > 0, y)
        isempty(k) && continue
        lines!(ax, h.t[k], y[k]; color=colors[mod1(i, length(colors))], label=name,
               linestyle=i > length(colors) ? :dash : :solid)
        drawn = true
    end
    drawn && dark_legend(:rb, ax)
    save_atomic(dir, "roughness.png", fig)
end

const PLOT_IMAGES = [
    (file="plots/horizon.png", title="Horizon",
     description="The horizon's coordinate radius (mean, band from smallest to largest) and M_irr − M."),
    (file="plots/constraints.png", title="Constraints",
     description="H, L2, in each shell and over the whole mask (dashed)."),
    (file="plots/profiles.png", title="Profiles",
     description="Lapse, conformal factor and shift along the x axis, at the latest record."),
    (file="plots/roughness.png", title="Roughness",
     description="Each group of variables' largest undivided sixth difference: which goes bad first.")]

# All of them, each in its own `try`: a figure must never stop a run.
function write_plots(outdir, h::PlotHistory, p, u, t, formulation; rough=nothing)
    dir = joinpath(outdir, "plots")
    for (name, f) in (("horizon", () -> plot_horizon(dir, h)),
                      ("constraints", () -> plot_constraints(dir, h)),
                      ("profiles", () -> plot_profiles(dir, p, u, t, formulation)),
                      ("roughness", () -> rough === nothing || plot_roughness(dir, rough)))
        try
            f()
        catch err
            @warn "the $name figure failed at t = $t" exception = (err, catch_backtrace()) maxlog = 3
        end
    end
    return nothing
end
