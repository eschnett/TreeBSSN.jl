# A single black hole, outside the suite: `ks-mclachlan.par`'s spinning hole on
# the rotating octant, or any variant of it, with a CSV of the record and a
# SimWatch status file.
#
#     julia --project=test -t 8 test/hole_runs.jl key=value ...
#
#   data=ks|puncture                the smoothed Kerr-Schild hole, or a single
#                                   puncture (`puncture_case`), whose defaults
#                                   differ: the octant [0, 128]³ (reflecting, or
#                                   rotating for a ≠ 0), radii 64,…,1,1/2 at N=16
#                                   roots=2, Z4c, Hilditch et al.'s gauge (C=1
#                                   eta=2/M evolve_A=0 evolve_B=0), a=0,
#                                   alpha_min=1e-8, chi_min=1e-4, and shells from
#                                   r = 1. With
#                                   a ≠ 0 it is ThreePunctures' quasi-isotropic
#                                   Kerr slice, which must be in the environment
#   a=4/5 M=1 eps=1                 the hole's spin, mass and smoothing radius
#   octant=rotating|reflecting|none the symmetry (reflecting needs a = 0)
#   L=128 N=32 roots=4              the box [0, L]³, blocks of N³, roots³ root blocks
#   radii=64,32,16,8,4              the nested refined cubes [0, R]³
#   t_end=128 chunk=1 cfl=2/5 q=4   the run
#   coarsen_at=8,16                 times at which the finest level goes
#   coarsen_horizon=5/4             and whenever the horizon's smallest radius
#                                   exceeds this times the finest level's extent
#   eko=1/5                         the Kreiss–Oliger amplitude
#   alpha_driver=1 eta=1 f=2 C=3/4  the gauge
#   advect_lapse=1 advect_shift=1   McLachlan's advectLapse, advectShift and
#   fix_advection=1                 fixAdvectionTerms (0 0 0: ks-mclachlan.par's)
#   evolve_A=1 evolve_B=1           McLachlan's evolveA, evolveB; 0: Hilditch et al.'s
#                                   gauge with the background's source frozen in
#                                   the slot (`BSSNGauge`; alpha_driver and
#                                   fix_advection then act on nothing there)
#   formulation=bssn|z4c            BSSN, or Z4c (Hilditch et al. 2013) with the
#   kappa1=1/50 kappa2=0            damping parameters κ₁, κ₂
#   alpha_min=1e-3 phi_max=Inf ...  the caps: alpha_min alpha_max phi_max K_max
#                                   At_max Xt_max A_max beta_max B_max chi_min
#                                   Theta_max
#   finder=4 horizon_N=16           the horizon every `finder` records (0: never)
#   backend=cpu|cuda                cuda needs CUDA in the active environment
#   shells=1.789,9/4,3,5,8          the radii of the shells whose norms go into
#   shell_in=67/50                  `shells.csv`, and the inner edge of the first:
#                                   TreeGeneralizedHarmonic's octant_runs.jl shells
#                                   (its r_1 and √(r₊² + a²) by default), so that
#                                   the two codes' norms are over the same points
#   out=output/<name> name=<label>  where `record.csv` and `simwatch.toml` go
#   var_shells=1/8,1/4,…            the shell edges (from 0) of `variables.csv`:
#                                   per record, shell and evolved variable, the
#                                   largest |u| and the largest grid-scale
#                                   roughness (`variable_shells`), to see which
#                                   variable goes bad first. Puncture default
#                                   1/8,1/4,1/2,1,2,4,16; Kerr-Schild
#                                   1/2,1,67/50,9/4,5,16
#   plots=1 plot_every=1            SimWatch's thumbnails in <out>/plots/ every
#                                   `plot_every` records (`simwatch_plots.jl`,
#                                   CairoMakie from the stacked environment
#                                   test/plots; 0: none)
#
# The SimWatch file carries a `summary` and a `[history]` of the last 100
# records, which SimWatch draws as graphs: the horizon's M_irr and J, H and M in
# the shell just outside the horizon, M in [3, 5), H overall, the lapse's
# minimum and, for Z4c, Θ.
#
# The default mesh is the one Erik asked for: h = 1 on [0, 128]³ and five
# nested cubes down to h = 1/32 on [0, 4]³.

using Printf
using TreeAMR
using TreeBSSN
using TreeBSSN: Horizon, BSSNGauge, BSSNCaps, SimWatchWriter, simwatch_update!,
                simwatch_finish!, horizon_radius

const OPTIONS = Dict{String,String}()
for arg in ARGS
    k, v = occursin('=', arg) ? split(arg, '='; limit=2) : (arg, "")
    OPTIONS[String(k)] = String(v)
end
opt(k, default) = get(OPTIONS, k, default)
rat(s) = (p = split(s, '/'); length(p) == 2 ? parse(Int, p[1]) // parse(Int, p[2]) :
                            occursin(r"[.eEI]", s) ? parse(Float64, s) : parse(Int, s))

const T = Float64
puncture = opt("data", "ks") == "puncture"
a = rat(opt("a", puncture ? "0" : "4/5"))
M = rat(opt("M", "1"))
ε = rat(opt("eps", "1"))
symmetry = Symbol(opt("octant", puncture && iszero(a) ? "reflecting" : "rotating"))
L = rat(opt("L", "128"))
N = parse(Int, opt("N", puncture ? "16" : "32"))
roots = parse(Int, opt("roots", puncture ? "2" : "4"))
radii = [rat(r) for r in split(opt("radii", puncture ? "64,32,16,8,4,2,1,1/2" :
                                               "64,32,16,8,4"), ',') if !isempty(r)]
coarsen_at = [rat(t) for t in split(opt("coarsen_at", ""), ',') if !isempty(t)]
coarsen_horizon = haskey(OPTIONS, "coarsen_horizon") ? rat(OPTIONS["coarsen_horizon"]) :
                  nothing
# a spinning puncture is ThreePunctures' slice, through TreeBSSN's extension
puncture && !iszero(a) && @eval using ThreePunctures
t_end = rat(opt("t_end", "128"))
chunk = rat(opt("chunk", "1"))
cfl = rat(opt("cfl", "2/5"))
q = parse(Int, opt("q", "4"))
eko = rat(opt("eko", "1/5"))
gauge = BSSNGauge{T}(; f=rat(opt("f", "2")), α_driver=rat(opt("alpha_driver", "1")),
                     C=rat(opt("C", puncture ? "1" : "3/4")),
                     η=puncture && !haskey(OPTIONS, "eta") ? 2 / M : rat(opt("eta", "1")),
                     advect_lapse=opt("advect_lapse", "1") == "1",
                     advect_shift=opt("advect_shift", "1") == "1",
                     fix=opt("fix_advection", "1") == "1",
                     evolve_A=opt("evolve_A", puncture ? "0" : "1") == "1",
                     evolve_B=opt("evolve_B", puncture ? "0" : "1") == "1")
capkeys = ("alpha_min" => :α_min, "alpha_max" => :α_max, "phi_max" => :φ_max,
           "K_max" => :K_max, "At_max" => :At_max, "Xt_max" => :Xt_max,
           "A_max" => :A_max, "beta_max" => :β_max, "B_max" => :B_max,
           "chi_min" => :χ_min, "Theta_max" => :Θ_max)
# the defaults of `hole_case` and `puncture_case`, then the options
capvals = Dict{Symbol,Any}(:α_min => puncture ? T(1) / T(100_000_000) : T(1) / T(1000))
puncture && (capvals[:χ_min] = T(1) / T(10_000))
for (k, s) in capkeys
    haskey(OPTIONS, k) && (capvals[s] = T(rat(OPTIONS[k])))
end
caps = BSSNCaps{T}(; capvals...)
formulation = opt("formulation", puncture ? "z4c" : "bssn") == "z4c" ?
              Z4c{T}(; κ1=rat(opt("kappa1", "1/50")), κ2=rat(opt("kappa2", "0"))) : BSSN()
finder = parse(Int, opt("finder", "4"))
backend = if opt("backend", "cpu") == "cuda"
    @eval using CUDA
    Base.invokelatest(() -> CUDA.CUDABackend())
else
    TreeBSSN.CPU()
end
name = opt("name", @sprintf("a%g-L%g-N%d-r%d-eko%g", a, L, N, roots, eko))
plot_every = parse(Int, opt("plot_every", "1"))
plots = opt("plots", "1") == "1" && plot_every > 0
if plots
    try
        push!(LOAD_PATH, joinpath(@__DIR__, "plots"))
        @eval using CairoMakie
        include(joinpath(@__DIR__, "simwatch_plots.jl"))
    catch err
        @warn "no thumbnails: CairoMakie did not load (instantiate test/plots)" exception = err
        global plots = false
    end
end
outdir = mkpath(abspath(opt("out", joinpath(@__DIR__, "..", "output", name))))

horizon = finder > 0 ? Horizon(T; every=finder, N=parse(Int, opt("horizon_N", "16"))) :
          nothing
case = puncture ?
       puncture_case(T; M=M, a=a, halfwidth=L, octant=symmetry === :none ? false : symmetry,
                     ε_KO=eko, gauge=gauge, caps=caps, chunk=chunk,
                     formulation=formulation, horizon=horizon) :
       hole_case(T; M=M, a=a, ε=ε, halfwidth=L, octant=symmetry === :none ? false : symmetry,
                 ε_KO=eko, gauge=gauge, caps=caps, chunk=chunk, formulation=formulation,
                 horizon=horizon)
forest = hole_forest(T, case; N=N, roots=roots, radii=radii)
levels = TreeBSSN.forest_levels(forest)
h_min = minimum_spacing(T, forest)
r₊ = horizon_radius(Float64(M), Float64(a))
M_irr_kerr = sqrt(M * r₊ / 2)
println("hole_runs: ", join(ARGS, " "))
println("  levels ", levels, ", h_min = ", h_min, ", ", nleaves(forest), " blocks of ", N, "³")
println(puncture ? "  a puncture, horizon at r = $(sqrt(M^2 - a^2) / 2) initially" :
        "  r₊ = $r₊",
        ", Kerr's M_irr = ", M_irr_kerr, ", out = ", outdir)
flush(stdout)

setup = Dict{String,Any}("data" => puncture ? "puncture" : "ks", "a" => Float64(a), "M" => Float64(M), "eps" => Float64(ε),
                         "octant" => String(symmetry), "L" => Float64(L), "N" => N,
                         "roots" => roots, "radii" => Float64.(radii), "levels" => levels,
                         "h_min" => Float64(h_min), "q" => q, "cfl" => Float64(cfl),
                         "eps_KO" => Float64(eko), "M_irr_kerr" => M_irr_kerr,
                         "backend" => string(nameof(typeof(backend))),
                         "formulation" => string(nameof(typeof(formulation))),
                         "options" => join(ARGS, " "))
sw = SimWatchWriter(outdir; name=name, code="TreeBSSN")
simwatch_update!(sw; force=true, status="starting", time_end=Float64(t_end), time_unit="M",
                 message="compiling and building the initial data",
                 extra=Dict("setup" => setup))

# a puncture's horizon grows from M/2 to about M: its shells start at 1 and its
# "near" shell is [3/2, 9/4)
r_eq = puncture ? 3 / 2 : sqrt(r₊^2 + Float64(a)^2)
shell_r = haskey(OPTIONS, "shells") ? [T(rat(x)) for x in split(OPTIONS["shells"], ',')] :
          T[r_eq, 9 // 4, 3, 5, 8]
shell_edges = vcat([T(rat(opt("shell_in", puncture ? "1" : "67/50")))], shell_r, [T(Inf)])
shells_csv = open(joinpath(outdir, "shells.csv"), "w")
println(shells_csv, "t,r_lo,r_hi,points,ham_l2,ham_linf,mom_l2,mom_linf,gam_l2,err_l2,err_linf,alpha_l2,alpha_linf,theta_l2,theta_linf")
flush(shells_csv)

# Point-weighted norms per shell, as TreeGeneralizedHarmonic's octant_runs.jl
# reports them: the constraints, the error against Kerr-Schild and the lapse's
# part of it.
var_edges = vcat([0.0], [Float64(rat(x)) for x in split(opt("var_shells",
                                                           puncture ? "1/8,1/4,1/2,1,2,4,16" :
                                                           "1/2,1,67/50,9/4,5,16"), ',')],
                 [Inf])
var_names = variable_names(formulation)
# the groups the log line and the roughness figure show: each a name and slots
var_groups = [("χ" => [1]), ("γ̃" => collect(2:7)), ("K" => [8]), ("Ã" => collect(9:14)),
              ("Γ̃" => collect(15:17)), ("α" => [18]), ("β" => collect(20:22)),
              (formulation isa Z4c ? ["Θ" => [26]] : [])...]
formulation isa Z4c || (var_groups[1] = "φ" => [1])
vars_csv = open(joinpath(outdir, "variables.csv"), "w")
println(vars_csv, "t,r_lo,r_hi,var,max_abs,rough,rough_r")
flush(vars_csv)

# Per record: `variables.csv`, and the roughest shell of each group of variables
# for the log, `(group, roughness, radius)`.
function variable_rows(p, t, u)
    vs = variable_shells(p, u; edges=var_edges)
    ns = length(var_edges) - 1
    for sh in 1:ns, v in eachindex(var_names)
        println(vars_csv, join((fmt(Float64(t)), fmt(var_edges[sh]), fmt(var_edges[sh + 1]),
                                var_names[v], fmt(vs.umax[sh, v]), fmt(vs.rough[sh, v]),
                                fmt(vs.rough_r[sh, v])), ","))
    end
    flush(vars_csv)
    return map(var_groups) do (name, slots)
        m, k = findmax(vs.rough[:, slots])
        (name, m, vs.rough_r[:, slots][k])
    end
end

levels_csv = open(joinpath(outdir, "levels.csv"), "w")
println(levels_csv, "t,level,points,ham_l2,ham_linf,mom_l2,mom_linf,gam_l2,gam_linf")
flush(levels_csv)

# A shell's name in the SimWatch file: its inner radius with `_` for the point,
# `r1_79` for [1.79, 2.25), so that a key path `shells.r1_79.ham_l2` has no dot of
# its own.
shell_key(r) = "r" * replace(@sprintf("%.3g", r), "." => "_")

function shell_rows(p, t, u)
    out = Dict{String,Any}()
    # per refinement level, over the case's mask (r ≥ r₊/2)
    bssn_constraints!(p, u, t)
    for n in level_constraint_norms(p; weighting=:points)
        println(levels_csv, join((fmt(x) for x in (Float64(t), n.level, n.points, n.ham_l2,
                                                    n.ham_linf, maximum(n.mom_l2),
                                                    maximum(n.mom_linf), maximum(n.gam_l2),
                                                    maximum(n.gam_linf))), ","))
    end
    flush(levels_csv)
    for i in 1:(length(shell_edges) - 1)
        m = ShellMask{T}((zero(T), zero(T), zero(T)), shell_edges[i], shell_edges[i + 1])
        bssn_constraints!(p, u, t; mask=m)
        n = counted_volume(p; weighting=:points)
        c = constraint_norms(p; weighting=:points)
        bssn_error!(p, u, t; mask=m)
        e = masked_norms(p, TreeBSSN.DIAG_ERR; weighting=:points, volume=n)
        α = masked_norms(p, TreeBSSN.DIAG_ERR_ALPHA; weighting=:points, volume=n)
        println(shells_csv, join((fmt(x) for x in (Float64(t), shell_edges[i],
                                                    shell_edges[i + 1], n, c.ham_l2,
                                                    c.ham_linf, maximum(c.mom_l2),
                                                    maximum(c.mom_linf), maximum(c.gam_l2),
                                                    e.l2, e.linf, α.l2, α.linf,
                                                    c.theta_l2, c.theta_linf)), ","))
        out[shell_key(shell_edges[i])] = Dict{String,Any}(
            "range" => @sprintf("[%g, %g)", shell_edges[i], shell_edges[i + 1]),
            "ham_l2" => Float64(c.ham_l2), "mom_l2" => Float64(maximum(c.mom_l2)),
            "theta_l2" => Float64(c.theta_l2), "alpha_err_l2" => Float64(α.l2))
    end
    flush(shells_csv)
    return out
end

# SimWatch's graphs (FORMAT.md, "History"): a window of the last `HISTORY_LEN`
# records of at most 8 series, each named like the key it tracks. The shell
# "just outside the horizon" is the one starting at its equatorial radius.
const HISTORY_LEN = 100
const NEAR = shell_key(r_eq)
const FAR = shell_key(3)
history = Dict{String,Vector{Float64}}()
function push_history!(key, x)
    v = get!(history, key, Float64[])
    push!(v, x === nothing ? NaN : round(Float64(x); sigdigits=6))
    length(v) > HISTORY_LEN && popfirst!(v)
    return nothing
end

const COLUMNS = (:t, :dt, :steps, :ham_l2, :ham_linf, :mom_l2, :mom_linf, :gam_l2,
                 :gam_linf, :err_l2, :err_linf, :alpha_l2, :alpha_linf, :theta_l2,
                 :theta_linf, :α_min, :φ_max, :χ_min, :K_max, :resets, :capped, :unif_dev, :area, :M_irr, :J, :M_ch, :r_min, :r_max, :wall)
csv = open(joinpath(outdir, "record.csv"), "w")
println(csv, join(string.(COLUMNS), ","))
flush(csv)
fmt(x) = x === nothing ? "" : x isa Bool ? string(x) : x isa Integer ? string(x) :
         @sprintf("%.10e", x)
steps = Ref(0)
last_msg = Ref("")
last_horizon = Ref{Any}((M_irr=nothing, J=nothing))
last_extra = Ref{Any}(nothing)

plot_history = plots ? PlotHistory([@sprintf("[%g, %g)", shell_edges[i], shell_edges[i + 1])
                                     for i in 1:(length(shell_edges) - 1)]) : nothing
plot_count = Ref(0)
rough_history = plots ? RoughHistory(first.(var_groups)) : nothing

function observe(p, t, u, row)
    steps[] += row.steps
    sh = shell_rows(p, t, u)
    groups = variable_rows(p, t, u)
    println("    rough ", join((@sprintf("%s %.1e@%.2f", g...) for g in groups), "  "))
    if plots
        push_rough_history!(rough_history, row.t, groups)
        push_plot_history!(plot_history, row,
                           Dict(v["range"] => v["ham_l2"] for v in values(sh)), M_irr_kerr)
        iszero(mod(plot_count[], plot_every)) &&
            write_plots(outdir, plot_history, p, u, t, formulation; rough=rough_history)
        plot_count[] += 1
    end
    nearsh = get(sh, NEAR, Dict{String,Any}())
    farsh = get(sh, FAR, Dict{String,Any}())
    push_history!("time", row.t)
    push_history!("horizon.M_irr", row.M_irr)
    push_history!("horizon.J", row.J)
    push_history!("shells.$NEAR.ham_l2", get(nearsh, "ham_l2", nothing))
    push_history!("shells.$NEAR.mom_l2", get(nearsh, "mom_l2", nothing))
    push_history!("shells.$FAR.mom_l2", get(farsh, "mom_l2", nothing))
    push_history!("constraints.ham_l2", row.ham_l2)
    push_history!("gauge.alpha_min", row.α_min)
    formulation isa Z4c && push_history!("constraints.theta_l2", row.theta_l2)
    println(csv, join((fmt(getfield(row, c)) for c in COLUMNS), ","))
    flush(csv)
    hz = row.M_irr === nothing ? "" :
         @sprintf("  M_irr−Kerr %+.2e  J−Ma %+.2e", row.M_irr - M_irr_kerr, row.J - M * a)
    conf = row.φ_max === nothing ? @sprintf("Θ %.2e χ_min %.2e", row.theta_l2, row.χ_min) :
           @sprintf("φ %.2f", row.φ_max)
    msg = @sprintf("t=%.2f H %.2e/%.2e M %.2e Γ %.2e err %.2e α_err %.2e α_min %.2e %s K %.1f caps %d%s",
                   t, row.ham_l2, row.ham_linf, row.mom_l2, row.gam_l2, row.err_l2,
                   row.alpha_linf, row.α_min, conf, row.K_max, row.capped, hz)
    row.finite || (msg = "non-finite values: " * msg)
    println(msg, @sprintf("  [%.0f s]", row.wall))
    flush(stdout)
    last_msg[] = msg
    row.M_irr === nothing || (last_horizon[] = (M_irr=row.M_irr, J=row.J))
    bhs = row.M_irr === nothing ? nothing :
          [(name="BH", irreducible_mass=row.M_irr, mass=row.M_ch,
            spin=isnan(row.J) ? nothing : [0.0, 0.0, row.J / row.M_ch^2],
            found=row.horizon_success)]
    simwatch_update!(sw; force=true, iteration=steps[], time=row.t,
                     time_end=Float64(t_end), time_unit="M", message=msg,
                     black_holes=bhs, images=plots ? PLOT_IMAGES : nothing,
                     extra=(last_extra[] = Dict("setup" => setup,
                                "record" => Dict(String(c) => getfield(row, c)
                                                 for c in COLUMNS
                                                 if getfield(row, c) !== nothing),
                                "shells" => sh,
                                "horizon" => Dict{String,Any}(
                                    "M_irr" => something(last_horizon[].M_irr, NaN),
                                    "J" => something(last_horizon[].J, NaN),
                                    "M_irr_kerr" => M_irr_kerr, "J_kerr" => Float64(M * a)),
                                "constraints" => Dict{String,Any}(
                                    "ham_l2" => row.ham_l2, "mom_l2" => row.mom_l2,
                                    "theta_l2" => row.theta_l2),
                                "gauge" => Dict{String,Any}("alpha_min" => row.α_min),
                                "summary" => ["shells.$NEAR.ham_l2", "shells.$NEAR.mom_l2",
                                              "horizon.M_irr", "horizon.J",
                                              "gauge.alpha_min"],
                                "history" => history)))
    return nothing
end

out = try
    evolve!(T, case; forest=forest, q=q, ops=Operators(prolongation=q + 2,
                                                         restriction=q + 2),
            t_end=t_end, chunk=chunk, cfl=cfl, observer=observe, backend=backend,
            coarsen_at=coarsen_at, coarsen_horizon=coarsen_horizon)
catch err
    simwatch_finish!(sw; status="failed", message=sprint(showerror, err),
                     time_end=Float64(t_end), time_unit="M",
                     images=plots ? PLOT_IMAGES : nothing,
                     extra=something(last_extra[], Dict("setup" => setup)))
    rethrow()
end
close(csv)
close(shells_csv)
close(levels_csv)
close(vars_csv)
ok = out.records[end].finite && out.records[end].t ≥ Float64(t_end) * (1 - 1e-12)
simwatch_finish!(sw; status=ok ? "finished" : "failed", iteration=steps[],
                 time=out.records[end].t, time_end=Float64(t_end), time_unit="M",
                 message=(ok ? "finished: " : "failed: ") * last_msg[],
                 images=plots ? PLOT_IMAGES : nothing,
                 extra=something(last_extra[], Dict("setup" => setup)))
