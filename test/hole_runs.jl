# A single black hole, outside the suite: `ks-mclachlan.par`'s spinning hole on
# the rotating octant, or any variant of it, with a CSV of the record and a
# SimWatch status file.
#
#     julia --project=test -t 8 test/hole_runs.jl key=value ...
#
#   a=4/5 M=1 eps=1                 the hole's spin, mass and smoothing radius
#   octant=rotating|reflecting|none the symmetry (reflecting needs a = 0)
#   L=128 N=32 roots=4              the box [0, L]³, blocks of N³, roots³ root blocks
#   radii=64,32,16,8,4              the nested refined cubes [0, R]³
#   t_end=128 chunk=1 cfl=2/5 q=4   the run
#   eko=1/5                         the Kreiss–Oliger amplitude
#   alpha_driver=1 eta=1 f=2 C=3/4  the gauge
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
a = rat(opt("a", "4/5"))
M = rat(opt("M", "1"))
ε = rat(opt("eps", "1"))
symmetry = Symbol(opt("octant", "rotating"))
L = rat(opt("L", "128"))
N = parse(Int, opt("N", "32"))
roots = parse(Int, opt("roots", "4"))
radii = [rat(r) for r in split(opt("radii", "64,32,16,8,4"), ',') if !isempty(r)]
t_end = rat(opt("t_end", "128"))
chunk = rat(opt("chunk", "1"))
cfl = rat(opt("cfl", "2/5"))
q = parse(Int, opt("q", "4"))
eko = rat(opt("eko", "1/5"))
gauge = BSSNGauge{T}(; f=rat(opt("f", "2")), α_driver=rat(opt("alpha_driver", "1")),
                     C=rat(opt("C", "3/4")), η=rat(opt("eta", "1")))
capkeys = ("alpha_min" => :α_min, "alpha_max" => :α_max, "phi_max" => :φ_max,
           "K_max" => :K_max, "At_max" => :At_max, "Xt_max" => :Xt_max,
           "A_max" => :A_max, "beta_max" => :β_max, "B_max" => :B_max,
           "chi_min" => :χ_min, "Theta_max" => :Θ_max)
caps = BSSNCaps{T}(; α_min=T(1) / T(1000),
                   (s => T(rat(OPTIONS[k])) for (k, s) in capkeys if haskey(OPTIONS, k))...)
formulation = opt("formulation", "bssn") == "z4c" ?
              Z4c{T}(; κ1=rat(opt("kappa1", "1/50")), κ2=rat(opt("kappa2", "0"))) : BSSN()
finder = parse(Int, opt("finder", "4"))
backend = if opt("backend", "cpu") == "cuda"
    @eval using CUDA
    Base.invokelatest(() -> CUDA.CUDABackend())
else
    TreeBSSN.CPU()
end
name = opt("name", @sprintf("a%g-L%g-N%d-r%d-eko%g", a, L, N, roots, eko))
outdir = mkpath(abspath(opt("out", joinpath(@__DIR__, "..", "output", name))))

case = hole_case(T; M=M, a=a, ε=ε, halfwidth=L, octant=symmetry === :none ? false : symmetry,
                 ε_KO=eko, gauge=gauge, caps=caps, chunk=chunk, formulation=formulation,
                 horizon=finder > 0 ? Horizon(T; every=finder,
                                             N=parse(Int, opt("horizon_N", "16"))) : nothing)
forest = hole_forest(T, case; N=N, roots=roots, radii=radii)
levels = TreeBSSN.forest_levels(forest)
h_min = minimum_spacing(T, forest)
r₊ = horizon_radius(Float64(M), Float64(a))
M_irr_kerr = sqrt(M * r₊ / 2)
println("hole_runs: ", join(ARGS, " "))
println("  levels ", levels, ", h_min = ", h_min, ", ", nleaves(forest), " blocks of ", N, "³")
println("  r₊ = ", r₊, ", Kerr's M_irr = ", M_irr_kerr, ", out = ", outdir)
flush(stdout)

setup = Dict{String,Any}("a" => Float64(a), "M" => Float64(M), "eps" => Float64(ε),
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

r_eq = sqrt(r₊^2 + Float64(a)^2)
shell_r = haskey(OPTIONS, "shells") ? [T(rat(x)) for x in split(OPTIONS["shells"], ',')] :
          T[r_eq, 9 // 4, 3, 5, 8]
shell_edges = vcat([T(rat(opt("shell_in", "67/50")))], shell_r, [T(Inf)])
shells_csv = open(joinpath(outdir, "shells.csv"), "w")
println(shells_csv, "t,r_lo,r_hi,points,ham_l2,ham_linf,mom_l2,mom_linf,gam_l2,err_l2,err_linf,alpha_l2,alpha_linf,theta_l2,theta_linf")
flush(shells_csv)

# Point-weighted norms per shell, as TreeGeneralizedHarmonic's octant_runs.jl
# reports them: the constraints, the error against Kerr-Schild and the lapse's
# part of it.
levels_csv = open(joinpath(outdir, "levels.csv"), "w")
println(levels_csv, "t,level,points,ham_l2,ham_linf,mom_l2,mom_linf,gam_l2,gam_linf")
flush(levels_csv)

function shell_rows(p, t, u)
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
    end
    flush(shells_csv)
    return nothing
end

const COLUMNS = (:t, :dt, :steps, :ham_l2, :ham_linf, :mom_l2, :mom_linf, :gam_l2,
                 :gam_linf, :err_l2, :err_linf, :alpha_l2, :alpha_linf, :theta_l2,
                 :theta_linf, :α_min, :φ_max, :χ_min, :K_max, :resets, :capped, :area, :M_irr, :J, :M_ch, :r_min, :r_max, :wall)
csv = open(joinpath(outdir, "record.csv"), "w")
println(csv, join(string.(COLUMNS), ","))
flush(csv)
fmt(x) = x === nothing ? "" : x isa Bool ? string(x) : x isa Integer ? string(x) :
         @sprintf("%.10e", x)
steps = Ref(0)
last_msg = Ref("")

function observe(p, t, u, row)
    steps[] += row.steps
    shell_rows(p, t, u)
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
    bhs = row.M_irr === nothing ? nothing :
          [(name="BH", irreducible_mass=row.M_irr, mass=row.M_ch,
            spin=isnan(row.J) ? nothing : [0.0, 0.0, row.J / row.M_ch^2],
            found=row.horizon_success)]
    simwatch_update!(sw; force=true, iteration=steps[], time=row.t,
                     time_end=Float64(t_end), time_unit="M", message=msg,
                     black_holes=bhs,
                     extra=Dict("setup" => setup,
                                "record" => Dict(String(c) => getfield(row, c)
                                                 for c in COLUMNS
                                                 if getfield(row, c) !== nothing)))
    return nothing
end

out = try
    evolve!(T, case; forest=forest, q=q, ops=Operators(prolongation=q + 2,
                                                         restriction=q + 2),
            t_end=t_end, chunk=chunk, cfl=cfl, observer=observe, backend=backend)
catch err
    simwatch_finish!(sw; status="failed", message=sprint(showerror, err),
                     time_end=Float64(t_end), time_unit="M", extra=Dict("setup" => setup))
    rethrow()
end
close(csv)
close(shells_csv)
close(levels_csv)
ok = out.records[end].finite && out.records[end].t ≥ Float64(t_end) * (1 - 1e-12)
simwatch_finish!(sw; status=ok ? "finished" : "failed", iteration=steps[],
                 time=out.records[end].t, time_end=Float64(t_end), time_unit="M",
                 message=(ok ? "finished: " : "failed: ") * last_msg[],
                 extra=Dict("setup" => setup))
