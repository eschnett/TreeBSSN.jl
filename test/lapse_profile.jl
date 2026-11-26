# The lapse along the x axis (y = z = 0) of a spinning hole at a few times,
# against Kerr-Schild's: how far, and where, the gauge drifts from the
# stationary slicing.
#
#     julia --project=test -t 8 test/lapse_profile.jl [key=value ...]
#
# The mesh and hole keys are hole_runs.jl's subset: a, L, N, roots, radii,
# t_end, eko, alpha_min; times=0,1,2,5,10,20,40 are the profiles' times. Writes
# `lapse_x.csv` (columns t, x, alpha, alpha_ks) and `simwatch.toml` into
# output/<name>/.

using Printf
using TreeAMR
using TreeBSSN
using TreeBSSN: IALPHA, SimWatchWriter, simwatch_update!, simwatch_finish!

const OPTIONS = Dict{String,String}()
for arg in ARGS
    k, v = split(arg, '='; limit=2)
    OPTIONS[String(k)] = String(v)
end
opt(k, d) = get(OPTIONS, k, d)
rat(s) = (p = split(s, '/'); length(p) == 2 ? parse(Int, p[1]) // parse(Int, p[2]) :
                            occursin(r"[.eEI]", s) ? parse(Float64, s) : parse(Int, s))

const T = Float64
a = rat(opt("a", "4/5"))
L = rat(opt("L", "16"))
N = parse(Int, opt("N", "16"))
roots = parse(Int, opt("roots", "2"))
radii = [rat(r) for r in split(opt("radii", "8,4,2"), ',')]
t_end = rat(opt("t_end", "40"))
eko = rat(opt("eko", "1/5"))
times = [rat(s) for s in split(opt("times", "0,1,2,5,10,20,40"), ',')]
name = opt("name", "lapse-profile")
outdir = mkpath(abspath(opt("out", joinpath(@__DIR__, "..", "output", name))))

case = hole_case(T; M=1, a=a, halfwidth=L, octant=:rotating, ε_KO=eko, chunk=1,
                 caps=BSSNCaps{T}(; α_min=T(rat(opt("alpha_min", "1/1000")))))
forest = hole_forest(T, case; N=N, roots=roots, radii=radii)
csv = open(joinpath(outdir, "lapse_x.csv"), "w")
println(csv, "t,x,alpha,alpha_ks")
sw = SimWatchWriter(outdir; name=name, code="TreeBSSN")
simwatch_update!(sw; force=true, status="starting", time_end=Float64(t_end), time_unit="M")

function observe(p, t, u, row)
    if any(τ -> abs(t - τ) < 1e-9, times)
        U = p.U
        A = statearray(u, U)
        pts = Tuple{T,T}[]
        for b in 1:nleaves(U.forest), i in 1:(N + 1)
            x = coordinates(U, b, (i, 1, 1) .+ U.G)
            x[2] == 0 && x[3] == 0 || continue
            push!(pts, (x[1], A[i, 1, 1, IALPHA, b]))
        end
        sort!(pts)
        # finest value at each x
        seen = Set{T}()
        for (x, α) in pts
            x in seen && continue
            push!(seen, x)
            αks = bssn_state(case.background, case.gauge, 0.0, (x, 0.0, 0.0))[IALPHA]
            @printf(csv, "%g,%.10g,%.10g,%.10g\n", t, x, α, αks)
        end
        flush(csv)
    end
    simwatch_update!(sw; force=true, time=row.t, time_end=Float64(t_end), time_unit="M",
                     message=@sprintf("t=%.1f α_min %.2e H %.2e", t, row.α_min, row.ham_l2))
    println(@sprintf("t=%.1f α_min %.3e  H %.3e  α_err∞ %.3e", t, row.α_min, row.ham_l2,
                     row.alpha_linf))
    flush(stdout)
end

out = evolve!(T, case; forest=forest, q=4, ops=Operators(prolongation=6, restriction=6),
              t_end=t_end, observer=observe)
close(csv)
simwatch_finish!(sw; status="finished", time=out.records[end].t, time_end=Float64(t_end),
                 time_unit="M")
