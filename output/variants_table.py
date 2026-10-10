# Growing-mode variants: per run, the momentum constraint in the shell
# [2.25, 3) and H in [1.79, 2.25) at t = 32, 64, 96, 128, the growth factor
# 64 -> 96, the horizon errors, and how the run ended.
import csv, collections, os, math, glob
Mk = 0.894427191
def shells(path):
    d = collections.defaultdict(dict)
    for r in csv.DictReader(open(path)):
        d[round(float(r['t']))][round(float(r['r_lo']), 3)] = r
    return d
def rec(path):
    return {round(float(r['t'])): r for r in csv.DictReader(open(path))}
runs = [('bssn-base', 'compare/bssn-shells.csv', 'compare/bssn-record.csv'),
        ('z4c-base', 'compare/shells.csv', 'compare/record.csv')]
for d in sorted(glob.glob('variants/*/')):
    n = os.path.basename(d.rstrip('/'))
    runs.append((n, d + 'shells.csv', d + 'record.csv'))
def g(x): 
    try: return float(x)
    except: return float('nan')
print(f"{'run':12s} {'end t':>6s} | M[2.25,3) t=32 64 96 128 | x(64→96) | H[1.79,2.25) t=64 128 | M_irr−K, J−Ma (last)")
for name, sp, rp in runs:
    if not os.path.exists(sp): print(name, "missing"); continue
    s, r = shells(sp), rec(rp)
    tend = max(t for t in r if not math.isnan(g(r[t]['ham_l2'])))
    M = [g(s[t][2.25]['mom_l2']) if t in s and 2.25 in s[t] else float('nan') for t in (32,64,96,128)]
    H = [g(s[t][1.789]['ham_l2']) if t in s and 1.789 in s[t] else float('nan') for t in (64,128)]
    hz = [t for t in r if r[t].get('M_irr') not in (None, '') and not math.isnan(g(r[t]['M_irr']))]
    th = max(hz) if hz else None
    hs = f"t={th}: {g(r[th]['M_irr'])-Mk:+.1e} {g(r[th]['J'])-0.8:+.1e}" if th is not None else "-"
    print(f"{name:12s} {tend:6d} | " + " ".join(f"{x:.1e}" for x in M) + f" | {M[2]/M[1]:6.1f} | " + " ".join(f"{x:.1e}" for x in H) + " | " + hs)
