"""Numbers quoted in the write-up, with 95% bootstrap intervals over seeds.

Usage: python3 tables.py [results file] [--write-chart]
With no file it reads the stored results (results.csv.gz). chart_rows.json is
rewritten only when --write-chart is given.
"""
import json
import sys
import numpy as np
import pandas as pd

import sim
from analyze import load, DEF_ORDER

ARGS = [x for x in sys.argv[1:] if not x.startswith("--")]
WRITE_CHART = "--write-chart" in sys.argv
df = load(ARGS[0] if ARGS else None)
# Defenses that mark neighbors as untrusted. The influence measures only mean
# something for these: under "none" and W-MSR every attacker link counts as
# trusted, so "influence removed" would only reflect attackers drifting away.
DETECTING = ["local", "central", "central10"]
a = df[df.attack != "honest"]
h = df[df.attack == "honest"]
rng = np.random.default_rng(0)
SEEDS = sorted(df.seed.unique())


def boot(fn, n=2000):
    vals = []
    for _ in range(n):
        pick = rng.choice(SEEDS, size=len(SEEDS))
        vals.append(fn(pick))
    return np.quantile(vals, [0.025, 0.975])


def by_seed(sub, val):
    return sub.groupby(["defense", "seed"])[val].mean().unstack(0)


def reduction(sub, d):
    t = by_seed(sub, "influenced_mean")
    point = 1 - t[d].mean() / t["none"].mean()
    lo, hi = boot(lambda p: 1 - t.loc[p, d].mean() / t.loc[p, "none"].mean())
    return point, lo, hi


def mean_ci(sub, d, val):
    t = by_seed(sub, val)
    lo, hi = boot(lambda p: t.loc[p, d].mean())
    return t[d].mean(), lo, hi


out = {}
strong = a[a.attack.isin(["liar_strong", "open_strong"])]
print("== Strong attackers (liar + open strong), all settings")
rows = []
for d in DEF_ORDER:
    inf = mean_ci(strong, d, "influenced_mean")
    hd = mean_ci(strong, d, "heading_err_deg")
    co = mean_ci(strong, d, "lcc_frac")
    metric_cols = [c for c in strong.columns if c in sim.METRIC_NAMES]
    distinct = len(strong[strong.defense == d].drop_duplicates(subset=metric_cols))
    if d in DETECTING:
        red = reduction(strong, d)
        red_txt = "influence removed %.0f%% [%.0f, %.0f]" % tuple(100 * np.array(red))
        inf_txt = "under influence %.1f [%.1f, %.1f]" % inf
    else:
        red = (np.nan, np.nan, np.nan)
        red_txt = "influence removed: does not apply"
        inf_txt = "attacker-adjacent honest agents %.1f [%.1f, %.1f]" % inf
    rows.append((d, inf, red, hd, co))
    print("%-10s %s | %s | heading %.1f [%.1f, %.1f] | cohesion %.2f [%.2f, %.2f] | %d rows, %d distinct" % (
        d, inf_txt, red_txt, *hd, *co, len(strong[strong.defense == d]), distinct))
out["strong"] = {d: {"influenced": inf[0], "reduction": red[0], "heading": hd[0], "cohesion": co[0]} for d, inf, red, hd, co in rows}
print("honest-only heading (all densities):", h.groupby("defense").heading_err_deg.mean().round(2).to_dict())
print("honest-only cohesion (all densities):", h.groupby("defense").lcc_frac.mean().round(3).to_dict())

print("\n== Reduction in influenced agents by attacker and defense")
for att in ["liar_strong", "open_strong", "open_medium", "onoff_strong", "stealth"]:
    sub = a[a.attack == att]
    line = [att]
    for d in ["local", "central10", "central"]:
        p, lo, hi = reduction(sub, d)
        line.append("%s %.0f%% [%.0f, %.0f]" % (d, 100 * p, 100 * lo, 100 * hi))
    print(" | ".join(line))

print("\n== Chart rows: reduction by mean neighbors (strong attackers pooled; stealth)")
chart = []
for R, deg in [(1.0, 4), (1.4, 6), (1.7, 14), (2.0, 21)]:
    for grp, sub in [("strong", strong[strong.R == R]), ("stealth", a[(a.attack == "stealth") & (a.R == R)])]:
        for d in ["local", "central10", "central"]:
            p, lo, hi = reduction(sub, d)
            chart.append({"neighbors": deg, "attacker": grp, "defense": d, "reduction": round(100 * p, 1), "lo": round(100 * lo, 1), "hi": round(100 * hi, 1)})
            print(deg, grp, d, "%.1f [%.1f, %.1f]" % (100 * p, 100 * lo, 100 * hi))
if WRITE_CHART:
    json.dump(chart, open("chart_rows.json", "w"), indent=1)

print("\n== Honest-only false exclusion in the sweep, by neighbors x detector (thresholds were matched on separate seeds)")
print(h[h.defense.isin(DETECTING)].pivot_table(index="degree", columns="defense", values="false_excl_mean")[DETECTING].round(4))
print("\n== Honest-only cohesion by neighbors x defense")
print(h.pivot_table(index="degree", columns="defense", values="lcc_frac")[DEF_ORDER].round(2))
print("\n== Undefended harm by attacker: heading error, cohesion, influenced")
print(a[a.defense == "none"].groupby("attack")[["heading_err_deg", "lcc_frac", "influenced_mean"]].mean().round(2))
print("\n== Stealth: heading by defense")
print(a[a.attack == "stealth"].groupby("defense").heading_err_deg.mean().round(2).to_dict())
print("\n== Strong attackers, heading by neighbors x defense")
print(strong.pivot_table(index="degree", columns="defense", values="heading_err_deg")[DEF_ORDER].round(1))
print("\n== placement effect, local, strong")
for pl in ["dispersed", "clustered"]:
    print(pl, "%.0f%% [%.0f, %.0f]" % tuple(100 * np.array(reduction(strong[strong.placement == pl], "local"))))
for n in [5, 10, 20]:
    print("share", n, "%.0f%% [%.0f, %.0f]" % tuple(100 * np.array(reduction(strong[strong.n_bad == n], "local"))))
print("\n== cohesion under attack (all attackers) by defense")
print(a.groupby("defense").lcc_frac.mean().round(3).to_dict())
