"""Summarize results.csv into the tables used in the write-up."""
import sys

import numpy as np
import pandas as pd

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)
DEF_ORDER = ["none", "wmsr1", "wmsr2", "local", "central", "central10"]
DEG = {1.0: 4, 1.4: 6, 1.7: 14, 2.0: 21}


def load(path=None):
    """Read a results file. With no path, read the stored results
    (results.csv.gz) so that a fresh results.csv from a rerun is never picked
    up by accident; pass a path to analyze a rerun."""
    import os
    if path is None:
        path = "results.csv.gz" if os.path.exists("results.csv.gz") else "results.csv"
    elif not os.path.exists(path) and os.path.exists(path + ".gz"):
        path = path + ".gz"
    print("reading", path)
    df = pd.read_csv(path)
    df["degree"] = df["R"].map(DEG)
    df["detect"] = 1 - df["exposure_mean"]
    return df


def ci(x, n_boot=2000, seed=0):
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return (np.nan, np.nan, np.nan)
    rng = np.random.default_rng(seed)
    b = rng.choice(x, size=(n_boot, x.size)).mean(axis=1)
    return (x.mean(), np.quantile(b, 0.025), np.quantile(b, 0.975))


def table(df, rows, cols, val, order=None):
    t = df.pivot_table(index=rows, columns=cols, values=val, aggfunc="mean")
    if order:
        t = t[[c for c in order if c in t.columns]]
    return t.round(3)


if __name__ == "__main__":
    df = load(sys.argv[1] if len(sys.argv) > 1 else None)
    print("rows", len(df))
    h = df[df.attack == "honest"]
    a = df[df.attack != "honest"]
    print("\n== Honest-only: cohesion by degree x defense")
    print(table(h, "degree", "defense", "lcc_frac", DEF_ORDER))
    print("\n== Honest-only: progress")
    print(table(h, "degree", "defense", "progress", DEF_ORDER))
    print("\n== Honest-only: false exclusion")
    print(table(h, "degree", "defense", "false_excl_mean", ["local", "central", "central10"]))
    for val in ["heading_err_deg", "lcc_frac", "astray_frac", "progress"]:
        print("\n== Attack runs: %s by attack x defense" % val)
        print(table(a, "attack", "defense", val, DEF_ORDER))
    det = a[a.defense.isin(["local", "central", "central10"])]
    print("\n== Detection (1 - exposure) by attack x defense")
    print(table(det, "attack", "defense", "detect", ["local", "central", "central10"]))
    print("\n== Detection by attack x degree, local")
    print(table(det[det.defense == "local"], "attack", "degree", "detect"))
    print("\n== Detection by attack x degree, central")
    print(table(det[det.defense == "central"], "attack", "degree", "detect"))
    print("\n== Detection by attack x degree, central10")
    print(table(det[det.defense == "central10"], "attack", "degree", "detect"))
    print("\n== False exclusion under attack by attack x defense")
    print(table(det, "attack", "defense", "false_excl_mean", ["local", "central", "central10"]))
    print("\n== Contained share and median time to contain (contained runs)")
    print(table(det, "attack", "defense", "contained", ["local", "central", "central10"]))
    print(det[det.contained == 1].pivot_table(index="attack", columns="defense", values="t_contain", aggfunc="median").round(1))
    print("\n== Local detection by placement x attack")
    print(table(det[det.defense == "local"], "attack", "placement", "detect"))
    print("\n== Local detection by share of attackers x attack")
    print(table(det[det.defense == "local"], "attack", "n_bad", "detect"))
    print("\n== Heading error by degree x defense (strong attacks: liar, open_strong)")
    s = a[a.attack.isin(["liar_strong", "open_strong"])]
    print(table(s, "degree", "defense", "heading_err_deg", DEF_ORDER))
    print("\n== Cohesion by degree x defense (all attacks)")
    print(table(a, "degree", "defense", "lcc_frac", DEF_ORDER))
    print("\n== Heading error, 20% clustered, by attack x defense")
    c = a[(a.n_bad == 20) & (a.placement == "clustered")]
    print(table(c, "attack", "defense", "heading_err_deg", DEF_ORDER))
    print("\n== Exposure during on-phases (onoff) vs constant open_strong, local/central")
    print(det[det.attack.isin(["onoff_strong", "open_strong"])].pivot_table(index="attack", columns="defense", values="exposure_on").round(3))
    print("\n== mean honest-attacker links per step by attack x defense")
    print(table(a, "attack", "defense", "bad_links_mean", DEF_ORDER))


def paired(df, d1, d2, val, mask=None, n_boot=4000, seed=1):
    """Mean of (d1 - d2) for `val`, paired on setting and seed, with a 95%
    bootstrap interval that resamples seeds (seeds are the independent unit)."""
    keys = ["R", "attack", "placement", "n_bad", "seed"]
    sub = df if mask is None else df[mask]
    a = sub[sub.defense == d1].set_index(keys)[val]
    b = sub[sub.defense == d2].set_index(keys)[val]
    d = (a - b).dropna().reset_index()
    per_seed = d.groupby("seed")[val].mean().values
    rng = np.random.default_rng(seed)
    boot = rng.choice(per_seed, size=(n_boot, per_seed.size)).mean(axis=1)
    return per_seed.mean(), np.quantile(boot, 0.025), np.quantile(boot, 0.975)


def fmt(t):
    return "%.3f [%.3f, %.3f]" % t


def second_pass(df):
    h = df[df.attack == "honest"]
    a = df[df.attack != "honest"]
    base = h.groupby(["R", "defense"])["heading_err_deg"].mean().rename("base_heading")
    a2 = a.join(base, on=["R", "defense"])
    a2["excess_heading"] = a2["heading_err_deg"] - a2["base_heading"]
    print("\n==== SECOND PASS ====")
    print("\n== Honest-only heading error by degree x defense")
    print(table(h, "degree", "defense", "heading_err_deg", DEF_ORDER))
    print("\n== Excess heading error (attack minus honest-only) by attack x defense")
    print(table(a2, "attack", "defense", "excess_heading", DEF_ORDER))
    print("\n== Honest agents under attacker influence per step, by attack x defense")
    print(table(a, "attack", "defense", "influenced_mean", DEF_ORDER))
    print("\n== Trusted honest-attacker links per step, by attack x defense")
    print(table(a, "attack", "defense", "trusted_links_mean", DEF_ORDER))
    t = a.pivot_table(index="attack", columns="defense", values="influenced_mean", aggfunc="mean")
    # W-MSR is left out on purpose: it never marks a neighbor as untrusted, so
    # this measure cannot credit it. Compare W-MSR on heading error and cohesion.
    red = (1 - t.div(t["none"], axis=0))[["local", "central", "central10"]]
    print("\n== Reduction in honest agents under influence vs no defense (detecting defenses only)")
    print(red.round(3))
    for d in ["local", "central", "central10"]:
        print("\n== %s: reduction in influenced agents by attack x degree" % d)
        tt = a[a.defense.isin(["none", d])].pivot_table(index=["attack", "degree"], columns="defense", values="influenced_mean", aggfunc="mean")
        print((1 - tt[d] / tt["none"]).unstack().round(3))
    det = a[a.defense.isin(["local", "central", "central10"])]
    print("\n== Share of attackers ever flagged, by attack x defense")
    print(table(det, "attack", "defense", "ever_flagged", ["local", "central", "central10"]))
    print("\n== Share of attackers ever flagged, local, by attack x degree")
    print(table(det[det.defense == "local"], "attack", "degree", "ever_flagged"))
    print("\n== Mean time to first flag (flagged attackers), by attack x defense")
    print(table(det, "attack", "defense", "first_flag_time", ["local", "central", "central10"]))
    print("\n== Local: reduction in influenced agents by placement and by share")
    for col in ["placement", "n_bad"]:
        tt = a[a.defense.isin(["none", "local"])].pivot_table(index=["attack", col], columns="defense", values="influenced_mean", aggfunc="mean")
        print((1 - tt["local"] / tt["none"]).unstack().round(3))

    strong = a.attack.isin(["liar_strong", "open_strong"])
    print("\n==== PREDICTIONS (paired differences, 95% interval over seeds) ====")
    for deg, R in [(4, 1.0), (6, 1.4), (14, 1.7), (21, 2.0)]:
        print("H1 heading, local - none, strong attacks, degree %d: %s" % (deg, fmt(paired(a, "local", "none", "heading_err_deg", strong & (a.R == R)))))
    for deg, R in [(4, 1.0), (6, 1.4), (14, 1.7), (21, 2.0)]:
        print("H2 influenced, central - local, all attacks, degree %d: %s" % (deg, fmt(paired(a, "central", "local", "influenced_mean", a.R == R))))
    for deg, R in [(4, 1.0), (6, 1.4), (14, 1.7), (21, 2.0)]:
        print("H2 influenced, local - none, strong attacks, degree %d: %s" % (deg, fmt(paired(a, "local", "none", "influenced_mean", strong & (a.R == R)))))
    print("H3 influenced, local - none, stealth: %s" % fmt(paired(a, "local", "none", "influenced_mean", a.attack == "stealth")))
    print("H3 heading, local - none, stealth: %s" % fmt(paired(a, "local", "none", "heading_err_deg", a.attack == "stealth")))
    print("H4 cohesion honest-only, wmsr1 - none, degree 4: %s" % fmt(paired(h, "wmsr1", "none", "lcc_frac", h.R == 1.0)))
    print("H4 cohesion honest-only, wmsr2 - none, degree 6: %s" % fmt(paired(h, "wmsr2", "none", "lcc_frac", h.R == 1.4)))
    c20 = (a.n_bad == 20) & (a.placement == "clustered") & strong
    print("H4 heading 20%% clustered strong, wmsr1 - none: %s" % fmt(paired(a, "wmsr1", "none", "heading_err_deg", c20)))
    print("H4 heading 20%% clustered strong, wmsr2 - none: %s" % fmt(paired(a, "wmsr2", "none", "heading_err_deg", c20)))
    print("cohesion honest-only, local - none, degree 6: %s" % fmt(paired(h, "local", "none", "lcc_frac", h.R == 1.4)))
    print("cohesion honest-only, local - none, degree 14: %s" % fmt(paired(h, "local", "none", "lcc_frac", h.R == 1.7)))
    print("cohesion under attack, local - none, all: %s" % fmt(paired(a, "local", "none", "lcc_frac")))
    print("cohesion under attack, central - none, all: %s" % fmt(paired(a, "central", "none", "lcc_frac")))
    print("heading strong, local - central: %s" % fmt(paired(a, "local", "central", "heading_err_deg", strong)))
    print("heading strong, local - central10: %s" % fmt(paired(a, "local", "central10", "heading_err_deg", strong)))
    print("heading strong, local - wmsr2: %s" % fmt(paired(a, "local", "wmsr2", "heading_err_deg", strong)))


if __name__ == "__main__":
    second_pass(load(sys.argv[1] if len(sys.argv) > 1 else None))
