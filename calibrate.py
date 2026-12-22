"""Calibrate check thresholds on honest-only runs. Writes thresholds.json."""
import json
import numpy as np
import sim

RADII = [1.0, 1.4, 1.7, 2.0]
SEEDS = range(1000, 1020)
Q = 0.99


def calibrate(R, q=Q, seeds=SEEDS):
    a1, c1 = [], []
    a2 = [[] for _ in range(sim.NB)]
    a3 = [[] for _ in range(sim.NB)]
    c2 = [[] for _ in range(sim.NB)]
    c3 = [[] for _ in range(sim.NB)]
    for s in seeds:
        m, s1, s2, n2, s3, n3, k1, k2, nk2, k3, nk3, _ = sim.run(s, R=R, calibrate=1)
        a1.append(s1)
        c1.append(k1)
        for b in range(sim.NB):
            a2[b].append(s2[b, :n2[b]])
            a3[b].append(s3[b, :n3[b]])
            c2[b].append(k2[b, :nk2[b]])
            c3[b].append(k3[b, :nk3[b]])

    def qs(lists):
        out, counts = [], []
        for b in range(sim.NB):
            x = np.concatenate(lists[b])
            counts.append(int(x.size))
            out.append(float(np.quantile(x, q)) if x.size >= 200 else None)
        # bins never seen in calibration borrow the nearest calibrated bin
        for b in range(sim.NB):
            if out[b] is None:
                near = [k for k in range(sim.NB) if out[k] is not None]
                out[b] = out[min(near, key=lambda k: abs(k - b))]
        return out, counts

    e2, n2c = qs(a2)
    e3, n3c = qs(a3)
    ce2, cn2 = qs(c2)
    ce3, cn3 = qs(c3)
    return {
        "eps1": float(np.quantile(np.concatenate(a1), q)),
        "eps2": e2, "eps3": e3,
        "ceps1": float(np.quantile(np.concatenate(c1), q)),
        "ceps2": ce2, "ceps3": ce3,
        "samples": {"p2": n2c, "p3": n3c, "c2": cn2, "c3": cn3},
    }


if __name__ == "__main__":
    out = {str(R): calibrate(R) for R in RADII}
    json.dump(out, open("thresholds.json", "w"), indent=1)
    for R, t in out.items():
        print("R", R, "eps1 %.3f" % t["eps1"])
        print("  eps2", np.round(t["eps2"], 3), "n", t["samples"]["p2"])
        print("  eps3", np.round(t["eps3"], 3))
        print("  central eps2", np.round(t["ceps2"], 3), "n", t["samples"]["c2"])
        print("  central eps3", np.round(t["ceps3"], 3))


# ---- operating point: match every detector to the same false-exclusion rate
TARGET_FE = 0.01
MATCH_SEEDS = range(1000, 1008)


def scaled(t, k_local=1.0, k_central=1.0):
    return {
        "eps1": t["eps1"] * k_local,
        "eps2": [x * k_local for x in t["eps2"]],
        "eps3": [x * k_local for x in t["eps3"]],
        "ceps1": t["ceps1"] * k_central,
        "ceps2": [x * k_central for x in t["ceps2"]],
        "ceps3": [x * k_central for x in t["ceps3"]],
    }


def false_excl(R, t, defense, q, k, seeds=MATCH_SEEDS):
    thr = scaled(t, k, k)
    vals = [sim.run(s, R=R, defense=defense, thr=thr, q=q)[0][3] for s in seeds]
    return float(np.mean(vals))


def match(R, t, defense, q):
    """Smallest threshold multiplier whose honest-only false exclusion <= target."""
    lo, hi = 0.5, 4.0
    for _ in range(9):
        mid = 0.5 * (lo + hi)
        if false_excl(R, t, defense, q, mid) > TARGET_FE:
            lo = mid
        else:
            hi = mid
    return hi


def main_match():
    base = json.load(open("thresholds.json"))
    out = {}
    for R in RADII:
        t = base[str(R)]
        kl = match(R, t, sim.D_LOCAL, 1.0)
        kc = match(R, t, sim.D_CENTRAL, 1.0)
        kc10 = match(R, t, sim.D_CENTRAL, 0.1)
        out[str(R)] = {
            "base": t,
            "k": {"local": kl, "central": kc, "central10": kc10},
            "local": scaled(t, kl, 1.0),
            "central": scaled(t, 1.0, kc),
            "central10": scaled(t, 1.0, kc10),
        }
        print("R", R, "multipliers local %.2f central %.2f central10 %.2f" % (kl, kc, kc10))
    json.dump(out, open("operating_point.json", "w"), indent=1)


if __name__ == "__main__":
    main_match()
