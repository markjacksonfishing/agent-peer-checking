"""Run the pre-specified sweep (see DESIGN.md). Writes results.csv."""
import csv
import itertools
import json
import sys
import time
from multiprocessing import Pool

import numpy as np

import sim

RADII = [1.0, 1.4, 1.7, 2.0]
SEEDS = list(range(20))
FRACTIONS = [5, 10, 20]
PLACEMENTS = {"dispersed": 0, "clustered": 1}
ATTACKS = {
    # name: (B, announcement, t_on, t_off)
    "liar_strong": (2.0, sim.ANN_LIE, 0, 0),
    "open_strong": (2.0, sim.ANN_TRUTH, 0, 0),
    "open_medium": (0.5, sim.ANN_TRUTH, 0, 0),
    "stealth": (0.1, sim.ANN_TRUTH, 0, 0),
    "onoff_strong": (2.0, sim.ANN_TRUTH, 30, 60),
}
DEFENSES = {
    # name: (defense code, wmsr F, audit share q, threshold set)
    "none": (sim.D_NONE, 0, 1.0, None),
    "wmsr1": (sim.D_WMSR, 1, 1.0, None),
    "wmsr2": (sim.D_WMSR, 2, 1.0, None),
    "local": (sim.D_LOCAL, 0, 1.0, "local"),
    "central": (sim.D_CENTRAL, 0, 1.0, "central"),
    "central10": (sim.D_CENTRAL, 0, 0.1, "central10"),
}
OP = json.load(open("operating_point.json"))


def one(job):
    R, dname, aname, pname, n_bad, seed, extra = job
    code, F, q, tset = DEFENSES[dname]
    thr = OP[str(R)][tset] if tset else None
    if aname == "honest":
        B, ann, t_on, t_off = 2.0, sim.ANN_TRUTH, 0, 0
        n_bad = 0
    else:
        B, ann, t_on, t_off = ATTACKS[aname]
    kw = dict(extra) if extra else {}
    m = sim.run(seed, R=R, defense=code, wmsr_F=F, n_bad=n_bad,
                clustered=PLACEMENTS.get(pname, 0), ann=ann, att_B=B,
                t_on=t_on, t_off=t_off, thr=thr, q=q, **kw)[0]
    return [R, dname, aname, pname, n_bad, seed] + [float(x) for x in m]


def jobs_main():
    jobs = []
    for R, d, s in itertools.product(RADII, DEFENSES, SEEDS):
        jobs.append((R, d, "honest", "none", 0, s, None))
    for R, d, a, p, n, s in itertools.product(RADII, DEFENSES, ATTACKS,
                                              PLACEMENTS, FRACTIONS, SEEDS):
        jobs.append((R, d, a, p, n, s, None))
    return jobs


def run_jobs(jobs, out):
    sim.run(0)  # compile once before forking
    t0 = time.time()
    with Pool(2) as pool, open(out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["R", "defense", "attack", "placement", "n_bad", "seed"]
                   + sim.METRIC_NAMES)
        for k, row in enumerate(pool.imap_unordered(one, jobs, chunksize=20)):
            w.writerow(row)
            if k % 500 == 0:
                print(k, len(jobs), round(time.time() - t0), flush=True)
    print("done", len(jobs), round(time.time() - t0), flush=True)


if __name__ == "__main__":
    run_jobs(jobs_main(), sys.argv[1] if len(sys.argv) > 1 else "results.csv")
