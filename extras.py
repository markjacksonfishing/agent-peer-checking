"""Follow-up runs decided after the main sweep: which check does the work,
and how sensitive the local method is to its trust threshold.
Writes extras.csv. These are exploratory, not pre-specified."""
import itertools
import sys

import experiments as ex

MASKS = {"p1_only": 1, "p2_only": 2, "p3_only": 4, "p1_p2": 3}
THETAS = [0.5, 0.6, 0.8, 0.9]


def one(job):
    R, tag, aname, pname, n_bad, seed, extra = job
    row = ex.one((R, "local", aname, pname, n_bad, seed, extra))
    row[1] = tag
    return row


def jobs():
    out = []
    for tag, mask in MASKS.items():
        for R, a, p, s in itertools.product(ex.RADII, ex.ATTACKS, ex.PLACEMENTS, ex.SEEDS):
            out.append((R, tag, a, p, 10, s, (("checks_mask", mask),)))
        for R, s in itertools.product(ex.RADII, ex.SEEDS):
            out.append((R, tag, "honest", "none", 0, s, (("checks_mask", mask),)))
    for th in THETAS:
        tag = "theta_%.1f" % th
        for R, a, s in itertools.product(ex.RADII, ["liar_strong", "open_strong", "stealth"], ex.SEEDS):
            out.append((R, tag, a, "dispersed", 10, s, (("theta", th),)))
        for R, s in itertools.product(ex.RADII, ex.SEEDS):
            out.append((R, tag, "honest", "none", 0, s, (("theta", th),)))
    return out


if __name__ == "__main__":
    import csv, time
    from multiprocessing import Pool
    import sim
    sim.run(0)
    js = jobs()
    t0 = time.time()
    with Pool(2) as pool, open(sys.argv[1] if len(sys.argv) > 1 else "extras.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["R", "defense", "attack", "placement", "n_bad", "seed"] + sim.METRIC_NAMES)
        for k, row in enumerate(pool.imap_unordered(one, js, chunksize=20)):
            w.writerow(row)
            if k % 500 == 0:
                print(k, len(js), round(time.time() - t0), flush=True)
    print("done", len(js), round(time.time() - t0), flush=True)
