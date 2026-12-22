"""Why do some honest agents keep trusting an attacker? Time course of trust
and of the attacker's P2 error as its honest neighbors see it. Exploratory."""
import json
import numpy as np
import sim

OP = json.load(open("operating_point.json"))


def course(R, B, ann, n_bad=10, seeds=range(20)):
    thr = OP[str(R)]["local"]
    tr = np.array([sim.run(s, R=R, defense=sim.D_LOCAL, n_bad=n_bad, ann=ann,
                           att_B=B, thr=thr)[-1] for s in seeds])
    tr = tr.sum(axis=0)
    links, trusted = tr[:, 0], tr[:, 1]
    err_bad = tr[:, 2] / np.maximum(tr[:, 3], 1)
    err_ok = tr[:, 4] / np.maximum(tr[:, 5], 1)
    return links / len(seeds), trusted / len(seeds), err_bad, err_ok, np.mean(thr["eps2"])


if __name__ == "__main__":
    windows = [(150, 160), (160, 180), (180, 250), (250, 400), (400, 700)]
    for R, deg in [(1.0, 4), (1.7, 14)]:
        for name, B, ann in [("open_strong", 2.0, sim.ANN_TRUTH), ("open_medium", 0.5, sim.ANN_TRUTH)]:
            links, trusted, eb, eo, eps = course(R, B, ann)
            print("degree %d, %s, P2 threshold about %.3f" % (deg, name, eps))
            print("  steps after onset | attacker links | still trusted | attacker P2 error | honest P2 error")
            for a, b in windows:
                print("  %4d-%4d | %6.1f | %6.1f (%.0f%%) | %.3f | %.3f" % (
                    a - 150, b - 150, links[a:b].mean(), trusted[a:b].mean(),
                    100 * trusted[a:b].sum() / max(links[a:b].sum(), 1), eb[a:b].mean(), eo[a:b].mean()))
