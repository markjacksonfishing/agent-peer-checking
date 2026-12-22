# Local promise checking in a flock

A simulation that tests one question: can a group of agents detect and contain a
misbehaving member when each agent only checks whether its own neighbors keep
their promises, with no central controller?

It extends the Adaptive Flock Simulation Algorithm (separation, alignment,
cohesion, goal seeking) with broadcast promises, three local checks, per-link
trust and exclusion, and compares the result with W-MSR trimming and a central
monitor under the same attacks.

A longer write-up of the method and results is available on request. The
original model this builds on is in `afsa-model-2024.md`.

## Files
| File | What it is |
|---|---|
| `DESIGN.md` | The design, measures and predictions, written before any defended attack run, with the two amendments made during honest-only calibration |
| `sim.py` | The simulation core (numba) |
| `calibrate.py` | Sets check thresholds from honest-only runs, then matches every detector to a 1% false-exclusion rate |
| `experiments.py` | The pre-specified sweep: 14,880 runs -> `results.csv` (stored here as `results.csv.gz`; the analysis scripts read either) |
| `extras.py` | Exploratory follow-ups: which check does the work, sensitivity to the trust threshold -> `extras.csv` |
| `analyze.py` | Prints the summary tables and the paired tests of each prediction |
| `tables.py` | Prints the numbers quoted in the write-up, with 95% bootstrap intervals over seeds |
| `diagnose.py` | Exploratory: how an attacker's visible error changes over time |
| `chart_rows.json` | Rows behind the density chart in the write-up |
| `thresholds.json`, `operating_point.json` | Calibration outputs used by the sweep |
| `results_v1_prespecified_metrics.csv` | The first full run, before four extra measures were added |

## Reproduce
```
pip install numpy numba pandas
python3 calibrate.py        # about 3 minutes
python3 experiments.py      # about 25 minutes on 2 cores
python3 extras.py           # about 10 minutes
python3 analyze.py          # reads the stored results.csv.gz
python3 tables.py           # same; pass a path to analyze a rerun
python3 diagnose.py
```
`analyze.py` and `tables.py` read the stored `results.csv.gz` unless you pass
another file, for example `python3 tables.py results.csv` after a rerun.

Runs are seeded. On one machine, repeated runs give identical output. Across
machines they agree closely but not bit for bit: a full rerun on arm64 macOS
(Python 3.12) against the stored results from x86-64 Linux (Python 3.13), with
the same numpy and numba versions, differed in 8,544 of 14,880 rows, only in
heading error and progress, by at most 3e-9. The other 16 measures were
identical in every row, and every number quoted below was unchanged. The
calibration files differed by at most 1.3e-14 (relative). The cause has not
been isolated.

## The model in brief
Every step each agent computes the shared rule and broadcasts the velocity it
intends to have next (its promise). Each honest agent runs three checks on each
neighbor:
- **P1 kept**: did the neighbor move as it announced?
- **P2 plausible**: does the announcement match the rule, recomputed from the
  part of the neighbor's surroundings the observer can see?
- **P3 drift**: is the running average of the P2 error consistently off zero?

Kept and broken promises feed a trust score per link. While trust is below 0.7
the observer ignores that neighbor for alignment and cohesion but still avoids
colliding with it. Trust is never shared between agents.

## Departures from the original AFSA
- The goal force steers toward a cruise velocity in the goal direction instead
  of growing with distance to the goal.
- The separation force tapers to zero at the separation radius. With a hard
  cutoff, sensing noise flipped neighbors in and out of range and an observer
  could not predict an honest agent's next move.
- Forces and speeds are capped.

## Measures
`exposure_mean` was the pre-specified detection measure: the share of
honest-attacker neighbor links where the honest agent still trusts the attacker.
It only counts pairs that are still neighbors. Honest agents that exclude an
attacker drift away from it and drop out of the count, while agents that keep
trusting it stay close and stay in the count, so the measure understates
detection. After the first full run four measures were added that do not have
this problem: `trusted_links_mean`, `influenced_mean`, `ever_flagged` and
`first_flag_time`. The first run is kept in
`results_v1_prespecified_metrics.csv`; all shared columns are identical.

## Headline results
Strong attackers (liar and strong open attacker pooled, 960 rows per defense):

| Defense | Heading error (deg) | Cohesion | Honest agents under influence | Influence removed |
|---|---|---|---|---|
| none | 10.6 | 0.74 | 12.2 | |
| W-MSR F=1 | 9.1 | 0.60 | does not apply | does not apply |
| W-MSR F=2 | 7.2 | 0.47 | does not apply | does not apply |
| local promise checking | 4.7 | 0.69 | 3.7 | 69% |
| central monitor, 10% of steps | 5.6 | 0.78 | 4.0 | 67% |
| central monitor, every step | 3.7 | 0.79 | 0.5 | 96% |

How to read it:
- Heading error and cohesion apply to every defense. Use them to compare W-MSR
  with the others.
- "Under influence" counts honest agents that still trust at least one
  neighboring attacker. W-MSR never marks a neighbor as untrusted, so the
  simulator counts every attacker link as trusted under W-MSR and the measure
  cannot credit it. An earlier version of this table listed 11% and 24% for
  W-MSR; those figures only reflected attackers drifting away and have been
  removed.
- 960 rows is not always 960 distinct runs. With no defense or W-MSR nobody
  reads the announcements, so the liar and the strong open attacker behave
  identically and each of those rows is 480 distinct runs counted twice. The
  detecting defenses have some identical pairs too: 661 distinct rows for the
  central monitor, 853 for the 10% monitor and 932 for local checking.

Against the stealth attacker local checking removed 6% of influence; the
central monitor removed 83%. Run `python3 tables.py` for everything quoted in
the write-up.

## Limits
- A 2D flock is a stand-in for AI agents, not a model of them. Whether real AI
  agents are predictable enough for a peer to check is untested.
- Attackers are scripted. They do not adapt to the thresholds.
- Every agent knows the rule and the goal, so an attacker cannot claim it was
  given different instructions.
- Trust is not shared, so collusion through false reports is not tested.
- One set of weights and noise levels, 100 agents, two dimensions, 20 seeds per
  setting.
- The design note says the predictions were written before any defended attack
  run. That is true of the order in which the work was done, but it cannot be
  checked from this repository: design, code and results arrived together in the
  first commit.
- Detectors were matched to a 1% false-exclusion rate on calibration seeds
  (1000-1007). On the sweep's own honest-only runs the rate was 0.5% to 1.2% for
  local checking and 0.8% to 1.0% for the central monitors, so the match is
  approximate.
- The same seed gives every defense the same starting positions and the same
  attackers, but not the same noise: defenses draw different numbers of random
  values, so the noise streams diverge.
- The code was built with an AI coding assistant and has not been independently
  reviewed. The author has rerun it on a second machine (see Reproduce), which
  checks that it runs and reproduces, not that the checks, the W-MSR baseline
  or the measures are implemented correctly. `extras.py` was not part of that
  rerun. Review and replication are welcome: please open an issue.
