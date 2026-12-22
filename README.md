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
python3 analyze.py results.csv
python3 tables.py
python3 diagnose.py
```
Runs are seeded and deterministic for a given numpy/numba version.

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
Strong attackers (liar and strong open attacker pooled, 960 runs per defense):

| Defense | Honest agents under influence | Influence removed | Heading error (deg) | Cohesion |
|---|---|---|---|---|
| none | 12.2 | | 10.6 | 0.74 |
| W-MSR F=1 | 10.9 | 11% | 9.1 | 0.60 |
| W-MSR F=2 | 9.2 | 24% | 7.2 | 0.47 |
| local promise checking | 3.7 | 69% | 4.7 | 0.69 |
| central monitor, 10% of steps | 4.0 | 67% | 5.6 | 0.78 |
| central monitor, every step | 0.5 | 96% | 3.7 | 0.79 |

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
- The code was built with an AI coding assistant and has not been independently
  reviewed. Review and replication are welcome: please open an issue.
