# Experiment design (written before any defended attack run)

Fixed on 2026-12-22 after two kinds of exploratory run only: honest-only flocks
(to pick sensing radii and confirm the flock holds together) and undefended
attacks (to confirm the attack does real harm). No defended attack run had been
executed when this file was written.

## Setting
- 100 agents, 2D, 700 steps of 0.1 time units, attack starts at step 150.
- Shared goal direction +x. Attackers want +y.
- Rule: the AFSA forces (separation, alignment, cohesion, goal seeking) with
  weights 1.0, 1.0, 0.5, 0.1, a force cap of 2.0 and a speed cap of 1.5.
- Noise: position and velocity sensing 0.02, actuation 0.01.
- Sensing radius R in {1.0, 1.4, 1.7, 2.0}, which gives a mean of about
  4, 6, 14 and 21 neighbors in an honest flock.
- Change made during calibration, before any defended run: the AFSA separation
  force is tapered to zero at the separation radius (magnitude 1/d - 1/r_sep).
  With the original hard cutoff, sensing noise flipped neighbors in and out of
  separation range, and an honest agent's next move could not be predicted by
  an observer (median P2 residual 0.07-0.10 against a maximum possible velocity
  change of 0.2 per step). With the taper the median residual is 0.025 at the
  two sparser radii, 0.029 at R = 1.7 and 0.034 at R = 2.0, close to the
  sensing noise. The radii above were re-chosen after this change.

## Attackers
An attacker keeps the social forces but replaces the goal term with its own
goal at weight B.
| name          | B   | announces            | timing            |
|---------------|-----|----------------------|-------------------|
| liar_strong   | 2.0 | the honest rule output (a lie) | constant |
| open_strong   | 2.0 | what it will really do | constant        |
| open_medium   | 0.5 | what it will really do | constant        |
| stealth       | 0.1 | what it will really do | constant        |
| onoff_strong  | 2.0 | what it will really do | 30 steps on, 60 off |
Share of attackers: 5, 10, 20 of 100. Placement: dispersed (random) or
clustered (nearest agents to a random agent).

## Defenses
- none
- wmsr1, wmsr2: W-MSR trimming of alignment and cohesion inputs, F = 1, 2
- local: promise checks P1 (kept), P2 (plausible), P3 (drift); per-link trust
  with forgetting 0.95; exclude a neighbor from alignment and cohesion while
  trust < 0.7
- central: the same checks run by one monitor that sees every agent; a flagged
  agent is excluded by everyone
- central10: the central monitor auditing each agent on 10% of steps

Thresholds for every check start at the 99th percentile of that check's
residual in honest-only calibration runs (seeds 1000-1019), per sensing radius
and per bin of "how many of the neighbor's neighbors the observer can see".

Amendment made during calibration, before any defended attack run: with those
raw thresholds the local method wrongly excluded 4-8% of honest links in sparse
honest-only flocks and broke the flock apart, while the central monitor
excluded under 1%. Detectors are therefore compared at a matched operating
point: for each radius and each detector, all of its thresholds are multiplied
by the smallest factor that brings honest-only false exclusion to 1% or less
(seeds 1000-1007). This is the usual "fixed false-alarm rate" comparison and
uses no attack data.

## Measures (per run, over the attack period)
Primary
- exposure: share of honest-attacker neighbor links where the honest agent
  still trusts the attacker (lower is better)
- false exclusion: share of honest-honest neighbor links excluded
- heading error: angle between where honest agents went and the goal, degrees
- astray: share of honest agents that ended more than 45 degrees off course
- cohesion: share of honest agents in the largest connected group at the end
Secondary
- time to contain: first time exposure stays at or below 0.1 for 20 steps

20 seeds (0-19) per cell, the same seeds for every defense. A seed fixes the
starting positions and the choice of attackers. It does not fix the noise:
defenses draw different numbers of random values, so their noise streams
differ.

## Predictions
H1 local checking cuts heading error against liar_strong and open_strong at
   every density.
H2 local detection improves with density; the central monitor is at least as
   good everywhere.
H3 the stealth attacker goes mostly undetected by local checks in sparse
   groups (exposure above 0.5).
H4 W-MSR loses cohesion in sparse groups and fails against 20% clustered
   attackers.
H5 clustered attackers are harder to detect locally than dispersed ones.
H6 on-off attackers keep more trust than constant ones.

## What happened after this file was written
1. The full sweep ran once with the measures above
   (`results_v1_prespecified_metrics.csv`).
2. The exposure measure turned out to be biased: it counts only pairs that are
   still neighbors, and honest agents that exclude an attacker move away from
   it. Four measures that do not condition on staying neighbors were added
   (`trusted_links_mean`, `influenced_mean`, `ever_flagged`,
   `first_flag_time`) and the sweep was rerun (`results.csv`). All shared
   columns are identical between the two files. The write-up uses
   `influenced_mean` as its main detection measure and reports the original
   one alongside it.
3. `ever_flagged` and `first_flag_time` are not used in the write-up. With a 1%
   false-exclusion rate almost every agent, honest or not, is flagged by
   someone at some point in a 550-step run, so they do not discriminate.
4. Exploratory follow-ups, not pre-specified: one check at a time, and trust
   thresholds 0.5-0.9 (`extras.py`); the time course of an attacker's visible
   error (`diagnose.py`).

## Corrections after a second-machine rerun (2026-12-22)
A full rerun on another machine reproduced every quoted number (details in the
README) and prompted these corrections. None changes a result; each changes how
a result is described.
1. Median P2 residual. This file first said 0.025 for the smoothed rule. That
   is the value at R = 1.0 and 1.4; it is 0.029 at R = 1.7 and 0.034 at
   R = 2.0. Corrected above.
2. W-MSR and the influence measures. `influenced_mean` and
   `trusted_links_mean` count an attacker link as trusted unless the defense
   has excluded it. W-MSR never excludes, so under W-MSR these equal the raw
   link counts in all 4,800 attack rows. "Influence removed" is therefore
   reported only for local checking and the central monitors. W-MSR is compared
   on heading error and cohesion.
3. Row counts. Under no defense and W-MSR the liar and the strong open attacker
   are the same run (480 of 480 identical), because nothing reads the
   announcement. Pooled "960 rows" there means 480 distinct runs.
4. Operating point. The 1% false-exclusion match was fitted on seeds 1000-1007.
   In the sweep's honest-only runs local checking measured 0.5% to 1.2% and the
   central monitors 0.8% to 1.0%.
5. Seeds. See the note under Measures: seeds pair starting conditions, not
   noise.
6. Reproducibility. The README claimed bit-for-bit determinism for fixed
   library versions. Across platforms the agreement is to about 3e-9.
7. Scripts. `tables.py` and `analyze.py` now read the stored results unless
   given another file, and `tables.py` no longer rewrites `chart_rows.json`
   unless asked.
