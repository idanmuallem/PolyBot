# Task: Replace the entry/exit Wang transform with a provably monotonic shrinkage mechanism

All code comments, docstrings, and notes must be written in English.

## Context

PolyBot's crypto pricing pipeline applies a Wang transform separately at
entry (wang_lambda = -0.75) and exit (wang_base_lambda = +0.183) to the
brain's raw probability, then blends the result with the market price
(model_weight = 0.4).

The bug: a constant shift in probit space is only "toward 0.5" on one side of
a lambda-dependent crossover point. For this system's real output range
(0.25-0.45) the entry transform pushes values AWAY from 0.5, contradicting
its own docstring, while the exit transform pushes the same values TOWARD
0.5. The entry value (-0.75) has no documented justification; the exit value
(+0.183) was empirically fit on ~291,000 contracts.

The brain itself was already fixed (first-passage/barrier formula, Brier
~0.047 vs market ~0.057). DO NOT touch the brain's pricing formula.

## Calibration input (Phase 1 result, already done by a human)

Phase 1 (scripts/phase1_analysis.py, docs/reports/PHASE1_FINDINGS.md) found NO usable
calibration signal:
- Divergence magnitude does not predict whether brain or market is closer to
  the outcome (r=-0.103, p=0.189).
- Divergence direction correlates (r=0.375) but is confounded: the sample is
  94% NO outcomes (far-OTM strikes), so a bearish correction wins almost
  mechanically. It is not evidence of skill.

Consequence: do NOT invent a fitted calibration. Use this evidence-based
default instead, and say so explicitly in code comments and scripts/loop/PROGRESS.md so
nobody mistakes "conservative default" for "empirically calibrated":

- Functional form (both entry and exit): logit-space proportional shrink
  toward 0.5:  p' = sigmoid(logit(p) * k),  k in [0, 1].
  Clip p to [1e-6, 1 - 1e-6] before logit so the function is total.
- Exit k: choose k so that the new mechanism reproduces, on average over the
  historical brain output range 0.25-0.45, the same average shift toward 0.5
  that the old exit lambda (+0.183) produced. That anchors it to the one value
  that WAS empirically fit. Document the computed number and how you got it.
- Entry k: use the same k as exit (no evidence supports a different one).
  Keep entry and exit as separate named constants so they can be tuned
  independently later, but both default to the same value.
- Keep model_weight = 0.4 unchanged.

## What to build

1. One shared shrinkage function used by BOTH entry and exit. Remove the old
   probit-shift Wang code paths from the entry/exit pricing route (keep the
   old formula only inside the test file, as a reference for the regression
   test below).
2. Replace the two lambda config values with two k config values (entry_k,
   exit_k), including wherever they are loaded from config/env, with clear
   names and comments. Update every call site.
3. Property test (the real regression test), using a dense numpy sweep with
   no new dependencies:
   - for every k in a grid over [0, 1] and every p in a dense grid over
     (0, 1) (include values very close to 0 and 1):
       * p < 0.5  ->  p <= p' <= 0.5
       * p > 0.5  ->  0.5 <= p' <= p
       * p == 0.5 ->  p' == 0.5
       * k = 1 is the identity, k = 0 maps everything to 0.5
       * p' is non-decreasing in p (order preserved)
   - a characterization test containing an inline copy of the OLD Wang
     probit shift with lambda = -0.75, asserting it moves some inputs away
     from 0.5 (documents the bug), and that the new function never does.
4. Unit tests for the end-to-end entry and exit blend using the new
   mechanism.
5. Never weaken, skip, or delete an existing test to make it pass. If an
   existing test encodes the old Wang behavior, update it and explain why in
   scripts/loop/PROGRESS.md.

## Out of scope (do not touch)

- min_ev, position sizing / Kelly fraction
- the crypto brain pricing formula and the resolution-type router
- data/, scripts/backtest_crypto_brain.py, scripts/phase1_analysis.py,
  docs/reports/PHASE1_FINDINGS.md
- any network access, trading, wallet, or deployment code
- do not run git commit or git push; the loop script does that

## Definition of done

- Full existing suite passes (baseline was ~377 tests) plus the new tests.
- The monotonicity property test passes for entry_k and exit_k and across the
  full k grid.
- Entry and exit call the same function.
- No remaining references to wang_lambda / wang_base_lambda outside the
  historical-reference test (verify with grep and paste the grep result in
  scripts/loop/PROGRESS.md).
- scripts/loop/PROGRESS.md records the chosen k, how it was derived, and the statement
  that it is a conservative default, not a fitted calibration.
- Only then end your final message with the exact line: LOOP_DONE
