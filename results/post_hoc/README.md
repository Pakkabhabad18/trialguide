# Post hoc analyses from saved outputs (15 Nov 2026)

These are analyses the proposal planned but the main runs did not report: the question budget sweep,
trial-level decisions, risk control at α = 2% and 10%, the risk-coverage curve and the checker's
calibration error. They were computed on 15 Nov, after the test run, from files already in `results/`, by

    python -m trialguide.eval.post_hoc --out results/post_hoc

No model was called. Nothing here changed the frozen system or its reported results. Files:
`budget_sweep.json`, `trial_level.json`, `risk_sweep.json`, `risk_coverage.png`.

## 1. Question budget sweep (test, 73 patients, 40% rule-targeted masking)

Budgets 0 to 3 are recovered exactly from the saved test run. The question chosen at turn k does not depend on
the budget, only the stopping does, and an answer re-checks only the rules of its own question. So at budget k
a rule has its final status from the budget-3 run if it belongs to one of the first k questions, and otherwise
the status the policy gives it before any question. The script checks this: at budget 3 it gives back every
saved final status (0 mismatched rules for each system), and the NDCG matches `results/test_run/asking.json`.
Budget 5 needs new model calls; it is run on Kaggle on the 24-patient subset of `results/t35_60pct/`.

B6 (abstain) is 0.731 and B1 (full note) 0.784.

| Budget | B7 NDCG@10 | B7 minus B6 [95% CI] | B4 | A1 (no inference) | A6 (no risk control) | B7 questions / patient |
|---|---|---|---|---|---|---|
| 0 | 0.726 | -0.004 [-0.027, +0.019] | 0.726 | 0.731 | 0.726 | 0.00 |
| 1 | 0.734 | +0.003 [-0.019, +0.026] | 0.731 | 0.732 | 0.734 | 1.00 |
| 2 | 0.735 | +0.005 [-0.018, +0.027] | 0.735 | 0.734 | 0.735 | 1.90 |
| 3 | 0.735 | +0.004 [-0.019, +0.027] | 0.733 | 0.735 | 0.734 | 2.66 |

- **Most of what asking adds comes from the first question.** B7 gains 0.008 NDCG from budget 0 to 1 and about
  0.001 more after that. Budget 2 and 3 are the same within a thousandth.
- **At budget 0, B7 is slightly below B6** (-0.004, CI includes 0): accepting inferences without asking anything
  does not help the ranking on its own. Questions bring it back to B6's level, no further.
- No budget moves any system beyond noise from B6, which matches the main result.

## 2. Trial-level decisions (test, 73 patients, 826 labelled patient-trial pairs, 263 of them eligible)

The main results report false-eligible and false-exclusion rates per rule, because per-trial decisions were not
saved. They can be derived from the saved final rule statuses: a trial is **ruled out** when a settled rule
excludes the patient (an inclusion rule not met or an exclusion rule met), which is exactly a TrialGPT score below
0. Against the expert trial labels (2 eligible, 1 excluded, 0 not relevant): false-exclusion = eligible trials ruled
out; false-eligible = ineligible trials (label 0 or 1) not ruled out; precision = share of eligible trials among
those not ruled out. Patient-level bootstrap 95% CIs.

| System | False-exclusion (eligible trials ruled out) | False-eligible (ineligible trials left in) | Precision of trials left in | Recall of eligible trials |
|---|---|---|---|---|
| B1 full note | 50.6% [43.5, 57.8] | 24.9% [20.4, 29.5] | 48.1% [42.8, 53.8] | 49.4% |
| B6 abstain | 54.0% [47.6, 60.5] | 37.7% [32.4, 43.1] | 36.3% [32.8, 39.9] | 46.0% |
| B2 every inference | 69.2% [63.4, 75.0] | 24.0% [19.7, 28.6] | 37.5% [32.0, 43.0] | 30.8% |
| B5 threshold 0.9 | 70.0% [64.6, 75.4] | 23.8% [19.5, 28.5] | 37.1% [31.8, 42.5] | 30.0% |
| **B7 TrialGuide** | 70.7% [64.8, 76.5] | 22.9% [18.7, 27.4] | 37.4% [31.6, 43.3] | 29.3% |
| B4 fixed order | 70.7% [64.8, 76.5] | 22.9% [18.7, 27.4] | 37.4% [31.6, 43.3] | 29.3% |
| A1 no inference | 54.4% [47.9, 60.9] | 35.9% [30.6, 41.4] | 37.3% [33.5, 41.0] | 45.6% |
| A6 no risk control | 70.3% [64.4, 76.2] | 23.1% [18.9, 27.6] | 37.5% [31.9, 43.1] | 29.7% |
| B3 ask everything | 71.1% [65.3, 76.8] | 22.9% [18.7, 27.4] | 37.1% [31.3, 43.0] | 28.9% |

- **Inference trades missed trials for fewer wrong ones.** Every system that infers rules out far more eligible
  trials than B6 (B7 70.7% against 54.0%) and leaves in fewer ineligible ones (22.9% against 37.7%). The precision
  of what is left in hardly changes (36% to 37%), so the net effect on the ranking is close to zero, as NDCG showed.
- **The cause is inference toward exclusion.** The policy accepts every inference that pushes a patient out of a
  trial, because it cannot be harmful in the proposal's sense (decision D15). At trial level they often
  contradict the experts' "eligible" label, and they cost eligible trials. A1 (no inference, questions only)
  stays at B6's level. Risk control does not change this: it acts only on inferences toward eligibility.
- **Even the full note rules out half of the eligible trials** (B1 50.6%). The checker with TrialGPT's score is
  stricter than the experts' trial labels, so part of this is the checker and scoring, not masking.
- This was not visible in the rule-level rates and is a limitation worth stating: TrialGuide controls the harmful
  direction (wrongly eligible) but not the costly one (wrongly excluded).

## 3. Risk control at α = 2%, 5% and 10%, and the risk-coverage curve

The cluster kept only totals for its expert-labelled checks, so per-threshold results use the Kaggle re-run of
the same frozen checker on the 26 calibration and 26 test patients (`results/resplits/`, 501 and 496 rules).
Both splits come from the same environment there. On Kaggle λ̂ at 5% is 0.562, not the cluster's 0.766 (see
`results/resplits/README.md`).

| α | λ̂ (Kaggle) | Accepted inferences on test | Harmful | Harmful rate on test [95% CI] | Inference coverage | Useful coverage |
|---|---|---|---|---|---|---|
| 2% | none accepted (not certifiable) | 21 | 0 | 0.0% | 5.3% [2.8, 8.2] | 1.3% [0.3, 2.3] |
| 5% | 0.562 | 49 | 13 | 4.1% [1.5, 7.4] | 12.3% [7.7, 17.7] | 5.0% [2.7, 8.0] |
| 10% | 0.562 | 49 | 13 | 4.1% [1.5, 7.4] | 12.3% [7.7, 17.7] | 5.0% [2.7, 8.0] |

On the cluster's calibration curve (`results/dev_run/calibration.json`): α = 2% is not certifiable, α = 5% gives
0.766 (the frozen value) and α = 10% gives 0.562, the smallest candidate, which accepts every inference on the
calibration patients. The cluster's per-rule test checks were not saved, so its test rate at 0.562 cannot be
computed here; at threshold 0 (B2) it was 4.1% [1.4, 7.6] (`results/test_run/risk_test.json`).

- **α = 2% cannot be certified with 26 calibration patients.** The conformal bound adds 1/(n+1) = 3.7% before any
  error, so the only safe choice is to accept no inference toward eligibility. The 21 accepted inferences at
  that setting are all toward exclusion.
- **At 5% and 10% the threshold reaches its floor.** With this few patients and this few permissive inferences,
  even accepting all of them keeps the calibration bound under 5% on Kaggle, so α = 5% and 10% give the same
  threshold. Risk control barely binds, as the verdicts README already says for H2.

![Risk vs coverage on test](risk_coverage.png)

The curve shows every threshold on the test split: coverage rises from 5.3% to 13.1% of the unsettled rules, and
the harmful rate from 0% to 4.3%. It stays under 5% at every threshold on these 26 patients.

## 4. Calibration error of the checker's confidence (Kaggle checks, expert-labelled rules)

| Split | Rules | Agreement with the expert status | Mean confidence | ECE, all rules | Rules decided (met / not met) | Accuracy of decided rules | ECE, decided rules |
|---|---|---|---|---|---|---|---|
| Calibration | 501 | 38.7% | 0.86 | 0.49 | 171 | 56.7% | 0.34 |
| Test | 496 | 35.5% | 0.86 | 0.51 | 151 | 53.0% | 0.37 |

The checker's confidence is its probability of the status it chose. Against the experts it is badly calibrated:
it is about 86% confident on average but agrees with the expert status about 37% of the time. Part of the gap is
by design, since the experts read the full note and the checker reads the masked one, so "not enough information"
on a hidden fact counts as a disagreement. Even on the rules it decides (met or not met) it is right 53% to 57% of the
time, while most of those decisions carry a confidence above 0.9. This is why the threshold is calibrated with conformal risk control on held-out patients
instead of being read as a probability.

## Limits

- All of this is post hoc: computed after the test run, on the frozen outputs. It does not replace any result.
- The trial-level definitions are ours (a trial is ruled out when its score is below 0); the proposal named the
  metrics but not this rule.
- Section 3 and 4 use the Kaggle checks, which differ slightly from the cluster's (λ̂ 0.562 against 0.766).
