# Softmax versus Poisson score-change comparison

Source: local StatsBomb Open Data interval table (no network).
Input SHA256: `cd8275228c8207baff5a8f57d4dc9a1493b9a27f907880660299c5ad05408d4d`.
Input SHA256 covers canonical shared scoring/state columns before row exclusion (including fatigue_minutes when supplied), not diagnostic or red-card columns.
Whole-match 70/15/15 split, seed=42; reuses data.fit.split_matches.

| Split | Matches | Team intervals | Both scored excluded | Scored intervals |
|---|---:|---:|---:|---:|
| train | 161 | 5795 | 18 | 5777 |
| held_out | 34 | 1224 | 4 | 1220 |
| test | 35 | 1260 | 2 | 1258 |

Excluded 1 exhausted-substitution rows before splitting, matching the existing Poisson pipeline.
Both-score counts above are team-perspective rows, not independent physical intervals. Every both-score interval (including 2-1) is excluded from categorical training/scoring. A retained interval with multiple goals by one side belongs to that side's class.

Classes are (our goals only, opponent goals only, no goals). Poisson/toy use u=1-exp(-lambda_for), v=1-exp(-lambda_against); probabilities are [u(1-v), (1-u)v, (1-u)(1-v)] / (1-uv). All four models score exactly the same rows and event; no clipping of observed score differences. These are conditional categorical LLs, not the count LLs in REPORT.md, so their magnitudes are not comparable.

Selected softmax L2=100; held-out mean categorical LL=-0.489753.
L2 multiplies the summed likelihood; intercepts are unpenalized. No-goals is the zero-coefficient reference class. Training only; no train+held-out refit.

| L2 | Held-out categorical LL |
|---:|---:|
| 0.1 | -0.492906 |
| 1 | -0.492274 |
| 10 | -0.490995 |
| 100 | -0.489753 |
| 1000 | -0.491323 |
| 10000 | -0.492016 |

Poisson independently reproduces the existing count-LL selection: target=xg, L2=10, fatigue cutoffs=[40.0, 70.0]; held-out count LL=-0.519453. It fits all valid training rows, including both-score rows, with training-only xG calibration. The original target/L2/cutoff grid and criterion are preserved rather than retuned to favor the new metric. Softmax shares its selected fatigue cutoffs and full x(s,a), including the post-substitution fatigue reset. The constant uses retained training class frequencies. No saved Poisson parameters are changed.

| Model | Held-out mean categorical LL | Test mean categorical LL |
|---|---:|---:|
| constant | -0.492112 | -0.461140 |
| toy | -0.492395 | -0.461428 |
| poisson | -0.489226 | -0.461621 |
| softmax | -0.489753 | -0.461134 |

Conclusion: softmax beats Poisson (delta=+0.000487) and beats the constant (delta=+0.000006) on test. These are numerical LL comparisons; higher is better, with no significance claim. The near-zero difference from the constant gives no evidence of a useful generalization gain from changing model families.

## Coefficient interpretation

Each beta is a change in log[P(class)/P(no goals)] relative to BALANCED stance and man_adv=0, holding other features fixed. exp(beta) is an odds ratio, not a goal-rate multiplier or marginal class probability change.

| Feature | For log-odds | Against log-odds | Conditional association vs no goals |
|---|---:|---:|---|
| stance:DEFENSIVE | +0.094524 | +0.032274 | scoring odds higher; conceding odds higher |
| stance:ATTACKING | +0.015808 | +0.047079 | scoring odds higher; conceding odds higher |
| man:-1 | -0.012137 | +0.018202 | scoring odds lower; conceding odds higher |
| man:1 | +0.018427 | -0.011161 | scoring odds higher; conceding odds lower |

## Methods and limitations

COSE361 ML 6 p.33: train/held-out/test separation; p.35: frequency MLE and likelihood; p.72-74: multiclass logistic regression p(c|x)=exp(x beta_c)/sum_k exp(x beta_k). Maximize sum_i log p(y_i|x_i) - L2/2 sum_{j>0,c} beta_jc^2 using numpy Newton/backtracking. L2 is a zero-mean Gaussian prior/MAP (lecture 7). Bayes nets 3: Poisson factorizes conditionally independent scoring counts; softmax directly fits the joint categorical outcome without that factorization.

Only train fits coefficients/calibration/frequencies and candidate fatigue terciles. Held-out selects settings; test is scored once after all choices are frozen. Split IDs, trials and selected settings are stored in softmax_params.json. This is a new model-family comparison on an already reported test split, not a new independent confirmatory test set.

Stance proxy confounding is not solved by changing model families: observed formations/actions mix team strength, score/time response and selection effects. Score/time controls do not establish causal tactical effects. Fatigue is a discretized workload proxy; sparse manpower cells and tournament sampling limit generalization. Both-score exclusion changes the estimand to conditional outcomes and discards information; it is not an unconditional transition model. Both team perspectives and adjacent intervals are correlated. No uncertainty/significance estimate is claimed; small LL differences alone do not establish superiority.

Reproduce: `python -m soccer_coach.data.softmax_model` (local intervals.csv required).
