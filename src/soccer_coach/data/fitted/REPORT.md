# Data transition model fit

Source: StatsBomb Open Data (input table; see input_sha256)
Input SHA256: `cd8275228c8207baff5a8f57d4dc9a1493b9a27f907880660299c5ad05408d4d`
Input SHA256 covers canonical shared scoring/state columns before row exclusion (including fatigue_minutes when supplied), not diagnostic columns. Poisson metadata separately fingerprints transition red-card inputs.

| Split | Matches | Team intervals |
|---|---:|---:|
| train | 161 | 5795 |
| held_out | 34 | 1224 |
| test | 35 | 1260 |

Excluded 1 rows with a substitution after the ordinary allowance was exhausted; the shared MDP cannot represent that action.

Selected target=xg, L2=10.0, k=0.1, fatigue cutoffs=[40.0, 70.0].
Held-out goal LL=-0.519453; fatigue+red LL=-0.350862.
LL is per team-interval; goal LL sums for/against using actual goal counts.

| Target | Best held-out goal LL |
|---|---:|
| xg | -0.519453 |
| goals | -0.520299 |

## Ablation comparison

Mean goal log-likelihood (higher is better); regressions independently select target, L2 and fatigue cutoffs on the same held-out matches. Constants use train means.

| Model | Held-out | Test |
|---|---:|---:|
| constant | -0.523459 | -0.478057 |
| toy | -0.525507 | -0.479076 |
| data | -0.519453 | -0.478764 |
| state_only | -0.520303 | -0.480301 |

State-only: target=xg, L2=0.1, k=0.1, fatigue cutoffs=[40.0, 70.0]. Retains score, time, manpower and pre-action fatigue; removes stance/sub indicators and the substitution reset from goal features. Transition mechanics are unchanged.

Data minus constant test LL: -0.000708. A higher LL is better; this comparison does not establish statistical significance.

Reference: BALANCED, NONE, score=0, man=0, post-sub LOW, first half.
Intercept is a five-minute rate; other rows are exp(beta) multipliers.

Match bootstrap: B=200, seed=42; 95% percentile CIs for exp(beta). Both perspectives and adjacent intervals are resampled together, with replacement. Each refit fixes selected settings and recomputes train xG calibration. Small B gives unstable percentile endpoints; B=1 is only a pipeline smoke check.

| Feature | For | 95% CI (for) | Against | 95% CI (against) | Conditional association |
|---|---:|---|---:|---|---|
| intercept | 0.0548 | [0.0494, 0.0623] | 0.0552 | [0.0498, 0.0628] | baseline rate |
| stance:DEFENSIVE | 1.4241 | [1.1031, 1.7946] | 0.9945 | [0.8361, 1.1782] | attack higher; conceding lower |
| stance:ATTACKING | 1.1157 | [0.9204, 1.3909] | 0.8697 | [0.7415, 1.0206] | attack higher; conceding lower |
| sub:LIKE_FOR_LIKE | 1.0382 | [0.9001, 1.2052] | 1.1564 | [1.0143, 1.3417] | attack higher; conceding higher |
| sub:ATTACKING | 1.1086 | [0.9170, 1.3585] | 1.2212 | [0.9845, 1.5018] | attack higher; conceding higher |
| sub:DEFENSIVE | 1.1207 | [0.9368, 1.3754] | 1.1087 | [1.0140, 1.2504] | attack higher; conceding higher |
| score:-2 | 1.0995 | [0.8821, 1.3433] | 1.2834 | [0.9974, 1.5673] | attack higher; conceding higher |
| score:-1 | 1.1982 | [1.0554, 1.3499] | 1.1296 | [0.9641, 1.2924] | attack higher; conceding higher |
| score:1 | 1.1260 | [0.9596, 1.2837] | 1.2044 | [1.0647, 1.3593] | attack higher; conceding higher |
| score:2 | 1.2663 | [0.9782, 1.4979] | 1.1317 | [0.9180, 1.3634] | attack higher; conceding higher |
| man:-1 | 0.9041 | [0.8139, 1.0049] | 1.0436 | [0.9360, 1.1592] | attack lower; conceding higher |
| man:1 | 1.0519 | [0.9458, 1.1579] | 0.9303 | [0.8660, 1.0000] | attack higher; conceding lower |
| fatigue:MID | 1.3799 | [1.2293, 1.5460] | 1.3242 | [1.1923, 1.4973] | attack higher; conceding higher |
| fatigue:HIGH | 1.0015 | [0.8573, 1.2162] | 1.1583 | [0.9826, 1.3651] | attack higher; conceding higher |
| second_half | 1.0435 | [0.9140, 1.1475] | 1.0799 | [0.9457, 1.2148] | attack higher; conceding higher |

Coefficients whose 95% CI includes 1 (no resolved rate association):

- for: stance:ATTACKING, sub:LIKE_FOR_LIKE, sub:ATTACKING, sub:DEFENSIVE, score:-2, score:1, score:2, man:-1, man:1, fatigue:HIGH, second_half.
- against: stance:DEFENSIVE, stance:ATTACKING, sub:ATTACKING, score:-2, score:-1, score:2, man:-1, man:1, fatigue:HIGH, second_half.

Coefficients that cannot be presented as causal effects: stance:DEFENSIVE, stance:ATTACKING, sub:LIKE_FOR_LIKE, sub:ATTACKING, sub:DEFENSIVE, score:-2, score:-1, score:1, score:2, man:-1, man:1, fatigue:MID, fatigue:HIGH, second_half. This includes coefficients whose CI excludes 1: bootstrap uncertainty does not remove observational confounding, proxy error, L2 bias or model misspecification. Intercept is a descriptive baseline rate, not an intervention effect.

Football sanity checks: a man advantage should generally increase scoring and reduce conceding; a disadvantage should reverse those effects. Defensive stance would usually reduce both rates, attacking stance increase both; high fatigue would usually reduce attack and raise conceding. Coefficients that reverse these expectations, especially formation-change labels or post-sub workload, indicate confounding/sparse support. Score/time coefficients mix team quality, game response and exposure, so no unique causal sign is expected. Substitution labels likewise mix fresh legs and game context.

League expected reward at initial_state(), substitution cost 0.02:

| Policy | Expected reward |
|---|---:|
| optimal | 1.726521 |
| never_change | 1.327467 |
| habitual_subs | 1.262886 |
| chase_or_protect | 1.283008 |

Training fatigue pairs=5472; projected=0. Final fatigue snapshots are unobserved.
Frequency tables apply (count+k)/(N+3k), then mask impossible fatigue jumps and renormalize. At k=0 an entirely unseen cell uses uniform feasible support.

Policy rewards above are evaluated inside the fitted model, not on held-out matches. Optimization can exploit confounded or unsupported action coefficients.

## Methods and limitations

COSE361: Poisson MLE/quasi-likelihood and frequency MLE (ML 6 p.34-35,66-74); L2 Gaussian-prior MAP (lecture 7); Laplace smoothing (ML 6 p.36). Conditional independence factorizes T (Bayes nets 3 p.34-43); half-specific fatigue stationarity (HMM 4 p.28); backward induction (MDP 5 p.46-49).

Fits use training matches only. Whole-match 70/15/15 split preserves the loader's seed-42 training membership. Held-out actual-goal likelihood selects target, L2 and fatigue cutoffs; conditional fatigue+red likelihood selects k. The test split is evaluated once, after selection. Full grids and split IDs are stored in the saved parameter metadata.
The committed params.json, params_hybrid.json and softmax_params.json reuse the same 35-match test split. These are model-family comparisons on an already reported test split, not new independent confirmatory test sets.
Bootstrap intervals condition on the selected target, L2 and preprocessing cutoffs; they do not include hyperparameter-selection uncertainty or guarantee nominal coverage after regularization. Match resampling accounts for within-match dependence, but not repeated teams across matches. The ablation uses the same resampling seed and procedure; its CIs and selected settings are also stored in metadata.

Stance and substitutions are observational and confounded by team strength, score and time; score/time controls do not establish causal tactical effects. Fatigue is a workload proxy with arbitrary discretization; substitutions are aggregated to one action, and out-of-support fatigue changes are projected. Sparse man-advantage/action cells and tournament-only sampling limit generalization. Unexpected coefficient signs describe the sample, not coaching advice.

Outcomes uses toy's at-most-one-goal approximation, while evaluation uses the underlying Poisson count likelihood. Net red events are exclusive; equal simultaneous dismissals cancel. Goal/fatigue/red factors are assumed conditionally independent, not empirically proven so. Both team perspectives are correlated; no independence-based uncertainty estimates are claimed. Stoppage time is folded into the last interval of each half, so equal five-minute exposure is approximate.

Reproduce from a source checkout (numpy plus .[data,dev]):

```bash
python -m soccer_coach.data.statsbomb
python -m soccer_coach.data.fit
```
