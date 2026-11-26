# Prior-anchored hybrid transition model fit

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
Held-out goal LL=-0.519442; fatigue+red LL=-0.350862.
LL is per team-interval; goal LL sums for/against using actual goal counts.

| Target | Best held-out goal LL |
|---|---:|
| xg | -0.519442 |
| goals | -0.520814 |

## Ablation comparison

Mean goal log-likelihood (higher is better); regressions independently select target, L2 and fatigue cutoffs on the same held-out matches. Constants use train means.

| Model | Held-out | Test |
|---|---:|---:|
| constant | -0.523459 | -0.478057 |
| toy | -0.525507 | -0.479076 |
| data | -0.519453 | -0.478764 |
| state_only | -0.520303 | -0.480301 |
| hybrid | -0.519442 | -0.478206 |

State-only: target=xg, L2=0.1, k=0.1, fatigue cutoffs=[40.0, 70.0]. Retains score, time, manpower and pre-action fatigue; removes stance/sub indicators and the substitution reset from goal features. Transition mechanics are unchanged.

## Toy-centred Gaussian prior (MAP)

Selected alpha_prior=10.0; held-out candidate grid=[0.0, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0]. This precision multiplies the SUM training likelihood, not its mean. All models fit train only; target, fatigue cutoffs and prior precision are selected using held-out actual-goal LL. Test scores are final comparisons only.

Objective: log likelihood - (alpha_prior/2) * sum_{j != intercept}(w_j - mu_j)^2. mu uses log toy stance/sub multipliers relative to BALANCED/NONE; all other means are zero. The intercept has a flat prior, as in the original data model. The sub prior covers only the direct multiplier; fatigue reset is already in x(s,a). Unused action columns keep their prior means when alpha_prior>0. At alpha_prior=0 this is MLE; mu=0 reproduces the old L2 path.

COSE361 ML 6 p.35-36: MLE versus MAP and smoothing; Deep Learning 7: L2 is a Gaussian prior; ML 6 p.33: held-out hyperparameter selection. Sparse effects stay closer to the prior, while well-supported coefficients respond more to likelihood. The same precision also shrinks state coefficients toward zero, not toy values. Bayes Net 3: observational conditional probabilities are not causal effects. Anchoring encodes toy assumptions; it does not remove confounding.

| Feature | Toy for | Toy against | Data for | Data against | Hybrid for | Hybrid against |
|---|---:|---:|---:|---:|---:|---:|
| stance:DEFENSIVE | 0.5500 | 0.7500 | 1.4241 | 0.9945 | 1.1553 | 0.8909 |
| stance:ATTACKING | 1.3500 | 1.5500 | 1.1157 | 0.8697 | 1.2133 | 1.0112 |
| sub:LIKE_FOR_LIKE | 1.0000 | 1.0000 | 1.0382 | 1.1564 | 1.0371 | 1.1594 |
| sub:ATTACKING | 1.1000 | 1.1500 | 1.1086 | 1.2212 | 1.1717 | 1.3263 |
| sub:DEFENSIVE | 0.8500 | 0.9000 | 1.1207 | 1.1087 | 0.9972 | 1.0278 |

Hybrid minus data test LL: +0.000558; hybrid minus constant: -0.000149. These differences do not establish statistical significance or policy transfer.

Jointly refitted coefficients need not lie between toy and data because features are correlated. A finite prior also does not force football-consistent signs: compare the defensive scoring multiplier to 1 in the table.

Coefficient table, conditional bootstrap CIs and policy rewards below refer to hybrid. Baseline data/state_only select their own settings on the same split, stored under data_reference/ablation. Confidence intervals keep the toy prior fixed.

Data minus constant test LL: -0.000708. A higher LL is better; this comparison does not establish statistical significance.

Reference: BALANCED, NONE, score=0, man=0, post-sub LOW, first half.
Intercept is a five-minute rate; other rows are exp(beta) multipliers.

Match bootstrap: B=200, seed=42; 95% percentile CIs for exp(beta). Both perspectives and adjacent intervals are resampled together, with replacement. Each refit fixes selected settings and recomputes train xG calibration. Small B gives unstable percentile endpoints; B=1 is only a pipeline smoke check.

| Feature | For | 95% CI (for) | Against | 95% CI (against) | Conditional association |
|---|---:|---|---:|---|---|
| intercept | 0.0549 | [0.0495, 0.0623] | 0.0552 | [0.0497, 0.0627] | baseline rate |
| stance:DEFENSIVE | 1.1553 | [0.8469, 1.5085] | 0.8909 | [0.7449, 1.0659] | attack higher; conceding lower |
| stance:ATTACKING | 1.2133 | [1.0101, 1.4986] | 1.0112 | [0.8747, 1.2053] | attack higher; conceding higher |
| sub:LIKE_FOR_LIKE | 1.0371 | [0.8991, 1.2018] | 1.1594 | [1.0166, 1.3455] | attack higher; conceding higher |
| sub:ATTACKING | 1.1717 | [0.9750, 1.4293] | 1.3263 | [1.0766, 1.6218] | attack higher; conceding higher |
| sub:DEFENSIVE | 0.9972 | [0.8258, 1.2365] | 1.0278 | [0.9398, 1.1675] | attack lower; conceding higher |
| score:-2 | 1.1106 | [0.8905, 1.3554] | 1.2753 | [0.9840, 1.5573] | attack higher; conceding higher |
| score:-1 | 1.1951 | [1.0518, 1.3494] | 1.1216 | [0.9553, 1.2859] | attack higher; conceding higher |
| score:1 | 1.1294 | [0.9658, 1.2883] | 1.2092 | [1.0686, 1.3648] | attack higher; conceding higher |
| score:2 | 1.2789 | [0.9824, 1.5311] | 1.1409 | [0.9266, 1.3754] | attack higher; conceding higher |
| man:-1 | 0.9242 | [0.8473, 1.0059] | 1.0558 | [0.9376, 1.1851] | attack lower; conceding higher |
| man:1 | 1.0505 | [0.9449, 1.1568] | 0.9306 | [0.8665, 1.0000] | attack higher; conceding lower |
| fatigue:MID | 1.3770 | [1.2258, 1.5432] | 1.3264 | [1.1974, 1.4998] | attack higher; conceding higher |
| fatigue:HIGH | 1.0025 | [0.8581, 1.2184] | 1.1605 | [0.9840, 1.3641] | attack higher; conceding higher |
| second_half | 1.0504 | [0.9174, 1.1567] | 1.0715 | [0.9371, 1.2061] | attack higher; conceding higher |

Coefficients whose 95% CI includes 1 (no resolved rate association):

- for: stance:DEFENSIVE, sub:LIKE_FOR_LIKE, sub:ATTACKING, sub:DEFENSIVE, score:-2, score:1, score:2, man:-1, man:1, fatigue:HIGH, second_half.
- against: stance:DEFENSIVE, stance:ATTACKING, sub:DEFENSIVE, score:-2, score:-1, score:2, man:-1, man:1, fatigue:HIGH, second_half.

Coefficients that cannot be presented as causal effects: stance:DEFENSIVE, stance:ATTACKING, sub:LIKE_FOR_LIKE, sub:ATTACKING, sub:DEFENSIVE, score:-2, score:-1, score:1, score:2, man:-1, man:1, fatigue:MID, fatigue:HIGH, second_half. This includes coefficients whose CI excludes 1: bootstrap uncertainty does not remove observational confounding, proxy error, L2 bias or model misspecification. Intercept is a descriptive baseline rate, not an intervention effect.

Football sanity checks: a man advantage should generally increase scoring and reduce conceding; a disadvantage should reverse those effects. Defensive stance would usually reduce both rates, attacking stance increase both; high fatigue would usually reduce attack and raise conceding. Coefficients that reverse these expectations, especially formation-change labels or post-sub workload, indicate confounding/sparse support. Score/time coefficients mix team quality, game response and exposure, so no unique causal sign is expected. Substitution labels likewise mix fresh legs and game context.

League expected reward at initial_state(), substitution cost 0.02:

| Policy | Expected reward |
|---|---:|
| optimal | 1.592965 |
| never_change | 1.333345 |
| habitual_subs | 1.268373 |
| chase_or_protect | 1.299690 |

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
python -m soccer_coach.data.fit --prior toy
```
