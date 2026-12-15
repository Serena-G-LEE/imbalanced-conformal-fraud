# imbalanced-conformal-fraud

Class-conditional (Mondrian) conformal prediction for triage in extremely imbalanced fraud detection.

Fraud models are usually evaluated by ranking quality (PR-AUC, ROC-AUC), but a deployed system has to
answer a different question for every transaction: approve it, block it, or spend a human reviewer on
it. This repository converts that decision into a calibrated prediction-set problem. A
gradient-boosted fraud model (XGBoost / LightGBM) is wrapped in split conformal prediction, every
transaction receives a set over `{legitimate (0), fraud (1)}`, and three calibration schemes are
compared on their fraud coverage and on the size of the manual review queue they imply: pooled
standard split CP, class-conditional (Mondrian) CP, and class-conditional *adaptive* CP (ACI).

The central claim the code is built to test: under extreme imbalance (0.172 % positives in ULB, ≈3.5 %
in IEEE-CIS) a pooled split keeps *marginal* coverage at `1 − α` while its *fraud* coverage collapses,
because the pooled quantile is dominated by the legitimate class; a Mondrian split restores the
class-conditional guarantee `P(Y ∈ C(X) | Y = y) ≥ 1 − α` and thereby makes the review workload a
measured quantity at a chosen coverage level instead of a by-product of threshold tuning. The second
claim is that this guarantee is only as good as the window it was calibrated in: on a chronological
test stream the score distribution moves, a static Mondrian split under-covers the minority class by
three to four points, and letting the two class-conditional levels move online (ACI) closes all but 0.2
of a percentage point of that gap — at a review cost that is measured rather than assumed
(see the [stage-3 results](#results-5-seed-stage-3-at-alpha--005)).

---

## Highlights

- **Three calibration schemes, one interface.** `StandardSplitCP`, `MondrianCP` and
  `AdaptiveMondrianCP` share the same finite-sample corrected quantile and differ only in how
  calibration scores are stratified and whether the level is allowed to move online.
- **Triage as a first-class output.** Prediction sets are mapped onto four operational outcomes:
  `{0}` auto-approve, `{1}` auto-decline, `{0,1}` manual review, `{}` reject / fall back.
- **Leakage-free protocol.** Chronological `train / calibration / test` split, preprocessing fit on the
  training block only, model never sees the calibration or test window.
- **A causal adaptive scheme.** Stage 3 updates one miscoverage level per class from labels that arrive
  *after* the set was formed, so the drift-tracking correction never uses information a deployed
  system would not have at decision time.
- **Seeded multi-run reporting.** Every `(model, method, alpha)` cell is reported as mean ± standard
  deviation over five seeds, with per-seed CSVs kept for auditing.
- **Three-stage protocol.** Stage 2 compares class re-weighting (`scale_pos_weight`) against post-hoc
  probability calibration (Platt / isotonic) on a leakage-free `prob_cal` split; stage 3 adds the
  adaptive level and separates the older and newer half of the test stream, so a coverage loss from
  temporal drift is attributable to *when* it happened.
- **Stage 3 is measured, not asserted.** Class-conditional ACI lifts IEEE-CIS fraud coverage from
  90.5 % – 92.4 % to 94.8 % (95.0 % in the newer half of the stream) for 12.9 – 17.2 points of extra
  review queue, and on ULB — where nothing drifts — it spends the over-coverage instead and cuts
  LightGBM's queue from 22.9 % to 13.8 %.
- **Lightweight tests.** The conformal layer is unit tested with `numpy` and `unittest` only, so the
  mathematics can be verified without the boosters installed.

## Overview

### Why a tuned threshold is not enough

The standard recipe — pick the decision threshold that reaches a target recall on a validation set —
has three problems in an imbalanced setting:

1. **No finite-sample guarantee.** The threshold is a point estimate; the recall it produces on the
   next time window is a random variable with no controlled tail.
2. **It hides ambiguity.** When several thousand transactions sit in the 0.4–0.6 score band, a
   threshold must send all of them to one side. There is no way to say "these need a human".
3. **It has to be re-tuned.** Any shift in the score distribution invalidates the previous cut-off, and
   the tuning is done on data that is then also used for reporting.

### What conformal prediction adds

Split conformal prediction replaces the hand-tuned threshold with a quantile of held-out
nonconformity scores and obtains a distribution-free, finite-sample guarantee under exchangeability:

```
P(Y ∈ C(X)) ≥ 1 − α
```

`α` is chosen by the business (e.g. `α = 0.05` means "at most 5 % of frauds may fall outside the
decision rule"), not by the model.

### Why the guarantee has to be class-conditional

The guarantee above is marginal: it averages over both classes. With 0.172 % positives the pooled
calibration quantile is almost entirely determined by the legitimate class, and the fraud
nonconformity scores sit far in the tail of that pooled distribution — they are excluded from the
prediction set even though marginal coverage looks healthy. Class-conditional (Mondrian) calibration
fits one quantile per label stratum,

```
P(Y ∈ C(X) | Y = y) ≥ 1 − α     for every y ∈ {0, 1}
```

at the price of wider sets, i.e. a larger `{0, 1}` review queue. Measuring that price is the point of
this repository.

## Method

**Nonconformity score** (probability of the wrong label):

```
s(x, y) = 1 − p̂(y | x),      p̂(0 | x) = 1 − p̂(1 | x)
```

**Finite-sample corrected quantile** over a stratum of `n` calibration scores:

```
q = s₍ₖ₎,      k = ⌈(n + 1)(1 − α)⌉,      q = 1.0  if k > n  (upper clip)
```

**Prediction set:**

```
C(x) = { y ∈ {0, 1} : s(x, y) ≤ q_y }
```

`q₀ = q₁` for the pooled split, separate `q₀`, `q₁` for the Mondrian split. An empty calibration
stratum (no fraud in the calibration window) falls back to `q_y = 1.0`: the label is never excluded and
every affected transaction is at least reviewed, and the fallback is visible in the output
(`n_cal_fraud = 0`, `min_prob_positive_for_fraud = 0`).

Implementation notes:

- ties are resolved by the observed order statistic (no randomisation), which preserves the coverage
  guarantee and keeps every run deterministic;
- the classifier is fit on the earliest block only, so calibration and test probabilities are strictly
  out of sample;
- `src/metrics.py` implements PR-AUC and ROC-AUC with `numpy` alone, so reported numbers do not depend
  on a scikit-learn version.

### Stage 3: the level becomes a sequence

Both schemes above calibrate once and then freeze. On a chronological split that is exactly the
assumption a fraud stream breaks: the quantile of the legitimate stratum in the *calibration* window is
not the quantile of the *test* window three weeks later, so `1 − α` is met on average over the
calibration block and missed on the block that matters. Class-conditional adaptive conformal inference
(ACI, Gibbs & Candès 2021) replaces the constant level with a sequence that reacts to its own errors,

```
α_{t+1, c} = α_{t, c} + γ (α − err_t)      for c = Y_t
α_{t+1, c'} = α_{t, c'}                    for c' ≠ Y_t
err_t = 1{ Y_t ∉ C_t(X_t) }
```

and forms the set at step `t` from the two class-conditional quantiles at their *current* levels,

```
C_t = { c ∈ {0, 1} : s(x_t, c) ≤ q_c(α_{t, c}) }
```

Three design choices carry the meaning of the method:

- **Only the observed class moves.** A miscoverage of the fraud quantile says nothing about how the
  legitimate quantile should be relaxed. Moving both levels on every event would let the majority
  class — which supplies almost every label — erase the correction the minority class needs.
- **The update is causal.** `Y_t` is consumed strictly after `C_t` has been emitted. In production the
  label of transaction `t` is a chargeback that arrives weeks later, which is the same order with a
  known delay; a set that used its own label would look perfect and be worthless.
- **The level is projected onto `[1e-4, 1 − 1e-4]`.** The quantile query needs a level strictly inside
  `(0, 1)`; the two ends mean "include the class for every transaction" and "keep only the most
  confident transactions". `γ` is the step size: a level can travel the whole `[0, 1]` range in about
  `1/γ` updates of one class, which is the resolution at which a shift can be followed. It is exposed
  as `aci_gamma` in the config and `--aci-gamma` on the command line.

What the guarantee becomes: for a class with enough labels in the stream, the long-run average error
rate of that class converges to `α`, so `1 − α` is recovered over the stream rather than assumed for
every transaction. With `α = 0.05` and `γ = 0.005` the fraud level moves by at most 0.05 % per observed
fraud, and the queue widens only where the errors actually accumulate.

## Project Structure

```
imbalanced-conformal-fraud
├── configs
│   ├── ulb.yaml                 # ULB paths, chronological split, seeds, alpha grid, model params
│   ├── ieee_cis.yaml            # IEEE-CIS config (transaction + identity join), same schema
│   ├── ulb_ablation.yaml        # stage-2 sweep: weighted / unweighted x none / platt / isotonic
│   ├── ieee_cis_ablation.yaml   # stage-2 sweep on IEEE-CIS, same schema
│   ├── ulb_stage3.yaml          # stage 3: standard vs mondrian vs adaptive_mondrian, unweighted_raw
│   └── ieee_cis_stage3.yaml     # stage 3 on IEEE-CIS, same schema
├── src
│   ├── __init__.py              # package metadata
│   ├── conformal.py             # StandardSplitCP, MondrianCP, AdaptiveMondrianCP, quantile helpers
│   ├── data.py                  # chronological split (+ optional prob_cal block); ULB and IEEE-CIS loaders
│   ├── metrics.py               # PR-AUC, ROC-AUC, Brier, ECE, coverage / triage metrics, half-stream report, CSV IO
│   ├── models.py                # XGBoost / LightGBM + Platt and isotonic calibrators
│   ├── utils.py                 # seeding, YAML config loading, output directories
│   └── visualize.py             # alpha trade-off figures (per scheme, per ablation arm, stage-3 comparison)
├── tests
│   ├── test_conformal.py        # quantile, four set types, class-conditional coverage (numpy only)
│   ├── test_stage3_aci.py       # ACI: causality, class-conditional update, drift recovery (numpy only)
│   ├── test_metrics.py          # PR-AUC / ROC-AUC vs. brute force, coverage accounting
│   ├── test_calibration.py      # Brier, ECE, Platt / isotonic, prob_cal split, leakage guards
│   ├── test_outputs.py          # dataset-prefixed metric filenames
│   └── test_data.py             # temporal split arithmetic, chronological ordering
├── results                      # committed stage summaries (see Results archive); raw runs stay ignored
├── figures                      # the three PNGs embedded below, redrawn by scripts/make_figures.py
├── scripts
│   └── make_figures.py          # results/*.csv -> figures/*.png; no training, no datasets
├── run_experiment.py            # CLI: models × seeds × methods × alphas -> CSVs + figures
├── requirements.txt
├── CONTRIBUTING.md              # branching strategy, commit conventions, reproducibility rules
└── README.md
```

Execution flow: `run_experiment.py` reads `configs/<dataset>.yaml`, builds a `SplitDataset` through
`src.data`, trains each configured model per seed with `src.models`, calibrates the configured CP
variants with `src.conformal` (the adaptive one consumes the test labels in time order), scores the
test block, and writes the tables from `src.metrics` and the figures from `src.visualize`.

## Getting Started

### 1. Installation

```bash
git clone https://github.com/Serena-G-LEE/imbalanced-conformal-fraud.git
cd imbalanced-conformal-fraud
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

On Windows PowerShell the same steps, with the interpreter and activation name the platform uses:

```powershell
py -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Python 3.9+ is required. The conformal layer and its tests need only `numpy`; `pandas`, `PyYAML`,
`matplotlib`, `xgboost` and `lightgbm` are needed for the full pipeline. `scikit-learn` is installed as
well because `XGBClassifier` / `LGBMClassifier` refuse to run without it — it is not used by the
conformal or calibration code, which stay numpy-only.

### 2. Prepare Datasets

Data files are not committed (see `.gitignore`); download them into `data/`.

**ULB — Credit Card Fraud Detection (primary).** 284,807 European card transactions over two days, 492
frauds (**0.172 %**). Features are `Time`, 28 anonymised PCA components (`V1..V28`) and `Amount`.

```bash
mkdir -p data/ulb
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/ulb --unzip
```

Alternatively download `creditcard.csv` manually from
<https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud>. Expected file:
`data/ulb/creditcard.csv`.

**IEEE-CIS Fraud Detection (extension).** 590,540 transactions (**≈3.5 %** fraud) with transaction and
identity tables, a richer feature set (card, address, device, Vesta aggregates) and a real time axis
(`TransactionDT`).

```bash
mkdir -p data/ieee_cis
kaggle competitions download -c ieee-fraud-detection -p data/ieee_cis --unzip
```

Expected files: `data/ieee_cis/train_transaction.csv` and `data/ieee_cis/train_identity.csv` (downloading
requires accepting the competition rules on Kaggle). The identity table is optional — the loader warns
and continues with transaction features only when it is absent.

| Dataset | Transactions | Fraud rate | Features used | Time column |
| --- | --- | --- | --- | --- |
| ULB | 284,807 | 0.172 % | 30 (`V1..V28`, log1p `Amount`) | `Time` |
| IEEE-CIS | 590,540 | ≈3.5 % | numeric + frequency-encoded categoricals | `TransactionDT` |

### 3. Run Experiments

```bash
# stage 1, default grid: 2 models × 5 seeds × 2 methods × 4 alphas
python run_experiment.py --dataset ulb --data-path data/ulb/creditcard.csv
python run_experiment.py --dataset ieee_cis --data-path data/ieee_cis

# a smaller sweep (one model, two seeds, two alphas)
python run_experiment.py --dataset ulb --data-path data/ulb/creditcard.csv --models xgboost --seeds 42 43 --alphas 0.05 0.10
python run_experiment.py --dataset ieee_cis --data-path data/ieee_cis --models xgboost --seeds 42 43 --alphas 0.05 0.10

# headless run without figures
python run_experiment.py --dataset ulb --data-path data/ulb/creditcard.csv --no-figures
python run_experiment.py --dataset ieee_cis --data-path data/ieee_cis --no-figures
```

Every command in this README is a single line on purpose: it pastes unchanged into a POSIX shell and
into Windows PowerShell, where a trailing `\` is not a line continuation.

| Flag | Default | Description |
| --- | --- | --- |
| `--dataset` | `ulb` | `ulb` or `ieee_cis` |
| `--config` | `configs/<dataset>.yaml` | experiment config |
| `--data-path` | from config | ULB: path to `creditcard.csv`; IEEE-CIS: directory holding the CSVs |
| `--output-dir` | `results` | root output directory |
| `--models` | all in config | subset of configured model names **or variant labels** |
| `--seeds` | `42 43 44 45 46` | random seeds |
| `--alphas` | `0.01 0.03 0.05 0.10` | target miscoverage levels |
| `--aci-gamma` | from config (`0.005`) | step size of the adaptive Mondrian (ACI) level update |
| `--no-figures` | off | skip PNG generation |

Config keys (both datasets share one schema):

```yaml
data:
  path: data/ulb/creditcard.csv     # or dir_path / transaction_file / identity_file for IEEE-CIS
  time_column: Time
  label_column: Class
  splits: {train: 0.60, calibration: 0.20, test: 0.20}
models:
  - name: xgboost
    scale_pos_weight: auto          # negatives / positives in the training block
    calibrator: none                # none | platt | isotonic
    variant: weighted_raw           # ablation label; defaults to weighted_<calibrator>
    params: {n_estimators: 400, max_depth: 4, learning_rate: 0.05}
  - name: xgboost
    scale_pos_weight: 1.0           # no re-weighting
    calibrator: platt
    variant: unweighted_platt
experiment:
  seeds: [42, 43, 44, 45, 46]
  alpha_grid: [0.01, 0.03, 0.05, 0.10]
  methods: [standard, mondrian]     # stage 3 adds adaptive_mondrian
  aci_gamma: 0.005                 # step size of the adaptive level update
  output_dir: results
```

`data.prob_cal_fraction` (default `0.15`) is only used when at least one model declares
`calibrator: platt|isotonic`; it is described in the next section.

### 4. Stage-2 calibration ablation

The base run answers "which calibration scheme keeps fraud coverage at the nominal level". It leaves open a
second question: *is the review queue as large as it is because the model's probabilities are on the wrong
scale?* `scale_pos_weight: auto` multiplies the positive class by `negatives / positives` (≈ 578 on ULB),
which minimises a re-weighted likelihood and pushes every predicted probability far above the true fraud
rate. The ablation crosses that choice with post-hoc probability calibration:

```bash
# ULB: 2 boosters x 5 arms x 5 seeds x 2 schemes x 4 alphas
python run_experiment.py --dataset ulb --config configs/ulb_ablation.yaml
# IEEE-CIS: 2 boosters x 5 arms x 5 seeds x 2 schemes x 4 alphas
python run_experiment.py --dataset ieee_cis --config configs/ieee_cis_ablation.yaml

# quick look: two arms, two seeds, no figures (10 arms x 600 trees is a long run on CPU)
python run_experiment.py --dataset ulb --config configs/ulb_ablation.yaml --models unweighted_raw unweighted_platt --seeds 42 43 --no-figures
python run_experiment.py --dataset ieee_cis --config configs/ieee_cis_ablation.yaml --models unweighted_raw unweighted_platt --seeds 42 43 --no-figures

# only the re-weighting question, all seeds
python run_experiment.py --dataset ulb --config configs/ulb_ablation.yaml --models weighted_raw unweighted_raw
python run_experiment.py --dataset ieee_cis --config configs/ieee_cis_ablation.yaml --models weighted_raw unweighted_raw
```

Arms in both ablation configs (`weighted_raw`, `unweighted_raw`, `unweighted_platt`,
`unweighted_isotonic`, `weighted_platt`):

| Variant | `scale_pos_weight` | `calibrator` | What it isolates |
| --- | --- | --- | --- |
| `weighted_raw` | `auto` | `none` | the stage-1 default: inflated odds, no repair |
| `unweighted_raw` | `1.0` | `none` | the cost of re-weighting, as seen by the score |
| `unweighted_platt` | `1.0` | `platt` | effect of a parametric recalibration on an already-sane score |
| `unweighted_isotonic` | `1.0` | `isotonic` | same, with a flexible (tie-producing) map |
| `weighted_platt` | `auto` | `platt` | repairing the inflated score after the fact |

**Leakage-free `prob_cal` split.** A calibrator is a fitted model, so it may not see the conformal
calibration scores either. When any arm declares a calibrator, the most recent `data.prob_cal_fraction`
(15 %) of the *training* window is carved out as `prob_cal`:

```
train_fit (oldest 85 % of the train block)  ->  booster fit
train_fit .. prob_cal (15 %)               ->  Platt / isotonic fit
calibration (20 %, untouched)              ->  conformal quantiles only
test (newest 20 %)                         ->  every reported number
```

Every arm is fit on the same `train_fit` rows and scored on the same `calibration` / `test` rows, so the
comparison is about re-weighting and calibration, not about how much data each arm saw. The stage-1
configs have no calibrator and keep the original three-block split unchanged.

**How to read it.** Two effects have to be separated, and one of them is structural:

- *Probability quality.* `brier` and `ece` are computed on the test block from the scores the conformal
  layer uses (`brier_raw` / `ece_raw` from the booster output). `weighted_raw` should sit well above
  `*_platt` on both; a Platt fit on the inflated score recovers the true scale, and the isotonic map
  recovers it non-parametrically.
- *Review queue.* `triage_rate` for **Mondrian** CP cannot move under a strictly increasing
  recalibration: each class-conditional threshold is a quantile of one monotone function of `p` per
  stratum, so the threshold moves with the scores and every membership test keeps its answer. This is
  asserted in `tests/test_calibration.py`. Pooled **standard** CP is the exception — its single
  threshold is a quantile of a vector that mixes `p` (legitimate scores) with `1 - p` (fraud scores), so
  a non-linear map reorders it, and its sets (mostly its `empty_rate`) do move. An isotonic fit can also
  move Mondrian sets slightly, because its plateaus create ties that widen the sets.

So the honest reading is: if a `weighted_*` model has a large review queue and its `*_platt` twin has the
same queue with a much lower Brier/ECE, the queue was **not** a probability-scale problem — it is the
model fit (the ranking) that the re-weighting changed, and recalibration alone cannot buy back review
capacity. That is exactly the negative control the stage-2 experiment is for.

The residual coverage shortfall that stage 2 measured on IEEE-CIS (both classes a few points below
nominal) is what stage 3 addresses with adaptive levels; see
[Stage 3: Adaptive Mondrian CP](#stage-3-adaptive-mondrian-cp-aci).

## Results: 5-seed Stage-2 ablation at `alpha = 0.05`

The two tables below are the `alpha = 0.05` slice (nominal 95 % coverage) of the stage-2 runs driven by
`configs/ulb_ablation.yaml` and `configs/ieee_cis_ablation.yaml`: ten arms, five seeds (`42–46`) per
cell, every number computed on the newest 20 % test block of a chronological split. Values are the mean
over the five seeds, rounded to three significant figures; the seed standard deviation of every column
sits in the corresponding `*_summary_metrics.csv`.

The per-run artifacts stay out of git — the per-seed CSVs, `run_metadata.json` and the matplotlib
trade-off figures are regenerated by the commands in this section — but the seed-averaged summaries are
committed under [`results/`](#results-archive). `results/ulb_stage2_summary_metrics.csv` and
`results/ieee_cis_stage2_summary_metrics.csv` are exactly the tables below, and every number in this
section was cross-checked against them. [`scripts/make_figures.py`](scripts/make_figures.py) redraws the
figures in [`figures/`](figures) from those same files, so a picture cannot drift from a table.

![Pooled and Mondrian coverage on the stage-2 winning arm](figures/fig1_pooled_vs_mondrian.png)

**Figure 1 — why the quantile has to be class-conditional.** The arm is the stage-2 winner
(`unweighted_raw`) and the score is identical in every curve, so the only thing that changes across a
curve is the calibration scheme. Pooled split CP (red) keeps its *marginal* coverage next to the nominal
line (the dotted red curve) while its *fraud* coverage collapses to 0.0 % on
ULB and to 20.6 % / 21.8 % on IEEE-CIS at `alpha = 0.05`; Mondrian CP (blue) holds 96.8 % – 98.1 % and
91.1 % – 92.1 % of the fraud class at the same level. The right column is the bill for it: a 26 % – 41 %
review queue at `alpha = 0.05`, where the pooled split's queue is exactly zero — its sets collapse to
`{0}` or `{}`, so there is nothing for a reviewer to look at. Points are the mean over seeds 42–46, the
error bars the seed standard deviation.

```bash
python run_experiment.py --dataset ulb --config configs/ulb_ablation.yaml
python run_experiment.py --dataset ieee_cis --config configs/ieee_cis_ablation.yaml
```

Both runs also write the `<dataset>_<model>_ablation_tradeoff.png` figures, which repeat this reading
across the whole `alpha` grid rather than at the single operating point tabulated here.

### ULB (0.172 % fraud, 284,807 transactions)

Mondrian CP, `alpha = 0.05`:

| Model | Variant | PR-AUC | Fraud coverage | Triage rate | ECE |
| --- | --- | --- | --- | --- | --- |
| LightGBM | `weighted_raw` | 0.491 | 96.5 % | 87.3 % | 2.15e-3 |
| LightGBM | `weighted_platt` | 0.447 | 100.0 % | 97.3 % | 5.92e-4 |
| LightGBM | `unweighted_raw` | **0.785** | **98.1 %** | **28.3 %** | 2.03e-4 |
| LightGBM | `unweighted_platt` | 0.785 | 98.1 % | 28.3 % | 2.55e-4 |
| LightGBM | `unweighted_isotonic` | 0.758 | 98.9 % | 65.7 % | 3.35e-4 |
| XGBoost | `weighted_raw` | 0.783 | 92.0 % | 14.9 % | 1.24e-3 |
| XGBoost | `weighted_platt` | 0.783 | 92.0 % | 14.9 % | 1.96e-4 |
| XGBoost | `unweighted_raw` | 0.782 | 96.8 % | 26.2 % | 4.46e-4 |
| XGBoost | `unweighted_platt` | 0.782 | 96.8 % | 26.2 % | 2.36e-4 |
| XGBoost | `unweighted_isotonic` | 0.748 | 100.0 % | 69.2 % | 3.12e-4 |

- **Standard CP collapses on fraud coverage while marginal coverage keeps looking healthy.** Across the
ten arms, marginal coverage at `alpha = 0.05` stays between 95.1 % and 97.5 %, but class-conditional
fraud coverage drops to 0.0 %–59.5 %: five arms (both `*_platt` arms of each booster, plus
`unweighted_raw` on LightGBM) exclude *every* fraud, and only the two `weighted_raw` arms reach
42.7 % / 59.5 %. This is the failure the repository exists to measure — a pooled quantile cannot see a
0.172 % class, so the marginal number is satisfied by the legitimate class alone.
- **On LightGBM, `scale_pos_weight` is what destroyed the ranking.** Disabling it lifts PR-AUC from
0.491 to 0.785 and, at a fixed 95 % target, shrinks the review queue from 87.3 % to 28.3 % (≈3× fewer
reviews) while fraud coverage improves from 96.5 % to 98.1 %. The same swap on XGBoost leaves PR-AUC
unchanged (0.783 → 0.782), so the damage is booster-specific rather than a general law of re-weighting.
- **Recalibration repairs the probability scale, not the queue.** `weighted_platt` on LightGBM improves
ECE 3.6× (2.15e-3 → 5.92e-4) and reaches 100 % fraud coverage, yet the queue *grows* from 87.3 % to
97.3 %: every extra point of coverage is paid for in review capacity, and ECE is not the lever that
sets triage. XGBoost reads the same way on a smaller scale — `weighted_raw` holds a shorter queue
(14.9 %) than `unweighted_raw` (26.2 %) only by missing the nominal target (92.0 % vs 96.8 % fraud
coverage), so the two queue sizes are not comparable at face value.
- **A monotone recalibration leaves Mondrian sets untouched to six decimals.** XGBoost `unweighted_raw`
and `unweighted_platt` share the identical triage rate (`0.261936`) and fraud coverage (`0.968`),
while ECE improves 4.46e-4 → 2.36e-4. This is the invariance asserted in `tests/test_calibration.py`,
now confirmed on real data. Isotonic is the exception: its plateaus create ties, and the triage rate
jumps to 69.2 % (LightGBM 65.7 %, with the widest seed spread in the table) — a flexible map buys
calibration quality by manufacturing ambiguity.

### IEEE-CIS (≈3.5 % fraud, temporal `TransactionDT` split)

Mondrian CP, `alpha = 0.05`:

| Model | Variant | PR-AUC | Fraud coverage | Triage rate | ECE |
| --- | --- | --- | --- | --- | --- |
| LightGBM | `weighted_raw` | 0.471 | 90.6 % | 42.2 % | 7.28e-2 |
| LightGBM | `weighted_platt` | 0.471 | 90.6 % | 42.2 % | 7.11e-3 |
| LightGBM | `unweighted_raw` | **0.485** | 91.1 % | 39.5 % | 7.74e-3 |
| LightGBM | `unweighted_platt` | 0.485 | 91.1 % | 39.5 % | 7.03e-3 |
| LightGBM | `unweighted_isotonic` | 0.468 | 92.2 % | 44.5 % | 7.53e-3 |
| XGBoost | `weighted_raw` | 0.468 | 90.3 % | 43.0 % | 1.20e-1 |
| XGBoost | `weighted_platt` | 0.468 | 90.3 % | 43.0 % | 5.48e-3 |
| XGBoost | `unweighted_raw` | **0.484** | **92.1 %** | **40.6 %** | 5.02e-3 |
| XGBoost | `unweighted_platt` | 0.484 | 92.1 % | 40.6 % | 5.29e-3 |
| XGBoost | `unweighted_isotonic` | 0.468 | 93.1 % | 45.7 % | 5.43e-3 |

- **`unweighted_raw` beats `weighted_raw` on all four columns, for both boosters.** XGBoost: PR-AUC
0.484 vs 0.468, fraud coverage 92.1 % vs 90.3 %, triage rate 40.6 % vs 43.0 %, ECE 5.02e-3 vs
1.20e-1. LightGBM: PR-AUC 0.485 vs 0.471, fraud coverage 91.1 % vs 90.6 %, triage rate 39.5 % vs
42.2 %, ECE 7.74e-3 vs 7.28e-2. There is no trade-off to reason about here — re-weighting costs
ranking quality, coverage and queue length at once.
- **Standard CP again fails the class-conditional target.** Marginal coverage stays at 94.8 %–95.2 %
while fraud coverage is 20.9 % (XGBoost) and 21.2 % (LightGBM) for `unweighted_raw`, and 50.3 % /
59.2 % for the two `weighted_raw` arms.
- **Temporal drift is the visible second effect.** With ≈3.5 % positives the calibration block carries
thousands of frauds, so the quantile is not starved; Mondrian fraud coverage still lands at 91.1 %–
92.1 % for the `unweighted_raw` / `unweighted_platt` arms, 3–4 %p short of the nominal 95 %. Normal
coverage is short on those same arms (94.4 %–94.6 %), which identifies the cause as exchangeability
breaking across `TransactionDT` rather than class imbalance: on ULB, where the file is a two-day draw
with no comparable shift, normal coverage sits *above* nominal for every arm (95.2 %–97.6 %). This is
the empirical motivation for stage 3 ([adaptive Mondrian CP](#stage-3-adaptive-mondrian-cp-aci)).
- **Isotonic is not free here either.** It lowers PR-AUC to 0.468 (from 0.484) and widens the queue to
44.5 %–45.7 %; Platt, by contrast, leaves sets identical to `unweighted_raw` while cutting ECE by one
to two orders of magnitude (1.20e-1 → 5.48e-3 on XGBoost, 7.28e-2 → 7.11e-3 on LightGBM).

![Stage-2 ablation: what each arm costs and covers, and ECE before and after recalibration](figures/fig2_stage2_ablation.png)

**Figure 2 — the ten arms as one move each, at `alpha = 0.05`.** Left: the queue an arm costs against the
fraud coverage it delivers. On IEEE-CIS `unweighted_raw` beats `weighted_raw` on both axes for both
boosters, which is the whole stage-2 result in one picture; on ULB the same swap is worth 87.3 % →
28.3 % of queue and 96.5 % → 98.1 % of coverage on LightGBM, while XGBoost's `weighted_raw` buys its
14.9 % queue by missing the nominal target (92.0 %), so the two XGBoost points are not comparable at face
value. The isotonic arms are the ones that pay for their map in queue: 65.7 % / 69.2 % on ULB and 44.5 % /
45.7 % on IEEE-CIS, against 28.3 % / 26.2 % and 39.5 % / 40.6 % for `unweighted_raw`. Right: ECE of the
booster output against the ECE of the score the
conformal layer uses, so a point's distance below the diagonal is what the arm's calibrator bought.
`weighted_raw` lies on the diagonal by construction (no calibrator) and its Platt twin drops one to two
decades below it (IEEE-CIS: 1.20e-1 → 5.48e-3 on XGBoost, ULB: 2.15e-3 → 5.92e-4 on LightGBM), while
the already-unweighted arms barely leave it. A recalibration that improves the number without moving the
point left in the first panel is exactly the negative control the ablation was built to show. `*_raw`
and `*_platt` markers coincide wherever the monotone map left the prediction sets unchanged.

**Operational reading.** Across both regimes the same ordering holds: use an unweighted booster if the
score feeds a decision rule, keep Mondrian CP for the class-conditional guarantee, and use Platt only
when an honest probability is needed downstream — it will not buy review capacity, and isotonic actively
spends it.

## Stage 3: Adaptive Mondrian CP (ACI)

Stage 2 left one number unexplained: on IEEE-CIS the *unweighted* Mondrian arms cover 91.1 % – 92.1 % of
fraud at `alpha = 0.05` against a 95 % target, while normal coverage is short on the same arms (94.4 % –
94.6 %). Both classes miss in the same direction, which identifies the cause as exchangeability breaking
across `TransactionDT` rather than class imbalance — on ULB, whose file is a two-day draw with no
comparable shift, normal coverage sits *above* nominal for every arm.

Stage 3 asks the obvious follow-up: if the thresholds are stale, let them move. `adaptive_mondrian` is
class-conditional ACI (see [Method](#stage-3-the-level-becomes-a-sequence) for the recursion): the two
quantiles still come from the untouched calibration block, but the level driving each of them is updated
by the errors the stream produces, one class at a time, strictly after each set has been emitted.

```bash
python run_experiment.py --dataset ulb --config configs/ulb_stage3.yaml
python run_experiment.py --dataset ieee_cis --config configs/ieee_cis_stage3.yaml
```

Both configs hold the stage-2 winning arm (`unweighted_raw`: `scale_pos_weight: 1.0`, `calibrator:
none`), five seeds (`42–46`) and the four levels `[0.01, 0.03, 0.05, 0.10]`, so the only thing that
changes across a row is the calibration scheme:

| `method` | threshold | level |
| --- | --- | --- |
| `standard` | one, pooled over both classes | fixed `alpha` |
| `mondrian` | one per class | fixed `alpha` |
| `adaptive_mondrian` | one per class | `alpha_t` per class, updated online (ACI) |

`experiment.aci_gamma` (default `0.005`, override with `--aci-gamma`) is the only new knob. A larger
step reacts faster and pays with a noisier level:

```bash
python run_experiment.py --dataset ulb --config configs/ulb_stage3.yaml --aci-gamma 0.01
python run_experiment.py --dataset ieee_cis --config configs/ieee_cis_stage3.yaml --aci-gamma 0.01
```

A run writes the usual `<dataset>_summary_metrics.csv` / `<dataset>_per_seed_metrics.csv` plus one
figure per model, `<dataset>_<model>_stage3_methods.png`:

- **left** — fraud coverage over the whole test block against the nominal `1 − α` line;
- **middle** — the manual review queue, i.e. what the extra coverage costs;
- **right** — fraud coverage in the *newer half* of the test stream, which is where a scheme calibrated
  once on the past loses the guarantee first and where the adaptive level is supposed to buy it back.

How to read a stage-3 run:

- Compare the right panel with the left panel. A static scheme whose two halves sit on top of each
  other has no drift to fix; one whose newer half drops below the nominal line has a coverage loss that
  is *dated*, and that is the case ACI addresses.
- `alpha_final_normal` / `alpha_final_fraud` in the CSVs are the levels the two classes ended on. A
  fraud level well below the nominal `alpha` means the stream kept missing frauds and the queue had to
  widen; a level that stays at `alpha` means the class was already covered. For the static schemes the
  two columns are simply `alpha`.
- ACI spends review capacity only where errors accumulate, so a rise in `triage_rate` is the price line
  of the coverage it recovers. Read the two together, never one without the other.
- The scheme needs minority-class labels **inside the stream**. IEEE-CIS has thousands of frauds in its
  20 % test block, so the fraud level gets a signal every few hundred transactions; ULB's test block holds
  roughly a hundred frauds over two days, which is close to the point where one fraud moves the level
  more than the drift does. A small or absent difference on ULB is therefore an expected outcome, not a
  failure of the implementation.
- `γ` sets the time scale. If `alpha_final_*` runs to a bound (the `1e-4` / `1 − 1e-4` projection), the
  stream is asking for coverage no fixed quantile can deliver; that is the honest signal that the
  *score* broke, not the calibration, and it is the case for a new model rather than a wider threshold.

### Results: 5-seed Stage-3 at `alpha = 0.05`

Both tables are the `alpha = 0.05` slice (nominal 95 % coverage) of the runs driven by
`configs/ulb_stage3.yaml` and `configs/ieee_cis_stage3.yaml`: three schemes × two boosters × five seeds
(`42–46`) on the stage-2 winning arm (`unweighted_raw`), every number evaluated on the newest 20 % test
block of the chronological split. Values are the mean over the five seeds, and the seed standard
deviation of every column sits in the matching `<dataset>_summary_metrics.csv`.

Within a model the score is identical in all three rows (PR-AUC 0.505 / 0.500 for LightGBM / XGBoost on
IEEE-CIS, 0.790 / 0.793 on ULB), so every difference below is a difference the calibration scheme
makes and nothing else.

```bash
python run_experiment.py --dataset ulb --config configs/ulb_stage3.yaml
python run_experiment.py --dataset ieee_cis --config configs/ieee_cis_stage3.yaml
```

#### ULB (0.172 % fraud, 284,807 transactions)

| Model | Method | Fraud coverage | Normal coverage | Triage rate | Late-half fraud coverage |
| --- | --- | --- | --- | --- | --- |
| LightGBM | `standard` | 0.27 % | 96.2 % | 0.0 % | 0.9 % |
| LightGBM | `mondrian` | 98.4 % | 96.1 % | 22.9 % | 98.2 % |
| LightGBM | `adaptive_mondrian` | **94.9 %** | **95.0 %** | **13.8 %** | 91.8 % |
| XGBoost | `standard` | 0.0 % | 96.0 % | 0.0 % | 0.0 % |
| XGBoost | `mondrian` | 95.2 % | 95.9 % | 13.3 % | 91.8 % |
| XGBoost | `adaptive_mondrian` | **94.4 %** | **95.0 %** | **11.0 %** | 91.8 % |

#### IEEE-CIS (≈3.5 % fraud, temporal `TransactionDT` split)

| Model | Method | Fraud coverage | Normal coverage | Triage rate | Late-half fraud coverage |
| --- | --- | --- | --- | --- | --- |
| LightGBM | `standard` | 21.8 % | 97.4 % | 0.0 % | 22.8 % |
| LightGBM | `mondrian` | 90.5 % | 94.5 % | 32.4 % | 90.5 % |
| LightGBM | `adaptive_mondrian` | **94.8 %** | **95.0 %** | 49.6 % | **95.0 %** |
| XGBoost | `standard` | 20.6 % | 97.4 % | 0.0 % | 21.4 % |
| XGBoost | `mondrian` | 92.4 % | 94.4 % | 35.6 % | 92.9 % |
| XGBoost | `adaptive_mondrian` | **94.8 %** | **95.0 %** | 48.4 % | **95.0 %** |

![Stage 3 across the alpha grid: whole block, review queue, newer half](figures/fig3_stage3_adaptive.png)

**Figure 3 — the same three schemes over the whole `alpha` grid.** All six curves in a panel come from one
score (`unweighted_raw`), so the panels separate the calibration schemes and nothing else. On IEEE-CIS
(bottom row) the pooled split (red) never recovers: it holds 21.8 % (LightGBM) / 20.6 % (XGBoost) of the
fraud class at `alpha = 0.05` and its queue is zero, i.e. the set collapses to `{0}` or `{}`. Static
Mondrian (blue) sits under the nominal line at every level, and the third panel dates the loss — the newer
half of the stream is 90.5 % / 92.9 % where the whole block is 90.5 % / 92.4 %. ACI (green) lands 0.2 %p under nominal on the
whole block and at 95.0 % in the newer half for both boosters. On ULB (top row) there is no comparable
drift to buy back, so ACI spends the static scheme's over-coverage instead: 98.4 % / 95.2 % becomes 94.9 %
/ 94.4 % and the queue shrinks from 22.9 % / 13.3 % to 13.8 % / 11.0 %. The newer half of ULB's two-day
block is noisy by design — it holds roughly a hundred frauds — which is why the green curves sit at 91.8 %
there while LightGBM's static Mondrian reads 98.2 %.

**What the two datasets say.**

1. **On IEEE-CIS the adaptive level closes the class-conditional gap, and it is the newer half that
   moves.** Static Mondrian fraud coverage (90.5 % LightGBM, 92.4 % XGBoost) becomes 94.8 % for both
   boosters — 0.2 %p under nominal — while normal coverage lands on 95.0 %. The recovery is not bought
   by over-covering the old window: the newer half of the stream goes from 90.5 % / 92.9 % to 95.0 %,
   which is where the static scheme's loss actually lived. The whole grid behaves the same way, with
   ACI landing within 0.35 %p of `1 − α` for both classes at every level: 98.8 – 98.9 % at 0.01,
   96.9 % at 0.03, 94.8 % at 0.05 and 89.7 – 89.8 % at 0.10.
2. **The price is a queue, and it is paid in proportion to the errors.** Triage rate rises from 32.4 %
   to 49.6 % on LightGBM (+17.2 %p) and from 35.6 % to 48.4 % on XGBoost (+12.9 %p) at `alpha = 0.05`;
   across the four levels the bill runs from +8.0 to +18.6 %p. `alpha_final_fraud` ends at 0.016 /
   0.018 and `alpha_final_normal` at 0.047 / 0.045 — the fraud level is the one that had to be cut to
   buy coverage back, which is the signature of a stream that keeps missing frauds and of nothing else.
3. **On ULB there is no drift to buy back, so ACI spends the over-coverage instead.** Static Mondrian
   covers 98.4 % (LightGBM) and 95.2 % (XGBoost) of fraud at a 22.9 % / 13.3 % queue; ACI pulls that
   down to 94.9 % / 94.4 % — nominal rather than above it — and shrinks the queue to 13.8 % (−9.1 %p)
   and 11.0 % (−2.3 %p). The gain here is review capacity, not coverage. It is also noisier by
   construction: ULB's test block holds roughly a hundred frauds, so the newer half reads 91.8 % for
   both boosters, and at `alpha = 0.03` XGBoost's level drifted up enough to add 2.1 %p of queue without
   moving coverage at all (95.7 % either way) — the label-scarce failure mode listed under
   [Limitations](#limitations-and-future-work).
4. **The pooled threshold does not recover, in either regime.** `standard` CP holds marginal coverage at
   94.7 % – 96.1 % while covering 20.6 % – 21.8 % of fraud on IEEE-CIS and 0.0 % – 0.27 % on ULB, with a
   triage rate of exactly zero: the set collapses to `{}` or `{0}`, so there is nothing for a reviewer to
   look at. The ladder the repository claims is therefore visible end to end on the same score — pooled
   split ≪ Mondrian ≲ ACI.

**Reproducibility note.** Both runs were executed on the machine that owns the data (the datasets are
not redistributed here) and their summary CSVs are committed as
`results/ulb_stage3_summary_metrics.csv` and `results/ieee_cis_stage3_summary_metrics.csv` — they are the
provenance of the tables above, and Figure 3 is drawn from them by `scripts/make_figures.py`. The
per-seed CSVs, `run_metadata.json` and the training-time figures stay gitignored and are regenerated by
the two commands in this section. One
difference from the stage-2 runs is worth stating: without a calibrator there is no `prob_cal` carve-out,
so the stage-3 boosters train on the full 60 % training block instead of 85 % of it. That is why the
static Mondrian row here (90.5 % / 92.4 % on IEEE-CIS) sits a few tenths away from the ablation run's
91.1 % / 92.1 %: same protocol and seeds, slightly larger fit block.

The *mechanism* is also pinned by tests, independently of the data: `tests/test_stage3_aci.py` runs a
synthetic stream whose fraud scores decay over time and asserts that static Mondrian coverage falls to
84 – 92 % at `alpha = 0.05` while the adaptive scheme recovers to at least 93 % on every seed, with the
legitimate level staying within two points of nominal so the review queue is not widened for a class
that did not drift.

## Results archive

Everything here is generated from the runs documented above and committed with the code, so the tables and
the figures can be audited without retraining a booster or downloading a dataset.

| File | Dataset | Stage | Rows | Regenerated by |
| --- | --- | --- | --- | --- |
| `results/ulb_stage1_summary_metrics.csv` | ULB | 1 — baseline | 16 | `python run_experiment.py --dataset ulb --data-path data/ulb/creditcard.csv` |
| `results/ieee_cis_stage1_summary_metrics.csv` | IEEE-CIS | 1 — baseline | 16 | `python run_experiment.py --dataset ieee_cis --data-path data/ieee_cis` |
| `results/ulb_stage2_summary_metrics.csv` | ULB | 2 — calibration ablation | 80 | `python run_experiment.py --dataset ulb --config configs/ulb_ablation.yaml` |
| `results/ieee_cis_stage2_summary_metrics.csv` | IEEE-CIS | 2 — calibration ablation | 80 | `python run_experiment.py --dataset ieee_cis --config configs/ieee_cis_ablation.yaml` |
| `results/ulb_stage3_summary_metrics.csv` | ULB | 3 — adaptive Mondrian | 24 | `python run_experiment.py --dataset ulb --config configs/ulb_stage3.yaml` |
| `results/ieee_cis_stage3_summary_metrics.csv` | IEEE-CIS | 3 — adaptive Mondrian | 24 | `python run_experiment.py --dataset ieee_cis --config configs/ieee_cis_stage3.yaml` |

| Figure | Drawn from | Shows |
| --- | --- | --- |
| `figures/fig1_pooled_vs_mondrian.png` | stage 2, `unweighted_raw` | pooled vs Mondrian fraud coverage and the queue it costs, both datasets |
| `figures/fig2_stage2_ablation.png` | stage 2, all ten arms at `alpha = 0.05` | queue vs coverage per arm, and ECE before / after each arm's calibrator |
| `figures/fig3_stage3_adaptive.png` | stage 3, whole `alpha` grid | pooled / Mondrian / ACI over the whole block, the queue, and the newer half |

Each CSV has one row per `(model, variant, method, alpha)` cell — stage 1 has no `variant` column, so its
key is `(model, method, alpha)` — and reports every metric as `*_mean` / `*_std` over seeds 42–46: 16 rows
for stage 1 (2 models × 2 methods × 4 alphas), 80 for stage 2 (2 models × 5 arms × 2 methods × 4 alphas)
and 24 for stage 3 (2 models × 3 methods × 4 alphas). The
column set grows with the stage: 23 columns at stage 1, 33 at stage 2 (`variant`, `brier`, `ece`,
`brier_raw`, `ece_raw`), 39 at stage 3 (`coverage_*_half`, `triage_rate_*_half`, `alpha_final_*`).

- **What the stage-1 files are.** They are the baseline runs that the ablation and the adaptive stage were
  built on, and the file format is the one the runner emitted at that time: no `variant` column, no
  `brier` / `ece`, no half-stream or `alpha_final_*` columns, and no `prob_cal` carve-out. They are kept
  as provenance, not as a current baseline — the two reported tables and all three figures use stages 2
  and 3, and cross-stage comparisons should be made within a stage.
- **Duplicate removed.** The ULB stage-2 run was exported twice under different random-suffixed file names
  (`summary_metrics-1feb…` and `summary_metrics-9072…`); the two exports are byte-identical and only one
  copy is kept as `results/ulb_stage2_summary_metrics.csv`. The other five exports of that batch map one
  to one onto the remaining five files above.
- **Not committed.** `results/<dataset>_per_seed_metrics.csv`, `run_metadata.json` and the training-time
  PNGs under `results/<dataset>/figures/` stay out of git (`.gitignore` lets only the six summaries
  through) and are regenerated by the commands in the table.
- **Regenerating the figures.** `python scripts/make_figures.py` reads the six CSVs and rewrites
  `figures/*.png`; it needs `matplotlib` only, never the datasets or the boosters. `--results-dir` and
  `--figures-dir` point it elsewhere.

## Evaluation Metrics

| Metric | Definition | Reported in |
| --- | --- | --- |
| `pr_auc` | average precision of the fraud probability on the test block | `<dataset>_per_seed_metrics.csv`, `<dataset>_summary_metrics.csv` |
| `roc_auc` | ROC-AUC (Mann-Whitney, ties = 0.5) | same |
| `brier` | Brier score `mean((p - y)^2)` of the score the conformal layer uses | same |
| `ece` | expected calibration error, equal-mass (quantile) bins, `sum_b n_b/n |acc_b - conf_b|` | same |
| `brier_raw`, `ece_raw` | the same two, computed on the uncalibrated booster output | same |
| `coverage` | share of test transactions whose true label is inside the prediction set | same |
| `coverage_normal`, `coverage_fraud` | the same computed inside each class — the quantity Mondrian CP protects | same |
| `triage_rate` | share of transactions in `{0, 1}`, i.e. the manual review workload | same |
| `empty_rate` | share of transactions in `{}` | same |
| `confident_fraud_rate`, `confident_normal_rate` | share of auto-declines and auto-approvals | same |
| `singleton_fraud_precision` / `_recall` | precision and recall of the `{1}` set alone | same |
| `singleton_normal_precision` / `_recall` | precision and recall of the `{0}` set alone | same |
| `fraud_triage_capture` | share of true frauds routed to review rather than auto-declined | same |
| `mean_set_size` | average cardinality of the prediction sets | same |
| `coverage_fraud_first_half`, `coverage_fraud_second_half` | fraud coverage in the older / newer half of the test stream (chronological order) | same |
| `triage_rate_first_half`, `triage_rate_second_half` | review-queue share in each half | same |
| `aci_gamma` | ACI step size used; `nan` for the two static schemes | same |
| `alpha_final_normal`, `alpha_final_fraud` | miscoverage level each class ended the stream on (`alpha` for the static schemes) | same |
| `coverage_*_mean/std`, `triage_rate_mean/std`, `coverage_fraud_second_half_mean`, `alpha_final_fraud_mean`, … | mean ± standard deviation across seeds | `<dataset>_summary_metrics.csv` |

`triage_rate` is the operational cost curve: at a fixed fraud-coverage target, the calibration scheme
with the lower `triage_rate` is the one an operations team wants.

The `*_first_half` / `*_second_half` columns split the test block at its midpoint, keeping the
chronological order the loaders guarantee. They are what separates "this scheme covers less" from "this
scheme covers less *now*": a static scheme that loses coverage in the newer half is the drift signature,
and an adaptive scheme is allowed to look flat across the two halves only if it paid for it in
`triage_rate_second_half`.

`ece` uses equal-mass bins by default (`strategy="quantile"`). At a 0.172 % fraud rate a uniform 15-bin
split over `[0, 1]` puts every transaction in the first bin, where the metric collapses to
`|prevalence - mean score|` and stops seeing the ranking; `src.metrics.ece` still accepts
`strategy="uniform"` for comparison.

## Expected Outputs

```
results/<dataset>/
├── <dataset>_per_seed_metrics.csv   # one row per model × variant × seed × method × alpha (37 columns)
├── <dataset>_summary_metrics.csv    # mean / std across seeds for every `(model, variant, method, alpha)`
├── run_metadata.json                # config, split sizes, prevalence, calibrator fits, timestamp, elapsed
└── figures/
    ├── <dataset>_<model>_alpha_tradeoff.png       # stage 1: scheme comparison
    ├── <dataset>_<model>_ablation_tradeoff.png    # stage 2: one line per variant
    └── <dataset>_<model>_stage3_methods.png       # stage 3: static vs adaptive, both halves
```

The metric CSVs are prefixed with the dataset name (`ulb_summary_metrics.csv`,
`ieee_cis_summary_metrics.csv`, and the matching `*_per_seed_metrics.csv`), so files copied out of
`results/` stay identifiable, and `<dataset>_summary_metrics.csv` is the table to read (committed here as
`results/<dataset>_stage<n>_summary_metrics.csv`). Only those seed-averaged summaries are versioned — see
the [Results archive](#results-archive) for the six files, the figures drawn from them and the commands
that produce both — while the per-seed CSV, `run_metadata.json` and the training-time PNGs are gitignored.
For each `(model, variant, method, alpha)` the summary reports
`coverage_fraud_mean/std`, `coverage_normal_mean/std`, `coverage_mean/std`, `triage_rate_mean/std`,
`empty_rate_mean/std`, `fraud_triage_capture_mean`, `mean_set_size_mean`,
`singleton_fraud_precision_mean`, `singleton_fraud_recall_mean`, `pr_auc_mean/std`,
`roc_auc_mean/std`, `brier_mean/std`, `ece_mean/std`, `brier_raw_mean/std` and `ece_raw_mean/std`,
plus the stage-3 columns `coverage_fraud_first_half_mean`, `coverage_fraud_second_half_mean`,
`triage_rate_first_half_mean`, `triage_rate_second_half_mean`, `alpha_final_normal_mean` and
`alpha_final_fraud_mean`.

Each stage-1 figure has two panels: empirical fraud coverage against the nominal `1 − α` reference line
on the left, and the share of transactions in `{0, 1}` on the right, both with seed-standard-deviation
error bars. The expected reading is a flat standard-CP curve far below the diagonal, a Mondrian curve
that tracks `1 − α`, and a review rate that rises as `α` is tightened — the cost of keeping the guarantee.
The ablation figure repeats it with one line per variant at a fixed scheme (Mondrian by default), so
`weighted_raw` versus `unweighted_raw` shows what re-weighting does to the queue and `*_platt` overlays
whether recalibration changed it. The stage-3 figure draws all three schemes on one scale and adds a
third panel with fraud coverage in the newer half of the stream, so the whole-block number and the
place where drift bites are visible in the same picture.

## Tests

```bash
python3 -m unittest discover -s tests
```

The suite covers the finite-sample quantile (order statistic, ceiling rule, `1.0` clip, empty stratum),
hand-computed thresholds for both calibration schemes, all four prediction-set outcomes, class-conditional
coverage on a 0.3 %-positive synthetic problem (pooled CP collapses on fraud, Mondrian CP does not),
PR-AUC and ROC-AUC against brute-force pairwise computation, the CSV / aggregation layer, and the
temporal split arithmetic. `tests/test_calibration.py` adds the probability-calibration layer: Brier and
ECE against hand-computed values, monotonicity and `out_of_bounds="clip"` behaviour of both calibrators,
the chronological `prob_cal` split (no overlap with `calibration`, arrays copied), the leakage guards
(`calibrator` without a `prob_cal` block, `X_prob_cal is X_cal`), and the invariance result — a strictly
increasing recalibration leaves Mondrian prediction sets unchanged while the pooled standard threshold
moves. `tests/test_stage3_aci.py` adds the adaptive scheme: the emitted set at every step is exactly the
set implied by the level recorded at that step, the same stream run twice is identical, frozen updates
reproduce static Mondrian codes to the last set (which pins the repeated quantile lookup to
`conformal_quantile`), and the causal property is tested from three angles — flipping every label from a
cut onwards, truncating the stream at a cut, and flipping one label — none of which may change a decision
taken before the change. The level recursion is checked against a hand-written ACI loop, only the
observed class may move, the levels stay inside their projection interval, and a synthetic drifting
stream shows the static scheme losing fraud coverage while the adaptive one recovers it without widening
the legitimate class. Only `numpy` is required; the pandas-backed loader test is skipped when pandas is
absent and the runner-integration test mocks the booster.

## Experimental Protocol and Reproducibility

- **Chronological split, not random.** The model trains on the oldest 60 % of transactions, conformal
  quantiles are calibrated on the next 20 %, and every reported number comes from the newest 20 %. A
  random split would leak future information into calibration. In the calibration ablation the oldest
  85 % of that training window is the fit block and its last 15 % is `prob_cal`, so the calibrator sees
  only data the booster has already been fit on and that the conformal quantile never uses.
- **Preprocessing is fit on the training block only** (IEEE-CIS frequency encoding, missing-value
  sentinels), so no statistic crosses the split boundary.
- **Seeds affect only the booster** (subsampling, column sampling). Conformal thresholds are
  deterministic given the calibration set, so seed variance reports model variance, not CP variance.
- **The adaptive stream is causal.** Stage 3 walks the test block in time order and updates a level only
  after the set of that transaction has been emitted. Nothing in the loop reads a label ahead of its own
  position, which is asserted by the causality tests, and the levels are a deterministic function of the
  label prefix — so the same seed produces the same stream and a truncated stream reproduces the same
  prefix.
- **Exchangeability.** The finite-sample guarantee assumes exchangeable data; a chronological split
  deliberately breaks it in exchange for an honest evaluation protocol. Empirical coverage is therefore
  the quantity to monitor, and it is reported per class at every `alpha`. Stage 3 does not restore the
  exchangeability assumption — it replaces the fixed level with an online one, whose guarantee is a
  long-run error rate over the stream rather than a per-transaction bound. The static guarantees should
  therefore still be read as the design target, and the adaptive numbers as what a deployed loop can
  actually hold.

## Branching Strategy

`main` keeps only verified states. Features and experiments are developed on short-lived branches
(`feat/<scope>`, `exp/<dataset>-<study>`) and merged with `--no-ff`, so each change is revertible as a
unit (`git revert -m 1 <merge-commit>`). Dataset-specific experiments branch from `main` as
`exp/ulb-baseline` and `exp/ieee-cis`, carrying only config overrides and result summaries — data and raw
outputs stay out of version control. Full rules, including commit conventions, are in
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Limitations and Future Work

- Binary sets only: `{0, 1}` is the whole ambiguity budget. Weighted CP or conformal risk control could
  bound a *cost* (review price × volume) directly instead of a coverage rate.
- Recalibration is only as good as its block: `prob_cal` is 15 % of the training window, which on ULB is
  a few hundred positives and on IEEE-CIS a few thousand. A quantile-of-score diagnostic (vary
  `prob_cal_fraction` and watch the Brier / ECE spread) is the natural follow-up, as is temperature
  scaling fit by cross-validation inside `train_fit`.
- Static quantiles, adaptive levels: the quantiles come from one 20 % window and only the *level* moves
  in stage 3. Time-weighted CP (weights decaying with age) would move the quantile itself and is the
  natural next comparison; so is an adaptive step size (`γ` is a fixed constant here, and a `γ` tuned
  per class would separate fast and slow drift).
- No label delay: real chargebacks arrive weeks after the transaction, so calibration labels here are
  optimistic. The adaptive loop reads label `t` immediately after step `t`; delaying it by a fixed
  number of steps changes the time scale of the correction and is the honest version of this protocol.
- The minority class needs labels: ACI can only correct a class it observes. On ULB's two-day test block
  that is roughly a hundred frauds, which is why the stage-3 effect is expected on IEEE-CIS and small on
  ULB; a delay-robust or label-scarce variant is future work.
- Planned: cost-sensitive queue construction (rank `{0, 1}` by score under a daily review budget), a
  per-time-slice coverage diagnostic finer than the two halves used here, and a comparison against
  cost-tuned threshold baselines at matched review volume.

## Citation

If you use this code, please cite the repository:

```bibtex
@misc{lee2026imbalancedconformalfraud,
  title  = {imbalanced-conformal-fraud: Class-conditional conformal prediction for triage in
            extremely imbalanced fraud detection},
  author = {Lee, Serena},
  year   = {2026},
  url    = {https://github.com/Serena-G-LEE/imbalanced-conformal-fraud}
}
```

## References

- Vovk, Gammerman & Shafer. *Algorithmic Learning in a Random World.* Springer, 2005. (Mondrian
  conformal predictors.)
- Angelopoulos & Bates. *A Gentle Introduction to Conformal Prediction and Distribution-Free
  Uncertainty Quantification.* arXiv:2107.07511, 2021.
- Lei, G'Sell, Rinaldo, Tibshirani & Wasserman. *Distribution-Free Predictive Inference for Regression.*
  JASA, 2018.
- Gibbs & Candès. *Adaptive Conformal Inference Under Distribution Shift.* NeurIPS, 2021. (The ACI
  recursion used in stage 3.)
- Gibbs & Candès. *Conformal Inference for Online Prediction with Arbitrary Distribution Shifts.*
  JMLR, 2024. (Long-run coverage of adaptive levels under drift.)
- Zaffran, Dieuleveut, Josse & Romano. *Adaptive Conformal Predictions for Time Series.* ICML, 2022.
  (Class-conditional adaptation of the same idea.)
- Dal Pozzolo, Caelen, Johnson & Bontempi. *Calibrating Probability with Undersampling for Unbalanced
  Classification.* IEEE SSCI, 2015. (ULB dataset.)
- IEEE-CIS Fraud Detection, Kaggle, 2019.

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
