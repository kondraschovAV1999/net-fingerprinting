# net-fingerprinting

Group project for COSC 760 — network traffic fingerprinting.

## `config/` (Hydra configurations)

Declarative `.yaml` files managed dynamically via [Hydra](https://hydra.cc).

- **`default.yaml`**: shared training entry point (applications, tracking,
  output paths). Composes the groups below.
- **`training/`**: per-type training config — `ml.yaml`, `nn.yaml`, `foap.yaml`
  (device, autolog, training loop).
- **`models/`**: model selection — `ml/` (classical: random_forest,
  decision_tree, linear, knn, svm, xgboost, lightgbm), `nn/` (cnn1d, lstm, gru,
  cnn_lstm), `foap/` (open-world).
- **`data_splitting/`**: split strategies — `default` (holdout),
  `cross_validation` (k-fold), `leave_one_out` (cross-dataset).
- **`hyperparams/`**: per-model Optuna search spaces (`foap`, `random_forest`,
  `xgboost`, `lightgbm`, `svm`, `knn`, `decision_tree`, `logistic`, `nn`).
- **`preprocessing/`**: flow-feature extraction presets (`foap`, `basic`,
  `statistical`).
- **`data_loading/`**: paths, batch/download settings for raw PCAPs.

## `data/` (data storage)

Progressive layout so raw data is never mutated:

- **`raw/`** — original, immutable data dump (read-only).
- **`interim/`** — partially cleaned/transformed data.
- **`processed/`** — canonical `combined.csv` used for training.

## `src/` (source code)

- **`runner/`** — strategy runners: base `Runner` + `MLRunner`, `NNRunner`,
  `FOAPRunner` (train/evaluate/log via the `@mlflow_run` decorator).
- **`data/`** — `FlowData` + `load_flow_data` (shared flow-feature loading).
- **`models/`** — `classical/` (sklearn classifiers), `Neural/` (PyTorch
  sequence models), `foap.py` (open-world).
- **`preprocessing/`** — `FlowFeatureExtractor` (flow-level features).
- **`data_splitting/`** — pcap-level `split_by_pcap`, `cross_validate_by_pcap`,
  `split_by_dataset`, `leave_one_dataset_out`, filtering.
- **`evaluation/`** — `compute_metrics` (accuracy/macro-F1/weighted-F1),
  reports, confusion matrix; `neural.py` (Lightning prediction collection).
- **`tracking/`** — MLflow autolog helpers (`_enable_autolog`).
- **`utils/`** — config schemas (`schema/`), `Lightning/` module + data module.
- **`notebooks/`** — exploratory notebooks.

## Root files

- **`train.py`** — training entry point (dispatches `training=ml|nn|foap`).
- **`main.py`** — data-loading entry point (downloads + parses PCAPs).
- **`pyproject.toml`** — project metadata + dependencies.
- **`visualize.py`** — visualization entry point

## Running MLflow

Every training run is logged to MLflow (parameters, metrics, confusion matrix,
the fitted model). The backend is configured in `config/default.yaml`
(`tracking_uri: sqlite:///mlflow.db`).

```bash
# Neural (Lightning) — current default
python train.py                              # nn/gru

# Classical ML
python train.py training=ml models=ml/random_forest
python train.py training=ml models=ml/xgboost
python train.py training=ml models=ml/random_forest \
  data_splitting=cross_validation data_splitting.n_folds=5

# Neural (Lightning)
python train.py training=nn models=nn/gru
python train.py training=nn models=nn/cnn1d epochs=100 accelerator=cpu

# FOAP (open-world, closed-world eval)
python train.py training=foap models=foap/default

# Several models in one Hydra multirun
python train.py --multirun training=ml models=ml/random_forest,ml/xgboost,ml/lightgbm
```

## Hyperparameter tuning (Optuna)

`train.py` supports hyperparameter search through the
[`hydra-optuna-sweeper`](https://hydra.cc/docs/1.3/plugins/optuna_sweeper/)
plugin. Search spaces are declarative configs in `config/hyperparams/`
(`foap`, `random_forest`, `xgboost`, `lightgbm`, `svm`, `knn`,
`decision_tree`, `logistic`, `nn`). The objective is `macro_f1` (maximized) on
the **validation** split (holdout) or CV/LOO mean fold — the test set is never
used for tuning. Configurable via `objective=<metric>`.

```bash
# FOAP
python train.py --multirun training=foap models=foap/default \
  hydra/sweeper=optuna hyperparams=foap

# Random forest
python train.py --multirun training=ml models=ml/random_forest \
  hydra/sweeper=optuna hyperparams=random_forest

# Neural (tunes learning_rate / batch_size / weight_decay / dropout)
python train.py --multirun training=nn models=nn/gru \
  hydra/sweeper=optuna hyperparams=nn

# Override trial budget / parallelism
python train.py --multirun hydra/sweeper=optuna hyperparams=foap \
  hydra.sweeper.n_trials=100 hydra.sweeper.n_jobs=2
```

Best params and best value are written to
`multirun/<date>/<time>/optimization_results.yaml`. Every trial is a normal
MLflow run (parameters, metrics, artifacts). Swept keys must already exist in
the model config under `config/models/`; extend the relevant YAML before
adding new search dimensions.

## Cross-dataset evaluation (leave-one-out)

`train.py` can evaluate cross-dataset generalization: train on one set of
datasets, test on another. Select the `data_splitting=leave_one_out` strategy.

```bash
# Full leave-one-dataset-out: iterate loo_groups (Qom / Tehran / Iraq)
python train.py data_splitting=leave_one_out

# Fixed direction: train Qom -> test Tehran_2 + Iraq
python train.py data_splitting=leave_one_out \
  data_splitting.train_datasets=[Qom] data_splitting.test_datasets=[Tehran_2,Iraq]

# Tune against cross-dataset macro-F1 (LOO mean fold)
python train.py --multirun training=foap models=foap/default \
  hydra/sweeper=optuna hyperparams=foap data_splitting=leave_one_out
```

`loo_groups` maps a fold name → its datasets (defaults `Qom`, `Tehran` =
`[Tehran_1, Tehran_2]`, `Iraq`), defined in
`config/data_splitting/leave_one_out.yaml`. Only datasets present in
`combined.csv` produce folds; absent groups are skipped with a warning. Set
`train_datasets`/`test_datasets` for a fixed single split.

## Open-world evaluation

Classify known apps **and** reject unknown apps (never seen in training).
Unknown apps are relabeled to `"unknown"` and routed to test/val only.

Config (`config/default.yaml`):

```yaml
applications: [ "Duolingo", "Google Drive", "LinkedIn"]   # known
unknown_applications: [ "Youtube", "Spotify" ]              # -> "unknown"
unknown_same_session: true                                   # keep unknown only from sessions with a known app
objective: rejection_x_known_f1                             # or unknown_rejection_rate / known_f1_macro
```

Run:

```bash
python train.py training=foap
```

Only **FOAP** rejects unknowns (rejection threshold → `"unknown"`). ML/NN always
predict a known class, so their `unknown_rejection_rate = 0`.

- **Split**: known apps → train/val/test (chronological per app); unknown →
  50/50 val/test (never train).
- **Metrics**: `known_accuracy`, `known_f1_macro`, `unknown_rejection_rate`,
  `rejection_x_known_f1` (= rejection × known F1).
- The pcap → split assignment is logged to
  `output/FOAP/foap/split_assignment.csv`.
- Rejection threshold is a FOAP hyperparameter (`models.params.threshold`,
  default 0.5), tuned with the other FOAP params:

```bash
python train.py --multirun training=foap models=foap/default \
  hydra/sweeper=optuna hyperparams=foap objective=rejection_x_known_f1
```

## Visualization

Compare metrics across MLflow runs with `visualize.py`. Filter runs by an
MLflow **tag** instead of listing run names:

```bash
python visualize.py tag=dataset=Qom
python visualize.py tag=framework=foap
```

Output: `output/<experiment>/<tag>/figures/<metric>.pdf`, bars sorted by value
(best first). Config in `config/visualization/default.yaml`:

```yaml
tag: "dataset=Qom"
metrics: ["test_macro_f1", "test_accuracy"]
```

Available tags: `framework` (`ml`/`nn`/`foap`), `dataset` (`Qom`, `all`,
`leave_one_out`).

## RQ2 (cross-environment) + Bandwidth

`rq2_bandwidth.py` reproduces the notebook's RQ2 (train on Qom, evaluate on
Tehran_1 / Iraq) and bandwidth analyses:

```bash
python rq2_bandwidth.py
```

View the experiment UI:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# then open http://127.0.0.1:5000
```

Notes:

- MLflow 3.x no longer uses the legacy `./mlruns` file store by default; this
  project tracks runs in the SQLite file `mlflow.db`, while model/artifact
  files still land under `./mlruns/`.
- Per-run outputs (`metrics.csv`, `classification_report.csv`,
  `confusion_matrix.csv`, `metadata.json`) are written to
  `output/<ML|NN|FOAP>/<model_name>/`.
- Runs are comparable across types: every run logs `framework` (`ml`/`nn`/
  `foap`), `model`, and the metrics `accuracy`/`macro_f1`/`weighted_f1`.
  The autolog flavor is set per training type in `config/training/*.yaml`.
  See `docs/configuration.md` for the full reference.
