# Configuration Reference

This project is configured declaratively with [Hydra](https://hydra.cc). There
are two entry points:

| Entry point | Config | Purpose |
|-------------|--------|---------|
| `python main.py` | `config/data_loading/default.yaml` | Download + parse raw PCAPs into `data/processed/combined.csv` |
| `python train.py` | `config/default.yaml` | Extract flow features, split, train, evaluate, log to MLflow |

`train.py` runs **one of three** training types, selected by the `training`
config group:

| `training` | Model group | Runs via | Framework |
|-----------|-------------|----------|-----------|
| `ml` (default) | `config/models/ml/*` | `MLRunner` | sklearn/xgboost/lightgbm |
| `nn` | `config/models/nn/*` | `NNRunner` | PyTorch Lightning |
| `foap` | `config/models/foap/*` | `FOAPRunner` | FOAP (open-world, closed-world eval) |

```bash
python train.py                              # ml, random_forest (default)
python train.py models=ml/xgboost
python train.py training=nn models=nn/gru
python train.py training=foap models=foap/default
python train.py training=nn models=nn/cnn1d epochs=100 accelerator=cpu
```

---

## Training config — `config/default.yaml`

The shared training entry point. It composes four config groups via `defaults`
and carries the fields shared across all training types:

```yaml
defaults:
  - data_splitting: default
  - preprocessing: default
  - training: ml            # ml | nn | foap
  - models: ml/random_forest
  - _self_
```

| Key | Default | Description |
|-----|---------|-------------|
| `dataset` | `Qom` | Dataset name; recorded as MLflow param and in `metadata.json` |
| `applications` | `[]` | Restrict training to these applications (case-insensitive); `[]` = all |
| `max_pcaps_per_app` | `null` | Cap pcaps per application (oldest first); `null` = no limit |
| `combined_csv` | `data/processed/combined.csv` | Input file (output of the `main.py` pipeline) |
| `base_output_folder` | `output` | Root for all model outputs |
| `tracking_uri` | `sqlite:///mlflow.db` | MLflow backend store |
| `zero_division` | `0` | Value for F1/precision/recall on classes with no predictions |

### Training group — `config/training/{ml,nn,foap}.yaml`

Type-specific settings. Each file sets `training: <type>` (the dispatch key) and
`autolog`, and `nn` adds device + training-loop fields:

`training/ml.yaml` / `training/foap.yaml`:

```yaml
# @package _global_
training: ml           # (foap for foap)
autolog: sklearn
```

`training/nn.yaml`:

```yaml
# @package _global_
training: nn

# Device.
accelerator: gpu       # gpu | cpu | auto (falls back to CPU if no GPU)
devices: auto
autolog: pytorch

# Sequence windowing.
seq_len: 64            # flows per window
stride_pct: 50         # stride as % of window (0-100; 0 clamps to 1)
val_size: 0.15         # NN-only validation split

# Training loop.
batch_size: 32
epochs: 20
learning_rate: 1e-3
weight_decay: 1e-4
num_workers: 0
```

---

## Model group — `config/models/`

### `config/models/ml/` (classical, sklearn API)

| Option | `params` | Notes |
|--------|----------|-------|
| `ml/random_forest` (default) | `n_estimators: 250` | |
| `ml/decision_tree` | `{}` | |
| `ml/linear` | `max_iter: 1000` | Logistic regression |
| `ml/knn` | `n_neighbors: 10` | |
| `ml/svm` | `{}` | |
| `ml/xgboost` | `{}` | |
| `ml/lightgbm` | `{}` | |

`params` are merged over `DEFAULT_PARAMS` in
`src/models/classical/classifiers.py` before instantiation.

### `config/models/nn/` (neural, sequence models)

| Option | `params` |
|--------|----------|
| `nn/cnn1d` | `dropout: 0.2` |
| `nn/lstm` | `hidden_size: 128, num_layers: 1, dropout: 0.3` |
| `nn/gru` | `hidden_size: 128, num_layers: 1, dropout: 0.3` |
| `nn/cnn_lstm` | `lstm_hidden_size: 128, dropout: 0.2` |

### `config/models/foap/default.yaml` (FOAP, open-world)

```yaml
name: foap
params:
  n_min: 10
  tau_min: 20.0
  lam: 1.0
  delta: 0.5
  s_min: 0.1
  s_max: 0.25
  window: 20.0
  q_min: 0.5
```

FOAP is evaluated **closed-world** (`predict_scores(...).argmax(1)`, no `-1`).

---

## Data splitting — `config/data_splitting/default.yaml`

| Key | Default | Description |
|-----|---------|-------------|
| `test_size` | `0.15` | Fraction of pcaps held out (newest) when `n_folds` is `null` |
| `n_folds` | `3` | `null` = single holdout split; `N` = N-fold StratifiedGroupKFold |
| `seed` | `42` | Random seed for CV fold shuffling |
| `dataset_scope` | `combined` | `combined` = split across datasets together; `per_dataset` = within each `(dataset, application)` |

## Preprocessing — `config/preprocessing/default.yaml`

| Key | Default | Description |
|-----|---------|-------------|
| `feature_config` | `statistical` | Feature preset: `foap` (123), `basic` (8), or `statistical` (103) |
| `rate_interval` | `1.0` | Packet-rate window size (seconds) |
| `interactive_bins` | `20` | Bins used to sample the interactive pattern |

---

## Data loading config — `config/data_loading/default.yaml`

Used by `python main.py` to download and parse PCAPs.

| Key | Default | Description |
|-----|---------|-------------|
| `datasets` | registry of `Qom`, `Tehran_1`, `Tehran_2`, `Iraq` | Maps `dataset_id` → `name`/`version` (Mendeley IDs) |
| `selected_datasets` | `Qom` | `null` = all; a single name; or a list of names (selected **by name**, not id) |
| `applications` | list of app names | `[]`/`null` = all applications |
| `download` | … | Mendeley API base URL, user-agent, archive extensions, chunk size |
| `extract` | `overwrite: false` | Archive extraction options |
| `parsing` | `packet_limit: 1000000` | PCAP parse limits |
| `paths` | `data/{raw,interim,processed}` | Directory layout |

---

## Config schema (dataclasses)

`train.py` merges the composed config into one of two schemas, selected by the
`training` group:

- `ml` / `foap` → `TrainConfig` (`src/utils/schema/train.py`)
- `nn` → `NNTrainConfig` (`src/utils/schema/nn_train.py`), which adds the NN
  fields (`seq_len`, `stride_pct`, `val_size`, `batch_size`, `epochs`,
  `learning_rate`, `weight_decay`, `num_workers`, `accelerator`, `devices`).

```python
@dataclass
class TrainConfig:
    dataset: str = "Qom"
    models: ModelSpec = field(default_factory=lambda: ModelSpec(name="random_forest"))
    data_splitting: DataSplittingConfig = field(default_factory=DataSplittingConfig)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    zero_division: int = 0
    applications: Optional[list[str]] = None
    max_pcaps_per_app: Optional[int] = None
    combined_csv: str = "data/processed/combined.csv"
    base_output_folder: str = "output"
    tracking_uri: str = "sqlite:///mlflow.db"
    autolog: str = "sklearn"
```

`ModelSpec` is `name: str` + `params: dict[str, Any] = {}`.

---

## Runners

Training is orchestrated by a strategy-based `Runner`
(`src/runner/`): a shared abstract `Runner` + `MLRunner`, `NNRunner`,
`FOAPRunner`. Each `run(FlowData) -> RunResult` trains and evaluates; the
`@mlflow_run` decorator (`src/runner/runner.py`) wraps it to manage the MLflow
lifecycle (tracking URI, autolog, start/end run, params, confusion-matrix
figure, `metadata.json`).

Data loading is decoupled: `load_flow_data(config) -> FlowData`
(`src/data/loaders.py`) reads `combined_csv` and produces flow features +
metadata once; runners consume `FlowData` (they do not read the CSV).

---

## MLflow tracking

Every run is logged to MLflow.

### Backend

`tracking_uri: sqlite:///mlflow.db` uses a SQLite backend store. MLflow 3.x no
longer writes the legacy `./mlruns` file store by default; run metadata lives
in `mlflow.db`, model/artifact files still land under `./mlruns/` (both
git-ignored).

### Autolog flavors (`autolog:`)

| Value | Effect |
|-------|--------|
| `sklearn` (ml/foap) | `mlflow.sklearn.autolog()` |
| `pytorch` (nn) | `mlflow.pytorch.autolog()` — also covers PyTorch Lightning |
| `xgboost` | `mlflow.xgboost.autolog()` |
| `lightgbm` | `mlflow.lightgbm.autolog()` |
| `tensorflow` | `mlflow.tensorflow.autolog()` — requires tensorflow installed |
| `all` | `mlflow.autolog()` (global) |

Unknown flavor → `ValueError`. A flavor whose framework is not installed →
`RuntimeError`.

### What is logged

- **Params:** `dataset`, `model`, `seed`, `test_size`, `n_folds` (`""` when
  `None`), `applications` (comma-joined), `framework` (`ml`/`nn`/`foap`).
- **Metrics:** `accuracy`, `macro_f1`, `weighted_f1`. Holdout logs
  `train_*`/`test_*` (ml/foap) or `val_*`/`test_*` (nn); CV logs
  `fold_<i>_*` plus `mean_*`/`std_*`.
- **Artifacts:** confusion matrix figure (`confusion_matrix.png`) + CSV.
- **Per-run outputs** in `output/<MODEL_TYPE>/<model_name>/` where
  `MODEL_TYPE` is `ML`, `NN`, or `FOAP`:
  - `metrics.csv`, `classification_report.csv`, `confusion_matrix.csv`,
    `metadata.json` (`mlflow_run_id`, `timestamp`, `config`, `results`).

### Viewing results

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# then open http://127.0.0.1:5000
```

`mlflow ui` and `mlflow server` are equivalent here; both read the SQLite
store and serve the local `./mlruns/` artifacts.
