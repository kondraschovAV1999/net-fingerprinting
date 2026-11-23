# Configuration Reference

This project is configured declaratively with [Hydra](https://hydra.cc). There
are two entry points, each composing its own Hydra config:

| Entry point | Config | Purpose |
|-------------|--------|---------|
| `python main.py` | `config/data_loading/default.yaml` | Download + parse raw PCAPs into `data/processed/combined.csv` |
| `python train.py` | `config/train.yaml` | Extract flow features, split, train, evaluate, and log to MLflow |

Configs live under `config/`. Values can be overridden on the command line
(`python train.py models=ml/xgboost`) or by editing the YAML.

---

## Training config — `config/train.yaml`

This is the training entry point. It composes three config groups via
`defaults` and carries the shared training fields:

```yaml
defaults:
  - data_splitting: default
  - preprocessing: default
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
| `autolog` | `sklearn` | MLflow autolog flavor (see below) |
| `zero_division` | `0` | Value for F1/precision/recall on classes with no predictions |

### Model group — `config/models/ml/*.yaml`

Each file under `config/models/ml/` is one selectable model option and exposes
`name` + `params`:

| Option | `params` | Notes |
|--------|----------|-------|
| `ml/random_forest` (default) | `n_estimators: 250` | |
| `ml/decision_tree` | `{}` | |
| `ml/linear` | `max_iter: 1000` | Logistic regression |
| `ml/knn` | `n_neighbors: 10` | |
| `ml/svm` | `{}` | |
| `ml/xgboost` | `{}` | |
| `ml/lightgbm` | `{}` | |

`params` are merged over the model's defaults in
`src/models/classical/classifiers.py` (`DEFAULT_PARAMS`) before instantiation,
so an empty `params: {}` still yields a runnable model.

Override with `models=ml/<name>`, or run several at once:

```bash
python train.py --multirun models=ml/random_forest,ml/xgboost,ml/lightgbm
```

### Data splitting — `config/data_splitting/default.yaml`

| Key | Default | Description |
|-----|---------|-------------|
| `test_size` | `0.15` | Fraction of pcaps held out (newest) when `n_folds` is `null` |
| `n_folds` | `3` | `null` = single holdout split; `N` = N-fold StratifiedGroupKFold |
| `seed` | `42` | Random seed for CV fold shuffling |
| `dataset_scope` | `combined` | `combined` = split across datasets together; `per_dataset` = split within each `(dataset, application)` |

### Preprocessing — `config/preprocessing/default.yaml`

| Key | Default | Description |
|-----|---------|-------------|
| `feature_config` | `statistical` | Feature preset: `foap`, `basic`, or `statistical` |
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

Hydra configs are merged into dataclasses in `src/utils/schema/`. The training
schema (`TrainConfig`, in `src/utils/schema/train.py`) has these defaults:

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

`ModelSpec` is `name: str` + `params: dict[str, Any] = {}`. The YAML values
above override these defaults when `python train.py` composes the config.

---

## MLflow tracking

Every training run is logged to MLflow. See `src/tracking/experiment.py`.

### Backend

`tracking_uri: sqlite:///mlflow.db` uses a SQLite backend store. MLflow 3.x no
longer writes the legacy `./mlruns` file store by default; this project tracks
run metadata in `mlflow.db`, while model/artifact files still land under
`./mlruns/` (both are git-ignored).

### Autolog flavors (`autolog:`)

| Value | Effect |
|-------|--------|
| `sklearn` (default) | `mlflow.sklearn.autolog()` |
| `xgboost` | `mlflow.xgboost.autolog()` |
| `lightgbm` | `mlflow.lightgbm.autolog()` |
| `pytorch` | `mlflow.pytorch.autolog()` — also covers PyTorch Lightning |
| `tensorflow` | `mlflow.tensorflow.autolog()` — requires `tensorflow` installed |
| `all` | `mlflow.autolog()` (global) |

Unknown flavor → `ValueError`. A flavor whose framework is not installed →
`RuntimeError`.

### What is logged

- **Params:** `dataset`, `seed`, `test_size`, `n_folds` (`""` when `None`),
  `model`, `applications` (comma-joined).
- **Metrics:** `accuracy`, `macro_f1`, `weighted_f1`. Holdout runs log
  `train_*` / `test_*`; CV runs log `fold_<i>_*` plus `mean_*` / `std_*`.
- **Artifacts:** confusion matrix figure (`confusion_matrix.png`) and CSV.
- **Per-run outputs** in `output/ML/<model_name>/`:
  - `metrics.csv` — per-fold/per-split metrics table
  - `classification_report.csv` — per-class precision/recall/F1/support
  - `confusion_matrix.csv` — labeled confusion matrix
  - `metadata.json` — `mlflow_run_id`, `timestamp`, full resolved `config`, and `results`

The model-type sub-folder is the uppercase constant `ML`
(`src/runner/runner.py`), so output is always
`<base_output_folder>/ML/<model_name>/`.

### Viewing results

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
# then open http://127.0.0.1:5000
```

`mlflow ui` and `mlflow server` are equivalent for this purpose; both read the
SQLite store and serve the local `./mlruns/` artifacts.
