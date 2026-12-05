# Time-Series ML Template

A Python starter repository for reproducible forecasting projects. Develop and train locally—including on your own CPU/GPU workstation—then package the same model for batch inference or a container runtime. AWS support is optional; the core workflow does not require cloud credentials.

## Step-by-step implementation guide

Use this sequence to go from a dataset or the included synthetic demo to a reproducible, tested model artifact.

Before implementing or training:

- create a written plan covering the objective, data contract, chronological split, leakage controls, baseline, metrics, and validation approach;
- treat the base dataset as read-only and write derived data and artifacts only to separate paths;
- never invent observations or data-derived results; identify synthetic data explicitly;
- run relevant tests and provide proof that the implementation and model workflow behave as intended.

### 1. Create the environment

Install Python 3.11 or newer, then choose one environment manager.

**Using uv:**

```bash
uv sync --extra dev --extra tuning --extra tracking
```

**Using Conda/Mamba:**

```bash
conda env create -f environment.yml
conda activate timeseries-ml-template
```

The Conda environment installs the package editable with AWS, Delta Lake, serving, tracking, tuning, and PyTorch extras. PyTorch accelerator builds are platform-specific, so adjust `torch` in `environment.yml` for your CUDA or ROCm host if necessary.

Verify the CLI:

```bash
uv run tsml --help
```

The commands below use uv syntax (`uv run tsml`). After activating the Conda/Mamba environment, replace `uv run tsml` with `tsml`.

### 2. Prepare project data

The starter expects a tabular dataset with:

- `timestamp`: a parseable timestamp column;
- `target`: a finite numeric target column;
- `series_id` (optional): an independent series identifier;
- additional numeric covariates (optional).

Place a project CSV in `data/raw/` or another local path, then validate it:

```bash
uv run tsml validate-data \
  --input data/raw/observations.csv \
  --timestamp timestamp \
  --target target \
  --group series_id
```

Validation checks required columns, timestamp and target values, duplicate observations within a series, and missing or non-finite targets. Use the output to fix data-quality issues before training.

For column names that differ from the defaults, set `timestamp_column`, `target_column`, and `group_column` in the experiment YAML.

#### If your source is non-tabular time-series data

The current CLI reads CSV or Delta tables; it does **not** decode or extract non-tabular sources such as gridded numerical weather prediction (NWP), satellite imagery, or other multidimensional time-series data. Add a project-specific extraction/adapter stage to convert your source into a documented tabular dataset before using the training workflow. For gridded scientific data, tools such as xarray and format-specific backends (for example cfgrib for GRIB) may help; they are not dependencies of this template.

First define the source-specific extraction contract. Depending on the data, document:

- **Observation or forecast time semantics:** timestamps, forecast cycle/issue time, valid time, lead, interval, and time zone where applicable. Keep issue time and valid time distinct when both exist.
- **Target reference:** verifying observation/product, label units, temporal aggregation, quality flags, spatial footprint, and timestamp convention.
- **Spatial mapping (for geospatial sources):** point/station, nearest grid cell, interpolation, area/polygon aggregation, or retained grid-cell series. Record coordinates, grid/projection identity, and mapping method.
- **Source dimensions and variables:** source-specific variable/channel names, units, vertical levels or bands, coordinate systems, and conversions or derived quantities.
- **Output grain and key:** for example one row per `(location_id, issue_time, lead_time)` with valid time, predictors, and matched target. Define uniqueness and missing-data behavior.

Keep all original source files immutable. Write extracted tables to a separate derived-data location and record source paths/identifiers, checksums or fingerprints, extraction code/version, relevant coordinate/grid metadata, variable/level or band selection, spatial mapping, time matching and tolerance, and units. Do not silently fill missing values, combine incompatible source cycles, or confuse a forecast's valid time with its issue time.

There is an important schema boundary: the current validator expects one row per `timestamp` and optional `group_column`. It has no first-class issue-time/lead key, so multiple forecast cycles for the same location and valid timestamp may be rejected as duplicates or represented ambiguously. Do not drop such rows just to make validation pass. Either define and document a deliberate source/cycle selection for the use case, or extend the data contract, split logic, and feature builder to preserve the time, lead, location, and source dimensions your task requires.

Before fitting, verify the extracted table: source coordinates/dimensions and mapping are plausible; units and ranges are consistent; keys are unique; time/lead relationships are valid; observation matches obey the declared tolerance; missingness and coverage are reported by variable, location, and period; and selected examples can be traced back to source records or cells. Keep these checks reproducible and test them on small, explicitly identified fixtures. The existing validator checks basic tabular fields only and does not perform these source-specific checks.

#### Contract examples

These are templates, not descriptions of data included in this repository. Replace every placeholder with verified project details; write `unknown` where a property has not been established instead of guessing.

**Simple tabular series**

```text
Row grain: one observation per [series] and [timestamp]
Primary key: ([series_id], [timestamp])  # omit series_id for a single series
timestamp: datetime; timezone/convention [specify]; duplicates [reject or documented rule]
series_id: string; nullable [yes/no]; meaning [site/product/etc.]
target: numeric; units [specify]; label source [specify]; missing/quality-flag policy [specify]
predictors: [column, type, units, availability time, missing-value policy for each]
cadence: [regular interval or irregular]; gap policy [specify]
```

**Example gridded forecast-to-table adapter**

```text
Source dimensions: [issue_time, lead, y, x, optional level/member]
Coordinates/grid: [coordinate names, CRS/grid mapping, units, resolution]
Selected fields: [source variable names, levels, units]
Spatial mapping: [station/grid-cell/interpolation/area aggregation and exact method]
Target: [observation source, variable, units, temporal/spatial aggregation, QC rule]
Time matching: valid_time = issue_time + lead; observation tolerance [specify]
Output row grain: one [location] x [issue_time] x [lead]
Output key: ([location_id], [issue_time], [lead])
Output columns: location_id, issue_time, lead, valid_time, [predictor columns], [target]
Missing data: [explicit policy; never silently fill or drop]
Provenance: [source identifiers/checksums, extraction version, grid and mapping version]
```

This second example is only an adapter-contract illustration. The current package does not decode these source dimensions or support the example key directly; the data contract, splitting logic, and feature builder must be extended or deliberately reduced to a documented one-row-per-timestamp/group view.

#### Copyable project instruction/specification

Use the following as a starting point for a development task or experiment request. Replace bracketed items, state unresolved details explicitly, and make acceptance checks observable. Do not start training while any unresolved detail could change label meaning, feature availability, data splits, or evaluation.

```text
Objective:
[What decision or forecast will this system support? Define target, prediction unit, and forecast horizon.]

Input data contract:
[Source locations/identifiers and immutable base data; formats; schema/dimensions;
time and spatial conventions; units; keys; expected coverage; quality flags.]

Label/target:
[Column or extraction rule; source; units; time/spatial aggregation; QC;
alignment with prediction time; missing-label policy.]

Predictors/features:
[Required source variables and derived features; units; availability cutoff at
prediction/issue time; transformations; known unavailable/leakage-prone fields.]

Derived-data plan:
[Read-only source inputs; new output locations; extraction/matching rules;
provenance and fingerprints to record.]

Validation before modeling:
[Schema/key/range/missingness checks; time alignment and leakage checks;
traceable source-to-row examples; required edge-case tests.]

Evaluation plan:
[Chronological train/validation/test periods; grouped or spatial holdouts;
rolling-origin design if needed; baseline; primary metric; slices to report;
how the test set will be reserved.]

Training flow:
[Baseline/model candidates; feature groups to compare; tuning scope; stopping/
selection rule. State which choices use validation and forbid test-set tuning.]

Deliverables and acceptance criteria:
[Code/config/docs/tests/plots/artifacts; exact checks and thresholds or qualitative
review criteria; required metadata and artifact locations.]

Constraints:
[Never modify base data; never invent observations/results; label synthetic
fixtures; record assumptions; stop and report blockers rather than guessing.]
```

### 3. Configure an experiment

Copy the demo configuration before changing project-specific settings:

```bash
cp configs/experiments/demo.yaml configs/experiments/my-project.yaml
```

Set at least:

- `name`: a meaningful experiment identifier;
- `data.path`: the CSV path, or `data.delta_table_uri` for Delta Lake;
- `timestamp_column`, `target_column`, and `group_column`;
- `data.lags`: target lag values used as features;
- `training.train_fraction` and `training.validation_fraction`;
- `training.random_seed`;
- `output_dir`: the model artifact directory.

The fractions must be positive and add up to less than `1`; the remaining fraction becomes the test partition. Configure only one data source: a CSV path or a Delta table URI.

Before choosing features or starting a training run, write down the objective and data contract: target/label and units, forecast issue time, lead(s), valid-time definition, spatial unit, prediction frequency, and which predictors are actually available at inference time. Specify the intended operational use (for example one forecast per issue cycle, a selected lead range, or a location-level estimate) so that data extraction, features, and metrics answer the same question.

Keep a short plan with the experiment, filling in project-specific values rather than assuming defaults:

```text
Objective and intended use:
Label definition, source, units, and valid-time alignment:
Prediction unit and forecast issue/lead(s):
Input features, units, and availability at issue time:
Data version/fingerprint and extraction/transform steps:
Train / validation / test periods and any location/group holdouts:
Leakage risks and controls:
Baseline and primary/supporting metrics:
Validation slices (for example lead, location, season, regime):
Artifact/report locations and acceptance criteria:
```

Example:

```yaml
name: demand-forecast

data:
  path: data/raw/observations.csv
  delta_table_uri: null
  delta_version: null
  timestamp_column: timestamp
  target_column: target
  group_column: series_id
  lags: [1, 2, 3, 7]

training:
  train_fraction: 0.70
  validation_fraction: 0.15
  random_seed: 42
  model: random_forest

output_dir: artifacts/demand-forecast
```

The demo needs no external data:

```bash
uv run tsml train-demo --config configs/experiments/demo.yaml
```

### 4. Run the training workflow

Train with a project-specific configuration:

```bash
uv run tsml train-demo --config configs/experiments/my-project.yaml
```

The workflow loads and validates data, generates lag features within each series, removes rows that do not have all configured lag values, chronologically splits unique timestamps, fits the random-forest baseline, and calculates validation and test metrics. Do not randomly split time-series observations.

The starter is deliberately a one-step forecast: each row predicts the current target from earlier observations in the same series.

#### What the current training command controls

The current `train-demo` path uses the configured data source and column names, target lag list, chronological train/validation fractions, random seed, tracking settings, and output directory. It fits the fixed random-forest baseline on the training partition and reports validation/test metrics; validation metrics do not automatically tune the model. The current feature builder uses target lags only—it does not yet include other numeric covariates or extracted source-specific predictors. The `model` setting currently supports only `random_forest`, and the separate Optuna helper is not wired into the CLI workflow.

To focus validation, explicitly define the decision being evaluated (for example adding a predictor family, changing lead-specific training, or selecting a model), keep the data/splits and primary metric fixed, compare candidates on validation or rolling-origin folds, and record results. Add the chosen preprocessing, feature generation, baseline comparison, and tuning loop to the project pipeline only after its data-availability and leakage checks are defined. Do not select candidates using test scores.

For project training, use the validation partition for model/feature decisions and reserve the test partition for a final check after those decisions are fixed. For time-dependent operational forecasts, prefer rolling-origin evaluation that mirrors the retraining and forecast schedule. For data spanning locations, years, or forecast regimes, consider an additional held-out location/period or other group-based evaluation when that matches deployment. Keep all records from one valid timestamp together across partitions when simultaneous cross-sectional forecasts could otherwise leak information. If normalization, imputation, feature selection, or other learned transformations are added, fit them on training data only and apply the fitted transform to validation/test.

Choose a primary metric before experiments and report supporting metrics by lead time, location/region, season, and important weather regime—not just as one aggregate. For continuous targets, MAE and RMSE are useful complementary measures; also inspect bias and compare against a simple operational baseline such as persistence or climatology where appropriate. A validation score is for selection, not an unbiased final estimate. Do not tune against the test set.

### 5. Inspect the run artifacts

A successful run creates:

```text
artifacts/demand-forecast/
├── model.joblib
└── metadata.json
```

`metadata.json` contains feature columns, metrics, the random seed, data source, data fingerprint, experiment configuration, runtime versions, and optional MLflow run details.

Use test metrics as a holdout check, not as proof of future performance. Production use should add project-specific backtesting, drift monitoring, calibration, and business-specific error evaluation.

### 6. Optionally pin data with Delta Lake

Install the data-versioning extra:

```bash
uv sync --extra data-versioning
```

Snapshot a validated CSV:

```bash
uv run tsml snapshot-data \
  --input data/raw/observations.csv \
  --table-uri data/processed/demand-forecast \
  --timestamp timestamp \
  --target target \
  --group series_id
```

For reproducible reruns, configure the exact table version:

```yaml
data:
  path: null
  delta_table_uri: data/processed/demand-forecast
  delta_version: 12
```

Without `delta_version`, training reads the latest version and records the resolved version in metadata.

### 7. Optionally enable MLflow tracking

Install the tracking extra:

```bash
uv sync --extra tracking
```

Start local MLflow and train:

```bash
uv run mlflow ui --backend-store-uri ./mlruns
uv run tsml train-demo --config configs/experiments/my-project.yaml --tracking
```

For a separate tracking or registry server:

```yaml
tracking:
  enabled: true
  experiment_name: demand-forecast
  tracking_uri: http://localhost:5000
  registry_uri: http://localhost:5000
  registered_model_name: demand-forecaster
```

MLflow logs metrics, parameters, data reference and fingerprint, configuration, and the model. Registry settings require a registry-capable backend.

### 8. Run quality checks

For a uv-managed environment:

```bash
uv run ruff check .
uv run pytest
```

Otherwise:

```bash
ruff check .
pytest
```

Add project-specific tests for data contracts, chronological splits, lag leakage, and storage integrations.

### 9. Serve the trained model locally

Install the serving extra:

```bash
uv sync --extra serving
```

Set the model path and start Uvicorn:

```bash
TSML_MODEL_PATH=artifacts/demand-forecast/model.joblib \
  uv run uvicorn tsml_template.serving.api:app --host 0.0.0.0 --port 8080
```

The API provides `/health` for liveness, `/ready` for artifact availability, and `/predict` for records containing all trained feature columns.

Example:

```bash
curl -X POST http://127.0.0.1:8080/predict \
  -H 'Content-Type: application/json' \
  -d '{"records":[{"target_lag_1":10.2,"target_lag_2":10.0,"target_lag_3":9.8,"target_lag_7":9.5}]}'
```

Only load trusted artifacts. Joblib uses pickle serialization and can execute code during deserialization.

### 10. Package and deploy

Train first, then build the container:

```bash
uv run tsml train-demo --config configs/experiments/my-project.yaml
docker build \
  --build-arg MODEL_DIR=artifacts/demand-forecast \
  -f deploy/Dockerfile \
  -t timeseries-ml:latest .

docker run --rm -p 8080:8080 timeseries-ml:latest
```

The optional AWS Terraform example creates an encrypted, versioned S3 bucket and a private ECR repository. It does not deploy compute or expose a public endpoint. Follow `deploy/aws/README.md` and adapt it to your organization's IAM, state-backend, networking, monitoring, and runtime standards.

The demo creates synthetic data, builds lag features, uses chronological holdout partitions, trains a scikit-learn model and prints holdout metrics. It writes the fitted model and feature metadata to `artifacts/demo/`. It needs no external data, credentials, or GPU.

To run with MLflow locally:

```bash
uv run mlflow ui --backend-store-uri ./mlruns
uv run tsml train-demo --config configs/experiments/demo.yaml --tracking
```

## Repository map

```text
src/tsml_template/       Reusable package: data, features, evaluation, training, tracking, serving
configs/                 Validated experiment configuration
examples/                Synthetic and project-specific runnable recipes
tests/                   Unit and integration tests
deploy/                  Container and optional AWS/Terraform examples
AGENTS.md                Agent roles, handoffs, and recommended intelligence levels
```

Use [AGENTS.md](AGENTS.md) as a starting point for assigning agents to data processing, testing, visualization, model architecture, and orchestration work.

## Use this as a GitHub template

1. Select **Use this template** on GitHub (or copy the repository).
2. Rename the distribution and Python package in `pyproject.toml` and `src/tsml_template/`.
3. Replace the synthetic example with your dataset loader and document its schema.
4. Add project-specific features, models, and configs without changing the shared evaluation contract.

Do not commit credentials or raw/private data. Use `.env` only for local, untracked development; on AWS, prefer an IAM role and the standard AWS credential chain.

## Data contract and forecasting workflow

Input data is a pandas DataFrame with:

- one timestamp column;
- a numeric target column;
- an optional series/group ID for panels;
- optional numeric covariates (the included lag baseline currently uses target lags only; wire covariates into project-specific feature generation as needed).

The data validator checks required columns, timestamps, duplicates within a series, and target validity. The lag feature builder shifts the target within each series, so a row only uses earlier observations from that same series. Split the resulting rows by timestamp in chronological order; never randomly split time-series observations. The starter `temporal_split` uses unique timestamps as boundaries, ensuring a timestamp does not straddle partitions.

The included demo is a baseline workflow, not a universal forecasting framework. It predicts one target observation per input row with lag features, equivalent to a rolling one-step forecast where the latest actual observation is available before each prediction. Multi-step recursive/direct strategies, known-future covariates, irregular sampling policy, and probabilistic forecasts should be chosen and tested per project. Run metadata includes a data fingerprint, config, runtime versions, and metrics.

## Non-tabular time-series analysis, verification, and feature engineering

### Initial exploratory analysis

Before modeling, profile the immutable source data and any derived tabular sample. Save summaries and plots under a separate experiment/report directory; do not overwrite source data or present synthetic examples as observed findings. At minimum, inspect:

- schema, units, coordinate reference/grid, time coverage, forecast cycles, lead distribution, spatial coverage, and row/key counts;
- missingness and valid-data coverage by variable, lead, location, season, and time period;
- distributions and physically plausible ranges for each predictor and target, including outliers and quality-control flags;
- time series and seasonal cycles, plus maps or spatial summaries when the data has a grid or locations;
- target-versus-predictor scatter plots and Pearson/Spearman correlation matrices, including lead-specific or season-specific slices where useful;
- forecast-versus-observation scatter plots, residual distributions, and error summaries by lead/location/regime for an existing baseline.

Correlations are exploratory, not proof of predictive value or causality. Strong correlations can arise from shared seasonality, spatial structure, autocorrelation, or leakage. Compute associations using training data for feature-selection decisions, use validation for comparisons, and leave the test period untouched until the final evaluation. Do not discard variables solely due to a single global correlation threshold.

### Verification and validation checklist

Treat **data validation** (are the inputs well-formed?) separately from **forecast verification** (how well do predictions match independent truth?).

**Data validation gates before training**

1. Validate schema, types, units, coordinate/grid metadata, key uniqueness, timestamp convention, and target definition.
2. Check missingness, ranges, quality flags, temporal gaps, spatial coverage, and duplicates; document handling rather than silently coercing or dropping records.
3. Check forecast chronology: features must be available at issue time; no target observation or future-derived quantity may enter predictors. Confirm lead and valid-time calculations.
4. Verify extraction and observation matching with traceable examples and reproducible tests, including edge cases around time zones, missing grid cells, boundaries, and duplicate cycles.
5. Fingerprint and version source references and derived data. Write every transform to a new derived path; never update or overwrite the base data.

**Forecast verification design**

1. Create train, validation, and test partitions chronologically according to the real forecast/retraining use case. Keep one valid time or forecast cycle grouped where needed; add spatial/group holdouts if deployment requires generalization to unseen sites.
2. Fit all learned preprocessing on training data only. Ensure features are computed with the same availability constraints in training and inference.
3. Select a simple baseline (for example persistence, climatology, or an existing operational forecast) and a primary metric before comparing models.
4. Choose models and features with validation or rolling-origin folds. Report metrics and sample counts overall and by lead, location/region, season, and relevant regimes; include error/bias diagnostics and uncertainty measures when required.
5. Freeze choices, then evaluate the test set once. Preserve split boundaries, config, data fingerprint, code/runtime versions, random seed, metrics, and artifact paths with the run.

The current starter has chronological holdout splitting and MAE/RMSE/sMAPE for a simple one-step baseline. It does not currently implement non-tabular source extraction, spatial split strategies, rolling-origin training orchestration, persistence/climatology baselines, stratified verification reports, plots, or a configurable multi-model pipeline; implement and test the project-specific pieces before relying on them.

### Feature engineering worklist

Select features based on the forecast question, data availability at issue time, and validation evidence. Useful candidate tasks include:

- **Source predictors:** select variables, channels, vertical levels, or bands; convert units; derive domain-appropriate quantities (for example wind speed/direction from components); add ensemble summaries; preserve source/cycle/lead metadata where relevant.
- **Spatial representation (when applicable):** extract nearest-cell or interpolated point values; aggregate grids over a region; add elevation, land/sea, or site descriptors; represent neighboring cells or spatial gradients when justified.
- **Time and forecast-cycle features:** encode lead time, hour/day/month, day-of-year, solar geometry, and cyclic calendar terms. Use issue time and valid time distinctly.
- **Temporal history:** add lagged target or observation features only when those observations would be available at the real issue time; consider rolling statistics and changes over selected windows.
- **Anomalies and climatology:** calculate departures from a suitable seasonal/location climatology using training-period or otherwise operationally available reference data, not future/test information.
- **Interactions and transformations:** test nonlinear transforms, interactions between variables/levels/leads, thresholds, bins, and physically motivated ratios; check units and plausible ranges.
- **Data quality and missingness:** encode valid-data/quality indicators where meaningful; compare explicit missingness indicators or train-fitted imputation strategies rather than silently filling values.
- **Target/label design:** define the verifying source, temporal aggregation, units, spatial footprint, quality control, and treatment of missing/uncertain observations. Align each label to the forecast valid time and intended lead.

Add features in small, documented groups and compare against the same baseline and split. Avoid adding variables unavailable in production or derived from the verifying observation. Fit scalers, imputers, encoders, climatologies, feature selection, and other data-learned transforms on training data only. Record selected columns, definitions, units, source availability, and calculation versions.

## Configuration and CLI

Experiment settings live in YAML and are validated with Pydantic:

```bash
uv run tsml validate-data --input path/to/data.csv --timestamp timestamp --target demand --group series_id
uv run tsml train-demo --config configs/experiments/demo.yaml
```

Select the YAML file that contains the desired experiment settings. The `--tracking` flag enables MLflow for a run without editing the config. Keep data paths and compute settings configurable; do not encode environment-specific paths in package code.

## Versioning data with Delta Lake

Delta Lake support is optional. Install it alongside the developer and tracking extras with `uv sync --extra dev --extra tracking --extra data-versioning`. Snapshot a validated CSV to a local Delta table or an object-store URI:

```bash
uv run tsml snapshot-data --input data/raw/observations.csv --table-uri data/processed/forecasting
```

The command reports the committed Delta version. Each run should pin the table URI and version in its experiment config:

```yaml
data:
  path: null
  delta_table_uri: s3://your-bucket/project/forecasting
  delta_version: 12
```

For local development, set `delta_table_uri` to a local table directory. To ingest to S3, use the standard AWS credential chain/IAM role and grant only the needed object-store permissions. `snapshot-data` writes a full overwrite snapshot as a new Delta transaction; serialize snapshot writes to a given table and avoid deleting old table files or vacuuming versions still needed for reproducibility. If `delta_version` is omitted, training reads the current latest version and records the resolved version, but pinning it is recommended for reruns.

The trained `metadata.json` records the source reference (including Delta URI/version), a content fingerprint, experiment config, and runtime versions. When tracking is enabled, MLflow logs the same data reference and fingerprint alongside metrics and the model artifact.

## Training on local high-performance machines

- Install a PyTorch build suitable for the machine and accelerator using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/); the `torch` extra is an optional dependency marker and may need to be customized for a platform-specific CUDA/ROCm build.
- The optional `tsml_template.models.torch_example.fit_regressor` demonstrates a small MLP and auto-selects CUDA, Apple MPS, or CPU. Treat it as a starter example; adapt architecture, checkpointing, validation, and distributed training to your workload.
- Set seeds and record package versions, data identity, feature settings, and device in each run.
- Keep large datasets and checkpoints outside Git. Store reproducible data references/checksums and use local disks or mounted high-throughput storage for active training.
- Start with a small smoke run, then scale workers/batches after measuring data loading, CPU, memory, and accelerator utilization.
- For long jobs, write checkpoints atomically and retain the config and run metadata next to each artifact.

## Experiment tracking and artifacts

MLflow is optional (`uv sync --extra tracking`). By default, `--tracking` logs to a local `./mlruns` store. A run logs the data reference/fingerprint, metrics, parameters, and model artifact. To create versions in a Model Registry, enable tracking and set `registered_model_name` in the YAML; optionally set `registry_uri` separately from `tracking_uri`:

```yaml
tracking:
  enabled: true
  tracking_uri: http://localhost:5000
  registry_uri: http://localhost:5000
  registered_model_name: demand-forecaster
```

Registry support requires a registry-capable MLflow backend. For team use, configure a trusted MLflow tracking server, a supported database backend, and remote artifact storage; S3 is suitable for artifacts when access is managed through IAM. Keep the tracking server's database and artifact permissions separately secured. The resulting MLflow run ID and registered model version are also written to the local `metadata.json`. Exported `joblib` artifacts can be loaded without MLflow; inference does not depend on a tracking service.

Optuna is optional (`uv sync --extra tuning`). The tuning helper supports a local SQLite study database so a search can be resumed on the same machine. For concurrent distributed tuning, use a shared RDB backend and configure its access/backup separately.

## Batch inference and container

The training demo saves a fitted estimator and its feature-column list. Install the serving extra and run the inference API with a compatible artifact:

```bash
uv sync --extra serving
TSML_MODEL_PATH=artifacts/demo/model.joblib uv run uvicorn tsml_template.serving.api:app --host 0.0.0.0 --port 8080
```

For a container image, train first and build with the resulting artifact directory:

```bash
uv run tsml train-demo --config configs/experiments/demo.yaml
docker build --build-arg MODEL_DIR=artifacts/demo -f deploy/Dockerfile -t timeseries-ml:latest .
```

The API accepts a JSON array of records whose keys match the trained feature columns. It exposes `/health` (liveness), `/ready` (model readiness), and `/predict`. Prediction logs include model identity and count, and responses include a model ID for downstream monitoring. The container uses the same package and reads the artifact path from `TSML_MODEL_PATH`. Only load trusted model artifacts: `joblib` files use pickle-based serialization and can execute code when loaded. Protect the service with platform authentication/network controls before exposing it beyond a trusted environment.

## Optional AWS path

The Terraform example provisions only an encrypted, versioned S3 artifact bucket and a private ECR repository with image scanning. It does not create compute, a public endpoint, or deploy a model. Push the Docker image to ECR and use your organization's approved AWS runtime (for example SageMaker, ECS, or EKS), IAM roles, networking, logging, autoscaling, and alarms.

```bash
cd deploy/aws/terraform
terraform init
terraform plan -var='name=your-project'
```

Review the plan, state-backend requirements, region, naming, retention, and access policy before applying in any shared or production account. Never place AWS keys in Terraform variables or source control. Use the template's cloud examples only after adapting them to your account's security and operational requirements.

## Quality checks

```bash
uv run ruff check .
uv run pytest
```

GitHub Actions runs lint and tests on pushes and pull requests. Add integration tests for any project-specific storage or cloud adapters; the default CI is deliberately credential-free.
