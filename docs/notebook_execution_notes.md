# Notebook Execution Notes

Status and setup notes for running the three notebooks in `notebooks/` locally
(macOS, host execution — not inside Docker).

The notebooks now **delegate their model and feature logic to the shared
`energy_pipeline` package** (`src/energy_pipeline/`) rather than re-deriving it
inline. This keeps the batch and streaming paths on a single feature
implementation — see `docs/design.md` Decisions 1, 2 and 4. Each notebook adds
`sys.path.insert(0, "src")` so the package imports without an editable install.

## Environment setup

The notebooks require a PySpark-compatible Python and a JVM. Python 3.14 cannot
run PySpark 3.4.1 (`ModuleNotFoundError: No module named 'typing.io'`), so use an
older interpreter.

| Item | Resolution |
|------|------------|
| Python | Build the venv on **Python 3.11** (`uv venv --python 3.11`); matches pinned `pyspark==3.4.1` (supports ≤3.11). |
| Java | Install **Temurin/OpenJDK 17** (`brew install openjdk@17` → `/opt/homebrew/opt/openjdk@17`). |
| Deps | `uv pip install -e ".[viz,dashboard]"`. Notebook 02 imports `KafkaProducer` from the pinned **`kafka-python==2.0.2`** — no extra Kafka package is needed. |
| Jupyter kernel | Register a kernel with `JAVA_HOME`, `PYSPARK_PYTHON`, `PYSPARK_DRIVER_PYTHON`, and `SPARK_DRIVER_MEMORY=10g` in its `env`, and select it in VSCode. |

> **Why `PYSPARK_PYTHON` matters:** without it, Spark's Python worker falls back to
> the system `python3` (3.14) and dies with `ModuleNotFoundError: No module named 'typing.io'`.

The batch notebook includes saved analysis and metrics from a previous run. The producer and inference notebooks show offline previews using local CSVs and the saved model. Run from the repository root. The live cells require Kafka.

## Per-notebook status

### 01 — `01_batch_ml_energy_prediction.ipynb`
- Loads the data and keeps the original exploratory analysis (EDA), then builds
  the **model** from the shared package:
  - `datasets.build_training_frame(spark, config)` assembles the labelled frame
    over real 6-hour `interval_start` timestamps and calls
    `features.engineer_features` (time-of-day from `floor(hour / 6)`, not a string
    bucket) — so batch and streaming compute features identically.
  - `features.build_estimator_pipeline(gbt)` wraps the estimator in the shared
    preprocessing stages: `Imputer → wind-direction SQLTransformer →
    StringIndexer/OneHotEncoder (primary_use **and** meter_type) →
    VectorAssembler → GBTRegressor`. The persisted model is therefore
    self-contained, and `meter_type` is kept as a predictor.
  - Outlier bounds are fit on the **training split only**
    (`datasets.compute_outlier_bounds` / `filter_outliers`), removing the earlier
    pre-split imputation/outlier leak. Evaluation uses `metrics.evaluate`
    (its RMSLE clamps negatives before `log1p`).
- **CV grid** is trimmed for tractable local runs:
  `maxDepth[3,5] × maxIter[10,20] × stepSize[0.1]` (4 combos × 3 folds = 12 GBT
  fits), versus the full `src` grid of `maxDepth[2,4,6] × maxIter[10,20,50] ×
  stepSize[0.05,0.1,0.2]` (81 fits) which is intractable on a single machine over
  the full dataset. Re-run locally to obtain current metrics.
- The model is saved to `config.paths.model` (`models/energy_pipeline_model`
  with `ARTIFACT_ROOT=models`), which notebook 03 loads.
- **Data paths:** the notebook uses root-relative paths (`data/meters.csv`). If
  you see `PATH_NOT_FOUND`, set `"jupyter.notebookFileRoot": "${workspaceFolder}"`.

### 02 — `02_kafka_producer.ipynb`
- The preview displays the JSON payload for three site intervals. The producer averages each weather column by site and six-hour interval before batching. Each event uses the interval start in the configured Spark time zone.
- Run `make kafka-up` and start the subscription in 03 before publishing. Set `PRODUCER_MAX_BATCHES` to limit the demo. The default publishes the complete CSV.

### 03 — `03_spark_streaming_prediction.ipynb`
- The offline preview decodes a sample payload, joins buildings, expands meter types and scores the records with the saved model. The tables show individual predictions and totals for the sample.
- Restart the kernel before running the live section so Spark can load the Kafka connector. The queries use `startingOffsets=latest`. Keep 02 publishing while the queries run.
- Use fresh output and checkpoint directories for a new replay. Older weather messages may contain hourly readings or the legacy notebook format. The current consumer expects one event per site and six-hour interval.

## Infra reference
- Start Kafka only: `make kafka-up` · full stack (Kafka+Prometheus+Grafana): `make up` · stop: `make down`.
- Broker reachable from the host at `localhost:9092` (advertised listener).
