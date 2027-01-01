# Six-hour electricity backtest

Run from the repository root using the same Python and JDK as the batch job.

```sh
python -m energy_pipeline.backtest --audit
python -m energy_pipeline.backtest
python -m energy_pipeline.backtest --test
```

The audit reports January–September raw hourly statistics by meter type and separates building 1099's steam
meter. Its extreme readings require unit and meter checks before using steam for training.
The electricity experiment uses known buildings from `meters.csv`. It requires one reading
for every hour of each six-hour interval. The GBT variants use depth 3 and 10 iterations. They use weather from
the previous six-hour block. Each site is joined by the exact next local interval, so
missing weather is handled by the training-fitted imputer. Wind direction is averaged
on the unit circle. The `weekly` variant adds a weekend flag and a sine/cosine encoding
of the 28 local slots in a week. Compare it with `previous_weather` to isolate this change.

The two historical baselines use meter readings alone. The earlier retrospective reference used weather from the target interval. The forecasting
experiment uses only observations available by the start of the target interval.

The default run trains on January through September 2022 and validates on October.
Validation filters both raw sources before aggregation to exclude November and December.
Reserve `--test` for the final comparison. It trains on January through October and
scores November and December. Each six-hour forecast can use readings available at
the start of that interval, including earlier observations from the evaluation period.

The weekly baseline repeats the same building's electricity use at the same local time
seven days earlier. All methods are scored only where this reading exists. Compare
`scored_intervals` with `intervals` to check coverage. Building MAE gives each building
equal weight. RMSE weights each interval equally. A win means strictly lower MAE for
that building. The target is pooled R² of at least 0.80 on the held-out electricity
intervals, calculated on the original scale using the global mean of the matched labels.
R² is undefined for a constant target. Report the baseline alongside it, since a high
pooled R² can conceal poor performance for individual buildings. The experiment does not publish or replace a model.

## Reproduce the October comparison

Use the pinned Python packages with `pip install -e ".[viz]"`, Python 3.11.15,
JDK 17, Spark 3.4.1 and the local 2022 CSVs. Run from the repository root.

```sh
SPARK_MASTER='local[2]' SPARK_SHUFFLE_PARTITIONS=24 SPARK_DRIVER_MEMORY=4g \
  MODEL_SEED=2025 SPARK_TIMEZONE=Australia/Melbourne \
  python -m energy_pipeline.backtest --output artifacts/october-replay
```

Use an unused directory each time. Each model is saved as a Spark PipelineModel,
reloaded, and checked against the original predictions. The output also includes
`metrics.json` and `comparison.png`. Compare the training, evaluation and prediction
checksums with [the versioned run](forecast/validation.json). These are order-independent
checksums of the processed rows, not hashes of the untouched files. The recorded
partitions and stable ordering reduce variation in Spark's split sampling. Compare
predictions rather than model directory bytes, which contain generated IDs.

The first two linear fits differed by about 1e-14 in the learned weights because
distributed floating-point sums can be reduced in different orders. Freeze the
learned expression at ten decimal places before evaluating and saving it. Report
metrics to the same precision. Prediction checksums still use the actual predictions
without rounding. This distinguishes reproducibility from agreement after formatting.

The fit and scoring cohorts both require a previous week reading. The history model
adds the previous six hours, same time yesterday, last week and a seven-day same-slot
mean and count. Missing recent observations use last week with explicit missing flags.
The log variant fits log1p usage to reduce the influence of the largest buildings and
converts back before evaluation. Supply the derived features when loading the model.
The existing Kafka feed supplies no meter history, so this remains an offline experiment.

## Findings and decisions

[October comparison](forecast/validation.png) · [Metrics and model settings](forecast/validation.json)

The [initial GBT-only comparison](forecast/october.json) used `gbt_*` metric keys.
The expanded report uses `model_*` for all candidates, including the linear model.
The four GBT prediction checksums match across both reports.

| Experiment | R² | Mean building MAE | RMSE | Buildings beating last week |
| --- | ---: | ---: | ---: | ---: |
| Last week | 0.94775 | 121.90 | 470.94 | — |
| Previous weather | 0.47435 | 660.00 | 1493.68 | 36 |
| Weekly calendar | 0.47435 | 660.00 | 1493.68 | 36 |
| History | 0.88009 | 264.56 | 713.40 | 73 |
| History, log target | 0.83320 | 218.51 | 841.40 | 219 |
| Seven-day same-slot mean | 0.95075 | 127.14 | 457.20 | 501 |
| Linear blend | 0.97060 | 104.19 | 353.25 | 565 |

1. The raw steam readings at building 1099 have a much larger scale than the other
   meters. Isolate electricity and report the steam series separately until its units
   are verified. The October baseline matched 116,746 of 118,247 complete intervals
   across 970 buildings. A separate pandas calculation confirmed the baseline.
2. Target-interval weather is unavailable at forecast time. Use the preceding block.
   Calendar alone had negligible effect on the shallow GBT. Earlier exploratory runs
   used a different training cohort and partition order. The table uses one fixed
   cohort for all variants.
3. Adding historical readings raised R² by 0.406 on the matched cohort. The log target
   improved mean building MAE but worsened pooled R². Both GBTs cleared 0.80 on validation.
   Weekly persistence led all three metrics against the GBT variants.
4. The same-slot mean improves pooled R² but raises mean building MAE. To preserve local
   scale, the linear model fits four weights on the training cohort with no intercept.
   Its inputs are last week, yesterday, the preceding block and the seven-day same-slot
   mean. The weights are 0.2252, 0.3654, 0.3103 and 0.1015 respectively. Negative
   estimates are floored at zero. This reduces RMSE by 25.0% and mean building MAE by
   14.5% relative to last week. The linear blend is the candidate for the sealed test.
   Keep weekly persistence as its reference. No holdout scores were computed.
