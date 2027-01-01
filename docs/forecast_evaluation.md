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
for every hour of each six-hour interval. The two models share fixed GBT depth 3 and 10 iterations. Both use weather from
the previous six-hour block. Each site is joined by the exact next local interval, so
missing weather is handled by the training-fitted imputer. Wind direction is averaged
on the unit circle. The `weekly` variant adds a weekend flag and a sine/cosine encoding
of the 28 local slots in a week. Compare it with `previous_weather` to isolate this change.

The earlier retrospective reference used weather from the target interval. The forecasting
experiment uses only observations available by the start of the target interval.

The default run trains on January through September 2022 and validates on October.
Validation filters both raw sources before aggregation to exclude November and December.
Reserve `--test` for the final comparison. It trains on January through October and
scores November and December. Each six-hour forecast can use readings available at
the start of that interval, including earlier observations from the evaluation period.

The weekly baseline repeats the same building's electricity use at the same local time
seven days earlier. Both methods are scored only where this reading exists. Compare
`scored_intervals` with `intervals` to check coverage. Building MAE gives each building
equal weight. RMSE weights each interval equally. A win means strictly lower MAE for
that building. The target is pooled R² of at least 0.80 on the held-out electricity
intervals, calculated on the original scale using the global mean of the matched labels.
R² is undefined for a constant target. Report the baseline alongside it, since a high
pooled R² can conceal poor performance for individual buildings. The experiment does not publish or replace a model.
