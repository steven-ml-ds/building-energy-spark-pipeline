from datetime import datetime, timedelta

import pytest
from pyspark.sql import functions as F

from energy_pipeline import backtest, features
from energy_pipeline.schemas import WEATHER_NUMERIC_COLS


def test_complete_intervals_reject_missing_and_duplicate_hours(spark):
    start = datetime(2022, 1, 1)
    rows = [(1, "e", start + timedelta(hours=h), 2.0) for h in range(6)]
    rows += [(2, "e", start + timedelta(hours=h), 2.0) for h in range(5)]
    rows.append((2, "e", start, 2.0))
    frame = spark.createDataFrame(rows, ["building_id", "meter_type", "ts", "value"])
    (interval,) = backtest.complete_intervals(frame).collect()
    assert interval.building_id == 1
    assert interval.energy_consumption == 12


def test_weekly_baseline_uses_exact_slot_and_prior_split(spark):
    start = datetime(2022, 9, 24, 6)
    rows = [(1, "e", start + timedelta(days=d), float(d)) for d in (0, 1, 7, 9, 38)]
    rows.append((2, "e", start + timedelta(days=7), 30.0))
    frame = spark.createDataFrame(
        rows, ["building_id", "meter_type", "interval_start", backtest.LABEL]
    )
    history = backtest.add_history(frame)
    train, validation = backtest.split(history, test=False)
    assert train.count() == 2
    assert {r.energy_consumption: r.last_week for r in validation.collect()} == {
        7.0: 0.0,
        9.0: None,
        30.0: None,
    }
    _, test = backtest.split(history, test=True)
    assert test.first().energy_consumption == 38


def test_compare_weights_buildings_equally(spark):
    frame = spark.createDataFrame(
        [(1, 10.0, 12.0, 10.0), (1, 10.0, 12.0, 10.0), (2, 10.0, 10.0, 14.0)],
        ["building_id", backtest.LABEL, "last_week", "prediction"],
    )
    scores = backtest.compare(frame)
    assert scores["model_wins"] == 1
    assert scores["weekly_building_mae"] == 1
    assert scores["model_building_mae"] == 2
    assert scores["model_r2"] is None
    assert scores["weekly_r2"] is None


def test_r2_uses_pooled_variance_across_buildings(spark):
    frame = spark.createDataFrame(
        [(1, 2.0, 3.0, 2.0), (2, 4.0, 3.0, 4.0)],
        ["building_id", backtest.LABEL, "last_week", "prediction"],
    )
    scores = backtest.compare(frame)
    assert scores["weekly_r2"] == 0
    assert scores["model_r2"] == 1


def test_audit_separates_suspect_steam_series(spark):
    meters = spark.createDataFrame(
        [(1099, "s", 9000.0), (1, "s", 1.0), (1099, "e", 2.0)],
        ["building_id", "meter_type", "value"],
    )
    groups = backtest.meter_audit(meters).collect()
    assert {(r.meter_type, r.steam_1099): r.maximum for r in groups} == {
        ("s", True): 9000.0,
        ("s", False): 1.0,
        ("e", False): 2.0,
    }


def test_previous_weather_has_no_future_observations(spark):
    start = datetime(2022, 10, 1)
    rows = [
        (1, start + timedelta(hours=h), temp, 0.0, 0.0, 0.0, angle, 1.0)
        for h, temp, angle in [(0, 10.0, 350.0), (1, 12.0, 10.0), (6, 99.0, 90.0)]
    ]
    raw = spark.createDataFrame(rows, ["site_id", "timestamp", *WEATHER_NUMERIC_COLS])
    first, second = backtest.previous_weather(raw).orderBy("interval_start").collect()
    assert first.interval_start == start + timedelta(hours=6)
    assert first.air_temperature == 11.0
    assert first.wind_direction % 360 == pytest.approx(0.0)
    assert second.air_temperature == 99.0


def test_weekly_features_follow_local_calendar(spark):
    start = datetime(2022, 10, 2, 18)
    times = [(start + timedelta(hours=h),) for h in (0, 6, 174)]
    frame = spark.createDataFrame(times, ["interval_start"])
    frame = features.add_time_features(frame, "interval_start")
    sunday, monday, next_monday = (
        features.add_weekly_features(frame, "interval_start").orderBy("interval_start").collect()
    )
    assert sunday.is_weekend == 1
    assert monday.is_weekend == 0
    assert monday.week_sin == pytest.approx(0.0)
    assert monday.week_cos == next_monday.week_cos == 1.0


def test_validation_excludes_holdout_before_processing(spark):
    rows = [(datetime(2022, 10, 31, 23),), (datetime(2022, 11, 1),)]
    frame = spark.createDataFrame(rows, ["ts"])
    (last,) = backtest.observations(frame, "ts", test=False).collect()
    assert last.ts == rows[0][0]


def test_history_uses_only_prior_slots_of_same_meter(spark):
    start = datetime(2022, 10, 1, 6)
    rows = [
        (1, "e", start + timedelta(hours=h), value)
        for h, value in [(0, 10.0), (144, 20.0), (162, 30.0), (168, 500.0), (174, 999.0)]
    ]
    rows.append((1, "s", start + timedelta(hours=144), 300.0))
    frame = spark.createDataFrame(
        rows, ["building_id", "meter_type", "interval_start", backtest.LABEL]
    )
    history = backtest.add_history(frame)
    row = history.where("energy_consumption = 500").first()
    assert (row.last_week, row.last_day, row.last_interval) == (10.0, 20.0, 30.0)
    assert (row.slot_mean, row.slot_count) == (15.0, 2)
    assert row.missing_day == row.missing_interval == 0
    earlier = history.where("energy_consumption = 20").first()
    assert earlier.last_week is None
    assert earlier.slot_mean == 10.0
    assert earlier.missing_day == earlier.missing_interval == 1


def test_history_ignores_changes_to_current_and_future_labels(spark):
    start = datetime(2022, 10, 1, 6)
    rows = [(1, "e", start + timedelta(days=d), float(d)) for d in range(10)]
    frame = spark.createDataFrame(
        rows, ["building_id", "meter_type", "interval_start", backtest.LABEL]
    )
    cutoff = start + timedelta(days=7)
    changed = frame.withColumn(
        backtest.LABEL,
        F.when(F.col("interval_start") >= cutoff, 999.0).otherwise(F.col(backtest.LABEL)),
    )

    def features_at_cutoff(source):
        return (
            backtest.add_history(source)
            .where(F.col("interval_start") == cutoff)
            .select(*backtest.HISTORY_INPUTS)
            .first()
        )

    assert features_at_cutoff(frame) == features_at_cutoff(changed)


def test_linear_blend_uses_only_history_at_prediction_time(spark):
    rows = [(float(i), float(i % 3), float(i % 2), float(i % 5), float(i)) for i in range(1, 30)]
    train = spark.createDataFrame(
        rows, ["last_week", "last_day", "last_interval", "slot_mean", backtest.LABEL]
    )
    models = backtest.historical_models(train)
    inputs = train.drop(backtest.LABEL)
    mean, _, _ = models["slot_mean"]
    blend, columns, weights = models["linear_blend"]
    assert mean.transform(inputs).first().prediction == inputs.first().slot_mean
    assert set(weights) == set(columns)
    predictions = blend.transform(inputs)
    assert predictions.where("prediction < 0").count() == 0
    assert predictions.where("abs(prediction - last_week) > 0.00001").count() == 0
