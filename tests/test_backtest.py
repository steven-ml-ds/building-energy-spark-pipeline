from datetime import datetime, timedelta

from energy_pipeline import backtest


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
    history = backtest.add_baseline(frame)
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
    assert scores["gbt_wins"] == 1
    assert scores["weekly_building_mae"] == 1
    assert scores["gbt_building_mae"] == 2
    assert scores["gbt_r2"] is None
    assert scores["weekly_r2"] is None


def test_r2_uses_pooled_variance_across_buildings(spark):
    frame = spark.createDataFrame(
        [(1, 2.0, 3.0, 2.0), (2, 4.0, 3.0, 4.0)],
        ["building_id", backtest.LABEL, "last_week", "prediction"],
    )
    scores = backtest.compare(frame)
    assert scores["weekly_r2"] == 0
    assert scores["gbt_r2"] == 1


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


def test_validation_excludes_holdout_before_processing(spark):
    rows = [(datetime(2022, 10, 31, 23),), (datetime(2022, 11, 1),)]
    frame = spark.createDataFrame(rows, ["ts"])
    (last,) = backtest.observations(frame, "ts", test=False).collect()
    assert last.ts == rows[0][0]
