"""Feature-engineering tests, including the train/serve skew regression."""

from __future__ import annotations

import datetime as dt
import json

import pytest
from pyspark.ml import Pipeline
from pyspark.ml.regression import GBTRegressor

from energy_pipeline import datasets, features, producer, stream_infer
from energy_pipeline.config import Config, Paths


def _sample_rows():
    # One row per 6-hour interval so all four time buckets are exercised.
    base = dt.datetime(2022, 6, 1)
    rows = []
    for i, hour in enumerate([0, 6, 12, 18]):
        rows.append(
            {
                "event_time": base.replace(hour=hour),
                "site_id": 1,
                "building_id": 100 + i,
                "primary_use": "Education",
                "meter_type": "e",
                "square_feet": 10000 + i,
                "floor_count": 3,
                "year_built": 1995,
                "air_temperature": 20.0,
                "cloud_coverage": 2.0,
                "dew_temperature": 10.0,
                "sea_level_pressure": 1013.0,
                "wind_direction": 180.0,
                "wind_speed": 5.0,
                "latent_y": 0.1,
                "latent_s": 0.2,
                "latent_r": 0.3,
                "energy_consumption": 500.0 + 10 * i,
            }
        )
    return rows


def test_time_features_are_not_collapsed(spark):
    """Regression for the original bug where time_sin/time_cos were always 0.

    The integer-vs-string ``time_interval`` mismatch made every cyclical time
    feature collapse to zero at serving time. With the shared module the four
    intervals must produce distinct, non-trivial encodings.
    """
    df = features.engineer_features(spark.createDataFrame(_sample_rows()), ts_col="event_time")
    intervals = {r["time_interval_num"] for r in df.select("time_interval_num").collect()}
    assert intervals == {0, 1, 2, 3}

    sins = {round(r["time_sin"], 6) for r in df.select("time_sin").collect()}
    assert len(sins) > 1, "time_sin collapsed to a single value (skew bug regression)"


def test_train_serve_parity(spark, tmp_path):
    """Compare actual training and Kafka inputs after fitting one preprocessor."""
    config = Config(paths=Paths(data_root=str(tmp_path)))
    (tmp_path / "building_information.csv").write_text(
        "site_id,building_id,primary_use,square_feet,floor_count,row_id,year_built,"
        "latent_y,latent_s,latent_r\n1,102,Education,10002,3,1,1995,0.1,0.2,0.3\n"
    )
    buildings = datasets.load_buildings(spark, config)
    (tmp_path / "meters.csv").write_text(
        "building_id,meter_type,ts,value,row_id\n102,e,2022-06-01 13:00:00,500,1\n"
    )
    (tmp_path / "weather.csv").write_text(
        "site_id,timestamp,air_temperature,cloud_coverage,dew_temperature,"
        "sea_level_pressure,wind_direction,wind_speed\n"
        "1,2022-06-01 13:00:00,18,,10,1013,180,5\n"
        "1,2022-06-01 17:00:00,22,2,10,1013,180,5\n"
    )
    train = datasets.build_training_frame(spark, config)
    intervals = producer.load_intervals(config.paths.weather)
    payload = producer.weather_payload(intervals.to_dict("records"))
    raw = spark.createDataFrame([(json.dumps(payload),)], ["value"])
    serving = stream_infer.build_feature_frame(raw, buildings, config).where("meter_type = 'e'")

    model = Pipeline(stages=features.build_preprocessing_stages()).fit(train)
    expected = model.transform(train).select("features").first().features
    (actual,) = model.transform(serving).select("features").collect()
    assert actual.features.toArray() == pytest.approx(expected.toArray())


def test_building_features(spark):
    df = features.engineer_features(spark.createDataFrame(_sample_rows()), ts_col="event_time")
    first = df.first()
    assert first["decade"] == 1990
    assert first["log_square_feet"] > 0


def test_pipeline_produces_feature_vector(spark):
    """The shared preprocessing stages must fit and emit a 'features' vector,
    proving imputation/encoding/assembly live inside the persisted model."""
    df = features.engineer_features(spark.createDataFrame(_sample_rows()), ts_col="event_time")
    estimator = GBTRegressor(
        featuresCol="features", labelCol="energy_consumption", maxIter=2, maxDepth=2
    )
    model = features.build_estimator_pipeline(estimator).fit(df)
    out = model.transform(df)
    assert "features" in out.columns
    assert "prediction" in out.columns


def test_wind_direction_imputed_before_encoding(spark):
    """A null wind_direction must be imputed before the cyclical encoding runs,
    so wind_dir_sin/cos are never null in the assembled feature space."""
    rows = _sample_rows()
    rows[0]["wind_direction"] = None  # missing reading
    df = features.engineer_features(spark.createDataFrame(rows), ts_col="event_time")
    estimator = GBTRegressor(
        featuresCol="features", labelCol="energy_consumption", maxIter=2, maxDepth=2
    )
    model = features.build_estimator_pipeline(estimator).fit(df)
    out = model.transform(df).select("wind_dir_sin", "wind_dir_cos").collect()
    assert all(r["wind_dir_sin"] is not None and r["wind_dir_cos"] is not None for r in out)
