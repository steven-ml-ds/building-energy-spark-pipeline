"""Rolling six-hour electricity forecasts for known buildings in the 2022 dataset."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

from pyspark.ml import PipelineModel
from pyspark.ml.feature import SQLTransformer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F

from . import datasets, features
from .config import Config, load_config
from .schemas import WEATHER_NUMERIC_COLS
from .spark import build_spark

LABEL = "energy_consumption"
VALIDATION_START = "2022-10-01"
TEST_START = "2022-11-01"
END = "2023-01-01"
PARTITIONS = 24
HISTORY_INPUTS = (
    "last_week",
    "last_day",
    "last_interval",
    "slot_mean",
    "slot_count",
    "missing_day",
    "missing_interval",
)


def complete_intervals(meters: DataFrame) -> DataFrame:
    """Require exactly one non-null reading for each of the six local hours."""
    hourly = meters.withColumn("interval_start", datasets._interval_start("ts"))
    return (
        hourly.groupBy("building_id", "meter_type", "interval_start")
        .agg(
            F.sum("value").alias(LABEL),
            F.count("*").alias("rows"),
            F.countDistinct(F.hour("ts")).alias("hours"),
            F.count("value").alias("readings"),
        )
        .where("rows = 6 AND hours = 6 AND readings = 6")
        .drop("rows", "hours", "readings")
    )


def add_history(frame: DataFrame) -> DataFrame:
    # Order by local calendar slot so missing rows and daylight saving do not shift lags.
    slot = F.datediff("interval_start", F.lit("2022-01-01")) * 4 + F.hour("interval_start") / 6
    history = Window.partitionBy("building_id", "meter_type").orderBy(slot.cast("long"))
    same_slot = (
        Window.partitionBy("building_id", "meter_type", F.hour("interval_start"))
        .orderBy(slot.cast("long"))
        .rangeBetween(-28, -1)
    )
    return (
        frame.withColumn("last_week", F.max(LABEL).over(history.rangeBetween(-28, -28)))
        .withColumn("last_day", F.max(LABEL).over(history.rangeBetween(-4, -4)))
        .withColumn("last_interval", F.max(LABEL).over(history.rangeBetween(-1, -1)))
        .withColumn("slot_mean", F.avg(LABEL).over(same_slot))
        .withColumn("slot_count", F.count(LABEL).over(same_slot))
        .withColumn("missing_day", F.col("last_day").isNull().cast("int"))
        .withColumn("missing_interval", F.col("last_interval").isNull().cast("int"))
        .withColumn("last_day", F.coalesce("last_day", "last_week"))
        .withColumn("last_interval", F.coalesce("last_interval", "last_week"))
    )


def split(frame: DataFrame, test: bool) -> tuple[DataFrame, DataFrame]:
    start = TEST_START if test else VALIDATION_START
    end = END if test else TEST_START
    timestamp = F.col("interval_start")
    train = frame.where((timestamp >= "2022-01-01") & (timestamp < start))
    evaluation = frame.where((timestamp >= start) & (timestamp < end))
    return train, evaluation


def building_errors(predictions: DataFrame) -> DataFrame:
    """Score both methods on exactly the same rows and give each building equal weight."""
    errors = predictions.select(
        "building_id",
        LABEL,
        F.abs(F.col(LABEL) - F.col("last_week")).alias("weekly"),
        F.abs(F.col(LABEL) - F.col("prediction")).alias("model"),
    )
    return errors.groupBy("building_id").agg(
        F.count("*").alias("rows"),
        F.sum(LABEL).alias("total"),
        F.sum(F.col(LABEL) ** 2).alias("squares"),
        F.avg("weekly").alias("weekly_mae"),
        F.avg("model").alias("model_mae"),
        F.sum(F.col("weekly") ** 2).alias("weekly_sse"),
        F.sum(F.col("model") ** 2).alias("model_sse"),
    )


def compare(predictions: DataFrame) -> dict:
    # Pooled R² uses the global mean, not an average of per-building R² values.
    sst = F.sum("squares") - F.sum("total") ** 2 / F.sum("rows")
    return (
        building_errors(predictions)
        .agg(
            F.sum("rows").alias("scored_intervals"),
            F.count("*").alias("buildings"),
            F.sum((F.col("model_mae") < F.col("weekly_mae")).cast("int")).alias("model_wins"),
            F.when(sst > 0, 1 - F.sum("weekly_sse") / sst).alias("weekly_r2"),
            F.when(sst > 0, 1 - F.sum("model_sse") / sst).alias("model_r2"),
            F.avg("weekly_mae").alias("weekly_building_mae"),
            F.avg("model_mae").alias("model_building_mae"),
            F.sqrt(F.sum("weekly_sse") / F.sum("rows")).alias("weekly_rmse"),
            F.sqrt(F.sum("model_sse") / F.sum("rows")).alias("model_rmse"),
        )
        .first()
        .asDict()
    )


def meter_audit(meters: DataFrame) -> DataFrame:
    """Separate the suspect steam series from its peers without altering the source."""
    suspect = (F.col("building_id") == 1099) & (F.col("meter_type") == "s")
    return meters.groupBy("meter_type", suspect.alias("steam_1099")).agg(
        F.count("value").alias("readings"),
        F.percentile_approx("value", 0.5).alias("median"),
        F.max("value").alias("maximum"),
        F.sum(F.col("value") ** 2).alias("sum_squares"),
    )


def previous_weather(weather: DataFrame) -> DataFrame:
    """Use only observations from the preceding six-hour block for each site."""
    direction = F.radians("wind_direction")
    averages = [F.avg(c).alias(c) for c in WEATHER_NUMERIC_COLS if c != "wind_direction"]
    grouped = (
        weather.withColumn("interval_start", datasets._interval_start("timestamp"))
        .groupBy("site_id", "interval_start")
        .agg(*averages, F.avg(F.sin(direction)).alias("y"), F.avg(F.cos(direction)).alias("x"))
    )
    # Opposing directions have no meaningful mean bearing.
    bearing = F.when(
        F.col("x") ** 2 + F.col("y") ** 2 > 1e-12,
        F.pmod(F.degrees(F.atan2("y", "x")), F.lit(360.0)),
    )
    # Shift in local wall time, even when a daylight-saving transition crosses the block.
    next_slot = F.expr(
        "CAST(CAST(interval_start AS TIMESTAMP_NTZ) + INTERVAL 6 HOURS AS TIMESTAMP)"
    )
    return (
        grouped.withColumn("wind_direction", bearing)
        .drop("x", "y")
        .withColumn("interval_start", next_slot)
    )


def observations(frame: DataFrame, timestamp: str, test: bool) -> DataFrame:
    """Restrict the source before any aggregation, history calculation or fit."""
    cutoff = END if test else TEST_START
    return frame.where((F.col(timestamp) >= "2022-01-01") & (F.col(timestamp) < cutoff))


def run(spark: SparkSession, config: Config, test: bool, output: Path | None = None) -> dict:
    meters = observations(datasets.load_meters(spark, config), "ts", test).where("meter_type = 'e'")
    intervals = add_history(complete_intervals(meters))
    buildings = datasets.load_buildings(spark, config)
    weather = previous_weather(
        observations(datasets.load_weather(spark, config), "timestamp", test)
    )
    frame = intervals.join(buildings, "building_id").join(
        weather, ["site_id", "interval_start"], "left"
    )
    prepared = features.engineer_features(frame, "interval_start")
    prepared = features.add_weekly_features(prepared, "interval_start")
    # Spark samples feature bins by partition. Fix the input order before fitting.
    prepared = (
        prepared.repartition(PARTITIONS, "building_id")
        .sortWithinPartitions("building_id", "interval_start")
        .persist()
    )
    try:
        return evaluate(prepared, config, test, output)
    finally:
        prepared.unpersist()


def fingerprint(frame: DataFrame) -> str:
    """Order-independent checksum of scoped inputs or predictions, without exporting readings."""
    hashes = F.xxhash64(*frame.columns).cast("decimal(38,0)")
    return str(frame.select(F.sum(hashes)).first()[0])


def fit_variant(train: DataFrame, inputs: tuple[str, ...], seed: int, log_target: bool):
    estimator = GBTRegressor(labelCol=LABEL, maxDepth=3, maxIter=10, seed=seed)
    pipeline = features.build_estimator_pipeline(estimator, inputs)
    if log_target:
        # Compress the right tail during fitting and restore the original scale for scoring.
        train = train.withColumn("log_usage", F.log1p(F.col(LABEL)))
        estimator.setLabelCol("log_usage").setPredictionCol("log_prediction")
        inverse = SQLTransformer(
            statement="SELECT *, GREATEST(0.0, EXP(log_prediction) - 1.0) AS prediction "
            "FROM __THIS__"
        )
        pipeline.setStages([*pipeline.getStages(), inverse])
    return pipeline.fit(train)


def historical_models(train: DataFrame) -> dict:
    """Compare an equal-weight mean with weights estimated from training data only."""
    average = SQLTransformer(statement="SELECT *, slot_mean AS prediction FROM __THIS__")
    inputs = ["last_week", "last_day", "last_interval", "slot_mean"]
    assembler = VectorAssembler(inputCols=inputs, outputCol="history_vector")
    # A zero intercept keeps the estimate proportional to building load.
    blend = LinearRegression(
        featuresCol="history_vector",
        labelCol=LABEL,
        predictionCol="raw_estimate",
        fitIntercept=False,
        solver="normal",
    )
    fitted = blend.fit(assembler.transform(train))
    # Distributed reduction order can perturb the last digits of the fitted weights.
    # Freeze the deployed expression at a precision finer than the meter readings.
    weights = {name: round(float(value), 10) for name, value in zip(inputs, fitted.coefficients)}
    terms = " + ".join(f"{value:.10f} * {name}" for name, value in weights.items())
    estimate = SQLTransformer(
        statement=f"SELECT *, GREATEST(0.0, {terms}) AS prediction FROM __THIS__"
    )
    model = PipelineModel(stages=[estimate])
    return {
        "slot_mean": (PipelineModel(stages=[average]), ["slot_mean"], None),
        "linear_blend": (model, inputs, weights),
    }


def evaluate(frame: DataFrame, config: Config, test: bool, output: Path | None = None) -> dict:
    train, evaluation = split(frame, test)
    eligible = evaluation.where("last_week IS NOT NULL")
    # All variants fit on the same cohort, including the same history availability rule.
    train = train.where("last_week IS NOT NULL")
    weekly = tuple(features.WEEKLY_INPUTS)
    variants = {
        "previous_weather": (),
        "weekly": weekly,
        "history": weekly + HISTORY_INPUTS,
        "history_log": weekly + HISTORY_INPUTS,
    }
    candidates = {
        name: (
            fit_variant(train, inputs, config.model.seed, name == "history_log"),
            [*features.ASSEMBLER_INPUTS, *inputs],
            None,
        )
        for name, inputs in variants.items()
    }
    candidates.update(historical_models(train))
    results = {}
    for name, (model, inputs, weights) in candidates.items():
        predictions = model.transform(eligible)
        result = compare(predictions)
        if not result["scored_intervals"]:
            raise ValueError("No evaluation intervals have a matching previous week")
        result["features"] = inputs
        if weights is not None:
            result["weights"] = weights
        result["prediction_checksum"] = fingerprint(
            predictions.select("building_id", "interval_start", "prediction")
        )
        if output:
            path = str(output / name)
            model.save(path)
            restored = PipelineModel.load(path).transform(eligible)
            if (
                fingerprint(restored.select("building_id", "interval_start", "prediction"))
                != result["prediction_checksum"]
            ):
                raise ValueError(f"Reloaded {name} predictions differ")
        results[name] = {
            key: round(value, 10) if isinstance(value, float) else value
            for key, value in result.items()
        }
    return {
        "period": "test" if test else "validation",
        "intervals": evaluation.count(),
        "training_intervals": train.count(),
        "training_checksum": fingerprint(train),
        "evaluation_checksum": fingerprint(eligible),
        "seed": config.model.seed,
        "partitions": PARTITIONS,
        "max_depth": 3,
        "max_iter": 10,
        "spark": frame.sparkSession.version,
        "python": platform.python_version(),
        "timezone": frame.sparkSession.conf.get("spark.sql.session.timeZone"),
        "models": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--test", action="store_true", help="Use the held-out November–December set")
    mode.add_argument("--audit", action="store_true", help="Inspect raw meter scales only")
    parser.add_argument("--output", type=Path, help="New directory for models, metrics and chart")
    args = parser.parse_args()
    config = load_config()
    spark = build_spark(config)
    try:
        if args.audit:
            meters = observations(datasets.load_meters(spark, config), "ts", test=False)
            meter_audit(meters.where(F.col("ts") < VALIDATION_START)).show(truncate=False)
        else:
            if args.output:
                args.output = args.output.resolve()
                args.output.mkdir(parents=True, exist_ok=False)
            report = run(spark, config, args.test, args.output)
            if args.output:
                from .forecast_report import save_report

                save_report(report, args.output)
            print(json.dumps(report, indent=2))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
