"""Kafka weather producer (replaces the producer notebook).

Publish one weather event per site and six-hour interval. The event time is
the start of the observation interval in the Spark session's local time.

Run:
    python -m energy_pipeline.producer --batch-size 120 --interval 5
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from collections.abc import Iterator

import pandas as pd
from kafka import KafkaProducer

from .config import Config, load_config
from .schemas import WEATHER_NUMERIC_COLS

log = logging.getLogger("energy_pipeline.producer")


def load_intervals(weather_csv: str) -> pd.DataFrame:
    """Match the training frame's per-site weather averages before batching."""
    weather = pd.read_csv(weather_csv, parse_dates=["timestamp"])
    weather["timestamp"] = weather["timestamp"].dt.floor("6h")
    return (
        weather.groupby(["timestamp", "site_id"], as_index=False)[WEATHER_NUMERIC_COLS]
        .mean()
    )


def _iter_batches(df: pd.DataFrame, batch_size: int) -> Iterator[list[dict]]:
    for start in range(0, len(df), batch_size):
        chunk = df.iloc[start : start + batch_size]
        yield chunk.to_dict(orient="records")


def _to_event(record: dict) -> dict:
    event = {"site_id": int(record["site_id"]), "event_time": str(record["timestamp"])}
    for col in WEATHER_NUMERIC_COLS:
        value = record.get(col)
        event[col] = None if pd.isna(value) else float(value)
    return event


def weather_payload(rows: list[dict]) -> dict:
    return {
        "batch_ts": pd.Timestamp.utcnow().isoformat(),
        "rows": [_to_event(row) for row in rows],
    }


def run(
    config: Config, weather_csv: str, batch_size: int, interval: float, max_batches: int = 0
) -> None:
    df = load_intervals(weather_csv)
    log.info("Loaded %d site intervals; publishing in batches of %d", len(df), batch_size)
    producer = KafkaProducer(
        bootstrap_servers=config.kafka.bootstrap_servers,
        value_serializer=lambda v: json.dumps(v).encode("utf-8"),
        acks="all",
        retries=3,
    )

    try:
        for number, rows in enumerate(_iter_batches(df, batch_size), start=1):
            payload = weather_payload(rows)
            producer.send(config.kafka.weather_topic, value=payload)
            producer.flush()
            log.info("Published batch of %d events", len(rows))
            if max_batches and number >= max_batches:
                break
            time.sleep(interval)
    finally:
        producer.close()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = load_config()
    parser = argparse.ArgumentParser(description="Publish weather events to Kafka.")
    parser.add_argument("--weather-csv", default=config.paths.weather)
    parser.add_argument("--batch-size", type=int, default=120)
    parser.add_argument("--interval", type=float, default=5.0, help="Seconds between batches.")
    args = parser.parse_args()
    run(config, args.weather_csv, args.batch_size, args.interval)


if __name__ == "__main__":
    main()
