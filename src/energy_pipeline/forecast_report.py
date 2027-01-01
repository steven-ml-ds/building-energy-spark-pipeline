"""Save an offline comparison without needing a graphical display."""

from __future__ import annotations

import json
from pathlib import Path

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure


def save_report(report: dict, output: Path) -> None:
    models = report["models"]
    baseline = next(iter(models.values()))
    names = ["Last week", *[name.replace("_", " ").title() for name in models]]
    scores = [
        ("R²", "r2"),
        ("Mean building MAE", "building_mae"),
        ("RMSE", "rmse"),
    ]
    figure = Figure(figsize=(12, 5), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(1, 3, sharey=True)
    period = "October 2022 validation" if report["period"] == "validation" else "Nov–Dec 2022 test"
    figure.suptitle(
        f"Six-hour electricity forecasts   |   {period}\n"
        f"{baseline['buildings']:,} buildings · {baseline['scored_intervals']:,} matched intervals"
    )
    for axis, (title, key) in zip(axes, scores):
        values = [baseline[f"weekly_{key}"], *[m[f"model_{key}"] for m in models.values()]]
        bars = axis.barh(names, values, color=["#475569"] + ["#087e83"] * len(models))
        axis.set_title("R²    ·    Goal 0.80" if key == "r2" else title)
        axis.spines[["top", "right"]].set_visible(False)
        axis.margins(x=0.25)
        axis.bar_label(bars, fmt="%.3f" if key == "r2" else "%.2f", padding=4)
        if key == "r2":
            axis.axvline(0.8, color="#be4b22", linestyle="--", label="Goal 0.80")
    axes[0].invert_yaxis()
    figure.savefig(output / "comparison.png", dpi=160)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
