from __future__ import annotations

from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from prophet import Prophet


TRAIN_PATH = Path(r"D:\Python_code\本科毕设\project5\各行业数据\德国_train.csv")
TEST_PATH = Path(r"D:\Python_code\本科毕设\project5\各行业数据\德国_test.csv")
OUTPUT_DIR = Path(r"D:\Python_code\Project2\outputs")
PLOT_PATH = OUTPUT_DIR / "germany_prophet_compare.png"
FORECAST_PATH = OUTPUT_DIR / "germany_prophet_forecast.csv"


def load_dataset(path: Path) -> pd.DataFrame:
    data = pd.read_csv(path)
    data["ds"] = pd.to_datetime(data["ds"])
    data["y"] = pd.to_numeric(data["y"])
    return data.sort_values("ds").reset_index(drop=True)


def infer_seasonalities(data: pd.DataFrame, max_components: int = 3) -> list[dict[str, float | int | str]]:
    values = data["y"].to_numpy(dtype=float)
    values = values - values.mean()

    sample_minutes = (data["ds"].iloc[1] - data["ds"].iloc[0]).total_seconds() / 60
    sample_days = sample_minutes / (24 * 60)

    freqs = np.fft.rfftfreq(len(values), d=1.0)
    power = np.abs(np.fft.rfft(values)) ** 2

    candidates: list[tuple[float, float]] = []
    min_period_steps = max(8, int(round((2 * 60) / sample_minutes)))
    max_period_steps = min(len(values) // 2, int(round((14 * 24 * 60) / sample_minutes)))

    for frequency, strength in zip(freqs[1:], power[1:]):
        if frequency <= 0:
            continue
        period_steps = 1.0 / frequency
        if min_period_steps <= period_steps <= max_period_steps:
            candidates.append((period_steps, float(strength)))

    candidates.sort(key=lambda item: item[1], reverse=True)

    selected: list[float] = []
    for period_steps, _ in candidates:
        period_days = period_steps * sample_days
        is_duplicate = any(abs(period_days - prev) / prev < 0.08 for prev in selected)
        is_harmonic = any(abs((period_days / prev) - round(period_days / prev)) < 0.05 for prev in selected)
        if not is_duplicate and not is_harmonic:
            selected.append(period_days)
        if len(selected) >= max_components:
            break

    seasonalities: list[dict[str, float | int | str]] = []
    for index, period_days in enumerate(sorted(selected)):
        if abs(period_days - 1.0) < 0.2:
            name = "daily_cycle"
        elif abs(period_days - 7.0) < 0.5:
            name = "weekly_cycle"
        else:
            name = f"cycle_{index + 1}"

        fourier_order = int(np.clip(round(period_days * 6), 3, 20))
        seasonalities.append(
            {
                "name": name,
                "period_days": period_days,
                "fourier_order": fourier_order,
            }
        )

    return seasonalities


def build_model(seasonalities: list[dict[str, float | int | str]]) -> Prophet:
    model = Prophet(
        growth="linear",
        daily_seasonality=False,
        weekly_seasonality=False,
        yearly_seasonality=False,
        changepoint_prior_scale=0.08,
        seasonality_prior_scale=15.0,
    )

    for seasonality in seasonalities:
        model.add_seasonality(
            name=str(seasonality["name"]),
            period=float(seasonality["period_days"]),
            fourier_order=int(seasonality["fourier_order"]),
        )

    return model


def plot_forecast(test_df: pd.DataFrame, result_df: pd.DataFrame, output_path: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12.8, 7.2), dpi=100)

    ax.plot(test_df["ds"], test_df["y"], color="#1f77b4", linewidth=2.0, label="Actual Load")
    ax.plot(result_df["ds"], result_df["yhat"], color="#ff7f0e", linewidth=2.0, label="Predicted Load")

    ax.set_xlabel("Time", fontsize=16)
    ax.set_ylabel("Power Load", fontsize=18, fontfamily="Times New Roman")
    ax.tick_params(axis="both", labelsize=12)
    ax.legend(loc="upper right", fontsize=14, frameon=True)

    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=6, maxticks=10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    train_df = load_dataset(TRAIN_PATH)
    test_df = load_dataset(TEST_PATH)
    seasonalities = infer_seasonalities(train_df)

    model = build_model(seasonalities)
    model.fit(train_df)

    future = test_df[["ds"]].copy()
    forecast = model.predict(future)

    result = test_df.merge(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]], on="ds", how="left")
    result.to_csv(FORECAST_PATH, index=False, encoding="utf-8-sig")
    plot_forecast(test_df, result, PLOT_PATH)

    mae = np.mean(np.abs(result["y"] - result["yhat"]))
    rmse = np.sqrt(np.mean((result["y"] - result["yhat"]) ** 2))

    print("Detected seasonalities:")
    for item in seasonalities:
        print(
            f"  - {item['name']}: period={item['period_days']:.4f} days, "
            f"fourier_order={item['fourier_order']}"
        )

    print(f"MAE: {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")
    print(f"Forecast file: {FORECAST_PATH}")
    print(f"Plot file: {PLOT_PATH}")


if __name__ == "__main__":
    main()
