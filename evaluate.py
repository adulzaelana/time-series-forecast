"""
Evaluation metrics for time series forecasting.
"""
import numpy as np
import matplotlib.pyplot as plt


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def mape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)


def smape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    denominator = np.abs(y_true) + np.abs(y_pred)
    mask = denominator != 0
    return float(np.mean(2.0 * np.abs(y_true[mask] - y_pred[mask]) / denominator[mask]) * 100)


def mase(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray | None = None, seasonality: int = 1) -> float:
    if y_train is None:
        naive_errors = np.abs(np.diff(y_true, n=seasonality))
    else:
        naive_errors = np.abs(np.diff(y_train, n=seasonality))
    naive_mae = np.mean(naive_errors) if len(naive_errors) > 0 else 1.0
    return float(np.mean(np.abs(y_true - y_pred)) / naive_mae if naive_mae > 0 else 0.0)


def all_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "RMSE": rmse(y_true, y_pred),
        "MAE": mae(y_true, y_pred),
        "MAPE": mape(y_true, y_pred),
        "SMAPE": smape(y_true, y_pred),
    }


def plot_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str = "Forecast vs Actual",
    output_path: str = "forecast_vs_actual.png",
):
    plt.figure(figsize=(12, 5))
    plt.plot(y_true, label="Actual", color="blue", alpha=0.8)
    plt.plot(y_pred, label="Forecast", color="red", alpha=0.8, linestyle="--")
    plt.fill_between(
        range(len(y_pred)),
        y_pred - np.std(y_true - y_pred),
        y_pred + np.std(y_true - y_pred),
        alpha=0.2,
        color="red",
        label="Uncertainty (±1σ)",
    )
    plt.title(title)
    plt.xlabel("Time Step")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"Plot saved: {output_path}")
