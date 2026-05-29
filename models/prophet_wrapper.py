"""
Facebook Prophet wrapper for quick time series baselines.
"""
import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.plot import plot_plotly


class ProphetWrapper:
    """Wrapper around Facebook Prophet for time series forecasting."""

    def __init__(
        self,
        seasonality_mode: str = "multiplicative",
        yearly_seasonality: bool | int = "auto",
        weekly_seasonality: bool | int = "auto",
        daily_seasonality: bool | int = "auto",
        changepoint_prior_scale: float = 0.05,
        seasonality_prior_scale: float = 10.0,
        holidays_prior_scale: float = 10.0,
    ):
        self.model = Prophet(
            seasonality_mode=seasonality_mode,
            yearly_seasonality=yearly_seasonality,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=daily_seasonality,
            changepoint_prior_scale=changepoint_prior_scale,
            seasonality_prior_scale=seasonality_prior_scale,
            holidays_prior_scale=holidays_prior_scale,
        )

    def fit(self, df: pd.DataFrame, holidays: pd.DataFrame | None = None):
        """
        Fit Prophet model.

        Args:
            df: DataFrame with 'ds' (datetime) and 'y' (value) columns
            holidays: Optional DataFrame with holiday dates
        """
        if "ds" not in df.columns or "y" not in df.columns:
            raise ValueError("DataFrame must have 'ds' and 'y' columns")

        if holidays is not None:
            for _, row in holidays.iterrows():
                self.model.add_country_holidays(row["country"])

        self.model.fit(df)
        return self

    def predict(self, periods: int = 30, freq: str = "D") -> pd.DataFrame:
        """Generate forecast for specified number of periods."""
        future = self.model.make_future_dataframe(periods=periods, freq=freq)
        forecast = self.model.predict(future)
        return forecast

    def plot_forecast(self, forecast: pd.DataFrame, output_path: str = "forecast.png"):
        """Plot forecast components."""
        from prophet.plot import add_changepoints_to_plot
        import matplotlib.pyplot as plt

        fig = self.model.plot(forecast)
        ax = fig.gca()
        add_changepoints_to_plot(ax.gca(), self.model, forecast)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"Forecast plot saved to {output_path}")

    def plot_components(self, forecast: pd.DataFrame, output_path: str = "components.png"):
        """Plot forecast components (trend, seasonality)."""
        fig = self.model.plot_components(forecast)
        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
        plt.close()
        print(f"Components plot saved to {output_path}")

    def get_trend(self, forecast: pd.DataFrame) -> pd.Series:
        return forecast["trend"]

    def get_seasonal_components(self, forecast: pd.DataFrame) -> dict:
        """Extract seasonal components."""
        components = {}
        for col in forecast.columns:
            if "seasonal" in col.lower() or "weekly" in col.lower() or "yearly" in col.lower() or "daily" in col.lower():
                components[col] = forecast[col]
        return components

    def get_forecast_stats(self, forecast: pd.DataFrame) -> dict:
        """Get forecast statistics."""
        return {
            "forecast_mean": float(forecast["yhat"].mean()),
            "forecast_std": float(forecast["yhat"].std()),
            "trend_direction": "up" if forecast["trend"].iloc[-1] > forecast["trend"].iloc[0] else "down",
            "max_uncertainty": float((forecast["yhat_upper"] - forecast["yhat_lower"]).max()),
        }
