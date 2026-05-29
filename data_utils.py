"""
Data utilities for time series forecasting.
Handles loading, scaling, window creation, and splitting.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from typing import Tuple


def load_csv(path: str, target_col: str, date_col: str | None = None) -> pd.DataFrame:
    """Load time series data from CSV."""
    df = pd.read_csv(path)
    if date_col:
        df[date_col] = pd.to_datetime(df[date_col])
        df.set_index(date_col, inplace=True)
    return df


def prepare_data(
    df: pd.DataFrame,
    target_col: str,
    seq_len: int = 30,
    forecast_horizon: int = 1,
    val_split: float = 0.15,
    test_split: float = 0.15,
    scale_method: str = "minmax",
) -> Tuple:
    """
    Prepare time series data for training.

    Returns:
        train_loader, val_loader, test_loader, scaler
    """
    values = df[target_col].values.reshape(-1, 1)

    # Scale
    if scale_method == "minmax":
        scaler = MinMaxScaler()
    else:
        scaler = StandardScaler()

    scaled = scaler.fit_transform(values)
    tensor_data = torch.FloatTensor(scaled)

    # Sequential split (no shuffle for time series)
    n = len(tensor_data)
    test_len = int(n * test_split)
    val_len = int(n * val_split)
    train_len = n - val_len - test_len

    train_data = tensor_data[:train_len]
    val_data = tensor_data[train_len : train_len + val_len]
    test_data = tensor_data[train_len + val_len :]

    # Create datasets
    from models.lstm import SequenceDataset

    train_dataset = SequenceDataset(train_data, seq_len, forecast_horizon)
    val_dataset = SequenceDataset(val_data, seq_len, forecast_horizon)
    test_dataset = SequenceDataset(test_data, seq_len, forecast_horizon)

    return train_dataset, val_dataset, test_dataset, scaler


def create_dataloaders(
    dataset: torch.utils.data.Dataset,
    batch_size: int = 64,
    shuffle: bool = False,
) -> torch.utils.data.DataLoader:
    """Create DataLoader from dataset."""
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        pin_memory=torch.cuda.is_available(),
    )


def inverse_transform(
    predictions: np.ndarray,
    scaler,
) -> np.ndarray:
    """Inverse transform scaled predictions back to original scale."""
    return scaler.inverse_transform(predictions.reshape(-1, 1).reshape(-1, 1)).flatten()
