"""
End-to-end training script for time series forecasting.
"""
import argparse
import json
import os
import time
import warnings
import numpy as np
import torch
import torch.nn as nn

from data_utils import load_csv, prepare_data, create_dataloaders, inverse_transform
from evaluate import all_metrics, plot_predictions

warnings.filterwarnings("ignore", category=FutureWarning)


def train_lstm(args):
    from models.lstm import LSTMForecaster

    train_dataset, val_dataset, test_dataset, scaler = prepare_data(
        df, target_col=args.target,
        seq_len=args.seq_len, forecast_horizon=args.horizon,
        val_split=args.val_split, test_split=args.test_split,
    )

    train_loader = create_dataloaders(train_dataset, args.batch_size)
    val_loader = create_dataloaders(val_dataset, args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = LSTMForecaster(
        input_size=1, hidden_size=args.hidden_size,
        num_layers=args.num_layers, dropout=args.dropout,
        output_size=args.horizon,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    criterion = nn.MSELoss()

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).squeeze(-1)
            optimizer.zero_grad()
            pred = model(x)
            loss = criterion(pred, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device).squeeze(-1)
                pred = model(x)
                val_loss += criterion(pred, y).item()

        scheduler.step(val_loss)
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{args.epochs}] Train: {train_loss/len(train_loader):.6f}, Val: {val_loss/len(val_loader):.6f}")

    return model, scaler, test_dataset


def train_transformer(args):
    from models.transformer_forecast import TransformerForecaster

    train_dataset, val_dataset, test_dataset, scaler = prepare_data(
        df, target_col=args.target,
        seq_len=args.seq_len, forecast_horizon=args.horizon,
        val_split=args.val_split, test_split=args.test_split,
    )

    train_loader = create_dataloaders(train_dataset, args.batch_size)
    val_loader = create_dataloaders(val_dataset, args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerForecaster(
        input_size=1, d_model=args.hidden_size, nhead=args.nhead,
        num_encoder_layers=args.num_layers, num_decoder_layers=args.num_layers,
        output_size=args.horizon,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    for epoch in range(args.epochs):
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device).squeeze(-1)
            optimizer.zero_grad()
            pred = model(x, x)[:, -1, :]
            loss = criterion(pred, y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{args.epochs}] Train Loss: {train_loss/len(train_loader):.6f}")

    return model, scaler, test_dataset


def train_prophet(args):
    from models.prophet_wrapper import ProphetWrapper
    prophet_df = df.reset_index().rename(columns={df.index.name or "ds": "ds", args.target: "y"})
    if "ds" not in prophet_df.columns:
        prophet_df["ds"] = pd.to_datetime(prophet_df.index)
    model = ProphetWrapper()
    model.fit(prophet_df)

    forecast = model.predict(periods=args.horizon)
    model.plot_forecast(forecast, "prophet_forecast.png")
    model.plot_components(forecast, "prophet_components.png")

    print(f"Forecast stats: {json.dumps(model.get_forecast_stats(forecast), indent=2)}")
    return model, forecast


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time Series Forecasting")
    parser.add_argument("--data", type=str, required=True, help="Path to CSV data")
    parser.add_argument("--target", type=str, default="value", help="Target column name")
    parser.add_argument("--model", type=str, default="lstm", choices=["lstm", "transformer", "prophet"])
    parser.add_argument("--seq-len", type=int, default=30, help="Input sequence length")
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--nhead", type=int, default=4, help="Transformer heads")
    parser.add_argument("--val-split", type=float, default=0.15)
    parser.add_argument("--test-split", type=float, default=0.15)
    parser.add_argument("--save", type=str, default=None, help="Save model path")
    args = parser.parse_args()

    import pandas as pd
    df = pd.read_csv(args.data)
    print(f"Loaded {len(df)} rows from {args.data}")

    if args.model == "lstm":
        model, scaler, test_dataset = train_lstm(args)
        # Evaluate
        test_loader = create_dataloaders(test_dataset, args.batch_size)
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(model.device)
                pred = model(x).cpu().numpy()
                all_preds.extend(pred)
                all_true.extend(y.numpy())
        all_preds = np.array(all_preds).flatten()
        all_true = np.array(all_true).flatten()
        all_preds = inverse_transform(all_preds, scaler)
        all_true = inverse_transform(all_true, scaler)
        metrics = all_metrics(all_true, all_preds)
        print(f"\nTest Metrics: {json.dumps(metrics, indent=2)}")
        plot_predictions(all_true[:100], all_preds[:100], output_path="lstm_forecast.png")

    elif args.model == "transformer":
        model, scaler, test_dataset = train_transformer(args)
        test_loader = create_dataloaders(test_dataset, args.batch_size)
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for x, y in test_loader:
                x = x.to(model.device)
                pred = model(x, x)[:, -1, :].cpu().numpy()
                all_preds.extend(pred)
                all_true.extend(y.numpy())
        all_preds = np.array(all_preds).flatten()
        all_true = np.array(all_true).flatten()
        all_preds = inverse_transform(all_preds, scaler)
        all_true = inverse_transform(all_true, scaler)
        metrics = all_metrics(all_true, all_preds)
        print(f"\nTest Metrics: {json.dumps(metrics, indent=2)}")
        plot_predictions(all_true[:100], all_preds[:100], output_path="transformer_forecast.png")

    elif args.model == "prophet":
        model, forecast = train_prophet(args)

    if args.save and args.model != "prophet":
        torch.save(model.state_dict(), args.save)
        print(f"Model saved to {args.save}")
