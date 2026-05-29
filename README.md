# Time Series Forecasting

LSTM, Transformer, and Prophet models for time series prediction.

## Features

- **LSTM Forecaster** — configurable LSTM with dropout, bidirectional support
- **Transformer Forecaster** — encoder-decoder with positional encoding
- **Prophet Integration** — Meta's Prophet for quick baselines with seasonality
- **Comprehensive Metrics** — RMSE, MAE, MAPE, SMAPE, MASE
- **GPU Acceleration** — CUDA/ROCm for neural models
- **Visualization** — forecast vs actual plots, uncertainty bands

## Quick Start

```bash
pip install -r requirements.txt

# LSTM forecast
python train.py --data data.csv --target value --model lstm --epochs 100 --seq-len 30

# Transformer forecast
python train.py --data data.csv --model transformer --epochs 50

# Prophet baseline
python train.py --data data.csv --model prophet --horizon 30
```

## Models

| Model | Use Case | Best For |
|---|---|---|
| LSTM | General TS | Medium to long sequences |
| Transformer | Complex patterns | Multi-variate, long-range dependencies |
| Prophet | Business TS | Strong seasonality, holiday effects |

## Training Options

```
--seq-len       Input sequence length (default: 30)
--horizon       Forecast horizon (default: 1)
--epochs        Training epochs (default: 50)
--hidden-size   LSTM/Transformer hidden dimension (default: 128)
--num-layers    Number of layers (default: 2)
--batch-size    Batch size (default: 64)
--lr            Learning rate (default: 0.001)
```

## GPU Support

| Accelerator | Status |
|---|---|
| NVIDIA CUDA | ✅ Full |
| AMD ROCm | ✅ via HIP |
| CPU | ✅ Fallback |

## License

MIT
