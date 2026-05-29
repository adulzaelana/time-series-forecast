"""
PyTorch LSTM model for time series forecasting.
"""
import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):
    """LSTM-based time series forecaster."""

    def __init__(
        self,
        input_size: int = 1,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
        bidirectional: bool = False,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.bidirectional = bidirectional
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True,
            bidirectional=bidirectional,
        )

        lstm_out_size = hidden_size * (2 if bidirectional else 1)
        self.fc = nn.Sequential(
            nn.Linear(lstm_out_size, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.to(self.device)
        lstm_out, (hidden, cell) = self.lstm(x)

        if self.bidirectional:
            hidden = torch.cat((hidden[-2, :, :], hidden[-1, :, :]), dim=1)
        else:
            hidden = hidden[-1, :, :]

        output = self.fc(hidden)
        return output

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return self.forward(x)


class SequenceDataset(torch.utils.data.Dataset):
    """Create sliding window sequences from time series data."""

    def __init__(
        self,
        data: torch.Tensor,
        seq_len: int = 30,
        forecast_horizon: int = 1,
        stride: int = 1,
    ):
        self.data = data
        self.seq_len = seq_len
        self.forecast_horizon = forecast_horizon
        self.stride = stride

        self.sequences, self.targets = self._create_sequences()

    def _create_sequences(self):
        sequences, targets = [], []
        for i in range(0, len(self.data) - self.seq_len - self.forecast_horizon + 1, self.stride):
            seq = self.data[i : i + self.seq_len]
            tgt = self.data[i + self.seq_len : i + self.seq_len + self.forecast_horizon]
            sequences.append(seq)
            targets.append(tgt)
        return torch.stack(sequences), torch.stack(targets)

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]
