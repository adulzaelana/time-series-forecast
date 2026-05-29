"""
Transformer-based time series forecasting model.
"""
import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for transformer."""

    def __init__(self, d_model: int, max_len: int = 5000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class TransformerForecaster(nn.Module):
    """Transformer-based time series forecaster."""

    def __init__(
        self,
        input_size: int = 1,
        d_model: int = 128,
        nhead: int = 8,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 3,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        output_size: int = 1,
        max_len: int = 5000,
    ):
        super().__init__()
        self.input_size = input_size
        self.d_model = d_model
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.input_proj = nn.Linear(input_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len, dropout)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            num_decoder_layers=num_decoder_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        self.output_proj = nn.Sequential(
            nn.Linear(d_model, dim_feedforward // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward // 2, output_size),
        )

    def forward(
        self,
        src: torch.Tensor,
        tgt: torch.Tensor | None = None,
    ) -> torch.Tensor:
        src = src.to(self.device)
        src = self.input_proj(src)
        src = self.pos_encoder(src)

        if tgt is not None:
            tgt = tgt.to(self.device)
            tgt = self.input_proj(tgt)
            tgt = self.pos_encoder(tgt)
            output = self.transformer(src, tgt)
        else:
            output = self.transformer(src, src)

        return self.output_proj(output)

    def predict(self, src: torch.Tensor, forecast_steps: int = 1) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            src = src.to(self.device)
            batch_size = src.shape[0]
            output = self.forward(src, src)
            return self.output_proj(output)[:, -forecast_steps:, :]
