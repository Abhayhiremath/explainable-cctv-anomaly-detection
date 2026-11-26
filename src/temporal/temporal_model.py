import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Injects frame order information so the Transformer models activity evolution."""
    def __init__(self, d_model: int, max_len: int = 128):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))  # [1, max_len, d_model]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1), :]


class AdaptiveTemporalModel(nn.Module):
    """
    Objective 2: Adaptive temporal learning architecture for modelling
    activity evolution and distinguishing normal vs. abnormal behaviours.
    """
    def __init__(
        self,
        input_dim: int = 256,
        hidden_dim: int = 256,
        architecture: str = "transformer",
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.3,
        adaptive_window: bool = True,
    ):
        super().__init__()
        self.architecture = architecture.lower()
        self.adaptive_window = adaptive_window

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.pos_encoder = PositionalEncoding(hidden_dim)

        if self.architecture == "transformer":
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=hidden_dim,
                nhead=num_heads,
                dim_feedforward=hidden_dim * 2,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
            )
            self.temporal_net = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        elif self.architecture == "bilstm":
            self.temporal_net = nn.LSTM(
                input_size=hidden_dim,
                hidden_size=hidden_dim // 2,
                num_layers=num_layers,
                batch_first=True,
                dropout=dropout if num_layers > 1 else 0.0,
                bidirectional=True,
            )
        else:
            raise ValueError(f"Unsupported temporal architecture: {architecture}")

        if self.adaptive_window:
            self.temporal_gate = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 2),
                nn.Tanh(),
                nn.Linear(hidden_dim // 2, 1),
            )

        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, x: torch.Tensor):
        h = self.input_proj(x)

        if self.architecture == "transformer":
            h = self.pos_encoder(h)
            seq_out = self.temporal_net(h)
        else:
            seq_out, _ = self.temporal_net(h)

        seq_out = self.norm(seq_out)

        if self.adaptive_window:
            weights = torch.softmax(self.temporal_gate(seq_out), dim=1)
            clip_out = torch.sum(seq_out * weights, dim=1)
        else:
            weights = torch.ones(seq_out.size(0), seq_out.size(1), 1, device=seq_out.device) / seq_out.size(1)
            clip_out = seq_out.mean(dim=1)

        return seq_out, clip_out, weights