"""Small 1D CNN for single-channel 30-s EEG epochs: (B, 1, 3000) -> 5 logits."""
import torch
from torch import nn


def block(c_in, c_out, k, stride=1, pool=2):
    return nn.Sequential(
        nn.Conv1d(c_in, c_out, k, stride=stride, padding=k // 2, bias=False),
        nn.BatchNorm1d(c_out),
        nn.ReLU(inplace=True),
        nn.MaxPool1d(pool) if pool > 1 else nn.Identity(),
    )


class SleepCNN(nn.Module):
    def __init__(self, n_classes: int = 5, dropout: float = 0.5):
        super().__init__()
        self.features = nn.Sequential(
            block(1, 32, 50, stride=6, pool=4),  # 3000 -> 500 -> 125
            block(32, 64, 8),                    # -> 62
            block(64, 64, 8),                    # -> 31
            block(64, 128, 8),                   # -> 15
            block(128, 128, 8, pool=1),
        )
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(128, n_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))
