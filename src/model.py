"""The model: a small 1D CNN for the beat's shape, joined with the timing numbers."""
import torch
import torch.nn as nn


class ECGNetRR(nn.Module):
    def __init__(self, channels=(16, 32, 64), n_extra=4, n_classes=5, dropout=0.3):
        super().__init__()
        blocks, c_in = [], 1
        for c in channels:
            blocks += [nn.Conv1d(c_in, c, kernel_size=7, padding=3), nn.BatchNorm1d(c),
                       nn.ReLU(), nn.MaxPool1d(2)]
            c_in = c
        self.features = nn.Sequential(*blocks)
        self.pool = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten())
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(c_in + n_extra, 32),
            nn.ReLU(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x, extra):
        shape_vec = self.pool(self.features(x))                  # what the beat looks like
        return self.head(torch.cat([shape_vec, extra], dim=1))   # plus the timing numbers