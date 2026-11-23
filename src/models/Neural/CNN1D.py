from torch import nn, Tensor


class CNN1D(nn.Module):
    """
    1D Convolutional Neural Network for sequence data.

    Architecture:
        Conv1D(64, kernel=3) -> BatchNorm -> ReLU -> MaxPool1D
        -> Conv1D(128, kernel=3) -> BatchNorm -> ReLU -> Global Avg Pooling
        -> Dense
    """

    def __init__(self, in_features: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.conv_block1 = nn.Sequential(
            nn.Conv1d(in_channels=in_features, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        self.conv_block2 = nn.Sequential(
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
        )
        # Global Average Pooling collapses the temporal dimension to size 1
        self.global_pool = nn.AdaptiveAvgPool1d(output_size=1)
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features=128, out_features=num_classes)

    def forward(self, x: Tensor) -> Tensor:
        # Input shape: (batch_size, seq_len, in_features)
        # Conv1d expects: (batch_size, in_features, seq_len)
        x = x.transpose(1, 2)
        x = self.conv_block1(x)
        x = self.conv_block2(x)
        x = self.global_pool(x).squeeze(-1)  # Shape: (batch_size, 128)
        x = self.dropout(x)
        return self.fc(x)
