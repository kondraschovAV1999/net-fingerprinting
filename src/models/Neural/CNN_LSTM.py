from torch import nn, Tensor


class CNNLSTMModel(nn.Module):
    """
    Hybrid CNN-LSTM Network for sequence data.

    Architecture:
        CNN Feature Extraction (Conv1D(64) -> Pool -> Conv1D(128) -> Pool)
        -> LSTM(128)
        -> Dense
    """

    def __init__(
        self,
        in_features: int,
        num_classes: int,
        lstm_hidden_size: int = 128,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        # CNN feature extractor captures local temporal patterns and downsamples length
        self.cnn_extractor = nn.Sequential(
            nn.Conv1d(in_channels=in_features, out_channels=64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        # LSTM models long-range sequential dependencies over the extracted CNN features
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=lstm_hidden_size,
            num_layers=1,
            batch_first=True,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features=lstm_hidden_size, out_features=num_classes)

    def forward(self, x: Tensor) -> Tensor:
        # Input shape: (batch_size, seq_len, in_features)
        x = x.transpose(1, 2)  # -> (batch_size, in_features, seq_len)
        features = self.cnn_extractor(x)  # -> (batch_size, 128, reduced_seq_len)

        # Transpose back for LSTM: (batch_size, reduced_seq_len, 128)
        features = features.transpose(1, 2)
        lstm_out, _ = self.lstm(features)

        # Take the last temporal output: (batch_size, lstm_hidden_size)
        last_step_out = lstm_out[:, -1, :]
        last_step_out = self.dropout(last_step_out)
        return self.fc(last_step_out)