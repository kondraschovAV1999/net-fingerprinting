from torch import nn, Tensor


class GRUModel(nn.Module):
    """
    Gated Recurrent Unit (GRU) Network for sequence data.

    Architecture:
        GRU(128) -> Dropout -> Dense
    """

    def __init__(
            self,
            in_features: int,
            num_classes: int,
            hidden_size: int = 128,
            num_layers: int = 1,
            dropout: float = 0.3,
    ) -> None:
        super().__init__()
        gru_dropout = dropout if num_layers > 1 else 0.0
        self.gru = nn.GRU(
            input_size=in_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=gru_dropout,
        )
        self.dropout = nn.Dropout(p=dropout)
        self.fc = nn.Linear(in_features=hidden_size, out_features=num_classes)

    def forward(self, x: Tensor) -> Tensor:
        # Input shape: (batch_size, seq_len, in_features)
        out, _ = self.gru(x)
        # Use the hidden state from the final time step: (batch_size, hidden_size)
        last_step_out = out[:, -1, :]
        last_step_out = self.dropout(last_step_out)
        return self.fc(last_step_out)
