from typing import Dict, Tuple

import torch
from torch import Tensor, nn
import pytorch_lightning as pl


class SequenceLightningModule(pl.LightningModule):
    """
    PyTorch Lightning wrapper for training, validating, and testing
    any of the sequence models on classification tasks.

    Tip: To adapt this for regression instead of classification, set
    `num_classes=1`, replace `nn.CrossEntropyLoss()` with `nn.MSELoss()`,
    and remove the accuracy computation.
    """

    def __init__(
            self,
            model: nn.Module,
            learning_rate: float = 1e-3,
            weight_decay: float = 1e-4,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()
        self.model = model
        self.criterion = nn.CrossEntropyLoss()

    def forward(self, x: Tensor) -> Tensor:
        return self.model(x)

    def _shared_step(
            self, batch: Tuple[Tensor, Tensor], stage: str
    ) -> Tensor:
        """Runs a forward pass, computes loss and accuracy, and logs metrics."""
        x, y = batch
        logits = self(x)
        loss = self.criterion(logits, y)

        preds = torch.argmax(logits, dim=1)
        acc = (preds == y).float().mean()

        self.log(f"{stage}_loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self.log(f"{stage}_acc", acc, prog_bar=True, on_step=False, on_epoch=True)
        return loss

    def training_step(
            self, batch: Tuple[Tensor, Tensor], batch_idx: int
    ) -> Tensor:
        return self._shared_step(batch, stage="train")

    def validation_step(
            self, batch: Tuple[Tensor, Tensor], batch_idx: int
    ) -> Tensor:
        return self._shared_step(batch, stage="val")

    def test_step(
            self, batch: Tuple[Tensor, Tensor], batch_idx: int
    ) -> Tensor:
        return self._shared_step(batch, stage="test")

    def configure_optimizers(self) -> Dict[str, object]:
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=3,
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "monitor": "val_loss",
            },
        }
