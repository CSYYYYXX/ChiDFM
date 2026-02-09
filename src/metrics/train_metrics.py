import time

import wandb
import torch
from torch import Tensor
import torch.nn as nn
from torchmetrics import Metric, MeanSquaredError, MetricCollection

from metrics.abstract_metrics import (
    CrossEntropyMetric,
    KLDMetric,
)


class NodeMSE(MeanSquaredError):
    def __init__(self, *args):
        super().__init__(*args)


class EdgeMSE(MeanSquaredError):
    def __init__(self, *args):
        super().__init__(*args)


class TrainLossDiscrete(nn.Module):
    """Train with Cross entropy"""

    def __init__(self, lambda_train, kld=False, lambda_stereo=1.0):
        super().__init__()
        self.lambda_train = lambda_train
        self.lambda_stereo = lambda_stereo  # Weight for stereo loss
        if not kld:
            self.node_loss = CrossEntropyMetric()
            self.edge_loss = CrossEntropyMetric()
        else:
            self.node_loss = KLDMetric()
            self.edge_loss = KLDMetric()
        self.y_loss = CrossEntropyMetric()
        self.stereo_loss = CrossEntropyMetric()  # Stereo loss (ACHIRAL/R/S)

    def forward(
        self,
        masked_pred_X,
        masked_pred_E,
        pred_y,
        true_X,
        true_E,
        true_y,
        log: bool,
        masked_pred_S=None,
        true_S=None,
    ):
        """Compute train metrics
        masked_pred_X : tensor -- (bs, n, dx)
        masked_pred_E : tensor -- (bs, n, n, de)
        pred_y : tensor -- (bs, )
        true_X : tensor -- (bs, n, dx)
        true_E : tensor -- (bs, n, n, de)
        true_y : tensor -- (bs, )
        masked_pred_S : tensor -- (bs, n, ds) [optional, for chiral datasets]
        true_S : tensor -- (bs, n, ds) [optional, for chiral datasets]
        log : boolean."""
        true_X = torch.reshape(true_X, (-1, true_X.size(-1)))  # (bs * n, dx)
        true_E = torch.reshape(true_E, (-1, true_E.size(-1)))  # (bs * n * n, de)
        masked_pred_X = torch.reshape(
            masked_pred_X, (-1, masked_pred_X.size(-1))
        )  # (bs * n, dx)
        masked_pred_E = torch.reshape(
            masked_pred_E, (-1, masked_pred_E.size(-1))
        )  # (bs * n * n, de)

        # Remove masked rows
        mask_X = (true_X != 0.0).any(dim=-1)
        mask_E = (true_E != 0.0).any(dim=-1)

        flat_true_X = true_X[mask_X, :]
        flat_pred_X = masked_pred_X[mask_X, :]

        flat_true_E = true_E[mask_E, :]
        flat_pred_E = masked_pred_E[mask_E, :]

        loss_X = self.node_loss(flat_pred_X, flat_true_X) if true_X.numel() > 0 else 0.0
        loss_E = self.edge_loss(flat_pred_E, flat_true_E) if true_E.numel() > 0 else 0.0
        loss_y = self.y_loss(pred_y, true_y) if pred_y.numel() > 0 else 0.0
        
        # Compute stereo loss if stereo data provided
        loss_S = 0.0
        if masked_pred_S is not None and true_S is not None:
            true_S_flat = torch.reshape(true_S, (-1, true_S.size(-1)))  # (bs * n, ds)
            masked_pred_S_flat = torch.reshape(masked_pred_S, (-1, masked_pred_S.size(-1)))  # (bs * n, ds)
            
            mask_S = (true_S_flat != 0.0).any(dim=-1)
            flat_true_S = true_S_flat[mask_S, :]
            flat_pred_S = masked_pred_S_flat[mask_S, :]
            
            loss_S = self.stereo_loss(flat_pred_S, flat_true_S) if flat_true_S.numel() > 0 else 0.0

        if log:
            to_log = {
                "train_loss/batch_CE": (loss_X + loss_E + loss_y + loss_S).detach(),
                "train_loss/X_CE": (
                    self.node_loss.compute() if true_X.numel() > 0 else -1
                ),
                "train_loss/E_CE": (
                    self.edge_loss.compute() if true_E.numel() > 0 else -1
                ),
                "train_loss/y_CE": self.y_loss.compute() if true_y.numel() > 0 else -1,
            }
            if masked_pred_S is not None and true_S is not None:
                to_log["train_loss/S_CE"] = self.stereo_loss.compute() if flat_true_S.numel() > 0 else -1
            if wandb.run:
                wandb.log(to_log, commit=True)
        
        # Total loss: X + lambda_0*E + lambda_1*y + lambda_stereo*S
        total_loss = loss_X + self.lambda_train[0] * loss_E + self.lambda_train[1] * loss_y
        if masked_pred_S is not None:
            total_loss = total_loss + self.lambda_stereo * loss_S
        
        return total_loss

    def reset(self):
        for metric in [self.node_loss, self.edge_loss, self.y_loss, self.stereo_loss]:
            metric.reset()

    def log_epoch_metrics(self):
        epoch_node_loss = (
            self.node_loss.compute() if self.node_loss.total_samples > 0 else -1
        )
        epoch_edge_loss = (
            self.edge_loss.compute() if self.edge_loss.total_samples > 0 else -1
        )
        epoch_y_loss = (
            self.y_loss.compute() if self.y_loss.total_samples > 0 else -1
        )
        epoch_stereo_loss = (
            self.stereo_loss.compute() if self.stereo_loss.total_samples > 0 else -1
        )

        to_log = {
            "train_epoch/x_CE": epoch_node_loss,
            "train_epoch/E_CE": epoch_edge_loss,
            "train_epoch/y_CE": epoch_y_loss,
            "train_epoch/S_CE": epoch_stereo_loss,
        }
        if wandb.run:
            wandb.log(to_log, commit=False)

        return to_log
