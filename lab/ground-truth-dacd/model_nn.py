"""
Dynamic Adaptive Concept Drift (DACD) - Neural Network Classifier & Loss
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)

This module implements:
1. DACD Neural Network Architecture (Section 3.3.1 & Fig. 3):
   BatchNorm1d -> (Optional Linear Embedding) -> Linear(in, 128) -> ReLU -> Dropout(0.2) -> Linear(128, out)
2. Dynamic Class-Weighted Loss Functions:
   - Class-Weighted Binary Cross-Entropy (CBCE, Eq. 16)
   - Class-Weighted Cross-Entropy (CCE, Eq. 17)
3. Model training with AdamW (lr=0.001, weight_decay=0.01), ReduceLROnPlateau,
   Batch size B=256, Epochs E=50, and mixed-precision acceleration.
"""

from __future__ import annotations
from typing import Optional, Tuple, Union
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from preprocessing import compute_class_weights


class DACDNet(nn.Module):
    """
    DACD PyTorch Neural Network Architecture.
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        use_embedding: bool = False,
        embed_dim: int = 64,
        dropout_rate: float = 0.2,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.use_embedding = use_embedding

        # 1. Batch Normalization Layer (Eq. 10 - 13)
        self.bn_input = nn.BatchNorm1d(input_dim)

        # 2. Optional Embedding Layer for binary/high-dimensional features (Eq. 14)
        current_dim = input_dim
        if use_embedding:
            self.embedding = nn.Linear(input_dim, embed_dim)
            self.bn_embed = nn.BatchNorm1d(embed_dim)
            current_dim = embed_dim
        else:
            self.embedding = None

        # 3. Main Classifier Layer (Eq. 15)
        # Linear(current_dim, 128) -> ReLU -> Dropout -> Linear(128, output_dim)
        self.fc1 = nn.Linear(current_dim, 128)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=dropout_rate)
        self.fc2 = nn.Linear(128, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # BatchNorm1d requires at least 2 samples during train mode
        if self.training and x.size(0) == 1:
            x_bn = x
        else:
            x_bn = self.bn_input(x)

        if self.embedding is not None:
            emb = self.embedding(x_bn)
            if self.training and emb.size(0) == 1:
                x_bn = emb
            else:
                x_bn = self.bn_embed(emb)

        h1 = self.relu(self.fc1(x_bn))
        h1_drop = self.dropout(h1)
        out = self.fc2(h1_drop)
        return out


class ClassWeightedBCELoss(nn.Module):
    """
    Class-Weighted Binary Cross-Entropy (CBCE) Loss (Eq. 16):
        L_CBCE = - (1 / N) * sum( w_yi * [ yi * log(sigma(y_hat_i)) + (1 - yi) * log(1 - sigma(y_hat_i)) ] )
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        class_weights: torch.Tensor,
    ) -> torch.Tensor:
        # logits: shape (N, 1), targets: shape (N,) with values 0 or 1
        logits_flat = logits.view(-1)
        targets_flat = targets.view(-1).float()
        unweighted_bce = F.binary_cross_entropy_with_logits(logits_flat, targets_flat, reduction="none")

        # Map sample weight w_{y_i}
        sample_weights = class_weights[targets_flat.long()]
        weighted_loss = sample_weights * unweighted_bce
        return torch.mean(weighted_loss)


class ClassWeightedCrossEntropyLoss(nn.Module):
    """
    Class-Weighted Cross-Entropy (CCE) Loss (Eq. 17):
        L_CCE = - (1 / N) * sum_i sum_k ( w_k * y_{i,k} * log(P(y=k|x_i)) )
    """

    def __init__(self):
        super().__init__()

    def forward(
        self,
        logits: torch.Tensor,
        targets: torch.Tensor,
        class_weights: torch.Tensor,
    ) -> torch.Tensor:
        # logits: shape (N, K), targets: shape (N,) with class indices 0..K-1
        unweighted_ce = F.cross_entropy(logits, targets, reduction="none")
        sample_weights = class_weights[targets]
        weighted_loss = sample_weights * unweighted_ce
        return torch.mean(weighted_loss)


class DACDModelWrapper:
    """
    High-level training and prediction wrapper for DACD Neural Network.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        use_embedding: Optional[bool] = None,
        lr: float = 0.001,
        weight_decay: float = 0.01,
        batch_size: int = 256,
        epochs: int = 50,
        device: Optional[str] = None,
        seed: int = 42,
    ):
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.is_binary = (num_classes == 2)
        self.output_dim = 1 if self.is_binary else num_classes
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.seed = seed

        # Auto-detect binary features if use_embedding not explicitly provided
        self.use_embedding = use_embedding if use_embedding is not None else False

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        self.net = DACDNet(
            input_dim=self.input_dim,
            output_dim=self.output_dim,
            use_embedding=self.use_embedding,
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.net.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-5,
        )

        self.cbce_loss = ClassWeightedBCELoss()
        self.cce_loss = ClassWeightedCrossEntropyLoss()
        self.use_amp = (self.device.type == "cuda")
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

    def train_chunk(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
    ) -> float:
        """
        Trains model on augmented training set D_train for E=50 epochs with batch size B=256.
        Returns final epoch average loss.
        """
        N = len(y_train)
        if N == 0:
            return 0.0

        # Reset optimizer learning rate to base lr alpha for each training session (Algorithm 1, line 16)
        for param_group in self.optimizer.param_groups:
            param_group["lr"] = self.lr

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=5,
            min_lr=1e-4,
        )

        # Calculate dynamic class weights (Eq. 2)
        raw_weights = compute_class_weights(y_train, num_classes=self.num_classes)
        class_weights_t = torch.from_numpy(raw_weights).float().to(self.device)

        # PyTorch Dataset & DataLoader
        X_t = torch.from_numpy(X_train.astype(np.float32))
        y_t = torch.from_numpy(y_train.astype(np.int64))
        dataset = TensorDataset(X_t, y_t)
        
        # Avoid single-sample last batch if possible
        drop_last = (len(dataset) > self.batch_size) and (len(dataset) % self.batch_size == 1)
        loader = DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=True,
            drop_last=drop_last,
        )

        self.net.train()
        final_epoch_loss = 0.0

        for epoch in range(self.epochs):
            total_loss = 0.0
            num_batches = 0

            for batch_x, batch_y in loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)

                self.optimizer.zero_grad()

                with torch.amp.autocast("cuda", enabled=self.use_amp):
                    outputs = self.net(batch_x)
                    if self.is_binary:
                        loss = self.cbce_loss(outputs, batch_y, class_weights_t)
                    else:
                        loss = self.cce_loss(outputs, batch_y, class_weights_t)

                if self.use_amp:
                    self.scaler.scale(loss).backward()
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    loss.backward()
                    self.optimizer.step()

                total_loss += loss.item()
                num_batches += 1

            epoch_avg_loss = total_loss / max(1, num_batches)
            final_epoch_loss = epoch_avg_loss
            # Step scheduler on epoch loss
            self.scheduler.step(epoch_avg_loss)

        return float(final_epoch_loss)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts discrete class labels for input samples X.
        """
        self.net.eval()
        X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        with torch.no_grad():
            outputs = self.net(X_t)
            if self.is_binary:
                probs = torch.sigmoid(outputs).view(-1)
                preds = (probs >= 0.5).long().cpu().numpy()
            else:
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
        return preds

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Predicts class probabilities for input samples X.
        """
        self.net.eval()
        X_t = torch.from_numpy(X.astype(np.float32)).to(self.device)
        with torch.no_grad():
            outputs = self.net(X_t)
            if self.is_binary:
                p1 = torch.sigmoid(outputs).view(-1, 1)
                p0 = 1.0 - p1
                probs = torch.cat([p0, p1], dim=1).cpu().numpy()
            else:
                probs = torch.softmax(outputs, dim=1).cpu().numpy()
        return probs

    def get_model_size_mb(self) -> float:
        """Computes total memory size of model parameters and buffers in MB."""
        param_bytes = sum(p.numel() * p.element_size() for p in self.net.parameters())
        buffer_bytes = sum(b.numel() * b.element_size() for b in self.net.buffers())
        return float((param_bytes + buffer_bytes) / (1024.0 * 1024.0))

    def evaluate_accuracy(
        self,
        X: np.ndarray,
        y: np.ndarray,
        return_preds: bool = False,
    ) -> Tuple[float, int] | Tuple[float, int, np.ndarray]:
        """
        Computes racc_t: (accuracy, hits) and optionally predictions.
        """
        preds = self.predict(X)
        hits = int(np.sum(preds == y))
        acc = float(hits) / float(len(y))
        if return_preds:
            return acc, hits, preds
        return acc, hits
