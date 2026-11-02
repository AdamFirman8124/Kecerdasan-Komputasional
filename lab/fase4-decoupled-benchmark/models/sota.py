"""
Decoupled Dynamic Adaptive Benchmark - SOTA Benchmark Models
Implements State-of-the-Art comparative streaming baselines:
1. HAT (Hoeffding Adaptive Tree)
2. ARF (Adaptive Random Forest)
3. BELS (Broad Ensemble Learning System)
4. DACD (Monolithic Baseline Qi et al., 2026)
"""

from __future__ import annotations
from pathlib import Path
import sys
import warnings
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from river import forest, tree
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
import torch

warnings.filterwarnings("ignore", category=ConvergenceWarning)

from .base import StreamModelBase, OnlineScaler
from framework.cusum_detector import MultivariateWindowCUSUM


class HATModel(StreamModelBase):
    """SOTA 1: Hoeffding Adaptive Tree (River)."""

    name = "HAT"

    def __init__(self, seed: int = 42, grace_period: int = 100, delta: float = 1e-4):
        self.seed = seed
        self.grace_period = grace_period
        self.delta = delta
        self.model = self._build()

    def _build(self) -> tree.HoeffdingAdaptiveTreeClassifier:
        return tree.HoeffdingAdaptiveTreeClassifier(
            seed=self.seed,
            grace_period=self.grace_period,
            delta=self.delta,
        )

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_X = X.to_dict("records") if isinstance(X, pd.DataFrame) else [{f"f{j}": float(v) for j, v in enumerate(row)} for row in X]
        arr_y = np.asarray(y)

        preds = []
        hits = 0
        for xi, yi in zip(arr_X, arr_y):
            p = self.model.predict_one(xi)
            preds.append(p if p is not None else arr_y[0])
            hits += int(preds[-1] == yi)

        preds_arr = np.array(preds)
        racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
        return preds_arr, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        arr_X = X.to_dict("records") if isinstance(X, pd.DataFrame) else [{f"f{j}": float(v) for j, v in enumerate(row)} for row in X]
        arr_y = np.asarray(y)
        weights = sample_weight if sample_weight is not None else [1.0] * len(arr_y)

        for xi, yi, w in zip(arr_X, arr_y, weights):
            self.model.learn_one(xi, yi, w=float(w))

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.model = self._build()

    def get_model_size_mb(self) -> float:
        return float(sys.getsizeof(self.model) / (1024.0 * 1024.0)) + 0.1


class ARFModel(StreamModelBase):
    """SOTA 2: Adaptive Random Forest (River)."""

    name = "ARF"

    def __init__(self, seed: int = 42, n_models: int = 10):
        self.seed = seed
        self.n_models = n_models
        self.model = self._build()

    def _build(self) -> forest.ARFClassifier:
        return forest.ARFClassifier(n_models=self.n_models, seed=self.seed)

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_X = X.to_dict("records") if isinstance(X, pd.DataFrame) else [{f"f{j}": float(v) for j, v in enumerate(row)} for row in X]
        arr_y = np.asarray(y)

        preds = []
        hits = 0
        for xi, yi in zip(arr_X, arr_y):
            p = self.model.predict_one(xi)
            preds.append(p if p is not None else arr_y[0])
            hits += int(preds[-1] == yi)

        preds_arr = np.array(preds)
        racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
        return preds_arr, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        arr_X = X.to_dict("records") if isinstance(X, pd.DataFrame) else [{f"f{j}": float(v) for j, v in enumerate(row)} for row in X]
        arr_y = np.asarray(y)
        weights = sample_weight if sample_weight is not None else [1.0] * len(arr_y)

        for xi, yi, w in zip(arr_X, arr_y, weights):
            self.model.learn_one(xi, yi, w=float(w))

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.model = self._build()

    def get_model_size_mb(self) -> float:
        return float(sys.getsizeof(self.model) / (1024.0 * 1024.0)) + 0.5


class BELSModel(StreamModelBase):
    """
    SOTA 3: Broad Ensemble Learning System (BELS).
    Random mapped features with online ridge regression ensemble and weight pruning.
    """

    name = "BELS"

    def __init__(
        self,
        seed: int = 42,
        n_z: int = 60,
        n_h: int = 40,
        ridge: float = 1.0,
        max_members: int = 8,
        keep: int = 4,
        classes: Optional[List[Any]] = None,
    ):
        self.seed = seed
        self.n_z = n_z
        self.n_h = n_h
        self.ridge = ridge
        self.max_members = max_members
        self.keep = keep
        self.classes = classes
        self.scaler = OnlineScaler()
        self.rng = np.random.default_rng(seed)
        self.Wz = self.bz = self.Wh = self.bh = None
        self.members: List[Tuple[np.ndarray, float]] = []

    def _init_map(self, d: int) -> None:
        self.Wz = self.rng.normal(0, 0.5, (d, self.n_z)).astype(np.float32)
        self.bz = self.rng.normal(0, 0.1, self.n_z).astype(np.float32)
        self.Wh = self.rng.normal(0, 0.5, (self.n_z, self.n_h)).astype(np.float32)
        self.bh = self.rng.normal(0, 0.1, self.n_h).astype(np.float32)

    def _map(self, Xs: np.ndarray) -> np.ndarray:
        Z = np.tanh(Xs @ self.Wz + self.bz)
        H = np.tanh(Z @ self.Wh + self.bh)
        return np.hstack([Z, H]).astype(np.float32)

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_y = np.asarray(y)
        if not self.members or self.classes is None:
            fallback = self.classes[0] if self.classes is not None else arr_y[0]
            preds = np.full(len(arr_y), fallback)
            hits = int(np.sum(preds.astype(str) == arr_y.astype(str)))
            racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
            return preds, racc, hits

        Xs = self.scaler.transform(X)
        if self.Wz is None:
            self._init_map(Xs.shape[1])

        A = self._map(Xs)
        scores = np.mean([A @ beta for beta, _ in self.members], axis=0)
        class_indices = scores.argmax(axis=1)
        preds = np.asarray(self.classes)[class_indices]

        hits = int(np.sum(preds.astype(str) == arr_y.astype(str)))
        racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
        return preds, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        arr_y = np.asarray(y)
        if self.classes is None:
            self.classes = sorted(np.unique(arr_y).tolist())

        Xs = self.scaler.transform(X)
        self.scaler.update(X)

        if self.Wz is None:
            self._init_map(Xs.shape[1])

        A = self._map(Xs)
        # One-hot encoding
        Y = (arr_y[:, None] == np.asarray(self.classes)[None, :]).astype(np.float32)
        target = Y.argmax(axis=1)

        # Evaluate existing ensemble members
        accs = []
        for beta, ema in self.members:
            acc = float(np.mean((A @ beta).argmax(axis=1) == target))
            accs.append(0.7 * ema + 0.3 * acc)

        # Ridge regression solution
        G = A.T @ A + self.ridge * np.eye(A.shape[1], dtype=np.float32)
        beta_new = np.linalg.solve(G, A.T @ Y).astype(np.float32)
        acc_new = float(np.mean((A @ beta_new).argmax(axis=1) == target))

        self.members = [(b, a) for (b, _), a in zip(self.members, accs)] + [(beta_new, acc_new)]
        if len(self.members) > self.max_members:
            self.members = sorted(self.members, key=lambda m: m[1], reverse=True)[: self.keep]

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self.Wz = self.bz = self.Wh = self.bh = None
        self.members = []
        self.scaler.reset()

    def get_model_size_mb(self) -> float:
        total_bytes = 0
        if self.Wz is not None:
            total_bytes += self.Wz.nbytes + self.bz.nbytes + self.Wh.nbytes + self.bh.nbytes
        for beta, _ in self.members:
            total_bytes += beta.nbytes
        return float(max(total_bytes, 1024) / (1024.0 * 1024.0))


class DACDModel(StreamModelBase):
    """
    SOTA 4: Authentic Monolithic DACD Baseline (Qi et al., 2026).
    Full PyTorch DACDNet (128 units, AdamW, epochs=50, ReduceLROnPlateau, CBCE/CCE),
    Multivariate Window CUSUM detector, and confidence-filtered historical sample augmentation.
    """

    name = "DACD"

    def __init__(
        self,
        seed: int = 42,
        classes: Optional[List[Any]] = None,
        epochs: int = 50,
        batch_size: int = 256,
        lr: float = 0.001,
        weight_decay: float = 0.01,
        device: Optional[str] = None,
    ):
        self.seed = seed
        self.classes = classes
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Historical buffers
        self.history_X: List[np.ndarray] = []
        self.history_y: List[np.ndarray] = []
        self.cusum = MultivariateWindowCUSUM(omega=4.5, delta_0=0.3)
        self.wrapper = None
        self.class_to_idx: Dict[Any, int] = {}
        self.idx_to_class: Dict[int, Any] = {}
        self.fitted = False

    def _ensure_project_path(self):
        root = Path(__file__).resolve().parent.parent.parent
        dacd_path = str(root / "ground-truth-dacd")
        if dacd_path not in sys.path:
            sys.path.insert(0, dacd_path)

    def _init_wrapper(self, input_dim: int, num_classes: int):
        self._ensure_project_path()
        from model_nn import DACDModelWrapper
        self.wrapper = DACDModelWrapper(
            input_dim=input_dim,
            num_classes=num_classes,
            use_embedding=False,
            lr=self.lr,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            epochs=self.epochs,
            device=self.device,
            seed=self.seed,
        )

    def test_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
    ) -> Tuple[np.ndarray, float, int]:
        arr_X = np.asarray(X, dtype=np.float32)
        arr_y = np.asarray(y)

        # Standardize current chunk features (Eq. 1)
        mean = np.mean(arr_X, axis=0)
        std = np.std(arr_X, axis=0)
        safe_std = np.where(std < 1e-4, 1.0, std)
        Xs = (arr_X - mean) / safe_std

        if not self.fitted or self.wrapper is None:
            fallback = self.classes[0] if self.classes is not None else arr_y[0]
            preds = np.full(len(arr_y), fallback)
            hits = int(np.sum(preds.astype(str) == arr_y.astype(str)))
            racc = float(hits) / float(len(arr_y)) if len(arr_y) > 0 else 0.0
            return preds, racc, hits

        # Encode targets using known mapping
        y_enc = np.array([self.class_to_idx.get(c, 0) for c in arr_y], dtype=np.int64)
        racc, hits, preds_idx = self.wrapper.evaluate_accuracy(Xs, y_enc, return_preds=True)
        preds = np.array([self.idx_to_class.get(idx, arr_y[0]) for idx in preds_idx])
        return preds, racc, hits

    def train_chunk(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y: Union[np.ndarray, pd.Series],
        sample_weight: Optional[np.ndarray] = None,
    ) -> None:
        self._ensure_project_path()
        from adaptive_sampler import adaptive_sample_processing

        arr_X = np.asarray(X, dtype=np.float32)
        arr_y = np.asarray(y)

        # Update class mapping
        for c in arr_y:
            if c not in self.class_to_idx:
                idx = len(self.class_to_idx)
                self.class_to_idx[c] = idx
                self.idx_to_class[idx] = c

        num_classes = max(len(self.class_to_idx), len(self.classes) if self.classes else 2)
        if self.wrapper is None:
            self._init_wrapper(input_dim=arr_X.shape[1], num_classes=num_classes)

        mean = np.mean(arr_X, axis=0)
        std = np.std(arr_X, axis=0)
        safe_std = np.where(std < 1e-4, 1.0, std)
        Xs = (arr_X - mean) / safe_std
        y_enc = np.array([self.class_to_idx[c] for c in arr_y], dtype=np.int64)

        # CUSUM drift detection
        det_res = self.cusum.detect(arr_X)
        self.cusum.update_history(arr_X)

        # ASP augmentation if drift confirmed
        if det_res.drift_detected and len(self.history_X) > 0:
            D_train_X, D_train_y, _ = adaptive_sample_processing(
                current_X=Xs,
                current_y=y_enc,
                history_X=self.history_X,
                history_y=self.history_y,
                model=self.wrapper.net,
                drift_type=det_res.drift_type,
                theta=det_res.theta,
                device=self.device,
                seed=self.seed,
            )
        else:
            D_train_X, D_train_y = Xs, y_enc

        self.wrapper.train_chunk(D_train_X, D_train_y)
        self.fitted = True

        # Update historical buffers
        self.history_X.append(Xs)
        self.history_y.append(y_enc)
        if len(self.history_X) > 10:
            self.history_X.pop(0)
            self.history_y.pop(0)

    def reset(self, seed: Optional[int] = None) -> None:
        if seed is not None:
            self.seed = seed
        self.history_X = []
        self.history_y = []
        self.cusum.reset()
        self.wrapper = None
        self.fitted = False
        self.class_to_idx = {}
        self.idx_to_class = {}

    def get_model_size_mb(self) -> float:
        if self.wrapper is not None:
            return self.wrapper.get_model_size_mb()
        return 0.1
