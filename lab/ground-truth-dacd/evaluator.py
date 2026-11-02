"""
Dynamic Adaptive Concept Drift (DACD) - Evaluator Module
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)

This module implements:
1. Interleaved test-then-train (prequential) streaming evaluation protocol.
2. Real-time chunk accuracy racc_t (Eq. 24) & Fading Prequential Accuracy.
3. Average Real-time Accuracy Avgracc (Eq. 25) & Final Cumulative Accuracy Fincacc (Eq. 26).
4. Cohen's Kappa statistic per chunk and cumulative stream Kappa.
5. Concept drift recovery time (chunks and samples).
6. Degradation episode detection (episodes count, duration, maximum depth).
7. Execution latency profiling (inference per chunk and per sample, detection, training).
8. Memory footprint profiling (model parameters, buffer Wh, peak RAM & GPU VRAM).
"""

from __future__ import annotations
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import psutil
from sklearn.metrics import cohen_kappa_score
import torch

from cusum_detector import MultivariateWindowCUSUM, DriftDetectionResult
from adaptive_sampler import adaptive_sample_processing
from model_nn import DACDModelWrapper
from preprocessing import LabelRemapper, standardize

warnings.filterwarnings("ignore", category=UserWarning)


def safe_cohen_kappa(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Computes Cohen's Kappa score safely, handling single-class edge cases.
    """
    if len(y_true) == 0:
        return 0.0
    if np.array_equal(y_true, y_pred):
        return 1.0
    try:
        val = cohen_kappa_score(y_true, y_pred)
        if np.isnan(val):
            return 0.0
        return float(val)
    except Exception:
        return 0.0


@dataclass
class ChunkRecord:
    chunk_idx: int  # 1-based index (1..T)
    sample_start: int
    sample_end: int
    racc: float  # Real-time accuracy on this chunk
    hits: int
    num_samples: int
    cacc: float  # Cumulative prequential accuracy up to this chunk
    fading_acc: float  # Exponential fading prequential accuracy
    kappa: float  # Cohen's Kappa on this chunk
    cumulative_kappa: float  # Running cumulative Kappa
    drift_detected: bool
    drift_type: Optional[str]
    theta: float
    s_max: float
    num_drifted_features: int
    drift_start: Optional[int]
    drift_end: Optional[int]
    drift_range_L: int
    current_delta: float
    next_delta: float
    num_augmented_samples: int
    train_loss: float
    infer_latency_ms: float
    detect_latency_ms: float
    train_latency_ms: float
    infer_latency_per_sample_us: float
    chunk_time_sec: float
    ram_usage_mb: float
    gpu_vram_mb: float


@dataclass
class EvaluationSummary:
    dataset_name: str
    total_samples: int
    chunk_size: int
    total_chunks: int
    # Accuracy & Prequential Metrics
    avg_racc_all: float  # Over all chunks 1..T (Eq. 25)
    avg_racc_eval: float  # Excluding chunk 1 (chunks 2..T, standard warm-up)
    fin_cacc: float  # Final cumulative prequential accuracy (Eq. 26)
    fading_acc_final: float  # Final fading prequential accuracy
    # Kappa Metrics
    avg_kappa_eval: float  # Mean Kappa over chunks 2..T
    fin_kappa: float  # Final cumulative Kappa across entire stream
    # Drift Metrics & Recovery Time
    total_drifts: int
    abrupt_drifts: int
    gradual_drifts: int
    drift_chunks: List[int]
    mean_recovery_time_chunks: float  # Mean chunks needed to recover accuracy after drift
    mean_recovery_time_samples: float  # Mean samples needed to recover accuracy
    max_recovery_time_chunks: int
    recovery_times_chunks: List[int] = field(default_factory=list)
    # Degradation Episodes
    num_degradation_episodes: int = 0
    avg_degradation_duration_chunks: float = 0.0
    max_degradation_depth: float = 0.0
    # Execution Latency Profiling
    avg_infer_latency_ms: float = 0.0  # Average inference latency per chunk
    avg_infer_latency_per_sample_us: float = 0.0  # Average inference latency per sample (microseconds)
    avg_detect_latency_ms: float = 0.0  # Average drift detection latency per chunk
    avg_train_latency_ms: float = 0.0  # Average training latency per chunk
    avg_chunk_latency_ms: float = 0.0  # Total average latency per chunk
    p95_chunk_latency_ms: float = 0.0  # 95th percentile latency per chunk
    total_runtime_sec: float = 0.0
    # Memory Footprint
    model_size_mb: float = 0.0  # Neural network parameters and buffers in MB
    buffer_memory_mb: float = 0.0  # Historical window buffer Wh memory in MB
    peak_ram_mb: float = 0.0  # Peak RAM RSS memory consumed by process in MB
    peak_gpu_vram_mb: float = 0.0  # Peak GPU VRAM allocated in MB


class ActiveDriftMonitor:
    """Tracks recovery time for an active drift event."""

    def __init__(self, drift_chunk: int, baseline_acc: float, threshold: float):
        self.drift_chunk = drift_chunk
        self.baseline_acc = baseline_acc
        self.threshold = threshold
        self.recovered = False
        self.recovery_chunks = 0

    def check(self, chunk_idx: int, racc: float) -> bool:
        if not self.recovered:
            if racc >= self.threshold:
                self.recovered = True
                self.recovery_chunks = chunk_idx - self.drift_chunk
                return True
        return self.recovered


class DACDEvaluator:
    """
    Orchestrates the prequential evaluation of DACD over a streaming dataset,
    capturing comprehensive accuracy, agreement, drift adaptation, latency, and memory metrics.
    """

    def __init__(
        self,
        chunk_size: int = 500,
        historical_window_wh: int = 10,
        omega: float = 4.5,
        delta_0: float = 0.3,
        rho_abrupt: float = 0.3,
        rho_gradual: float = 0.6,
        epochs: int = 50,
        batch_size: int = 256,
        lr: float = 0.001,
        weight_decay: float = 0.01,
        use_embedding: Optional[bool] = None,
        device: Optional[str] = None,
        seed: int = 42,
    ):
        self.chunk_size = chunk_size
        self.historical_window_wh = historical_window_wh
        self.omega = omega
        self.delta_0 = delta_0
        self.rho_abrupt = rho_abrupt
        self.rho_gradual = rho_gradual
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.use_embedding = use_embedding
        self.device = device
        self.seed = seed

    def evaluate(
        self,
        X: np.ndarray,
        y: np.ndarray,
        dataset_name: str = "dataset",
        verbose: bool = True,
    ) -> Tuple[EvaluationSummary, pd.DataFrame]:
        """
        Runs the DACD algorithm on streaming data (X, y).
        Follows Algorithm 1 and interleaved test-then-train protocol.
        """
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        process = psutil.Process()
        start_time_all = time.time()
        num_samples, num_features = X.shape
        num_chunks = num_samples // self.chunk_size

        # Initialize label remapper
        remapper = LabelRemapper()
        remapper.fit_partial(y)
        num_classes = remapper.num_classes
        y_encoded = remapper.transform(y)

        # Detect if features are binary (to toggle optional embedding layer)
        is_binary_feat = bool(np.all(np.isin(X, [0, 1])))
        use_emb = self.use_embedding if self.use_embedding is not None else is_binary_feat

        if verbose:
            print(f"\n========================================================")
            print(f"Starting Comprehensive DACD Evaluation: {dataset_name}")
            print(f"Samples: {num_samples:,}, Features: {num_features}, Classes: {num_classes}")
            print(f"Chunks: {num_chunks} (S={self.chunk_size}), Binary Features: {is_binary_feat}")
            print(f"Embedding Layer: {use_emb}, Device: {self.device or 'auto'}")
            print(f"========================================================\n")

        # 1. Initialize Network M (Algorithm 1, line 1)
        model = DACDModelWrapper(
            input_dim=num_features,
            num_classes=num_classes,
            use_embedding=use_emb,
            lr=self.lr,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            epochs=self.epochs,
            device=self.device,
            seed=self.seed,
        )

        # 2. Initialize Multivariate Window CUSUM detector
        detector = MultivariateWindowCUSUM(
            omega=self.omega,
            delta_0=self.delta_0,
            window_size_wh=self.historical_window_wh,
            chunk_size_s=self.chunk_size,
        )

        # Buffers for history
        history_X: List[np.ndarray] = []
        history_y: List[np.ndarray] = []

        chunk_records: List[ChunkRecord] = []
        cumulative_hits = 0
        total_evaluated_samples = 0

        # Prequential tracking
        fading_acc = 0.0
        all_stream_preds: List[int] = []
        all_stream_targets: List[int] = []

        # Drift Recovery Monitors
        active_drift_monitors: List[ActiveDriftMonitor] = []
        all_drift_monitors: List[ActiveDriftMonitor] = []

        # Degradation Episode Tracker
        in_degradation = False
        curr_deg_len = 0
        degradation_durations: List[int] = []
        max_degradation_depth = 0.0
        rolling_racc_window: List[float] = []

        peak_ram_mb = 0.0

        for t in range(num_chunks):
            chunk_start_wall = time.time()
            chunk_idx = t + 1  # 1-based index

            idx_s = t * self.chunk_size
            idx_e = (t + 1) * self.chunk_size

            raw_X_chunk = X[idx_s:idx_e]
            y_chunk = y_encoded[idx_s:idx_e]

            # Standardize current chunk features (Eq. 1)
            X_chunk, _, _ = standardize(raw_X_chunk)

            # --- INTERLEAVED TEST-THEN-TRAIN ---
            # Step A: Test on incoming chunk D_t (Eq. 24)
            t_infer_start = time.perf_counter()
            racc_t, hits_t, preds_t = model.evaluate_accuracy(X_chunk, y_chunk, return_preds=True)
            infer_latency_ms = (time.perf_counter() - t_infer_start) * 1000.0
            infer_per_sample_us = (infer_latency_ms * 1000.0) / float(len(y_chunk))

            cumulative_hits += hits_t
            total_evaluated_samples += len(y_chunk)
            cacc_t = float(cumulative_hits) / float(total_evaluated_samples)

            # Fading factor prequential accuracy (decay factor 0.99)
            if t == 0:
                fading_acc = float(racc_t)
            else:
                fading_acc = 0.99 * fading_acc + 0.01 * float(racc_t)

            # Chunk Cohen's Kappa & Cumulative Kappa
            chunk_kappa = safe_cohen_kappa(y_chunk, preds_t)
            all_stream_preds.extend(preds_t)
            all_stream_targets.extend(y_chunk)
            cum_kappa = safe_cohen_kappa(np.array(all_stream_targets), np.array(all_stream_preds))

            # Update Active Recovery Monitors from previous drifts
            for mon in active_drift_monitors:
                mon.check(chunk_idx, racc_t)
            # Remove recovered monitors from active list
            active_drift_monitors = [m for m in active_drift_monitors if not m.recovered]

            # Degradation Episode Tracking
            # Baseline is moving average of previous chunks (up to 10 chunks)
            rolling_racc_window.append(racc_t)
            if len(rolling_racc_window) > self.historical_window_wh:
                rolling_racc_window.pop(0)

            if t > 0:
                prev_baseline = float(np.mean(rolling_racc_window[:-1]))
                drop = prev_baseline - racc_t
                if drop >= 0.05:  # Significant performance degradation >= 5%
                    if not in_degradation:
                        in_degradation = True
                        curr_deg_len = 1
                    else:
                        curr_deg_len += 1
                    if drop > max_degradation_depth:
                        max_degradation_depth = float(drop)
                else:
                    if in_degradation:
                        in_degradation = False
                        degradation_durations.append(curr_deg_len)
                        curr_deg_len = 0

            # Step B: Drift Detection on raw features vs reference distribution (Algorithm 1, lines 6-9)
            t_det_start = time.perf_counter()
            dtype: Optional[str] = None
            theta: float = 0.0
            det_res = DriftDetectionResult(
                drift_detected=False,
                drift_type=None,
                theta=0.0,
                drift_score_max=0.0,
                num_drifted_features=0,
                total_features=num_features,
                drifted_features=[],
                drift_start=None,
                drift_end=None,
                drift_range_L=0,
                delta=detector.current_delta,
                next_delta=detector.current_delta,
            )

            if t >= 1:
                det_res = detector.detect(raw_X_chunk)
                dtype = det_res.drift_type
                theta = det_res.theta
            detect_latency_ms = (time.perf_counter() - t_det_start) * 1000.0

            # Track new drift recovery event
            if det_res.drift_detected:
                # Pre-drift baseline accuracy
                baseline = float(np.mean(rolling_racc_window)) if len(rolling_racc_window) > 0 else 0.5
                thresh = 0.95 * baseline
                mon = ActiveDriftMonitor(drift_chunk=chunk_idx, baseline_acc=baseline, threshold=thresh)
                # If chunk racc is already above threshold, recovery is immediate (0 chunks)
                if racc_t >= thresh:
                    mon.recovered = True
                    mon.recovery_chunks = 0
                else:
                    active_drift_monitors.append(mon)
                all_drift_monitors.append(mon)

            # Step C: Adaptive Sample Augmentation (Algorithm 1, lines 10-15)
            t_train_start = time.perf_counter()
            D_train_X = X_chunk
            D_train_y = y_chunk
            num_augmented = 0

            if dtype is not None and len(history_X) > 0:
                D_train_X, D_train_y, num_augmented = adaptive_sample_processing(
                    current_X=X_chunk,
                    current_y=y_chunk,
                    history_X=history_X,
                    history_y=history_y,
                    model=model.net,
                    drift_type=dtype,
                    theta=theta,
                    rho_abrupt=self.rho_abrupt,
                    rho_gradual=self.rho_gradual,
                    device=model.device.type,
                    seed=self.seed + t,
                )

            # Step D: Train model M on D_train (Algorithm 1, line 16)
            train_loss = model.train_chunk(D_train_X, D_train_y)
            train_latency_ms = (time.perf_counter() - t_train_start) * 1000.0

            # Step E: Update History W_hist (Algorithm 1, lines 17-20)
            detector.update_history(raw_X_chunk)
            history_X.append(X_chunk)
            history_y.append(y_chunk)
            if len(history_X) > self.historical_window_wh:
                history_X.pop(0)
                history_y.pop(0)

            chunk_time = time.time() - chunk_start_wall

            # Memory profiling per chunk
            ram_mb = process.memory_info().rss / (1024.0 * 1024.0)
            if ram_mb > peak_ram_mb:
                peak_ram_mb = ram_mb
            gpu_vram_mb = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0

            rec = ChunkRecord(
                chunk_idx=chunk_idx,
                sample_start=idx_s,
                sample_end=idx_e,
                racc=float(racc_t),
                hits=int(hits_t),
                num_samples=int(len(y_chunk)),
                cacc=float(cacc_t),
                fading_acc=float(fading_acc),
                kappa=float(chunk_kappa),
                cumulative_kappa=float(cum_kappa),
                drift_detected=det_res.drift_detected,
                drift_type=det_res.drift_type,
                theta=float(det_res.theta),
                s_max=float(det_res.drift_score_max),
                num_drifted_features=det_res.num_drifted_features,
                drift_start=det_res.drift_start,
                drift_end=det_res.drift_end,
                drift_range_L=det_res.drift_range_L,
                current_delta=det_res.delta,
                next_delta=det_res.next_delta,
                num_augmented_samples=num_augmented,
                train_loss=float(train_loss),
                infer_latency_ms=float(infer_latency_ms),
                detect_latency_ms=float(detect_latency_ms),
                train_latency_ms=float(train_latency_ms),
                infer_latency_per_sample_us=float(infer_per_sample_us),
                chunk_time_sec=float(chunk_time),
                ram_usage_mb=float(ram_mb),
                gpu_vram_mb=float(gpu_vram_mb),
            )
            chunk_records.append(rec)

            if verbose and (chunk_idx % 20 == 0 or det_res.drift_detected):
                status_str = f"[DRIFT: {det_res.drift_type} (theta={det_res.theta:.2f}, L={det_res.drift_range_L}, aug={num_augmented})]" if det_res.drift_detected else ""
                print(
                    f"Chunk {chunk_idx:3d}/{num_chunks} | racc: {racc_t*100:5.2f}% | cacc: {cacc_t*100:5.2f}% | "
                    f"kappa: {chunk_kappa:5.2f} | infer: {infer_latency_ms:4.1f}ms | train: {train_latency_ms:5.1f}ms {status_str}"
                )

        # Finalize unclosed degradation episode
        if in_degradation:
            degradation_durations.append(curr_deg_len)

        # Finalize unrecovered drift monitors (set to remaining chunks)
        for mon in active_drift_monitors:
            mon.recovery_chunks = num_chunks - mon.drift_chunk

        total_runtime = time.time() - start_time_all
        df_records = pd.DataFrame([asdict(r) for r in chunk_records])

        # Metrics computations
        all_racc = df_records["racc"].values
        avg_racc_all = float(np.mean(all_racc))
        avg_racc_eval = float(np.mean(all_racc[1:])) if len(all_racc) > 1 else avg_racc_all
        fin_cacc = float(df_records["cacc"].iloc[-1])
        fading_acc_fin = float(df_records["fading_acc"].iloc[-1])

        # Kappa statistics
        all_kappa = df_records["kappa"].values
        avg_kappa_eval = float(np.mean(all_kappa[1:])) if len(all_kappa) > 1 else float(np.mean(all_kappa))
        fin_kappa = float(df_records["cumulative_kappa"].iloc[-1])

        # Drift statistics & Recovery Time
        drifts_df = df_records[df_records["drift_detected"] == True]
        total_drifts = len(drifts_df)
        abrupt_drifts = int(np.sum(drifts_df["drift_type"] == "Abrupt"))
        gradual_drifts = int(np.sum(drifts_df["drift_type"] == "Gradual"))
        drift_chunks = drifts_df["chunk_idx"].tolist()

        recovery_times = [m.recovery_chunks for m in all_drift_monitors]
        mean_rec_chunks = float(np.mean(recovery_times)) if len(recovery_times) > 0 else 0.0
        mean_rec_samples = mean_rec_chunks * float(self.chunk_size)
        max_rec_chunks = int(np.max(recovery_times)) if len(recovery_times) > 0 else 0

        # Degradation Episodes
        num_deg_episodes = len(degradation_durations)
        avg_deg_duration = float(np.mean(degradation_durations)) if num_deg_episodes > 0 else 0.0

        # Execution Latency aggregates
        avg_infer_ms = float(np.mean(df_records["infer_latency_ms"]))
        avg_infer_us_sample = float(np.mean(df_records["infer_latency_per_sample_us"]))
        avg_detect_ms = float(np.mean(df_records["detect_latency_ms"]))
        avg_train_ms = float(np.mean(df_records["train_latency_ms"]))
        chunk_latencies_ms = df_records["chunk_time_sec"].values * 1000.0
        avg_chunk_ms = float(np.mean(chunk_latencies_ms))
        p95_chunk_ms = float(np.percentile(chunk_latencies_ms, 95))

        # Memory footprint
        model_size_mb = model.get_model_size_mb()
        buffer_bytes = sum(x.nbytes for x in history_X) + sum(y.nbytes for y in history_y)
        buffer_mb = float(buffer_bytes / (1024.0 * 1024.0))
        peak_gpu_mb = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if torch.cuda.is_available() else 0.0

        summary = EvaluationSummary(
            dataset_name=dataset_name,
            total_samples=num_samples,
            chunk_size=self.chunk_size,
            total_chunks=num_chunks,
            avg_racc_all=avg_racc_all,
            avg_racc_eval=avg_racc_eval,
            fin_cacc=fin_cacc,
            fading_acc_final=fading_acc_fin,
            avg_kappa_eval=avg_kappa_eval,
            fin_kappa=fin_kappa,
            total_drifts=total_drifts,
            abrupt_drifts=abrupt_drifts,
            gradual_drifts=gradual_drifts,
            drift_chunks=drift_chunks,
            mean_recovery_time_chunks=mean_rec_chunks,
            mean_recovery_time_samples=mean_rec_samples,
            max_recovery_time_chunks=max_rec_chunks,
            recovery_times_chunks=recovery_times,
            num_degradation_episodes=num_deg_episodes,
            avg_degradation_duration_chunks=avg_deg_duration,
            max_degradation_depth=max_degradation_depth,
            avg_infer_latency_ms=avg_infer_ms,
            avg_infer_latency_per_sample_us=avg_infer_us_sample,
            avg_detect_latency_ms=avg_detect_ms,
            avg_train_latency_ms=avg_train_ms,
            avg_chunk_latency_ms=avg_chunk_ms,
            p95_chunk_latency_ms=p95_chunk_ms,
            total_runtime_sec=total_runtime,
            model_size_mb=model_size_mb,
            buffer_memory_mb=buffer_mb,
            peak_ram_mb=peak_ram_mb,
            peak_gpu_vram_mb=peak_gpu_mb,
        )

        if verbose:
            print(f"\n========================================================")
            print(f"Evaluation Completed: {dataset_name}")
            print(f"Prequential Accuracy (eval 2..T)   : {avg_racc_eval*100:6.2f}% | Final Cumulative (cacc): {fin_cacc*100:6.2f}%")
            print(f"Kappa Statistic (eval 2..T)        : {avg_kappa_eval:6.4f}  | Final Cumulative Kappa  : {fin_kappa:6.4f}")
            print(f"Concept Drift Recovery Time        : {mean_rec_chunks:.2f} chunks ({mean_rec_samples:,.0f} samples) [Max: {max_rec_chunks} chunks]")
            print(f"Degradation Episodes               : {num_deg_episodes} episodes (Avg Duration: {avg_deg_duration:.1f} chunks, Max Depth: -{max_degradation_depth*100:.2f}%)")
            print(f"Execution Latency per Chunk        : Infer: {avg_infer_ms:.2f}ms ({avg_infer_us_sample:.1f}us/sample) | Train: {avg_train_ms:.1f}ms | Total Avg: {avg_chunk_ms:.1f}ms (p95: {p95_chunk_ms:.1f}ms)")
            print(f"Memory Footprint                   : Model: {model_size_mb:.2f}MB | Buffer (Wh): {buffer_mb:.2f}MB | Peak RAM: {peak_ram_mb:.1f}MB | Peak GPU: {peak_gpu_mb:.1f}MB")
            print(f"Total Drifts Detected              : {total_drifts} (Abrupt: {abrupt_drifts}, Gradual: {gradual_drifts}) | Runtime: {total_runtime:.2f}s")
            print(f"========================================================\n")

        return summary, df_records
