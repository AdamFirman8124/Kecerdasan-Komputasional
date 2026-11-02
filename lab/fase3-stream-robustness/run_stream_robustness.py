#!/usr/bin/env python3
"""
Fase 3: Data Stream Stochasticity & Generalizability Evaluation for DACD
Evaluates the robustness and generalizability of Multivariate Window CUSUM detector
and Adaptive Sample Processing (ASP) across 5 distinct stochastic stream variations
for the 6 benchmark synthetic concept drift datasets:
Sea, LED_abrupt, LED_gradual, RBFBlips, Hyperplane, and Tree.

Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)
"""

from __future__ import annotations
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import torch

# Setup project directories & imports
CURRENT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CURRENT_DIR.parent
DACD_SRC_DIR = PROJECT_ROOT / "ground-truth-dacd"

if str(DACD_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(DACD_SRC_DIR))
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from evaluator import DACDEvaluator, EvaluationSummary
from stream_generator import generate_stream_dataset, get_dataset_configs

# Paper Table 2 DACD reported accuracies
PAPER_BENCHMARKS = {
    "Sea": 0.8513,
    "RBFBlips": 0.9897,
    "LED_abrupt": 0.7220,
    "LED_gradual": 0.7426,
    "Tree": 0.6918,
    "Hyperplane": 0.9403,
}


def set_deterministic_seed(seed: int) -> None:
    """Sets random seeds for model initialization reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def calculate_ci95(data: np.ndarray) -> Tuple[float, float, float]:
    """Computes Mean, Standard Deviation, and 95% Confidence Interval Margin."""
    n = len(data)
    mean = float(np.mean(data))
    std = float(np.std(data, ddof=1)) if n > 1 else 0.0
    if n > 1 and std > 0:
        t_crit = stats.t.ppf(0.975, df=n - 1)
        margin = float(t_crit * (std / np.sqrt(n)))
    else:
        margin = 0.0
    return mean, std, margin


def plot_comprehensive_multistream(
    dataset_name: str,
    runs_df: pd.DataFrame,
    paper_val: Optional[float],
    output_png: Path,
) -> None:
    """
    Generates a 2x2 multi-panel diagnostic figure for Data Stream Stochasticity:
    1. Prequential Accuracy & Fincacc (Boxplot + Jitter + Paper benchmark).
    2. Cohen's Kappa distribution across stream realizations.
    3. Concept Drift Recovery Time & Degradation Episodes.
    4. Execution Latency (Infer per sample vs Train per chunk) & Memory Footprint.
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))

    # Panel 1: Accuracy Distribution across Stream Seeds
    ax1 = axes[0, 0]
    data_acc = [runs_df["avg_racc_eval"] * 100.0, runs_df["fin_cacc"] * 100.0]
    labels_acc = ["Prequential (eval)", "Cumulative (fin)"]
    bp1 = ax1.boxplot(data_acc, patch_artist=True, tick_labels=labels_acc, widths=0.4)
    colors1 = ["#1A73E8", "#34A853"]
    for patch, c in zip(bp1["boxes"], colors1):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
    for idx, d in enumerate(data_acc):
        jitter = np.random.normal(idx + 1, 0.04, size=len(d))
        ax1.scatter(jitter, d, color="black", s=45, alpha=0.9, zorder=4)
    if paper_val is not None:
        ax1.axhline(
            paper_val * 100.0,
            color="crimson",
            linestyle="--",
            linewidth=2.2,
            label=f"Paper Qi et al. Table 2 ({paper_val*100:.2f}%)",
        )
        ax1.legend(loc="best", framealpha=0.9)
    ax1.set_ylabel("Accuracy (%)", fontsize=11, fontweight="bold")
    ax1.set_title("Prequential & Cumulative Accuracy across Streams", fontsize=12, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.5)

    # Panel 2: Cohen's Kappa Distribution across Streams
    ax2 = axes[0, 1]
    data_kappa = [runs_df["avg_kappa_eval"], runs_df["fin_kappa"]]
    labels_kappa = ["Mean Kappa (eval)", "Cumulative Kappa"]
    bp2 = ax2.boxplot(data_kappa, patch_artist=True, tick_labels=labels_kappa, widths=0.4)
    colors2 = ["#FBBC05", "#EA4335"]
    for patch, c in zip(bp2["boxes"], colors2):
        patch.set_facecolor(c)
        patch.set_alpha(0.65)
    for idx, d in enumerate(data_kappa):
        jitter = np.random.normal(idx + 1, 0.04, size=len(d))
        ax2.scatter(jitter, d, color="black", s=45, alpha=0.9, zorder=4)
    ax2.set_ylabel(r"Cohen's Kappa ($\kappa$)", fontsize=11, fontweight="bold")
    ax2.set_title("Cohen's Kappa Agreement across Streams", fontsize=12, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.5)

    # Panel 3: Recovery Time & Degradation Episodes per Stream Seed
    ax3 = axes[1, 0]
    stream_seeds = runs_df["stream_seed"].values
    ax3.bar(
        stream_seeds - 0.18,
        runs_df["mean_recovery_time_chunks"],
        width=0.36,
        color="#8AB4F8",
        label="Mean Recovery Time (chunks)",
    )
    ax3.set_xlabel("Data Stream Seed", fontsize=11, fontweight="bold")
    ax3.set_ylabel("Recovery Time (chunks)", color="#1A73E8", fontsize=11, fontweight="bold")
    ax3.tick_params(axis="y", labelcolor="#1A73E8")
    ax3.set_xticks(stream_seeds)

    ax3_twin = ax3.twinx()
    ax3_twin.plot(
        stream_seeds,
        runs_df["num_degradation_episodes"],
        color="#D93025",
        marker="o",
        linewidth=2.2,
        markersize=7,
        label="Degradation Episodes",
    )
    ax3_twin.set_ylabel("Episode Count", color="#D93025", fontsize=11, fontweight="bold")
    ax3_twin.tick_params(axis="y", labelcolor="#D93025")
    ax3.set_title("Concept Drift Recovery Time & Degradation Episodes", fontsize=12, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.4)

    # Panel 4: Latency Profiling & Peak Memory
    ax4 = axes[1, 1]
    ax4.plot(
        stream_seeds,
        runs_df["avg_infer_per_sample_us"],
        marker="^",
        color="#9334E6",
        linewidth=1.8,
        markersize=6,
        label=r"Infer Latency ($\mu$s/sample)",
    )
    ax4.plot(
        stream_seeds,
        runs_df["avg_train_latency_ms"],
        marker="s",
        color="#F29900",
        linewidth=1.8,
        markersize=6,
        label="Train Latency (ms/chunk)",
    )
    ax4.set_xlabel("Data Stream Seed", fontsize=11, fontweight="bold")
    ax4.set_ylabel("Latency", fontsize=11, fontweight="bold")
    ax4.set_xticks(stream_seeds)
    ax4.legend(loc="upper left", framealpha=0.9)

    ax4_twin = ax4.twinx()
    mem_metric = runs_df["peak_gpu_vram_mb"] if runs_df["peak_gpu_vram_mb"].iloc[0] > 0 else runs_df["peak_ram_mb"]
    mem_label = "Peak GPU (MB)" if runs_df["peak_gpu_vram_mb"].iloc[0] > 0 else "Peak RAM (MB)"
    ax4_twin.plot(
        stream_seeds,
        mem_metric,
        color="#137333",
        linestyle="--",
        marker="d",
        linewidth=1.8,
        markersize=6,
        label=mem_label,
    )
    ax4_twin.set_ylabel("Memory (MB)", color="#137333", fontsize=11, fontweight="bold")
    ax4_twin.tick_params(axis="y", labelcolor="#137333")
    ax4_twin.legend(loc="upper right", framealpha=0.9)
    ax4.set_title("Execution Latency & Memory Footprint", fontsize=12, fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle(
        f"DACD Fase 3 Data Stream Stochasticity Evaluation: {dataset_name} (5 Multi-Seed Streams)",
        fontsize=15,
        fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved diagnostic multi-panel plot to: {output_png}")


def run_dataset_stream_robustness(
    dataset_name: str,
    stream_seeds: List[int],
    args: argparse.Namespace,
    data_dir: Path,
    output_dir: Path,
) -> Dict:
    """Executes multi-seed stream evaluations for a benchmark dataset and computes statistical aggregations."""
    print(f"\n{'='*78}")
    print(f"EVALUATING DATA STREAM ROBUSTNESS (FASE 3): {dataset_name.upper()}")
    print(f"Stream Seeds ({len(stream_seeds)}): {stream_seeds} | Model Seed: {args.model_seed}")
    print(f"Device: {args.device} | Epochs: {args.epochs} | Batch Size: {args.batch_size}")
    print(f"{'='*78}")

    run_records = []

    for run_idx, s_seed in enumerate(stream_seeds, start=1):
        # 1. Ensure stream CSV file exists
        csv_file = generate_stream_dataset(dataset_name, s_seed, data_dir)
        df_stream = pd.read_csv(csv_file)
        X = df_stream.drop(columns=["target"]).values
        y = df_stream["target"].values

        # 2. Fix model random seed so model initialization is controlled
        set_deterministic_seed(args.model_seed)
        t_start = time.time()

        # Dynamic initial boundary delta_0
        current_delta_0 = 0.1 if "abrupt" in dataset_name.lower() else args.delta_0

        evaluator = DACDEvaluator(
            chunk_size=args.chunk_size,
            historical_window_wh=args.wh,
            omega=args.omega,
            delta_0=current_delta_0,
            rho_abrupt=args.rho_abrupt,
            rho_gradual=args.rho_gradual,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            use_embedding=args.use_embedding,
            device=args.device,
            seed=args.model_seed,
        )

        summary, df_chunks = evaluator.evaluate(
            X=X,
            y=y,
            dataset_name=f"{dataset_name}_s{s_seed}",
            verbose=False,
        )
        elapsed = time.time() - t_start

        record = {
            "run_idx": run_idx,
            "dataset_name": dataset_name,
            "stream_seed": s_seed,
            "model_seed": args.model_seed,
            # Accuracy
            "avg_racc_all": summary.avg_racc_all,
            "avg_racc_eval": summary.avg_racc_eval,
            "fin_cacc": summary.fin_cacc,
            "fading_acc_final": summary.fading_acc_final,
            # Kappa
            "avg_kappa_eval": summary.avg_kappa_eval,
            "fin_kappa": summary.fin_kappa,
            # Drift & Recovery
            "total_drifts": summary.total_drifts,
            "abrupt_drifts": summary.abrupt_drifts,
            "gradual_drifts": summary.gradual_drifts,
            "mean_recovery_time_chunks": summary.mean_recovery_time_chunks,
            "mean_recovery_time_samples": summary.mean_recovery_time_samples,
            # Degradation Episodes
            "num_degradation_episodes": summary.num_degradation_episodes,
            "avg_degradation_duration_chunks": summary.avg_degradation_duration_chunks,
            "max_degradation_depth": summary.max_degradation_depth,
            # Latency Profiling
            "avg_infer_latency_ms": summary.avg_infer_latency_ms,
            "avg_infer_per_sample_us": summary.avg_infer_latency_per_sample_us,
            "avg_detect_latency_ms": summary.avg_detect_latency_ms,
            "avg_train_latency_ms": summary.avg_train_latency_ms,
            "avg_chunk_latency_ms": summary.avg_chunk_latency_ms,
            "p95_chunk_latency_ms": summary.p95_chunk_latency_ms,
            "runtime_sec": elapsed,
            # Memory Footprint
            "model_size_mb": summary.model_size_mb,
            "buffer_memory_mb": summary.buffer_memory_mb,
            "peak_ram_mb": summary.peak_ram_mb,
            "peak_gpu_vram_mb": summary.peak_gpu_vram_mb,
        }
        run_records.append(record)

        print(
            f"  [Stream Seed {s_seed:d} ({run_idx}/{len(stream_seeds)})] "
            f"Prequential Acc: {summary.avg_racc_eval*100:6.2f}% | "
            f"Kappa: {summary.avg_kappa_eval:5.3f} | "
            f"Recov: {summary.mean_recovery_time_chunks:4.1f} chk | "
            f"Degrad: {summary.num_degradation_episodes:2d} ep | "
            f"Infer: {summary.avg_infer_latency_per_sample_us:4.1f}us | "
            f"GPU: {summary.peak_gpu_vram_mb:4.0f}MB | "
            f"Time: {elapsed:4.1f}s"
        )

    runs_df = pd.DataFrame(run_records)

    # 1. Save detailed runs CSV
    output_runs_csv = output_dir / f"{dataset_name}_multistream_runs.csv"
    runs_df.to_csv(output_runs_csv, index=False)
    print(f"Saved run records to: {output_runs_csv}")

    # 2. Compute Statistical Aggregations
    mean_eval, std_eval, ci_eval = calculate_ci95(runs_df["avg_racc_eval"].values)
    mean_fin, std_fin, ci_fin = calculate_ci95(runs_df["fin_cacc"].values)
    mean_fade, std_fade, ci_fade = calculate_ci95(runs_df["fading_acc_final"].values)

    mean_kappa_eval, std_kappa_eval, ci_kappa_eval = calculate_ci95(runs_df["avg_kappa_eval"].values)
    mean_fin_kappa, std_fin_kappa, ci_fin_kappa = calculate_ci95(runs_df["fin_kappa"].values)

    mean_rec_chunks, std_rec_chunks, ci_rec_chunks = calculate_ci95(runs_df["mean_recovery_time_chunks"].values)
    mean_rec_samples, std_rec_samples, ci_rec_samples = calculate_ci95(runs_df["mean_recovery_time_samples"].values)

    mean_deg_ep = float(np.mean(runs_df["num_degradation_episodes"].values))
    std_deg_ep = float(np.std(runs_df["num_degradation_episodes"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0
    mean_deg_dur = float(np.mean(runs_df["avg_degradation_duration_chunks"].values))
    std_deg_dur = float(np.std(runs_df["avg_degradation_duration_chunks"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0
    mean_deg_depth = float(np.mean(runs_df["max_degradation_depth"].values))
    std_deg_depth = float(np.std(runs_df["max_degradation_depth"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0

    mean_infer_us = float(np.mean(runs_df["avg_infer_per_sample_us"].values))
    std_infer_us = float(np.std(runs_df["avg_infer_per_sample_us"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0
    mean_detect_ms = float(np.mean(runs_df["avg_detect_latency_ms"].values))
    std_detect_ms = float(np.std(runs_df["avg_detect_latency_ms"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0
    mean_train_ms = float(np.mean(runs_df["avg_train_latency_ms"].values))
    std_train_ms = float(np.std(runs_df["avg_train_latency_ms"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0
    mean_chunk_ms = float(np.mean(runs_df["avg_chunk_latency_ms"].values))
    std_chunk_ms = float(np.std(runs_df["avg_chunk_latency_ms"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0
    mean_p95_ms = float(np.mean(runs_df["p95_chunk_latency_ms"].values))
    std_p95_ms = float(np.std(runs_df["p95_chunk_latency_ms"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0
    mean_time = float(np.mean(runs_df["runtime_sec"].values))
    std_time = float(np.std(runs_df["runtime_sec"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0

    mean_ram = float(np.mean(runs_df["peak_ram_mb"].values))
    std_ram = float(np.std(runs_df["peak_ram_mb"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0
    mean_gpu = float(np.mean(runs_df["peak_gpu_vram_mb"].values))
    std_gpu = float(np.std(runs_df["peak_gpu_vram_mb"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0
    mean_buffer = float(np.mean(runs_df["buffer_memory_mb"].values))
    std_buffer = float(np.std(runs_df["buffer_memory_mb"].values, ddof=1)) if len(stream_seeds) > 1 else 0.0

    paper_val = PAPER_BENCHMARKS.get(dataset_name, None)
    gap = (mean_eval - paper_val) if paper_val is not None else None

    # One-sample t-test against paper canonical benchmark
    t_stat, p_val = None, None
    if paper_val is not None and len(stream_seeds) > 1 and std_eval > 0:
        ttest_res = stats.ttest_1samp(runs_df["avg_racc_eval"].values, paper_val)
        t_stat = float(ttest_res.statistic)
        p_val = float(ttest_res.pvalue)

    stat_summary = {
        "dataset_name": dataset_name,
        "num_stream_seeds": len(stream_seeds),
        "stream_seeds": stream_seeds,
        "model_seed": args.model_seed,
        "paper_benchmark": paper_val,
        "gap_vs_paper": gap,
        "t_stat_vs_paper": t_stat,
        "p_val_vs_paper": p_val,
        # 1. Prequential Accuracy
        "avg_racc_eval_mean": mean_eval,
        "avg_racc_eval_std": std_eval,
        "avg_racc_eval_ci95": ci_eval,
        "fin_cacc_mean": mean_fin,
        "fin_cacc_std": std_fin,
        "fin_cacc_ci95": ci_fin,
        "fading_acc_final_mean": mean_fade,
        "fading_acc_final_std": std_fade,
        # 2. Cohen's Kappa
        "avg_kappa_eval_mean": mean_kappa_eval,
        "avg_kappa_eval_std": std_kappa_eval,
        "avg_kappa_eval_ci95": ci_kappa_eval,
        "fin_kappa_mean": mean_fin_kappa,
        "fin_kappa_std": std_fin_kappa,
        "fin_kappa_ci95": ci_fin_kappa,
        # 3. Concept Drift Recovery Time
        "mean_recovery_time_chunks": mean_rec_chunks,
        "mean_recovery_time_chunks_std": std_rec_chunks,
        "mean_recovery_time_chunks_ci95": ci_rec_chunks,
        "mean_recovery_time_samples": mean_rec_samples,
        "mean_recovery_time_samples_std": std_rec_samples,
        "mean_recovery_time_samples_ci95": ci_rec_samples,
        # 4. Degradation Episodes
        "mean_degradation_episodes": mean_deg_ep,
        "std_degradation_episodes": std_deg_ep,
        "avg_degradation_duration_chunks_mean": mean_deg_dur,
        "avg_degradation_duration_chunks_std": std_deg_dur,
        "max_degradation_depth_mean": mean_deg_depth,
        "max_degradation_depth_std": std_deg_depth,
        # 5. Execution Latency
        "infer_per_sample_us_mean": mean_infer_us,
        "infer_per_sample_us_std": std_infer_us,
        "detect_latency_ms_mean": mean_detect_ms,
        "detect_latency_ms_std": std_detect_ms,
        "train_latency_ms_mean": mean_train_ms,
        "train_latency_ms_std": std_train_ms,
        "chunk_latency_ms_mean": mean_chunk_ms,
        "chunk_latency_ms_std": std_chunk_ms,
        "p95_chunk_latency_ms_mean": mean_p95_ms,
        "p95_chunk_latency_ms_std": std_p95_ms,
        "avg_runtime_sec": mean_time,
        "runtime_sec_std": std_time,
        # 6. Memory Footprint
        "peak_ram_mb_mean": mean_ram,
        "peak_ram_mb_std": std_ram,
        "peak_gpu_vram_mb_mean": mean_gpu,
        "peak_gpu_vram_mb_std": std_gpu,
        "model_size_mb": float(runs_df["model_size_mb"].iloc[0]),
        "buffer_memory_mb_mean": mean_buffer,
        "buffer_memory_mb_std": std_buffer,
    }

    # 3. Save JSON summary
    output_json = output_dir / f"{dataset_name}_multistream_summary.json"
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(stat_summary, f, indent=2)
    print(f"Saved multistream summary JSON to: {output_json}")

    # 4. Save 4-panel diagnostic plot
    output_png = output_dir / f"{dataset_name}_multistream_plot.png"
    plot_comprehensive_multistream(dataset_name, runs_df, paper_val, output_png)

    return stat_summary


def main():
    parser = argparse.ArgumentParser(description="DACD Fase 3: Multi-Seed Stream Robustness Evaluation")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["all_synthetic"],
        help="List of synthetic datasets to test, or 'all_synthetic'",
    )
    parser.add_argument(
        "--stream_seeds",
        nargs="+",
        type=int,
        default=[1, 2, 3, 4, 5],
        help="List of data stream seeds (default: 1 2 3 4 5)",
    )
    parser.add_argument(
        "--model_seed",
        type=int,
        default=42,
        help="Fixed internal model random seed (default: 42)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="fase3-stream-robustness/data",
        help="Directory where stream datasets are stored",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="fase3-stream-robustness/results",
        help="Directory to save robustness evaluation results",
    )
    parser.add_argument("--chunk_size", type=int, default=500, help="Chunk size S (default: 500)")
    parser.add_argument("--wh", type=int, default=10, help="Historical window Wh (default: 10)")
    parser.add_argument("--omega", type=float, default=4.5, help="Drift threshold omega (default: 4.5)")
    parser.add_argument("--delta_0", type=float, default=0.3, help="Initial drift boundary delta_0 (default: 0.3)")
    parser.add_argument("--rho_abrupt", type=float, default=0.3, help="Sampling ratio abrupt (default: 0.3)")
    parser.add_argument("--rho_gradual", type=float, default=0.6, help="Sampling ratio gradual (default: 0.6)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs (default: 50)")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size (default: 256)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate (default: 0.001)")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay (default: 0.01)")
    parser.add_argument("--use_embedding", action="store_true", default=None, help="Force use embedding")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device ('cuda' or 'cpu')",
    )

    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    data_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    if any(d.lower() == "all_synthetic" for d in args.datasets):
        target_datasets = ["Sea", "LED_abrupt", "LED_gradual", "RBFBlips", "Hyperplane", "Tree"]
    else:
        target_datasets = args.datasets

    print(f"\n================================================================================")
    print(f"DACD FASE 3: DATA STREAM STOCHASTICITY & GENERALIZABILITY EVALUATION")
    print(f"Target Datasets ({len(target_datasets)}): {target_datasets}")
    print(f"Stream Seeds ({len(args.stream_seeds)}): {args.stream_seeds}")
    print(f"Internal Model Seed (fixed): {args.model_seed}")
    print(f"Device: {args.device} | Output Dir: {output_dir}")
    print(f"================================================================================\n")

    all_stats = []
    for dset in target_datasets:
        try:
            stat = run_dataset_stream_robustness(
                dataset_name=dset,
                stream_seeds=args.stream_seeds,
                args=args,
                data_dir=data_dir,
                output_dir=output_dir,
            )
            all_stats.append(stat)
        except Exception as e:
            print(f"[ERROR] Failed stream robustness test on {dset}: {e}")
            import traceback
            traceback.print_exc()

    # Save overall compilation summary CSV
    if len(all_stats) > 0:
        summary_df = pd.DataFrame(all_stats)
        summary_csv = output_dir / "overall_multistream_summary.csv"
        summary_df.to_csv(summary_csv, index=False)
        print(f"\nSaved overall multi-stream summary to: {summary_csv}")

        # Display formatted comparison table
        print("\n### Tabel Kompilasi Fase 3: Ketahanan Aliran Data DACD Multi-Seed vs Paper Qi et al. (2026)\n")
        print("| Dataset | Paper Acc | Avgracc_eval (Mean ± Std [95% CI]) | Fincacc (Mean ± Std) | Kappa (eval ± Std) | Recov Time (chunks / smp) | Degradation (Eps / Depth) | Latency (Infer / Train) | Peak GPU / RAM |")
        print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
        for s in all_stats:
            p_val = f"{s['paper_benchmark']*100:.2f}%" if s["paper_benchmark"] is not None else "N/A"
            mean_acc = f"{s['avg_racc_eval_mean']*100:.2f}% ± {s['avg_racc_eval_std']*100:.2f}% (±{s['avg_racc_eval_ci95']*100:.2f}%)"
            fin_acc = f"{s['fin_cacc_mean']*100:.2f}% ± {s['fin_cacc_std']*100:.2f}%"
            kappa_str = f"{s['avg_kappa_eval_mean']:.3f} ± {s['avg_kappa_eval_std']:.3f}"
            rec_str = f"{s['mean_recovery_time_chunks']:.2f} chk ({s['mean_recovery_time_samples']:.0f} smp)"
            deg_str = f"{s['mean_degradation_episodes']:.1f} eps (-{s['max_degradation_depth_mean']*100:.1f}%)"
            lat_str = f"{s['infer_per_sample_us_mean']:.1f}µs / {s['train_latency_ms_mean']:.1f}ms"
            mem_str = f"{s['peak_gpu_vram_mb_mean']:.0f}MB / {s['peak_ram_mb_mean']:.0f}MB"
            print(f"| {s['dataset_name']} | {p_val} | {mean_acc} | {fin_acc} | {kappa_str} | {rec_str} | {deg_str} | {lat_str} | {mem_str} |")
        print("\n")


if __name__ == "__main__":
    main()
