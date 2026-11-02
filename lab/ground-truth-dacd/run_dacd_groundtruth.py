#!/usr/bin/env python3
"""
Dynamic Adaptive Concept Drift (DACD) - Benchmark Runner
Reference: Qi et al., Applied Intelligence, 2026 (s10489-026-07520-7)

Runs ground-truth DACD on synthetic datasets, logs chunk-by-chunk metrics,
saves JSON summaries and CSV logs, and plots real-time accuracy curves.
"""

from __future__ import annotations
import argparse
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

# Ensure local modules can be imported
CURRENT_DIR = Path(__file__).resolve().parent
if str(CURRENT_DIR) not in sys.path:
    sys.path.insert(0, str(CURRENT_DIR))

from evaluator import DACDEvaluator, EvaluationSummary


def plot_accuracy_curve(
    df_records: pd.DataFrame,
    summary: EvaluationSummary,
    output_png: Path,
) -> None:
    """
    Plots real-time accuracy and cumulative accuracy over chunks,
    annotating drift detection events.
    """
    chunks = df_records["chunk_idx"].values
    racc = df_records["racc"].values * 100.0
    cacc = df_records["cacc"].values * 100.0

    plt.figure(figsize=(12, 6))
    plt.plot(chunks, racc, label="Real-time Accuracy ($racc_t$)", color="#1f77b4", alpha=0.75, linewidth=1.5)
    plt.plot(chunks, cacc, label="Cumulative Accuracy ($cacc_t$)", color="#2ca02c", linewidth=2.0)

    # Annotate drift detection points
    abrupt_chunks = df_records[df_records["drift_type"] == "Abrupt"]["chunk_idx"].values
    gradual_chunks = df_records[df_records["drift_type"] == "Gradual"]["chunk_idx"].values

    if len(abrupt_chunks) > 0:
        plt.scatter(
            abrupt_chunks,
            df_records.loc[df_records["chunk_idx"].isin(abrupt_chunks), "racc"].values * 100.0,
            color="red",
            s=70,
            marker="^",
            zorder=5,
            label=f"Abrupt Drift Detected (count={len(abrupt_chunks)})",
        )

    if len(gradual_chunks) > 0:
        plt.scatter(
            gradual_chunks,
            df_records.loc[df_records["chunk_idx"].isin(gradual_chunks), "racc"].values * 100.0,
            color="orange",
            s=40,
            marker="o",
            zorder=4,
            label=f"Gradual Drift Detected (count={len(gradual_chunks)})",
        )

    plt.title(
        f"DACD Ground-Truth Performance: {summary.dataset_name}\n"
        f"Avg racc: {summary.avg_racc_all*100:.2f}% (eval: {summary.avg_racc_eval*100:.2f}%) | "
        f"Fincacc: {summary.fin_cacc*100:.2f}% | Runtime: {summary.total_runtime_sec:.1f}s",
        fontsize=12,
        fontweight="bold",
    )
    plt.xlabel("Chunk Index (Chunk Size S = 500)", fontsize=11)
    plt.ylabel("Accuracy (%)", fontsize=11)
    plt.ylim([0, 105])
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right", framealpha=0.9)
    plt.tight_layout()

    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved plot to: {output_png}")


PROJECT_ROOT = CURRENT_DIR.parent.parent


def load_benchmark_dataset(dataset_name: str, data_dir: Optional[Path] = None) -> tuple[np.ndarray, np.ndarray, str]:
    """
    Loads benchmark dataset by name (synthetic or real-world).
    Returns (X, y, formal_name).
    """
    name_lower = dataset_name.lower().strip()
    root = PROJECT_ROOT

    if name_lower in ["sea", "rbfblips", "led_abrupt", "led_gradual", "tree", "hyperplane"]:
        cand_dir = data_dir if data_dir and data_dir.exists() else root / "lab/Dataset/datasets_synthetic"
        # Search matching file case-insensitively
        matches = [f for f in cand_dir.glob("*.csv") if f.stem.lower() == name_lower]
        if not matches:
            raise FileNotFoundError(f"Synthetic dataset '{dataset_name}' not found in {cand_dir}")
        target_file = matches[0]
        df = pd.read_csv(target_file)
        X = df.drop(columns=["target"]).values
        y = df["target"].values
        return X, y, target_file.stem

    elif name_lower == "electricity":
        for cand in [
            root / "lab/Dataset/datasets_realworld/electricity/electricity.csv",
            root / "dataset/Datasets/electricity.csv",
        ]:
            if cand.exists():
                df = pd.read_csv(cand)
                cols = [c for c in df.columns if c not in ["date", "class"]]
                X = df[cols].values
                y = (df["class"].astype(str).str.upper() == "UP").astype(int).values
                return X, y, "Electricity"
        raise FileNotFoundError("Electricity dataset not found in expected paths.")

    elif name_lower in ["covertype", "covtype"]:
        for cand in [
            root / "dataset/Datasets/covtype.csv",
            root / "lab/Dataset/datasets_realworld/covertype/covtype.data",
        ]:
            if cand.exists():
                if cand.suffix == ".csv":
                    df = pd.read_csv(cand)
                    X = df.drop(columns=["target"]).values
                    y = df["target"].values
                else:
                    df = pd.read_csv(cand, header=None)
                    X = df.iloc[:, :-1].values
                    y = df.iloc[:, -1].values
                return X, y, "Covertype"
        raise FileNotFoundError("Covertype dataset not found in expected paths.")

    elif name_lower in ["kddcup", "kddcup99"]:
        cand = root / "lab/Dataset/datasets_realworld/kddcup99/kdd_df.csv"
        if cand.exists():
            df = pd.read_csv(cand)
            for c in ["protocol_type", "service", "flag"]:
                if c in df.columns:
                    df[c] = df[c].astype("category").cat.codes
            drop_cols = [c for c in ["target", "attack_type"] if c in df.columns]
            X = df.drop(columns=drop_cols).values
            y = df["target"].values
            return X, y, "Kddcup99"
        raise FileNotFoundError("Kddcup99 dataset not found in expected paths.")

    elif name_lower in ["weather", "weatherhistory"]:
        for cand in [
            root / "lab/Dataset/datasets_realworld/weather/weatherHistory.csv",
            root / "dataset/Datasets/weatherHistory.csv",
        ]:
            if cand.exists():
                df = pd.read_csv(cand)
                # Precip Type: 3 classes (none, rain, snow)
                df["Precip Type"] = df["Precip Type"].fillna("none")
                feature_cols = [
                    "Summary",
                    "Temperature (C)",
                    "Apparent Temperature (C)",
                    "Humidity",
                    "Wind Speed (km/h)",
                    "Wind Bearing (degrees)",
                    "Visibility (km)",
                    "Loud Cover",
                    "Pressure (millibars)",
                ]
                df["Summary"] = df["Summary"].astype("category").cat.codes
                X = df[feature_cols].values.astype(np.float32)
                y = df["Precip Type"].astype("category").cat.codes.values
                # Per Table 1 of paper: 95,100 samples
                if len(X) >= 95100:
                    X = X[:95100]
                    y = y[:95100]
                return X, y, "Weather"

        cand = root / "dataset/Datasets/weather.csv"
        if cand.exists():
            df = pd.read_csv(cand)
            X = df.drop(columns=["target"]).values
            y = df["target"].values
            return X, y, "Weather"
        raise FileNotFoundError("Weather dataset not found in expected paths.")

    # Fallback to direct path or CSV file
    file_path = Path(dataset_name)
    if file_path.exists() and file_path.suffix == ".csv":
        df = pd.read_csv(file_path)
        if "target" in df.columns:
            X = df.drop(columns=["target"]).values
            y = df["target"].values
        elif "class" in df.columns:
            X = df.drop(columns=["class"]).values
            y = df["class"].values
        else:
            X = df.iloc[:, :-1].values
            y = df.iloc[:, -1].values
        return X, y, file_path.stem

    raise ValueError(f"Unknown dataset name or file path: {dataset_name}")


def run_single_dataset(
    dataset_name: str,
    output_dir: Path,
    args: argparse.Namespace,
    data_dir: Optional[Path] = None,
) -> EvaluationSummary:
    """Runs evaluation on a single dataset."""
    X, y, formal_name = load_benchmark_dataset(dataset_name, data_dir)
    print(f"\nLoaded dataset '{formal_name}': X={X.shape}, y={y.shape}")

    evaluator = DACDEvaluator(
        chunk_size=args.chunk_size,
        historical_window_wh=args.wh,
        omega=args.omega,
        delta_0=args.delta_0,
        rho_abrupt=args.rho_abrupt,
        rho_gradual=args.rho_gradual,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        use_embedding=args.use_embedding,
        device=args.device,
        seed=args.seed,
    )

    summary, df_records = evaluator.evaluate(
        X=X,
        y=y,
        dataset_name=formal_name,
        verbose=True,
    )

    # Save CSV records
    output_csv = output_dir / f"{formal_name}_chunks.csv"
    df_records.to_csv(output_csv, index=False)
    print(f"Saved chunk records to: {output_csv}")

    # Save JSON summary
    output_json = output_dir / f"{formal_name}_summary.json"
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(asdict(summary), f, indent=2)
    print(f"Saved summary to: {output_json}")

    # Plot accuracy curve
    output_png = output_dir / f"{formal_name}_accuracy_curve.png"
    plot_accuracy_curve(df_records, summary, output_png)

    return summary


def main():
    parser = argparse.ArgumentParser(description="Run Ground-Truth DACD Benchmark")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["Sea", "LED_abrupt"],
        help="List of dataset names (or 'all' for all 10 datasets)",
    )
    parser.add_argument(
        "--data_dir",
        type=str,
        default="lab/Dataset/datasets_synthetic",
        help="Path to synthetic datasets directory",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="lab/ground-truth-dacd/results",
        help="Path to save results",
    )
    parser.add_argument("--chunk_size", type=int, default=500, help="Chunk size S (default: 500)")
    parser.add_argument("--wh", type=int, default=10, help="Historical window size W_h (default: 10)")
    parser.add_argument("--omega", type=float, default=4.5, help="Drift threshold omega (default: 4.5)")
    parser.add_argument("--delta_0", type=float, default=0.3, help="Initial drift boundary delta_0 (default: 0.3)")
    parser.add_argument("--rho_abrupt", type=float, default=0.3, help="Sampling ratio for abrupt drift (default: 0.3)")
    parser.add_argument("--rho_gradual", type=float, default=0.6, help="Sampling ratio for gradual drift (default: 0.6)")
    parser.add_argument("--epochs", type=int, default=50, help="Training epochs per chunk (default: 50)")
    parser.add_argument("--batch_size", type=int, default=256, help="Batch size B (default: 256)")
    parser.add_argument("--lr", type=float, default=0.001, help="Learning rate alpha (default: 0.001)")
    parser.add_argument("--weight_decay", type=float, default=0.01, help="AdamW weight decay lambda (default: 0.01)")
    parser.add_argument("--use_embedding", action="store_true", default=None, help="Force use embedding layer")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Device to use ('cuda' or 'cpu')",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed")

    args = parser.parse_args()

    data_dir = Path(args.data_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Ground-Truth DACD Runner Initialized")
    print(f"Data Dir: {data_dir}")
    print(f"Output Dir: {output_dir}")
    print(f"Device: {args.device}")

    # Expand 'all' or process dataset list
    if any(d.lower() == "all" for d in args.datasets):
        target_datasets = [
            "Sea", "RBFBlips", "LED_abrupt", "LED_gradual", "Tree", "Hyperplane",
            "Electricity", "Weather", "Kddcup99", "Covertype"
        ]
    else:
        target_datasets = args.datasets

    summaries = []
    for dset in target_datasets:
        try:
            summary = run_single_dataset(dset, output_dir, args, data_dir)
            summaries.append(summary)
        except Exception as e:
            print(f"[ERROR] Failed to run dataset {dset}: {e}")
            import traceback
            traceback.print_exc()

    # Print summary table
    if len(summaries) > 0:
        print("\n" + "=" * 80)
        print(f"{'Dataset':<15} | {'Avg racc (all)':<16} | {'Avg racc (eval)':<16} | {'Fincacc':<10} | {'Drifts':<8} | {'Time (s)':<10}")
        print("-" * 80)
        for s in summaries:
            print(
                f"{s.dataset_name:<15} | {s.avg_racc_all*100:14.2f}% | {s.avg_racc_eval*100:14.2f}% | "
                f"{s.fin_cacc*100:8.2f}% | {s.total_drifts:2d} (A:{s.abrupt_drifts:1d},G:{s.gradual_drifts:1d}) | {s.total_runtime_sec:8.1f}s"
            )
        print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
