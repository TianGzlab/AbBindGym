#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation script for special models (AbLang2, AntiBERTy, IgBert, OneHot, AAIndex).

This script loads trained checkpoints and evaluates them with additional metrics:
- CCC (Concordance Correlation Coefficient)
- GMFE (Geometric Mean Fold Error)
- P2_within (Proportion within 2-fold)
- P3_within (Proportion within 3-fold)

Usage:
    python -m supervised.common.evaluate_special_models \
        --dataset-name AbCoV \
        --model-key ablang2 \
        --data-path <data.csv> \
        --target-column pkd \
        --splits-path <splits.json> \
        --results-root results/supervised/<dataset> \
        --checkpoint-root results/supervised/<dataset>/checkpoints

Output:
    - Updates the existing CSV summary file with CCC, GMFE, P2_within, P3_within metrics
    - Creates a new CSV file with suffix "_evaluated.csv"
"""

from __future__ import annotations

import argparse
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

# Allow both `python -m supervised.common.evaluate_special_models` and direct
# path execution from the repository root or dataset batch scripts.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from supervised.common.base_runner import (
    DEVICE,
    AffinityRegressor,
    SequenceDataset,
    build_encoder,
    evaluate_with_predictions,
    fold_context,
    fold_frames,
    load_checkpoint,
    load_special_inputs,
    scaled_frame,
    sequence_collate,
)


def evaluate_fold(model_key, fold_idx, train_df, valid_df, test_df, checkpoint_path,
                  target_name, using_dms, kd_metrics_enabled, batch_size=16, max_length=512):
    """Recreate the training transformation without fitting on test labels."""
    encoder = build_encoder(model_key, max_length)
    model = AffinityRegressor(encoder=encoder, max_length=max_length).to(DEVICE)
    scaler = StandardScaler().fit(train_df[["affinity"]])
    context = fold_context(model, fold_idx, target_name, scaler, train_df, valid_df, test_df,
                           using_dms, kd_metrics_enabled)
    load_checkpoint(model, checkpoint_path, context)
    scaled = scaled_frame(test_df, scaler)
    loader = DataLoader(SequenceDataset(scaled, double_labels=True), batch_size=batch_size,
                        shuffle=False, num_workers=0, collate_fn=sequence_collate)
    return evaluate_with_predictions(
        model, loader, target=target_name, using_dms=using_dms,
        kd_metrics_enabled=kd_metrics_enabled, scaler=scaler,
    )


def run_evaluation(
    dataset_name: str,
    model_key: str,
    data_path: str,
    target_column: str,
    splits_path: str,
    results_root: Path,
    checkpoint_root: Path,
    batch_size: int = 16,
    max_length: int = 512,
):
    """Main evaluation loop."""
    print(f"\n{'='*80}")
    print(f"Evaluating {model_key} on {dataset_name}")
    print(f"{'='*80}")
    print(f"Data: {data_path}")
    print(f"Splits: {splits_path}")
    print(f"Checkpoints: {checkpoint_root}")
    print(f"Results: {results_root}")
    print(f"Device: {DEVICE}")
    print(f"{'='*80}\n")

    dataset, splits, info = load_special_inputs(data_path, splits_path, target_column)
    fold_results: List[Dict[str, float]] = []
    for fold_idx, fold in enumerate(splits):
        checkpoint_path = checkpoint_root / model_key / f"fold_{fold_idx}" / "best.pt"
        metrics, _ = evaluate_fold(
            model_key, fold_idx, *fold_frames(dataset, fold), checkpoint_path,
            target_column, info["using_dms"], info["kd_metrics_enabled"], batch_size, max_length,
        )
        metrics["Fold"] = fold_idx + 1
        fold_results.append(metrics)
        print(f"Fold {fold_idx + 1}: RMSE={metrics['RMSE']:.4f}, Spearman={metrics['Spearman']:.4f}")

    # Save results
    save_evaluation_results(
        dataset_name=dataset_name,
        model_key=model_key,
        fold_results=fold_results,
        results_root=results_root,
    )

    # Print summary
    print(f"\n{'='*80}")
    print(f"Evaluation Complete!")
    print(f"{'='*80}")
    for metric_name in ["MSE", "Spearman", "CCC", "GMFE", "P2_within"]:
        values = [m[metric_name] for m in fold_results if not math.isnan(m[metric_name])]
        if values:
            mean_val = np.mean(values)
            print(f"Average {metric_name}: {mean_val:.4f}")
    print(f"{'='*80}\n")


def save_evaluation_results(
    dataset_name: str,
    model_key: str,
    fold_results: List[Dict[str, float]],
    results_root: Path,
):
    """Save evaluation results to CSV."""
    csv_dir = results_root / 'csv'
    csv_dir.mkdir(parents=True, exist_ok=True)

    # Determine output filename
    csv_path = csv_dir / f'{dataset_name}_model_summary.csv'

    # Prepare new records (keep train_03/train_04-compatible columns to avoid CSV column-shift bugs when merging)
    new_records = []
    run_tag = datetime.now().strftime("%Y%m%d_%H%M%S") + "_special_eval"
    for metrics in fold_results:
        row = {
            'Model': model_key,
            'Net': model_key,
            'Fold': metrics['Fold'],
            'RunTag': run_tag,
        }
        row.update(metrics)
        row.setdefault('Pooling', 'mean')
        new_records.append(row)

    df_new = pd.DataFrame(new_records)

    # Merge with existing CSV if it exists
    if csv_path.exists():
        try:
            df_existing = pd.read_csv(csv_path)

            # Remove old records for this model
            if 'Model' in df_existing.columns or 'Net' in df_existing.columns:
                model_col = 'Model' if 'Model' in df_existing.columns else 'Net'
                df_existing = df_existing[df_existing[model_col] != model_key]

            # Concatenate
            df_all = pd.concat([df_existing, df_new], ignore_index=True)

            # Ensure Fold is integer
            if 'Fold' in df_all.columns:
                df_all['Fold'] = pd.to_numeric(df_all['Fold'], errors='coerce').fillna(0).astype(int)

            print(f"OK: Updated existing CSV: {csv_path}")
        except Exception as e:
            print(f"[WARN] Could not merge with existing CSV: {e}")
            df_all = df_new
    else:
        df_all = df_new
        print(f"OK: Created new CSV: {csv_path}")

    df_all.to_csv(str(csv_path), index=False)

    # Also save a separate file with suffix
    eval_csv_path = csv_dir / f'{dataset_name}_model_summary_evaluated.csv'
    df_new.to_csv(str(eval_csv_path), index=False)
    print(f"OK: Saved evaluation results to: {eval_csv_path}")


# --------------------------------------------------------------------------------------
# CLI Interface
# --------------------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Evaluation script for special models with additional metrics",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Required arguments
    parser.add_argument("--dataset-name", required=True, help="Dataset tag (e.g., AbCoV)")
    parser.add_argument(
        "--model-key",
        required=True,
        choices=["ablang2", "antiberty", "igbert", "onehot", "aaindex"],
        help="Special model identifier",
    )
    parser.add_argument("--data-path", required=True, help="Path to CSV file with data")
    parser.add_argument("--target-column", required=True, help="Target column name (e.g., 'pkd')")
    parser.add_argument("--splits-path", required=True, help="Path to JSON splits file")
    parser.add_argument(
        "--results-root",
        type=Path,
        required=True,
        help="Root directory for results (will save to csv/ subdir)",
    )
    parser.add_argument(
        "--checkpoint-root",
        type=Path,
        required=True,
        help="Root directory for checkpoints, e.g. results/supervised/<dataset>/checkpoints",
    )

    # Optional arguments
    parser.add_argument("--batch-size", type=int, default=16, help="Batch size for evaluation")
    parser.add_argument("--max-length", type=int, default=512, help="Maximum sequence length")

    return parser.parse_args()


def main() -> None:
    """Main entry point."""
    args = parse_args()

    run_evaluation(
        dataset_name=args.dataset_name,
        model_key=args.model_key,
        data_path=str(Path(args.data_path).expanduser().resolve()),
        target_column=args.target_column,
        splits_path=str(Path(args.splits_path).expanduser().resolve()),
        results_root=args.results_root.expanduser().resolve(),
        checkpoint_root=args.checkpoint_root.expanduser().resolve(),
        batch_size=args.batch_size,
        max_length=args.max_length,
    )


if __name__ == "__main__":
    main()
