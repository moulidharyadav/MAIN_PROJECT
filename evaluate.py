"""
Evaluation and Benchmark Script for Multi-Task Retinal Network.
Computes ROC-AUC, F1-macro, Quadratic Weighted Kappa, CDR MAE, and generates summary charts.
"""

import argparse
import json
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch.utils.data import DataLoader

from src.config import MODELS_DIR, REPORTS_DIR, SAMPLES_DIR, DiseaseConfig
from src.data.dataset import RetinalMultiTaskDataset
from src.data.sample_generator import RetinalFundusSimulator
from src.models.multi_task_model import RetinalMultiTaskNet
from src.training.metrics import MultiTaskRetinalMetrics


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate Trained Multi-Task Model")
    parser.add_argument("--checkpoint", type=str, default=str(MODELS_DIR / "best_model.pt"))
    parser.add_argument("--data-csv", type=str, default="")
    parser.add_argument("--image-dir", type=str, default="")
    parser.add_argument("--out-dir", type=str, default=str(REPORTS_DIR))
    return parser.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load Data
    if args.data_csv and Path(args.data_csv).exists():
        df = pd.read_csv(args.data_csv)
        img_dir = Path(args.image_dir) if args.image_dir else None
    else:
        sample_csv = SAMPLES_DIR / "samples_metadata.csv"
        if not sample_csv.exists():
            sim = RetinalFundusSimulator()
            df = sim.generate_benchmark_dataset(num_samples=30, output_dir=SAMPLES_DIR)
        else:
            df = pd.read_csv(sample_csv)
        img_dir = SAMPLES_DIR

    dataset = RetinalMultiTaskDataset(metadata_df=df, image_dir=img_dir, is_training=False)
    loader = DataLoader(dataset, batch_size=8, shuffle=False)

    # 2. Load Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = RetinalMultiTaskNet().to(device)
    if Path(args.checkpoint).exists():
        ckpt = torch.load(args.checkpoint, map_location=device)
        model.load_state_dict(ckpt.get("model_state_dict", ckpt))
        print(f"Loaded weights from {args.checkpoint}")
    else:
        print("Evaluating with initialized model architecture.")

    model.eval()

    all_d_targets, all_d_preds = [], []
    all_dr_targets, all_dr_preds = [], []
    all_cdr_targets, all_cdr_preds = [], []
    all_q_targets, all_q_preds = [], []

    print(f"Evaluating {len(dataset)} validation samples on device {device}...")
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device)
            targets = {k: v.to(device) for k, v in batch["targets"].items()}
            outputs = model(imgs)

            all_d_targets.append(targets["disease_labels"].cpu().numpy())
            all_d_preds.append(outputs["disease_probs"].cpu().numpy())

            all_dr_targets.append(targets["dr_grade"].cpu().numpy())
            all_dr_preds.append(torch.argmax(outputs["dr_grade_probs"], dim=1).cpu().numpy())

            all_cdr_targets.append(targets["cdr"].cpu().numpy())
            all_cdr_preds.append(outputs["cdr_prediction"].cpu().numpy())

            all_q_targets.append(targets["quality"].cpu().numpy())
            all_q_preds.append(torch.argmax(outputs["quality_probs"], dim=1).cpu().numpy())

    d_targets = np.concatenate(all_d_targets, axis=0)
    d_preds = np.concatenate(all_d_preds, axis=0)
    dr_targets = np.concatenate(all_dr_targets, axis=0)
    dr_preds = np.concatenate(all_dr_preds, axis=0)
    cdr_targets = np.concatenate(all_cdr_targets, axis=0)
    cdr_preds = np.concatenate(all_cdr_preds, axis=0)
    q_targets = np.concatenate(all_q_targets, axis=0)
    q_preds = np.concatenate(all_q_preds, axis=0)

    metrics = MultiTaskRetinalMetrics.compute_all(
        d_targets, d_preds,
        dr_targets, dr_preds,
        cdr_targets, cdr_preds,
        q_targets, q_preds
    )

    print("\n" + "=" * 65)
    print("              MULTI-TASK VALIDATION BENCHMARK              ")
    print("=" * 65)
    print(f"1. Multi-Disease AUC-ROC (Macro) : {metrics['disease_auc_macro']:.4f}")
    print(f"   Multi-Disease F1-Score (Macro): {metrics['disease_f1_macro']:.4f}")
    print(f"2. DR Severity Quadratic Kappa   : {metrics['dr_kappa_quadratic']:.4f}")
    print(f"   DR Grading Exact Accuracy     : {metrics['dr_accuracy']*100:.2f}%")
    print(f"3. Cup-to-Disc Ratio (CDR) MAE   : {metrics['cdr_mae']:.4f}")
    print(f"   CDR Pearson Correlation (r)   : {metrics['cdr_pearson_r']:.4f}")
    print(f"4. Image Quality Accuracy        : {metrics['quality_accuracy']*100:.2f}%")
    print("-" * 65)
    print(f"COMPOSITE CLINICAL SCORE         : {metrics['composite_score']:.4f}")
    print("=" * 65)

    eval_json = out_dir / "evaluation_metrics.json"
    with open(eval_json, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved to: {eval_json}\n")


if __name__ == "__main__":
    main()
