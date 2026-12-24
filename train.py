"""
CLI Training Script for Multi-Task Retinal Fundus Health Condition Prediction.
Usage:
    python train.py --epochs 10 --batch-size 8 --use-synthetic
"""

import argparse
import sys
from pathlib import Path
import pandas as pd
from torch.utils.data import DataLoader, random_split

from src.config import TrainingConfig, ModelConfig, SAMPLES_DIR, RAW_DATA_DIR, MODELS_DIR
from src.data.dataset import RetinalMultiTaskDataset
from src.data.sample_generator import RetinalFundusSimulator
from src.models.multi_task_model import RetinalMultiTaskNet
from src.training.trainer import RetinalMultiTaskTrainer


def parse_args():
    parser = argparse.ArgumentParser(description="Train Multi-Task Retinal Network")
    parser.add_argument("--epochs", type=int, default=15, help="Number of training epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--data-csv", type=str, default="", help="Path to metadata CSV")
    parser.add_argument("--image-dir", type=str, default="", help="Path to image directory")
    parser.add_argument("--num-samples", type=int, default=40, help="Number of synthetic samples to build if no dataset is provided")
    return parser.parse_args()


def main():
    args = parse_args()
    print("=" * 70)
    print("  RETINAMTL-XAI: Multi-Task Retinal Fundus Learning & Explainability  ")
    print("=" * 70)

    # 1. Prepare Data
    metadata_df = None
    if args.data_csv and Path(args.data_csv).exists():
        metadata_df = pd.read_csv(args.data_csv)
        img_dir = Path(args.image_dir) if args.image_dir else None
        print(f"Loaded existing dataset from {args.data_csv} with {len(metadata_df)} records.")
    else:
        sample_csv = SAMPLES_DIR / "samples_metadata.csv"
        if not sample_csv.exists() or len(pd.read_csv(sample_csv)) < args.num_samples:
            print(f"Generating synthetic clinical benchmark cohort ({args.num_samples} samples)...")
            sim = RetinalFundusSimulator(size=512)
            metadata_df = sim.generate_benchmark_dataset(num_samples=args.num_samples, output_dir=SAMPLES_DIR)
        else:
            metadata_df = pd.read_csv(sample_csv)
            print(f"Using benchmark sample cohort ({len(metadata_df)} samples) at {SAMPLES_DIR}")
        img_dir = SAMPLES_DIR

    # 2. Split into Train & Validation Datasets (80/20)
    dataset = RetinalMultiTaskDataset(metadata_df=metadata_df, image_dir=img_dir, is_training=True)
    val_size = max(1, int(len(dataset) * 0.20))
    train_size = len(dataset) - val_size
    train_ds, val_ds = random_split(dataset, [train_size, val_size])

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=(len(train_ds) > args.batch_size)
    )
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    print(f"Dataset Split: {train_size} Training samples | {val_size} Validation samples")

    # 3. Initialize Model & Config
    t_cfg = TrainingConfig()
    t_cfg.NUM_EPOCHS = args.epochs
    t_cfg.BATCH_SIZE = args.batch_size
    t_cfg.LEARNING_RATE = args.lr

    m_cfg = ModelConfig()
    model = RetinalMultiTaskNet(m_cfg)
    print(f"Initialized Multi-Task Architecture: {m_cfg.BACKBONE_NAME} backbone with CBAM attention.")

    # 4. Train
    trainer = RetinalMultiTaskTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        config=t_cfg,
        save_dir=MODELS_DIR
    )

    history = trainer.fit()
    print("=" * 70)
    print("Multi-Task Training Complete!")
    print(f"Best checkpoint saved to: {MODELS_DIR / 'best_model.pt'}")
    print(f"Training history saved to: {MODELS_DIR / 'training_history.json'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
