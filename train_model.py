"""
train_model.py
Run this script locally (or in a Colab/Jupyter environment) to train
the MobileNetV2 classifier on your labeled tiles and save cnn_model.h5.

Folder layout expected:
  data/
    3-way/        ← tile images of 3-way intersections
    4-way/        ← tile images of 4-way intersections
    no-intersection/ ← tile images with no intersection

Usage:
  python train_model.py --data_dir data --epochs 20
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "backend"))

from model_utils import train_model

DEFAULT_SAVE = os.path.join(os.path.dirname(__file__), "model", "cnn_model.h5")

def main():
    parser = argparse.ArgumentParser(description="Train Trafficous CNN")
    parser.add_argument("--data_dir", default="data",
                        help="Root folder with class sub-folders")
    parser.add_argument("--epochs",   type=int, default=20)
    parser.add_argument("--save",     default=DEFAULT_SAVE,
                        help="Where to save the trained model (.h5)")
    args = parser.parse_args()

    if not os.path.isdir(args.data_dir):
        print(f"[ERROR] data_dir not found: {args.data_dir}")
        sys.exit(1)

    os.makedirs(os.path.dirname(args.save), exist_ok=True)

    print(f"Training on: {args.data_dir}")
    print(f"Epochs:      {args.epochs}")
    print(f"Save to:     {args.save}")
    print("-" * 40)

    model, history = train_model(
        data_dir  = args.data_dir,
        epochs    = args.epochs,
        save_path = args.save,
    )

    val_acc = history.get("val_accuracy", [0])[-1]
    print(f"\nFinal val_accuracy: {val_acc:.4f}")
    print(f"Model saved to:     {args.save}")


if __name__ == "__main__":
    main()
