"""
run.py — Main entry point
=========================
Orchestrates the full pipeline:
  1. Train the CNN
  2. Evaluate on test set
  3. (Optional) Predict on a single image

Usage:
  python run.py                       # Train + Evaluate
  python run.py --predict <img_path>  # Predict only (model must exist)
  python run.py --evaluate            # Evaluate only (model must exist)
"""

import argparse
import os
import sys


def main():
    parser = argparse.ArgumentParser(
        description="Image Classification CNN — Run Pipeline"
    )
    parser.add_argument("--train",    action="store_true", help="Train the model")
    parser.add_argument("--evaluate", action="store_true", help="Evaluate the model")
    parser.add_argument("--predict",  type=str,            help="Path to image for prediction")
    parser.add_argument("--epochs",   type=int, default=50, help="Training epochs (default: 50)")
    args = parser.parse_args()

    # Default: if no flags, do both train + evaluate
    run_train = args.train or (not args.evaluate and not args.predict)
    run_evaluate = args.evaluate or (not args.predict and not args.train) or args.train

    print("\n" + "#" * 55)
    print("   IMAGE CLASSIFICATION USING CNN")
    print("   TensorFlow / Keras + Python")
    print("#" * 55 + "\n")

    # ── Training ─────────────────────────────
    if run_train:
        from src.train import train
        model, history = train(epochs=args.epochs)

    # ── Evaluation ───────────────────────────
    if run_evaluate and os.path.exists("saved_model/cnn_model.h5"):
        from src.evaluate import evaluate
        evaluate()

    # ── Prediction ───────────────────────────
    if args.predict:
        if not os.path.exists("saved_model/cnn_model.h5"):
            print("[ERROR] No saved model found. Run training first.")
            sys.exit(1)
        from src.predict import predict_image
        result = predict_image(args.predict)
        print(f"\n[RESULT] Predicted: {result['predicted_class']} "
              f"({result['confidence']:.1f}% confidence)")

    print("\n[INFO] Pipeline complete.")


if __name__ == "__main__":
    main()
