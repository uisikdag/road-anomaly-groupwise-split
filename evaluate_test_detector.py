from ultralytics import YOLO
import argparse
import os

# =================================================================================================
# YOLOv26 Object Detection — Test Set Evaluation Script
# =================================================================================================
# Evaluates the trained road damage detection model on the held-out test set.
# Reports mAP50, mAP50-95, precision, and recall per class.
# =================================================================================================

CLASS_NAMES = [
    'Pothole',
    'Speedbump',
    'Crack',
]

def main():
    # --- 1. Configuration ---
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join("trained_weights", "yolo26m", "yolo26m_seed0_best.pt"))
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    MODEL_PATH = args.weights
    DATA_YAML  = os.path.join("road_anomaly_dataset_clean", "data.yaml")

    # --- 2. Load Model ---
    if not os.path.exists(MODEL_PATH):
        print(f"Error: Model not found at {MODEL_PATH}")
        print("Train the model first using train_comparison.py")
        return

    print(f"Loading model from: {MODEL_PATH}")
    model = YOLO(MODEL_PATH)

    # --- 3. Run Evaluation on Test Split ---
    print("Evaluating on test set...")
    metrics = model.val(
        data=DATA_YAML,
        split="test",       # Use the test split defined in data.yaml
        device=args.device,
        workers=args.workers,
        plots=True,
        save_json=False,
        # the paper evaluates YOLO26 with the one-to-many branch + NMS, like the other models
        **({"end2end": False} if "yolo26" in os.path.basename(MODEL_PATH) else {}),
    )

    # --- 4. Report Results ---
    print("\n" + "=" * 60)
    print("  TEST SET EVALUATION RESULTS")
    print("=" * 60)
    print(f"  mAP50        : {metrics.box.map50:.4f}")
    print(f"  mAP50-95     : {metrics.box.map:.4f}")
    print(f"  Precision    : {metrics.box.mp:.4f}")
    print(f"  Recall       : {metrics.box.mr:.4f}")
    print("=" * 60)

    print("\n--- Per-Class AP50 ---\n")
    print(f"{'Class':<25} {'AP50':>8}")
    print("-" * 35)
    ap50_per_class = metrics.box.ap50
    for cls_name, ap in zip(CLASS_NAMES, ap50_per_class):
        print(f"{cls_name:<25} {ap:>8.4f}")

    print("\n--- Done ---")

if __name__ == "__main__":
    main()
