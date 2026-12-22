import os
import csv
import shutil
import argparse
import psutil
from ultralytics import YOLO

# =================================================================================================
# Multi-Model, Multi-Seed Training — Road Anomaly Detection
# =================================================================================================
# Trains every (model, seed) combination below and writes each into its own run directory:
#   runs/detect/road_anomaly_detection/<model_key>_seed<seed>/
#
# Safe to re-run: a combination is considered DONE only if results.csv's last row reaches the
# target epoch count. A run that was interrupted (crash, Ctrl+C, power loss) is RESUMED from its
# weights/last.pt at the last completed epoch. Use --no-resume to restart such runs from scratch
# instead (the stale run directory is then removed first so Ultralytics doesn't append to old logs).
#
# While a combo trains, the sweep holds <run_dir>/.sweep.lock (its PID + process start time). An
# incomplete run is skipped only if that lock belongs to a sweep process that is still alive, so a
# run you just stopped (Ctrl+C, crash) is resumed immediately on restart, while a run being trained
# by a concurrent sweep (e.g. on another GPU) is left untouched.
#
# Usage:
#   python train_comparison.py                     # run the full sweep (4 models x 3 seeds = 12 runs)
#   python train_comparison.py --models yolov8m yolo26m   # restrict to a subset of models
#   python train_comparison.py --seeds 0 1                # restrict to a subset of seeds
#   python train_comparison.py --force                     # retrain everything, even completed runs
#   python train_comparison.py --device 0                  # use another GPU (default: GPU 1)
#
# Dataset: road_anomaly_dataset_clean/ (leak-free split built by build_clean_dataset.py).
# After each run, best.pt is copied to trained_weights/<model>/<model>_seed<seed>_best.pt, which is
# where evaluate_test_detector.py reads weights from.
# =================================================================================================

DATA_YAML = os.path.join("road_anomaly_dataset_clean", "data.yaml")
PROJECT_NAME = "road_anomaly_detection"

# model_key -> checkpoint file
MODELS = {
    "yolov8m": "yolov8m.pt",
    "yolo12m": "yolo12m.pt",
    "yolo26n": "yolo26n.pt",
    "yolo26m": "yolo26m.pt",
}

SEEDS = [0, 1, 2]
DEVICE = 1          # CUDA GPU index used for training and evaluation

EPOCHS = 100
IMG_SIZE = 640
BATCH_SIZE = 16


def run_name(model_key: str, seed: int) -> str:
    return f"{model_key}_seed{seed}"


def run_dir(model_key: str, seed: int) -> str:
    return os.path.join("runs", "detect", PROJECT_NAME, run_name(model_key, seed))


def completed_epochs(model_key: str, seed: int) -> int:
    """Number of epochs actually logged in results.csv (0 if missing/empty/unreadable)."""
    results_csv = os.path.join(run_dir(model_key, seed), "results.csv")
    if not os.path.exists(results_csv):
        return 0
    try:
        with open(results_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return 0
        return int(float(rows[-1]["epoch"]))
    except Exception:
        return 0


def already_done(model_key: str, seed: int) -> bool:
    weights = os.path.join(run_dir(model_key, seed), "weights", "best.pt")
    if not os.path.exists(weights):
        return False
    return completed_epochs(model_key, seed) >= EPOCHS


def lock_path(model_key: str, seed: int) -> str:
    return os.path.join(run_dir(model_key, seed), ".sweep.lock")


def looks_actively_running(model_key: str, seed: int) -> bool:
    """True only if another live sweep process holds this run's lock file (PID + start time match)."""
    lock = lock_path(model_key, seed)
    if not os.path.exists(lock):
        return False
    try:
        with open(lock) as f:
            pid, create_time = f.read().split()
        proc = psutil.Process(int(pid))
        return pid != str(os.getpid()) and abs(proc.create_time() - float(create_time)) < 1.0
    except Exception:
        return False  # unreadable lock or dead process -> stale lock, safe to take over


def acquire_lock(model_key: str, seed: int) -> None:
    os.makedirs(run_dir(model_key, seed), exist_ok=True)
    with open(lock_path(model_key, seed), "w") as f:
        f.write(f"{os.getpid()} {psutil.Process().create_time()}")


def release_lock(model_key: str, seed: int) -> None:
    try:
        os.remove(lock_path(model_key, seed))
    except OSError:
        pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=list(MODELS.keys()), default=list(MODELS.keys()))
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--force", action="store_true", help="Retrain even if best.pt already exists")
    parser.add_argument("--device", default=DEVICE, help="CUDA device index (default: 1)")
    parser.add_argument("--no-resume", action="store_true",
                        help="Restart interrupted runs from scratch instead of resuming from last.pt")
    args = parser.parse_args()

    combos = [(m, s) for m in args.models for s in args.seeds]
    print(f"Sweep: {len(combos)} runs -> {[c[0] for c in combos[:1]]} ... models={args.models} seeds={args.seeds}")

    for i, (model_key, seed) in enumerate(combos, 1):
        name = run_name(model_key, seed)
        print(f"\n{'=' * 90}\n[{i}/{len(combos)}] {name}\n{'=' * 90}")

        if not args.force and already_done(model_key, seed):
            print(f"  -> skip (already completed {EPOCHS}/{EPOCHS} epochs)")
            continue

        done_epochs = completed_epochs(model_key, seed)
        existing_dir = run_dir(model_key, seed)

        if looks_actively_running(model_key, seed):
            print(f"  -> skip (another live sweep process holds {lock_path(model_key, seed)}: "
                  f"{done_epochs}/{EPOCHS} epochs). Not touching it.")
            continue

        last = os.path.join(existing_dir, "weights", "last.pt")
        resume = not args.force and not args.no_resume and os.path.exists(last) and done_epochs > 0

        if os.path.exists(existing_dir) and not resume:
            reason = "forced retrain" if args.force else f"stale/incomplete: {done_epochs}/{EPOCHS} epochs logged"
            print(f"  -> retraining ({reason}); removing stale run dir {existing_dir}")
            shutil.rmtree(existing_dir)

        checkpoint = MODELS[model_key]
        if not resume and not os.path.exists(checkpoint):
            print(f"  -> ERROR: checkpoint not found: {checkpoint}. Skipping.")
            continue

        acquire_lock(model_key, seed)
        try:
            if resume:
                # Continue from the last completed epoch (optimizer, EMA and epoch counter are restored
                # from last.pt; all other training arguments come from the original run).
                print(f"  -> resuming from {last} ({done_epochs}/{EPOCHS} epochs done)")
                YOLO(last).train(resume=True, device=args.device)
            else:
                YOLO(checkpoint).train(
                    data=DATA_YAML,
                    epochs=EPOCHS,
                    imgsz=IMG_SIZE,
                    batch=BATCH_SIZE,
                    project=PROJECT_NAME,
                    name=name,
                    device=args.device,
                    seed=seed,
                    deterministic=True,
                    plots=True,
                    exist_ok=True,
                )
        except Exception as e:
            print(f"  -> ERROR during training of {name}: {e}")
            release_lock(model_key, seed)
            continue

        # Evaluate on the held-out test split right after training so results.csv/val
        # metrics from train_run alone are never mistaken for test performance.
        try:
            best = os.path.join("runs", "detect", PROJECT_NAME, name, "weights", "best.pt")
            YOLO(best).val(data=DATA_YAML, split="test", device=args.device, project=PROJECT_NAME,
                            name=f"{name}_test", exist_ok=True, plots=True)
        except Exception as e:
            print(f"  -> ERROR during test-set eval of {name}: {e}")

        # Copy (not move) best.pt to the flat location the analysis scripts read from; keeping the
        # original in runs/ lets already_done() recognise the run as complete on re-invocation.
        try:
            dst_dir = os.path.join("trained_weights", model_key)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(best, os.path.join(dst_dir, f"{name}_best.pt"))
        except Exception as e:
            print(f"  -> ERROR copying best.pt of {name}: {e}")

        release_lock(model_key, seed)

    print("\nSweep complete.")


if __name__ == "__main__":
    main()
