"""Rebuild the group-wise split from the Kaggle download and split/split_assignments.csv.

Usage: python apply_split.py --src road_anomaly_dataset --dst road_anomaly_dataset_clean
--src is the unpacked Kaggle dataset david2do/road-anomaly-ds (version 3), --dst must not exist yet. Files are copied unchanged."""
import argparse, csv, os, shutil, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--src", default="road_anomaly_dataset")
ap.add_argument("--dst", default="road_anomaly_dataset_clean")
a = ap.parse_args()
if os.path.exists(a.dst):
    sys.exit(f"{a.dst} already exists; choose a new folder (nothing was changed)")
orig = {}  # file name -> predefined Kaggle subset, from the manifest
with open(os.path.join(HERE, "split", "manifest.csv"), newline="") as f:
    for r in csv.DictReader(f):
        if r["new_split"]:
            orig[r["file"]] = r["orig_split"]
with open(os.path.join(HERE, "split", "split_assignments.csv"), newline="") as f:
    rows = list(csv.DictReader(f))
jobs, missing = [], []
for r in rows:
    label = os.path.splitext(r["file"])[0] + ".txt"
    for sub, name in (("images", r["file"]), ("labels", label)):
        p = os.path.join(a.src, orig[r["file"]], sub, name)
        (jobs if os.path.exists(p) else missing).append((p, os.path.join(a.dst, r["split"], sub, name)))
if missing:
    sys.exit(f"{len(missing)} files not found in {a.src}, e.g. {missing[0][0]} (nothing was written)")
for s in ("train", "val", "test"):
    for sub in ("images", "labels"):
        os.makedirs(os.path.join(a.dst, s, sub))
for p, q in jobs:
    shutil.copy2(p, q)
for n in ("data.yaml", "manifest.csv"):
    shutil.copy2(os.path.join(HERE, "split", n), os.path.join(a.dst, n))
print({s: sum(r["split"] == s for r in rows) for s in ("train", "val", "test")}, "images copied with their labels")
