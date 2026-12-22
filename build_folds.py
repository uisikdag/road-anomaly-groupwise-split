import os
import sys
import json
import random
import argparse
import numpy as np
import pandas as pd

# =================================================================================================
# Group-wise k-fold cross-validation folds over the 53 groups of the split
# =================================================================================================
# Universe: the 4,825 "kept" files of road_anomaly_dataset_clean (2,133 photos in 53 groups). The group
# is the unit that is never split: every file of a group lives in exactly one fold.
#
# Protocol (round r = 0..k-1):  test = fold r,  val = fold (r+1) % k,  train = the other k-2 folds.
#   * test and val use ONE image per photo (same rule as the clean split's val/test: eval sets must not
#     count one photo several times); the copy is chosen with a seeded RNG.
#   * train uses ALL kept files (augmented copies) of its groups, as in the clean split's train.
#   * val is a different fold from test, so checkpoint selection (best.pt) never sees test data.
#   * the clean split's own file -> split labels are ignored here; only group membership is used.
#
# Fold assignment: 50 of the 53 groups contain a single class, so balance is obtained by assigning whole
# groups. A seeded local search (moves + swaps, many restarts) minimises the squared relative deviation of
# each fold from the mean in 5 quantities: photos, pothole / speed-bump / crack instances (counted on the
# eval copy), and files (so that the training-set size is similar across rounds). Every fold must contain every class.
#
# Outputs (cv_folds/):
#   group_fold.csv   group -> fold, photos, files, instances per class
#   image_fold.csv        every kept file: group, photo, fold, eval_copy (True = the one used when its fold is test/val)
#   fold_summary.csv per fold and per round: photos / files / instances per class in train, val, test
#   build_report.json  parameters, objective, checks
#   cv/fold<r>/{train,val,test}/{images,labels} + data.yaml   hard links to the clean-split files (no extra disk space);
#   use --copy to make real copies instead.
#
# Usage (project root):  python build_folds.py [--k 5] [--seed 0] [--no-materialise]
# Never writes into road_anomaly_dataset_clean (read-only use).
# =================================================================================================

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = HERE
os.chdir(ROOT)
CLEAN = "road_anomaly_dataset_clean"
OUT = os.path.join(HERE, "cv_folds")
CLASSES = ["Pothole", "Speedbump", "Crack"]


def read_counts(split, file):
    lab = os.path.join(CLEAN, split, "labels", os.path.splitext(file)[0] + ".txt")
    c = [0, 0, 0]
    with open(lab) as fh:
        for line in fh:
            p = line.split()
            if p:
                c[int(p[0])] += 1
    return c


def load_universe(seed):
    m = pd.read_csv(os.path.join(CLEAN, "manifest.csv"))
    k = m[m.new_split.notna()].copy()
    k["photo"] = k.source_photo.astype(str).str.zfill(5) if k.source_photo.dtype != object else k.source_photo.astype(str)
    k["cur_split"] = k.new_split
    cnt = np.array([read_counts(r.cur_split, r.file) for r in k.itertuples()])
    k[CLASSES] = cnt
    # eval copy: one file per photo (the only one if the photo has a single kept file), seeded choice otherwise
    rng = random.Random(seed)
    k["eval_copy"] = False
    for photo, idx in sorted(k.groupby("photo").groups.items()):
        idx = list(idx)
        pick = idx[0] if len(idx) == 1 else rng.choice(sorted(idx, key=lambda i: k.loc[i, "file"]))
        k.loc[pick, "eval_copy"] = True
    assert k.groupby("photo").eval_copy.sum().eq(1).all()
    return k.reset_index(drop=True)


def group_table(k):
    e = k[k.eval_copy]
    g = k.groupby("group").agg(files=("file", "size"), photos=("photo", "nunique"))
    g[[f"inst_{c}" for c in CLASSES]] = e.groupby("group")[CLASSES].sum()
    return g.fillna(0).astype(int)


def objective(assign, W, k):
    tot = np.zeros((k, W.shape[1]))
    for gi, f in enumerate(assign):
        tot[f] += W[gi]
    mean = W.sum(0) / k
    return float((((tot - mean) / mean) ** 2).sum()), tot


def search(W, k, seed, restarts):
    rng = np.random.default_rng(seed)
    n = W.shape[0]
    best = (1e18, None)
    for _ in range(restarts):
        order = np.argsort(-W[:, 0] + rng.normal(0, 3, n))          # large groups first, with jitter
        assign = np.empty(n, int)
        tot = np.zeros((k, W.shape[1]))
        mean = W.sum(0) / k
        for gi in order:
            cost = [(((tot[f] + W[gi] - mean) / mean) ** 2).sum() for f in range(k)]
            f = int(np.argmin(cost) if rng.random() > 0.15 else rng.integers(k))
            assign[gi] = f
            tot[f] += W[gi]
        cur, tot = objective(assign, W, k)
        improved = True
        while improved:
            improved = False
            for gi in rng.permutation(n):                              # single-group moves
                for f in range(k):
                    if f == assign[gi]:
                        continue
                    old = assign[gi]
                    assign[gi] = f
                    c, _ = objective(assign, W, k)
                    if c < cur - 1e-12:
                        cur, improved = c, True
                    else:
                        assign[gi] = old
            for a in range(n):                                         # pairwise swaps
                for b in range(a + 1, n):
                    if assign[a] == assign[b]:
                        continue
                    assign[a], assign[b] = assign[b], assign[a]
                    c, _ = objective(assign, W, k)
                    if c < cur - 1e-12:
                        cur, improved = c, True
                    else:
                        assign[a], assign[b] = assign[b], assign[a]
        if cur < best[0] and (tot_has_all_classes(assign, W, k)):
            best = (cur, assign.copy())
    return best


def tot_has_all_classes(assign, W, k):
    _, tot = objective(assign, W, k)
    return bool((tot[:, 1:4] > 0).all())


def link_or_copy(src, dst, copy):
    if os.path.exists(dst):
        return
    if not copy:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    import shutil
    shutil.copy2(src, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--restarts", type=int, default=400)
    ap.add_argument("--no-materialise", action="store_true")
    ap.add_argument("--copy", action="store_true", help="real copies instead of hard links")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    k = load_universe(a.seed)
    g = group_table(k)
    W = np.column_stack([g.photos, g[[f"inst_{c}" for c in CLASSES]].values, 0.7 * g.files]).astype(float)   # photos, 3 class counts, files (train size)
    cost, assign = search(W, a.k, a.seed, a.restarts)
    assert assign is not None, "no assignment with every class in every fold"
    g["fold"] = assign
    k["fold"] = k.group.map(g.fold)
    g.reset_index().to_csv(os.path.join(OUT, "group_fold.csv"), index=False)
    k[["file", "cur_split", "group", "photo", "fold", "eval_copy"] + CLASSES].to_csv(os.path.join(OUT, "image_fold.csv"), index=False)

    rows = []
    for r in range(a.k):
        roles = {"test": r, "val": (r + 1) % a.k}
        for role in ("train", "val", "test"):
            if role == "train":
                sel = k[~k.fold.isin(roles.values())]
            else:
                sel = k[(k.fold == roles[role]) & k.eval_copy]
            rows.append(dict(round=r, role=role, folds=("others" if role == "train" else roles[role]), groups=sel.group.nunique(),
                             photos=sel.photo.nunique(), files=len(sel), **{f"inst_{c}": int(sel[c].sum()) for c in CLASSES}))
    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, "fold_summary.csv"), index=False)

    # checks
    checks = {}
    checks["every_group_in_one_fold"] = bool(k.groupby("group").fold.nunique().eq(1).all())
    checks["every_photo_in_one_group"] = bool(k.groupby("photo").group.nunique().eq(1).all())
    checks["one_eval_copy_per_photo"] = bool(k.groupby("photo").eval_copy.sum().eq(1).all())
    for r in range(a.k):
        te, va = r, (r + 1) % a.k
        tr_groups = set(k[~k.fold.isin([te, va])].group)
        assert not (tr_groups & set(k[k.fold == te].group)) and not (tr_groups & set(k[k.fold == va].group))
        assert not (set(k[k.fold == te].group) & set(k[k.fold == va].group))
    checks["no_group_in_two_roles_any_round"] = True
    checks["every_class_in_every_test_fold"] = bool(S[S.role == "test"][[f"inst_{c}" for c in CLASSES]].gt(0).all().all())
    checks["every_class_in_every_train"] = bool(S[S.role == "train"][[f"inst_{c}" for c in CLASSES]].gt(0).all().all())
    report = dict(k=a.k, seed=a.seed, restarts=a.restarts, objective=cost, n_groups=int(len(g)), n_photos=int(k.photo.nunique()), n_files=int(len(k)),
                  largest_group_photos=int(g.photos.max()), checks=checks)
    json.dump(report, open(os.path.join(OUT, "build_report.json"), "w"), indent=2)

    fs = k[k.eval_copy].groupby("fold").agg(groups=("group", "nunique"), photos=("photo", "nunique"), **{c: (c, "sum") for c in CLASSES})
    print("fold sizes on the eval copy (one image per photo):")
    print(fs.to_string())
    print("\nper round:")
    print(S.to_string(index=False))
    print("\nchecks:", json.dumps(checks), " objective:", round(cost, 5))

    if a.no_materialise:
        return
    cv = os.path.join(OUT, "cv")
    os.makedirs(cv, exist_ok=True)
    n = 0
    for r in range(a.k):
        te, va = r, (r + 1) % a.k
        base = os.path.join(cv, f"fold{r}")
        for role in ("train", "val", "test"):
            if role == "train":
                sel = k[~k.fold.isin([te, va])]
            else:
                sel = k[(k.fold == (te if role == "test" else va)) & k.eval_copy]
            for sub in ("images", "labels"):
                os.makedirs(os.path.join(base, role, sub), exist_ok=True)
            for x in sel.itertuples():
                stem = os.path.splitext(x.file)[0]
                link_or_copy(os.path.join(CLEAN, x.cur_split, "images", x.file), os.path.join(base, role, "images", x.file), a.copy)
                link_or_copy(os.path.join(CLEAN, x.cur_split, "labels", stem + ".txt"), os.path.join(base, role, "labels", stem + ".txt"), a.copy)
                n += 2
        with open(os.path.join(base, "data.yaml"), "w") as fh:
            fh.write(f"path: {os.path.abspath(base).replace(os.sep, '/')}\ntrain: train/images\nval: val/images\ntest: test/images\n\nnc: 3\nnames: ['Pothole', 'Speedbump', 'Crack']\n")
    print(f"\nmaterialised {n} file entries under {cv} ({'copies' if a.copy else 'hard links'})")


if __name__ == "__main__":
    main()
