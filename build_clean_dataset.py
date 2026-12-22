import os
import re
import csv
import json
import shutil
import hashlib
import argparse
import collections
import numpy as np
from PIL import Image

# =================================================================================================
# Build a leak-free version of the Road Anomaly dataset
# =================================================================================================
# The Kaggle export (road_anomaly_dataset/) is not safe to train/evaluate on as-is:
#   - 234 files in train/images are byte-identical copies of val (121) or test (113) images;
#   - the 6,409 images come from only ~2,150 distinct source photos: most photos are present as
#     ~3 Roboflow-augmented copies (flip / rotation / grayscale / brightness / crop), and these
#     copies are spread over train, val and test;
#   - images with neighbouring file numbers (e.g. 00639 / 00640) are near-identical but sit in
#     different splits. The numbering suggests consecutive video frames, but the dataset contains no
#     video files or metadata, so "frame", "video" and "sequence" below are inferred from file names.
#
# This script groups every image with all of its copies and near-identical frames, and assigns
# each GROUP to exactly one split, so no photo (or augmented copy of it) appears in two splits.
#
#   group  = union of  (a) same source name  (file name before "_jpg.rf.<hash>")
#                      (b) perceptual near-duplicates: 256-bit dHash distance <= NEAR_DUP_BITS or
#                          64-bit DCT pHash distance <= PHASH_BITS, each taking the minimum over the
#                          8 flips/rotations of the image (catches augmented copies and adjacent frames)
#                      (c) numbered sequences (presumed video): files with the same name prefix are ordered by
#                          frame number and cut into segments of SEQ_BLOCK consecutive frames
#   guard  = after the split, any val/test frame within SEQ_GUARD positions of a frame of the same
#            sequence in another split is dropped (buffer between neighbouring segments)
#   split  = group-level, class-stratified 70 / 15 / 15 (by number of distinct source photos)
#   train  = every image of the group (augmented copies kept), byte-identical files removed
#   val/test = ONE image per source photo (the medoid of its copies), so evaluation counts each
#              photo once
#
# Output: road_anomaly_dataset_clean/{train,val,test}/{images,labels}, data.yaml,
#         test_gc/images (sample images for the class-logit maps), manifest.csv and dataset_report.json.
#
# WARNING: --dst is deleted first if it exists.
#
# Usage:
#   python build_clean_dataset.py
#   python build_clean_dataset.py --src road_anomaly_dataset --dst road_anomaly_dataset_clean --seed 0
# =================================================================================================

CLASS_NAMES = ["Pothole", "Speedbump", "Crack"]
SPLITS = ["train", "val", "test"]
TARGET = {"train": 0.70, "val": 0.15, "test": 0.15}
NEAR_DUP_BITS = 28          # of 256; chosen by visual inspection of nearest-neighbour pairs
PHASH_BITS = 2              # of 63; only together with dHash <= PHASH_DHASH_BITS (pHash alone chains images)
PHASH_DHASH_BITS = 48
SEQ_BLOCK = 100             # consecutive file numbers per segment
SEQ_GUARD = 3               # frame positions; buffer between segments that land in different splits
HASH_SIZE = 16
N_CAM_SAMPLES = 8


def source_name(fname):
    return re.sub(r"_(jpg|jpeg|png)\.rf\.[0-9a-f]+\.\w+$", "", fname, flags=re.I)


def canonical_name(src):
    """Strip copy markers and trailing separators: '09471-Copy' -> '09471', 'speedbreaker-100-' -> 'speedbreaker-100'."""
    return re.sub(r"[-_ ]+$", "", re.sub(r"[-_ ]*\(?copy\)?$", "", src, flags=re.I))


def sequence_id(src):
    """(video family, frame number) or None. Bare numbers: zero-padded and plain are different sources."""
    m = re.fullmatch(r"(.*?)(\d+)", canonical_name(src))
    if m is None:
        return None
    prefix, digits = m.group(1), m.group(2)
    family = prefix if prefix else ("", len(digits) if digits.startswith("0") else "var")
    return family, int(digits)


def phash_variants(img_gray):
    from scipy.fft import dctn
    def ph(im):
        a = np.asarray(im.resize((32, 32), Image.LANCZOS), dtype=np.float32)
        d = dctn(a, norm="ortho")[:8, :8].ravel()[1:]
        return d > np.median(d)
    ops = [None, Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_90, Image.ROTATE_180,
           Image.ROTATE_270, Image.TRANSPOSE, Image.TRANSVERSE]
    return np.stack([ph(img_gray if op is None else img_gray.transpose(op)) for op in ops]).astype(np.float32)


def pairwise_min_dist(H):
    """H: (n, 8, bits). Min Hamming distance over the 8 transforms, symmetrised."""
    H0 = H[:, 0]
    D = np.full((len(H), len(H)), 999, np.float32)
    for k in range(H.shape[1]):
        Hk = H[:, k]
        D = np.minimum(D, H0 @ (1 - Hk).T + (1 - H0) @ Hk.T)
    D = np.minimum(D, D.T)
    np.fill_diagonal(D, 999)
    return D


def dhash_variants(img_gray):
    def dh(im):
        a = np.asarray(im.resize((HASH_SIZE + 1, HASH_SIZE), Image.LANCZOS), dtype=np.int16)
        return (a[:, 1:] > a[:, :-1]).ravel()
    ops = [None, Image.FLIP_LEFT_RIGHT, Image.FLIP_TOP_BOTTOM, Image.ROTATE_90, Image.ROTATE_180,
           Image.ROTATE_270, Image.TRANSPOSE, Image.TRANSVERSE]
    return np.stack([dh(img_gray if op is None else img_gray.transpose(op)) for op in ops]).astype(np.float32)


def read_labels(path):
    if not os.path.exists(path):
        return []
    return [l for l in open(path).read().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="road_anomaly_dataset")
    ap.add_argument("--dst", default="road_anomaly_dataset_clean")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hash-cache", default=None, help="optional pickle to cache image hashes between runs")
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)

    # ---- load every image of the export ---------------------------------------------------------
    items = []
    if args.hash_cache and os.path.exists(args.hash_cache):
        import pickle
        items = pickle.load(open(args.hash_cache, "rb"))
    for s in (SPLITS if not items else []):
        for f in sorted(os.listdir(os.path.join(args.src, s, "images"))):
            p = os.path.join(args.src, s, "images", f)
            im = Image.open(p)
            lab = read_labels(os.path.join(args.src, s, "labels", os.path.splitext(f)[0] + ".txt"))
            items.append(dict(split=s, file=f, path=p, src=source_name(f), size=im.size,
                              md5=hashlib.md5(open(p, "rb").read()).hexdigest(),
                              labels=lab, classes=[int(l.split()[0]) for l in lab],
                              H=dhash_variants(im.convert("L")), P=phash_variants(im.convert("L"))))
    if args.hash_cache and not os.path.exists(args.hash_cache):
        import pickle
        pickle.dump(items, open(args.hash_cache, "wb"))
    n = len(items)
    print(f"loaded {n} images from {args.src}")

    # ---- pairwise flip/rotation-invariant hash distance -----------------------------------------
    D = pairwise_min_dist(np.stack([it["H"] for it in items]))
    DP = pairwise_min_dist(np.stack([it["P"] for it in items]))

    # ---- union-find groups ----------------------------------------------------------------------
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    first = {}
    for it in items:
        it["src"] = canonical_name(it["src"])
    for i, it in enumerate(items):
        if it["src"] in first:
            union(i, first[it["src"]])
        else:
            first[it["src"]] = i
    near = (D <= NEAR_DUP_BITS) | ((DP <= PHASH_BITS) & (D <= PHASH_DHASH_BITS))
    for i, j in zip(*np.where(np.triu(near, 1))):
        union(i, j)
    # position of every source photo within its numbered sequence
    fam_frames = collections.defaultdict(set)
    for it in items:
        sid = sequence_id(it["src"])
        if sid:
            fam_frames[sid[0]].add(sid[1])
    pos = {fam: {fr: r for r, fr in enumerate(sorted(v))} for fam, v in fam_frames.items()}
    for it in items:
        sid = sequence_id(it["src"])
        it["seq"] = None if sid is None else (sid[0], pos[sid[0]][sid[1]])
    seg_first = {}
    for i, it in enumerate(items):
        if it["seq"] is None:
            continue
        key = (it["seq"][0], it["seq"][1] // SEQ_BLOCK)
        if key in seg_first:
            union(i, seg_first[key])
        else:
            seg_first[key] = i
    groups = collections.defaultdict(list)
    for i in range(n):
        groups[find(i)].append(i)
    groups = list(groups.values())

    # ---- one representative per source photo (medoid of its copies) ------------------------------
    by_src = collections.defaultdict(list)
    for i, it in enumerate(items):
        by_src[it["src"]].append(i)
    rep = {}
    for s, idx in by_src.items():
        rep[s] = idx[0] if len(idx) == 1 else idx[int(np.argmin(D[np.ix_(idx, idx)].clip(max=256).sum(1)))]

    # ---- class-stratified group-level split (counted on representatives) -------------------------
    def rep_hist(g):
        h = np.zeros(len(CLASS_NAMES) + 1)          # last slot = number of photos
        for s in {items[i]["src"] for i in g}:
            for c in items[rep[s]]["classes"]:
                h[c] += 1
            h[-1] += 1
        return h

    hists = [rep_hist(g) for g in groups]
    total = np.sum(hists, axis=0)
    order = rng.permutation(len(groups))
    order = sorted(order, key=lambda k: -hists[k][-1])   # place big groups first, random tie-break
    current = {s: np.zeros_like(total) for s in SPLITS}
    assign = {}
    for k in order:
        h = hists[k]
        # pick the split whose fill (relative to its target) is lowest on the classes this group has;
        # label-free groups are balanced on photo count instead
        mask = h > 0
        if mask[:-1].any():
            mask[-1] = False
        def fill(s):
            return np.mean((current[s][mask] + h[mask]) / (TARGET[s] * total[mask]))
        s = min(SPLITS, key=fill)
        assign[k] = s
        current[s] += h

    # ---- sequence guard: drop eval frames too close to a frame of the same sequence elsewhere ------
    split_of_item = {}
    for k, g in enumerate(groups):
        for i in g:
            split_of_item[i] = assign[k]
    frames = collections.defaultdict(list)          # family -> [(frame position, split)]
    for i, it in enumerate(items):
        if it["seq"]:
            frames[it["seq"][0]].append((it["seq"][1], split_of_item[i]))
    guard_drop = set()
    rank = {"train": 0, "val": 1, "test": 2}
    for i, it in enumerate(items):
        sid = it["seq"]
        s_i = split_of_item[i]
        if sid is None or s_i == "train":
            continue
        for fr, s_j in frames[sid[0]]:
            # drop if a nearby frame sits in train, or (val vs test) drop the val copy
            if s_j != s_i and abs(fr - sid[1]) <= SEQ_GUARD and (s_j == "train" or rank[s_i] < rank[s_j]):
                guard_drop.add(i)
                break

    # ---- write output ---------------------------------------------------------------------------
    if os.path.exists(args.dst):
        shutil.rmtree(args.dst)
    for s in SPLITS:
        os.makedirs(os.path.join(args.dst, s, "images"))
        os.makedirs(os.path.join(args.dst, s, "labels"))

    manifest, kept_md5, kept_split = [], set(), {}
    for k, g in enumerate(groups):
        s = assign[k]
        if s == "train":
            members = g
        else:
            members = sorted({rep[items[i]["src"]] for i in g})
        for i in g:
            it = items[i]
            keep = i in members and it["md5"] not in kept_md5 and i not in guard_drop
            reason = ("kept" if keep else "sequence guard (neighbouring frame in another split)" if i in guard_drop
                      else "exact duplicate" if i in members else "augmented copy (eval split keeps one per photo)")
            if keep:
                kept_md5.add(it["md5"])
                kept_split[i] = s
                shutil.copy2(it["path"], os.path.join(args.dst, s, "images", it["file"]))
                with open(os.path.join(args.dst, s, "labels", os.path.splitext(it["file"])[0] + ".txt"), "w") as f:
                    f.write("\n".join(it["labels"]) + ("\n" if it["labels"] else ""))
            manifest.append(dict(group=k, new_split=s if keep else "", status=reason, source_photo=it["src"],
                                 orig_split=it["split"], file=it["file"], width=it["size"][0],
                                 height=it["size"][1], n_labels=len(it["labels"])))

    with open(os.path.join(args.dst, "manifest.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)

    with open(os.path.join(args.dst, "data.yaml"), "w") as f:
        f.write("train: ./train/images\nval: ./val/images\ntest: ./test/images\n\n"
                f"nc: {len(CLASS_NAMES)}\nnames: {CLASS_NAMES}\n")

    # ---- sample images for the class-logit maps: one test image per class + extra, deterministic ----------------------
    os.makedirs(os.path.join(args.dst, "test_gc", "images"))
    test_imgs = sorted(os.listdir(os.path.join(args.dst, "test", "images")))
    picked = []
    for c in range(len(CLASS_NAMES)):
        cands = [f for f in test_imgs if f not in picked and
                 str(c) in {l.split()[0] for l in read_labels(os.path.join(args.dst, "test", "labels", os.path.splitext(f)[0] + ".txt"))}]
        picked += list(rng.choice(cands, min(len(cands), N_CAM_SAMPLES // 3 + (c == 0) + (c == 1)), replace=False))
    for f in picked[:N_CAM_SAMPLES]:
        shutil.copy2(os.path.join(args.dst, "test", "images", f), os.path.join(args.dst, "test_gc", "images", f))

    # ---- report + leak check --------------------------------------------------------------------
    report = {"source": args.src, "seed": args.seed, "near_dup_bits": NEAR_DUP_BITS,
              "phash_bits": PHASH_BITS, "phash_dhash_bits": PHASH_DHASH_BITS, "seq_block": SEQ_BLOCK, "seq_guard": SEQ_GUARD,
              "input_images": n, "distinct_source_photos": len(by_src), "groups": len(groups),
              "largest_group": max(len(g) for g in groups), "splits": {}}
    for s in SPLITS:
        files = sorted(os.listdir(os.path.join(args.dst, s, "images")))
        cls = collections.Counter()
        sizes = collections.Counter()
        for f in files:
            for l in read_labels(os.path.join(args.dst, s, "labels", os.path.splitext(f)[0] + ".txt")):
                cls[CLASS_NAMES[int(l.split()[0])]] += 1
        for m in manifest:
            if m["new_split"] == s:
                sizes[f"{m['width']}x{m['height']}"] += 1
        report["splits"][s] = {"images": len(files), "source_photos": len({source_name(f) for f in files}),
                               "labels": sum(cls.values()), "per_class": dict(cls), "image_sizes": dict(sizes)}
    kept = sorted(kept_split)
    ks = np.array([kept_split[i] for i in kept])
    Dk = D[np.ix_(kept, kept)]
    cross = int((near[np.ix_(kept, kept)] & (ks[:, None] != ks[None, :])).sum() // 2)
    DPk = np.where(ks[:, None] != ks[None, :], DP[np.ix_(kept, kept)], 999)
    report["closest_cross_split_phash"] = sorted(int(x) for x in DPk.min(1))[:10]
    src_splits = collections.defaultdict(set)
    for i in kept:
        src_splits[items[i]["src"]].add(kept_split[i])
    src_cross = sum(len(v) > 1 for v in src_splits.values())
    file_names = collections.Counter(items[i]["file"] for i in kept)
    report["duplicate_file_names_within_kept"] = sum(v > 1 for v in file_names.values())
    kept_frames = collections.defaultdict(list)
    for i in kept:
        sid = items[i]["seq"]
        if sid:
            kept_frames[sid[0]].append((sid[1], kept_split[i]))
    seq_cross = 0
    for fam, v in kept_frames.items():
        v.sort()
        for a in range(len(v)):
            for b in range(a + 1, len(v)):
                if v[b][0] - v[a][0] > SEQ_GUARD:
                    break
                seq_cross += v[a][1] != v[b][1]
    report["leak_check"] = {"cross_split_sequence_neighbours": seq_cross, "cross_split_near_duplicate_pairs": cross, "source_photos_in_two_splits": src_cross}
    with open(os.path.join(args.dst, "dataset_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
