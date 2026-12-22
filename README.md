# Group-wise split for the Road Anomaly dataset

Split manifest and code for the paper *Comparative Evaluation of YOLO Models for Road Anomaly Detection*.
The images are not included. Download them from Kaggle: [david2do/road-anomaly-ds](https://www.kaggle.com/datasets/david2do/road-anomaly-ds), version 3.

## Contents
| Path | Content |
|---|---|
| `split/split_assignments.csv` | The 4,825 images used: file name, subset, group, source photograph (train 4,191 / val 335 / test 299; 53 groups) |
| `split/manifest.csv` | All 6,409 images of the Kaggle export, with the reason for every excluded file |
| `split/linked_pairs.csv` | Image pairs linked by the near-duplicate hashes |
| `split/dataset_report.json`, `split/data.yaml` | Counts and settings; YOLO dataset file |
| `folds/` | Five-fold group cross-validation: fold of every group and image, summary |
| `apply_split.py` | Rebuilds the split from the Kaggle download and the lists above |
| `build_clean_dataset.py` | Constructs the split from scratch (hashing, grouping, assignment) |
| `build_folds.py` | Constructs the five folds |
| `train_comparison.py` | Trains the four main models with three seeds each |
| `evaluate_test_detector.py` | Evaluates one trained model on the test set |

## Use
Unpack the Kaggle dataset as `road_anomaly_dataset/` in this folder (it must contain `train/`, `val/` and `test/`), then:

```
pip install -r requirements.txt
python apply_split.py                                        # writes road_anomaly_dataset_clean/
python build_folds.py                                        # optional: writes cv_folds/ (five folds)
python train_comparison.py --device 0
python evaluate_test_detector.py --weights trained_weights/yolo26m/yolo26m_seed0_best.pt
```

`python build_clean_dataset.py` gives the same split as `apply_split.py`.
**It deletes its output folder (`--dst`) first if that folder exists.**

## Notes
- The dataset has no video or location labels. Images were grouped by source file name, perceptual hashes and file numbering, so separation by video or road segment is not verified.
- YOLO26 was evaluated in the paper with the one-to-many branch followed by NMS (`end2end=False`), like the other models.
- Trained weights, the other analysis scripts and per-run outputs are available from the corresponding author upon reasonable request.

## Licence
The code and the split and fold files in this repository are released under the MIT licence (see `LICENSE`). The images are not part of this repository and remain under the terms of the Kaggle dataset and its sources.
