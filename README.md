# CrystalPat

Python code for **CrystalPat: A crystal-graph-inspired rank transition descriptor for multichannel EEG and ECG classification** (Goktas, Kivrak, Baygin, Dogan, Tuncer).

CrystalPat takes eight short differences inside a six-sample window, ranks the channels by each difference and counts which channel follows which. The counts are selected with CWINCA and classified with tkNN. Selected features can be read back as channel pairs and brain-region symbols.

> **This is a reimplementation written from the manuscript. It is not the original analysis code.**
> It was checked on the public eye-state recordings only (table below). The artifact and ECG results of the paper have **not** been reproduced with this code, because those recordings were not available when it was written. Choices the manuscript leaves open are listed in [ASSUMPTIONS.md](ASSUMPTIONS.md).

## What was checked

Eyes open or closed, 109 volunteers, 2,616 five-second segments, 14 channels ([EEG Motor Movement/Imagery Database](https://physionet.org/content/eegmmidb/1.0.0/), runs 1 and 2). Accuracy in percent, one run with seed 0:

| Test | Paper | This code |
|---|---|---|
| Volunteer identification, CrystalPat | 62.4 | 62.42 |
| Volunteer identification, wavelet | 45.5 | 45.45 |
| Volunteer identification, TTPat | 34.9 | 34.37 |
| New volunteers, CrystalPat | 66.32 [63.00, 69.61] | 65.37 [61.89, 68.92] |
| New volunteers, raw channel ranks | 69.42 [66.32, 72.52] | 68.77 [65.67, 71.90] |
| New volunteers, TTPat | 70.57 [67.32, 73.70] | 70.68 [67.43, 73.81] |
| New volunteers, wavelet + SVM | 81.00 [77.91, 84.02] | 80.73 [77.68, 83.75] |
| Known volunteers, CrystalPat | 97.29 [96.02, 98.36] | 98.13 [97.17, 98.93] |
| Known volunteers, TTPat | 84.33 [81.61, 86.93] | 84.98 [82.45, 87.35] |
| Known volunteers, wavelet + SVM | 92.51 [90.86, 94.00] | 92.51 [90.86, 94.07] |

Brackets give 95% intervals from 10,000 bootstrap draws of whole volunteers. The fold assignment of the paper was not available, so small differences are expected. Scores and predictions are in `results/`.

Also checked:

- The feature counts, table totals, paired-branch bound and offset invariance of Section 3 (`tests/`).
- The ECG scores of Table 5, from the confusion matrix, and the accuracies of Tables S18-S20, from the printed counts (`scripts/check_reported_scores.py`). This checks the arithmetic of the tables, not the experiments.

`run_artifact.py` was run on synthetic files only. CrystalPat + SVM was not run on the eye-state data.

## Install

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest
```

The results above used Python 3.13, NumPy 2.5.5, SciPy 1.18.1, scikit-learn 1.10.0, Numba 0.68.1 and PyWavelets 1.8.0.

## Use

```python
from crystalpat import TransitionClassifier, crystal_features

features = crystal_features(signals)      # (segments, samples, channels) -> (segments, 8 C^2)
model = TransitionClassifier(seed=0).fit(features[train], y[train], inner_folds)
predicted = model.predict(features[test])
```

`inner_folds` holds one fold number per training segment. When the test set holds new people, keep each person inside one inner fold as well.

### Eye state

Download the database from PhysioNet (folders `S001` to `S109`), then:

```bash
python scripts/run_eyestate.py identify --data /path/to/eegmmidb
python scripts/run_eyestate.py classify --data /path/to/eegmmidb --model crystalpat --split volunteer
```

`--model` takes `crystalpat`, `raw_ranks`, `ttpat`, `crystalpat_svm` or `wavelet_svm`. `--split segment` puts segments of the same volunteer on both sides. A CrystalPat run takes one to two minutes on four cores. `crystalpat_svm` takes much longer.

### EEG artifacts

The recordings are not included. Ask the authors of the dataset paper (Tuncer et al., *Knowledge-Based Systems* 2024;305:112555). Files must be named `class_id_index_code.mat`, each with one 640 x 14 array.

```bash
python scripts/run_artifact.py --data DIR --task 7 --split id        # one of seven file IDs held out
python scripts/run_artifact.py --data DIR --task 7 --split segment   # stratified ten-fold
python scripts/run_artifact.py --data DIR --task 8 --split mixed     # held-out IDs plus clean blocks
python scripts/run_artifact.py --data DIR --adaptation               # Table S20
```

## Layout

| Path | Content |
|---|---|
| `crystalpat/transform.py` | Crystal Transformation, transition tables, raw ranks, TTPat, index decoding |
| `crystalpat/nca.py`, `selection.py` | NCA weights and the CWINCA search |
| `crystalpat/tknn.py`, `model.py` | 60 kNN outcomes, 58 votes, and the nested classifier |
| `crystalpat/wavelet.py` | Wavelet features, fixed and tuned radial SVM |
| `crystalpat/splits.py`, `metrics.py` | Folds, scores, cluster bootstrap, Holm correction |
| `crystalpat/symbols.py` | Directed Lobish, Cardioish, Algorithm 1, entropy, stability |
| `crystalpat/data.py` | Dataset readers |
| `scripts/` | Experiments and the check of the printed scores |

## Reading the scores

Segment folds let the same person or recording appear in training and test data. They measure how well recordings are recognized, not how well the model transfers to new people. Report the held-out split when transfer is the question. This code is for research and is not a diagnostic tool.
