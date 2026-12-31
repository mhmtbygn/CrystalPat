"""Recompute scores that follow from counts printed in the paper. Needs no recordings."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crystalpat.metrics import scores_from_confusion  # noqa: E402

# Section 4.1: 3,569 of 3,570 beats are correct; one bipolar beat is called schizophrenia.
ECG = np.diag([900, 841, 202, 1627])
ECG[1, 1] -= 1
ECG[1, 3] += 1
TABLE_5_ECG = {
    "accuracy": 99.97, "macro_precision": 99.98, "macro_recall": 99.97, "macro_f1": 99.98,
    "weighted_precision": 99.97, "weighted_f1": 99.97, "geometric_mean": 99.97,
    "kappa": 99.96, "mcc": 99.96,
}
# (source, correct, total, printed accuracy)
COUNTS = [
    ("Section 4.1, EEG single loop", 2293, 2498, 91.79),
    ("Table S18, 7 segment, CrystalPat", 903, 1249, 72.30),
    ("Table S18, 7 segment, raw ranks", 674, 1249, 53.96),
    ("Table S18, 7 segment, TTPat", 735, 1249, 58.85),
    ("Table S18, 7 segment, CrystalPat SVM", 829, 1249, 66.37),
    ("Table S18, 7 segment, wavelet SVM", 818, 1249, 65.49),
    ("Table S18, 7 held ID, CrystalPat", 408, 1249, 32.67),
    ("Table S18, 7 held ID, raw ranks", 375, 1249, 30.02),
    ("Table S18, 7 held ID, TTPat", 372, 1249, 29.78),
    ("Table S18, 7 held ID, CrystalPat SVM", 509, 1249, 40.75),
    ("Table S18, 7 held ID, wavelet SVM", 618, 1249, 49.48),
    ("Table S18, 8 mixed, CrystalPat", 1365, 2498, 54.64),
    ("Table S18, 8 mixed, raw ranks", 1315, 2498, 52.64),
    ("Table S18, 8 mixed, TTPat", 1312, 2498, 52.52),
    ("Table S18, 8 mixed, CrystalPat SVM", 1498, 2498, 59.97),
    ("Table S18, 8 mixed, wavelet SVM", 1586, 2498, 63.49),
    ("Table S20, cutoff 0", 204, 631, 32.33),
    ("Table S20, cutoff 1", 258, 631, 40.89),
    ("Table S20, cutoff 2", 297, 631, 47.07),
    ("Table S20, cutoff 4", 363, 631, 57.53),
    ("Table S20, cutoff 6", 401, 631, 63.55),
]
# Table S19: held-out ID -> (segments, correct, printed accuracy)
TABLE_S19 = {
    1: (260, 80, 30.77), 2: (82, 26, 31.71), 3: (169, 59, 34.91), 4: (252, 81, 32.14),
    5: (72, 37, 51.39), 6: (158, 58, 36.71), 7: (256, 67, 26.17),
}


def main():
    failures = 0

    def check(name, value, printed):
        nonlocal failures
        good = abs(value - printed) <= 0.005 + 1e-9
        failures += not good
        print(f"{'ok  ' if good else 'DIFF'} {name}: {value:.4f} (printed {printed})")

    for name, value in scores_from_confusion(ECG).items():
        check(f"Table 5, ECG {name}", float(value), TABLE_5_ECG[name])
    for name, correct, total, printed in COUNTS:
        check(name, 100 * correct / total, printed)
    for held, (total, correct, printed) in TABLE_S19.items():
        check(f"Table S19, ID {held}", 100 * correct / total, printed)
    check("Table S19, sum of segments", sum(v[0] for v in TABLE_S19.values()), 1249)
    check("Table S19, sum of correct", sum(v[1] for v in TABLE_S19.values()), 408)
    print(f"{failures} differences")
    return failures


if __name__ == "__main__":
    sys.exit(bool(main()))
