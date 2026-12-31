"""ID-based analysis of the EEG artifact dataset (Sections 3.7 and 4.2, Tables S18-S21).

python scripts/run_artifact.py --data DIR --task 7 --split id --model crystalpat
python scripts/run_artifact.py --data DIR --task 8 --split mixed --model wavelet_svm
python scripts/run_artifact.py --data DIR --adaptation
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crystalpat import TransitionClassifier  # noqa: E402
from crystalpat.data import load_artifact  # noqa: E402
from crystalpat.metrics import cluster_bootstrap, confusion, scores_from_confusion  # noqa: E402
from crystalpat.splits import held_id_folds, mixed_folds, segment_folds  # noqa: E402
from crystalpat.transform import crystal_features, raw_rank_features, ttpat_features  # noqa: E402
from crystalpat.wavelet import fixed_svm, wavelet_features  # noqa: E402

MODELS = {
    "crystalpat": (crystal_features, "tknn"),
    "raw_ranks": (raw_rank_features, "tknn"),
    "ttpat": (ttpat_features, "tknn"),
    "crystalpat_svm": (crystal_features, "svm"),
    "wavelet_svm": (wavelet_features, "svm"),
}


def make_folds(split, y, ids, blocks, seed):
    if split == "segment":
        return segment_folds(y, 10, seed)
    if split == "id":
        return held_id_folds(ids)
    return mixed_folds(ids, blocks, y == 0)


def cross_validate(f, y, ids, blocks, split, classifier, seed):
    outer = make_folds(split, y, ids, blocks, seed)
    predicted, sizes = np.full(len(y), -1), {}
    for fold in np.unique(outer):
        train, test = outer != fold, outer == fold
        if classifier == "svm":
            model = fixed_svm().fit(f[train], y[train])
            sizes[int(fold)] = f.shape[1]
        else:
            # The same rule builds the inner folds: six for ID-based splits.
            inner = make_folds(split, y[train], ids[train], blocks[train], seed)
            model = TransitionClassifier(seed=int(fold)).fit(f[train], y[train], inner)
            sizes[int(fold)] = len(model.selected_)
        predicted[test] = model.predict(f[test])
        print(f"fold {fold}: {(predicted[test] == y[test]).sum()}/{test.sum()} correct", flush=True)
    return outer, predicted, sizes


def adaptation(f, y, ids, index, cutoffs=(0, 1, 2, 4, 6)):
    """Table S20: add files of the held-out ID with index <= m; always test on index > 6."""
    tested = index > 6
    rows = []
    for m in cutoffs:
        predicted = np.full(len(y), -1)
        for held in np.unique(ids):
            train = (ids != held) | (index <= m)
            test = (ids == held) & tested
            # The added files form an inner fold of their own (ASSUMPTIONS.md, A7).
            model = TransitionClassifier(seed=7000 + int(held))
            model.fit(f[train], y[train], held_id_folds(ids[train]))
            predicted[test] = model.predict(f[test])
        scores = scores_from_confusion(confusion(y[tested], predicted[tested], np.unique(y)))
        rows.append(
            {
                "cutoff": m,
                "correct": int((predicted == y)[tested].sum()),
                "segments": int(tested.sum()),
                "accuracy": float(scores["accuracy"]),
                "macro_f1": float(scores["macro_f1"]),
            }
        )
        print(rows[-1], flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, help="folder with class_id_index_code.mat files")
    parser.add_argument("--task", type=int, choices=[7, 8], default=7)
    parser.add_argument("--split", choices=["segment", "id", "mixed"], default="id")
    parser.add_argument("--model", choices=MODELS, default="crystalpat")
    parser.add_argument("--block-field", type=int, choices=[2, 3],
                        help="zero-based filename field with the clean block number")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--adaptation", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    if not args.adaptation and (args.task, args.split) in {(7, "mixed"), (8, "id")}:
        parser.error("use --split id with --task 7 and --split mixed with --task 8")

    x, y, ids, index, blocks = load_artifact(args.data, args.block_field)
    if args.adaptation or args.task == 7:
        keep = y != 0
        x, y, ids, index, blocks = (a[keep] for a in (x, y, ids, index, blocks))
    extract, classifier = MODELS[args.model]
    args.out.mkdir(parents=True, exist_ok=True)

    if args.adaptation:
        result, stem = adaptation(crystal_features(x), y, ids, index), "artifact_adaptation"
    else:
        outer, predicted, sizes = cross_validate(
            extract(x), y, ids, blocks, args.split, classifier, args.seed
        )
        clean = y == 0
        clusters = np.where(clean, blocks, ids)
        scores = scores_from_confusion(confusion(y, predicted, np.unique(y)))
        result = {
            "task": args.task, "split": args.split, "model": args.model,
            "correct": int((y == predicted).sum()), "segments": len(y),
            "scores": {k: float(v) for k, v in scores.items()},
            "interval_95": cluster_bootstrap(y, predicted, clusters, strata=clean),
            "features_per_fold": sizes,
        }
        stem = f"artifact{args.task}_{args.split}_{args.model}"
        with open(args.out / f"{stem}.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["id", "index", "block", "label", "fold", "prediction"])
            writer.writerows(zip(ids, index, blocks, y, outer, predicted))
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
