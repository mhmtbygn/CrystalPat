"""Eyes open or closed in 109 volunteers (Section 4.5, Tables 7, S15 and S16).

python scripts/run_eyestate.py identify --data /path/to/eegmmidb
python scripts/run_eyestate.py classify --data /path/to/eegmmidb --model crystalpat --split volunteer
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crystalpat import TransitionClassifier  # noqa: E402
from crystalpat.data import load_eyestate  # noqa: E402
from crystalpat.metrics import cluster_bootstrap, confusion, scores_from_confusion  # noqa: E402
from crystalpat.splits import group_folds, segment_folds  # noqa: E402
from crystalpat.transform import crystal_features, raw_rank_features, ttpat_features  # noqa: E402
from crystalpat.wavelet import tuned_svm, wavelet_features  # noqa: E402

FEATURES = {
    "crystalpat": crystal_features,
    "ttpat": ttpat_features,
    "raw_ranks": raw_rank_features,
    "wavelet": wavelet_features,
}
MODELS = {
    "crystalpat": ("crystalpat", "tknn"),
    "raw_ranks": ("raw_ranks", "tknn"),
    "ttpat": ("ttpat", "tknn"),
    "crystalpat_svm": ("crystalpat", "svm"),
    "wavelet_svm": ("wavelet", "svm"),
}


def identify(x, y, volunteer, features):
    """One nearest neighbor (city block, standardized): match a volunteer across runs."""
    f = FEATURES[features](x)
    predicted = np.empty(len(y), dtype=int)
    for train_run in (0, 1):
        train, test = y == train_run, y != train_run
        mean, scale = f[train].mean(0), f[train].std(0)
        scale[scale == 0] = 1
        distance = cdist((f[test] - mean) / scale, (f[train] - mean) / scale, "cityblock")
        predicted[test] = volunteer[train][distance.argmin(1)]
    return predicted


def classify(x, y, volunteer, model, split, seed, inner):
    name, classifier = MODELS[model]
    f = FEATURES[name](x)
    outer = (
        group_folds(volunteer, 10, seed) if split == "volunteer" else segment_folds(y, 10, seed)
    )
    predicted = np.full(len(y), -1)
    n_inner = 5 if classifier == "svm" else 10
    for fold in range(10):
        train, test = outer != fold, outer == fold
        inner_folds = (
            group_folds(volunteer[train], n_inner, seed)
            if inner == "volunteer"
            else segment_folds(y[train], n_inner, seed)
        )
        if classifier == "svm":
            m = tuned_svm(f.shape[1], inner_folds).fit(f[train], y[train])
            note = str(m.best_params_)
        else:
            m = TransitionClassifier(seed=seed).fit(f[train], y[train], inner_folds)
            note = f"{len(m.selected_)} features, {len(m.rule_)} votes"
        predicted[test] = m.predict(f[test])
        print(f"fold {fold}: {100 * (predicted[test] == y[test]).mean():.2f}%  {note}", flush=True)
    return outer, predicted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["identify", "classify"])
    parser.add_argument("--data", required=True, help="folder that holds S001 ... S109")
    parser.add_argument("--model", choices=MODELS, default="crystalpat")
    parser.add_argument("--split", choices=["volunteer", "segment"], default="volunteer")
    parser.add_argument("--inner", choices=["volunteer", "segment"],
                        help="inner folds; the default follows --split (ASSUMPTIONS.md, A4)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()

    x, y, volunteer = load_eyestate(args.data)
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    if args.task == "identify":
        result = {}
        for name in ("crystalpat", "wavelet", "ttpat"):
            hit = identify(x, y, volunteer, name) == volunteer
            result[name] = {"correct": int(hit.sum()), "accuracy": 100 * float(hit.mean())}
        stem = "eyestate_identify"
    else:
        inner = args.inner or args.split
        outer, predicted = classify(x, y, volunteer, args.model, args.split, args.seed, inner)
        scores = scores_from_confusion(confusion(y, predicted, [0, 1]))
        result = {
            "model": args.model, "split": args.split, "inner": inner, "seed": args.seed,
            "correct": int((y == predicted).sum()), "segments": len(y),
            "scores": {k: float(v) for k, v in scores.items()},
            "interval_95": cluster_bootstrap(y, predicted, volunteer),
        }
        stem = f"eyestate_{args.model}_{args.split}_inner-{inner}_seed{args.seed}"
        with open(args.out / f"{stem}.csv", "w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["volunteer", "label", "fold", "prediction"])
            writer.writerows(zip(volunteer, y, outer, predicted))
    result["seconds"] = round(time.time() - start, 1)
    (args.out / f"{stem}.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
