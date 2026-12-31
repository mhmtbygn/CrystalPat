import numpy as np
import pytest

from crystalpat import TransitionClassifier
from crystalpat.data import ARTIFACT_NAME, clean_block_labels
from crystalpat.metrics import cluster_bootstrap, confusion, holm, scores_from_confusion
from crystalpat.nca import _objective_gradient
from crystalpat.selection import _prefix_correct, cumulative_range
from crystalpat.splits import group_folds, held_id_folds, mixed_folds
from crystalpat.symbols import (
    DLOB, EMOTIV_14, selection_stability, sentence, transition_statistics, transition_type,
)
from crystalpat.tknn import SETTINGS, choose_rule, knn_outcomes, majority
from crystalpat.transform import (
    crystal_edges, crystal_features, crystal_orderings, crystal_tables, decode_feature,
    incidence_matrix, raw_rank_features, ttpat_features,
)
from crystalpat.wavelet import wavelet_features

L, C = 640, 14


@pytest.fixture(scope="module")
def signal():
    return np.cumsum(np.random.default_rng(1).normal(size=(L, C)), axis=0)


def test_matches_direct_implementation_of_the_equations(signal):
    x = np.round(signal[:60], 0)  # rounding creates ties
    expected = np.zeros((8, C, C), dtype=int)
    for u, (plus, minus) in enumerate(crystal_edges()):
        sequence = []
        for t in range(len(x) - 5):
            sequence += list(np.argsort(x[t + plus] - x[t + minus], kind="stable"))
        for a, b in zip(sequence, sequence[1:]):
            expected[u, a, b] += 1
    assert np.array_equal(crystal_tables(x)[0], expected)


def test_counts_and_sizes_stated_in_the_paper(signal):
    tables = crystal_tables(signal)[0]
    assert (tables.sum(axis=(1, 2)) == 8889).all()
    assert (crystal_tables(signal, across_windows=False)[0].sum(axis=(1, 2)) == 8255).all()
    assert crystal_features(signal).shape == (1, 1568)
    assert crystal_features(signal[:, :12]).shape == (1, 1152)
    assert raw_rank_features(signal).shape == (1, 196)
    assert ttpat_features(signal).shape == (1, 392)
    assert wavelet_features(signal).shape == (1, 336)


def test_graph(signal):
    b = incidence_matrix()
    assert b.shape == (8, 6) and np.linalg.matrix_rank(b) == 5
    for window in (4, 5, 6, 7, 8):
        assert len(crystal_edges(window)) == 2 * (window - 2)


def test_paired_branches(signal):
    orderings = crystal_orderings(signal)
    tables = crystal_tables(signal, across_windows=False)[0]
    for h in range(1, 5):
        shift = 5 - h
        # Eq. (5): branch 9-h reverses branch h, 5-h samples later.
        assert np.array_equal(orderings[8 - h][:-shift], orderings[h - 1][shift:, ::-1])
        gap = np.abs(tables[8 - h] - tables[h - 1].T).sum()
        assert gap <= 2 * shift * (C - 1)  # Eq. (6)


def test_invariance_and_its_limit():
    rng = np.random.default_rng(2)
    x = rng.integers(-500, 500, size=(L, C)).astype(float)  # exact arithmetic
    changed = 2 * x + rng.integers(-200, 200, size=C) + rng.integers(-50, 50, size=(L, 1))
    assert np.array_equal(crystal_features(x), crystal_features(changed))
    assert not np.array_equal(raw_rank_features(x), raw_rank_features(changed))
    gains = x * rng.uniform(0.9, 1.1, size=C)
    assert not np.array_equal(crystal_features(x), crystal_features(gains))


@pytest.mark.parametrize("order", ["column", "row"])
def test_feature_index_round_trip(signal, order):
    tables, f = crystal_tables(signal)[0], crystal_features(signal, order=order)[0]
    for e in (0, 1, 14, 200, 777, 1567):
        assert f[e] == tables[decode_feature(e, C, order)]


def test_equation_10_and_14_agree():
    for e in range(1, 1569):
        u, q, w = (i + 1 for i in decode_feature(e - 1, C))
        assert e == q + C * (w - 1) + C**2 * (u - 1)


def test_nca_gradient_matches_finite_differences():
    rng = np.random.default_rng(3)
    x, y = rng.random((40, 5)).astype(np.float32), rng.integers(0, 3, 40)
    w, batch = np.array([1.0, 0.5, 2.0, 1.5, 0.8], np.float32), np.arange(40)
    _, grad = _objective_gradient(x, y, w, batch, 0.025)
    for r in range(5):
        up, down = w.copy(), w.copy()
        up[r] += 0.01
        down[r] -= 0.01
        high, low = (_objective_gradient(x, y, v, batch, 0.025)[0] for v in (up, down))
        assert grad[r] == pytest.approx((high - low) / 0.02, abs=2e-3)


def test_prefix_search_matches_brute_force():
    rng = np.random.default_rng(4)
    x, y, folds = rng.normal(size=(60, 12)), rng.integers(0, 3, 60), np.arange(60) % 5
    got = _prefix_correct(np.asfortranarray(x), y, folds, 3, 12)
    for m in range(3, 13):
        hits = 0
        for i in range(60):
            other = np.flatnonzero(folds != folds[i])
            distance = np.abs(x[other, :m] - x[i, :m]).sum(axis=1)
            hits += y[other[distance.argmin()]] == y[i]
        assert got[m - 3] == hits


def test_cumulative_range():
    ranking, low, high = cumulative_range(np.array([1.0, 4.0, 3.0, 2.0]))
    assert ranking.tolist() == [1, 2, 3, 0] and (low, high) == (2, 4)


def test_tknn_outcomes_match_scikit_learn():
    from sklearn.neighbors import KNeighborsClassifier

    rng = np.random.default_rng(5)
    x, y, q = rng.normal(size=(80, 4)), rng.integers(0, 3, 80), rng.normal(size=(30, 4))
    weights = {
        "equal": "uniform", "inverse": "distance", "squaredinverse": lambda d: 1.0 / d**2,
    }
    outcomes = knn_outcomes(x, y, q, 3)
    assert len(SETTINGS) == len(outcomes) == 60
    for row, (metric, weighting, k) in zip(outcomes, SETTINGS):
        reference = KNeighborsClassifier(k, metric=metric, weights=weights[weighting])
        assert np.array_equal(row, reference.fit(x, y).predict(q))


def test_exact_match_wins():
    x, y = np.arange(12.0)[:, None], np.array([0] + [1] * 11)
    outcomes = knn_outcomes(x, y, np.array([[0.0]]), 2)
    weighted = [i for i, s in enumerate(SETTINGS) if s[1] != "equal"]
    assert (outcomes[weighted, 0] == 0).all()


def test_choose_rule_is_best_of_118():
    rng = np.random.default_rng(6)
    y = rng.integers(0, 4, 200)
    outcomes = np.where(rng.random((60, 200)) < 0.6, y, rng.integers(0, 4, (60, 200)))
    order = np.argsort(-(outcomes == y).mean(axis=1), kind="stable")
    candidates = [(outcomes[i] == y).mean() for i in order]
    candidates += [(majority(outcomes[order[: r + 2]], 4) == y).mean() for r in range(1, 59)]
    assert len(candidates) == 118
    rule, accuracy = choose_rule(outcomes, y, 4)
    assert accuracy == max(candidates)
    assert (majority(outcomes[list(rule)], 4) == y).mean() == accuracy


def test_classifier_learns_and_ignores_test_data():
    rng = np.random.default_rng(7)
    y = np.repeat([10, 20, 30], 40)
    x = rng.normal(size=(120, 30))
    x[:, 4] += y / 4
    model = TransitionClassifier(seed=0).fit(x, y, np.arange(120) % 6)
    test = rng.normal(size=(60, 30))
    truth = np.repeat([10, 20, 30], 20)
    test[:, 4] += truth / 4
    together = model.predict(test)
    assert (together == truth).mean() > 0.8
    assert model.selected_[0] == 4
    assert np.array_equal(together, np.concatenate([model.predict(t[None]) for t in test]))


def test_folds_keep_groups_whole():
    groups = np.repeat(np.arange(109), 24)
    folds = group_folds(groups)
    assert all(len(np.unique(folds[groups == g])) == 1 for g in range(109))

    rng = np.random.default_rng(8)
    clean = np.arange(600) < 300
    ids = np.where(clean, 0, rng.integers(1, 8, 600))
    blocks = np.where(clean, rng.integers(1, 32, 600), -1)
    folds = mixed_folds(ids, blocks, clean)
    assert set(folds) == set(range(7))
    for i in range(1, 8):
        assert len(np.unique(folds[ids == i])) == 1
    for b in np.unique(blocks[clean]):
        assert len(np.unique(folds[blocks == b])) == 1
    load = np.bincount(folds[clean])
    assert load.max() - load.min() <= np.bincount(blocks[clean]).max()
    train = folds != 0
    assert len(np.unique(mixed_folds(ids[train], blocks[train], clean[train]))) == 6
    assert len(np.unique(held_id_folds(ids[~clean]))) == 7


def test_scores_match_scikit_learn():
    from sklearn import metrics as sk

    rng = np.random.default_rng(9)
    y = rng.integers(0, 5, 400)
    p = np.where(rng.random(400) < 0.6, y, rng.integers(0, 5, 400))
    s = scores_from_confusion(confusion(y, p, range(5)))
    assert s["accuracy"] == pytest.approx(100 * sk.accuracy_score(y, p))
    assert s["macro_f1"] == pytest.approx(100 * sk.f1_score(y, p, average="macro"))
    assert s["weighted_f1"] == pytest.approx(100 * sk.f1_score(y, p, average="weighted"))
    assert s["kappa"] == pytest.approx(100 * sk.cohen_kappa_score(y, p))
    assert s["mcc"] == pytest.approx(100 * sk.matthews_corrcoef(y, p))
    low, high = cluster_bootstrap(y, p, np.arange(400) % 20, n_draws=500)["accuracy"]
    assert low < s["accuracy"] < high


def test_holm():
    assert holm([0.01, 0.04, 0.03]).tolist() == pytest.approx([0.03, 0.06, 0.06])


def test_symbols():
    assert transition_type("FL", "FL") == "Texture"
    assert transition_type("FL", "FR") == "Edge"
    assert transition_type("FL", "TL") == "Corner"
    assert transition_type("FL", "TR") == "Breakpoint"
    assert sum(DLOB[c][0] == "F" for c in EMOTIV_14) == 8  # 57.1% of the montage
    from crystalpat.symbols import CARDIOISH

    ecg = list(CARDIOISH.values())
    assert "Corner" not in {transition_type(a, b) for a in ecg for b in ecg}
    words = sentence([0, 14, 200], EMOTIV_14, DLOB)
    stats = transition_statistics(words, n_shuffles=200)
    assert len(words) == 6 and sum(v["observed"] for v in stats.values()) == 5


def test_stability_limits():
    assert selection_stability([[1, 2, 3]] * 5, 20) == pytest.approx(1)
    rng = np.random.default_rng(10)
    random_sets = [rng.choice(1000, 100, replace=False) for _ in range(50)]
    assert abs(selection_stability(random_sets, 1000)) < 0.02


def test_filenames_and_blocks():
    assert ARTIFACT_NAME.match("1_1_2_3.mat").groups() == ("1", "1", "2", "3")
    fields = np.array([[0, 0, i % 31, i % 7] for i in range(100)])
    assert clean_block_labels(fields, fields[:, 0] == 0) == 2
    with pytest.raises(ValueError):
        clean_block_labels(np.zeros((5, 4), int), np.ones(5, bool))
