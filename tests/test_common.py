"""Юнит-тесты на синтетических данных: настоящий набор данных для них не нужен."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import common, metrics, models  # noqa: E402


@pytest.fixture
def df():
    rng, n = np.random.default_rng(0), 600
    data = {c: rng.choice(["a", "b", "c"], n) for c in common.CATEGORICAL}
    data |= {c: rng.integers(0, 2, n) for c in common.BINARY}
    data |= {c: rng.uniform(1, 20, n) for c in common.NUMERIC}
    y = (data["velocity_score"] + rng.normal(0, 2, n) > 17).astype(int)
    return pd.DataFrame({common.ID_COL: range(n), **data, common.TARGET: y})


def test_split_is_stratified_and_disjoint(df):
    X_tr, X_te, y_tr, y_te = common.split_data(df)
    assert len(X_te) == 120 and not set(X_tr.index) & set(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.01
    assert common.TARGET not in X_tr and common.ID_COL not in X_tr


def test_impurity_and_information_gain():
    y = [0, 0, 1, 1]
    assert metrics.entropy(y) == pytest.approx(1) and metrics.gini(y) == pytest.approx(0.5)
    assert metrics.entropy([1, 1]) == 0
    assert metrics.information_gain(y, [0, 0, 1, 1]) == pytest.approx(1)
    assert metrics.information_gain(y, [0, 1, 0, 1]) == pytest.approx(0)


def test_evaluate_and_threshold():
    y, p = np.array([0, 0, 0, 1, 1]), np.array([.1, .2, .6, .55, .9])
    m = metrics.evaluate(y, p, 0.5)
    assert (m["TN"], m["FP"], m["FN"], m["TP"]) == (2, 1, 0, 2)
    assert m["G-mean"] == pytest.approx(np.sqrt(2 / 3))
    assert metrics.best_f1_threshold(y, p) == pytest.approx(0.55)


def test_encoder_ignores_unknown_and_names_match(df):
    X_tr, X_te, y_tr, _ = common.split_data(df)
    model = models.decision_tree(max_depth=3).fit(X_tr, y_tr)
    X_te.loc[X_te.index[0], "card_type"] = "новая карта"
    assert len(model.predict(X_te)) == len(X_te)
    assert len(common.get_feature_names(model)) == model["clf"].n_features_in_


def test_oob_score_is_meaningful(df):
    X_tr, _, y_tr, _ = common.split_data(df)
    forest = models.random_forest(n_estimators=100, min_samples_leaf=5).fit(X_tr, y_tr)["clf"]
    never_oob = forest.oob_decision_function_.sum(axis=1) == 0
    assert not never_oob[y_tr.to_numpy() == 1].any()
    assert metrics.oob_roc_auc(forest, y_tr) > 0.8


def test_boosting_uses_balanced_weights(df):
    X_tr, X_te, y_tr, _ = common.split_data(df)
    small = {"n_estimators": 20}
    balanced = models.gradient_boosting(**small).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    plain = models.gradient_boosting(**small)
    plain.fit(X_tr, y_tr, clf__sample_weight=np.ones(len(y_tr)))
    assert balanced.mean() > plain.predict_proba(X_te)[:, 1].mean()
