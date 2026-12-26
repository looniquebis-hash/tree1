"""Метрики: энтропия, Джини, информационный выигрыш, OOB ROC-AUC, G-mean, подбор порога."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)


def _probabilities(y):
    return np.unique(np.asarray(y), return_counts=True)[1] / len(y)


def entropy(y):
    """Энтропия Шеннона в битах: H = -sum(p * log2(p))."""
    p = _probabilities(y)
    return float(-(p * np.log2(p)).sum() + 0.0)


def gini(y):
    """Критерий Джини: G = 1 - sum(p^2)."""
    return float(1 - (_probabilities(y) ** 2).sum())


def information_gain(y, groups, criterion=entropy):
    """Насколько снижается неоднородность y после разбиения на группы groups."""
    y, groups = np.asarray(y), np.asarray(groups)
    child = sum((groups == g).mean() * criterion(y[groups == g]) for g in np.unique(groups))
    return criterion(y) - child


def g_mean(y_true, y_pred):
    """Среднее геометрическое полноты по двум классам."""
    return float(np.sqrt(recall_score(y_true, y_pred) * recall_score(y_true, y_pred, pos_label=0)))


def oob_roc_auc(forest, y):
    """ROC-AUC по объектам, не попавшим в бутстрэп-выборку деревьев (нужен oob_score=True)."""
    votes = forest.oob_decision_function_
    seen = np.nan_to_num(votes).sum(axis=1) > 0      # у объектов без OOB-деревьев строка нулевая
    return float(roc_auc_score(np.asarray(y)[seen], votes[seen, 1]))


def best_f1_threshold(y_true, proba):
    """Порог вероятности с максимальным F1. Подбирается только по обучающим данным (out-of-fold)."""
    precision, recall, thresholds = precision_recall_curve(y_true, proba)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def evaluate(y_true, proba, threshold=0.5):
    """Все метрики для класса «мошенничество» при заданном пороге."""
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {"ROC-AUC": roc_auc_score(y_true, proba), "PR-AUC": average_precision_score(y_true, proba),
            "Accuracy": accuracy_score(y_true, pred),
            "Precision": precision_score(y_true, pred, zero_division=0),
            "Recall": recall_score(y_true, pred), "F1": f1_score(y_true, pred),
            "G-mean": g_mean(y_true, pred),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}


def bootstrap_ci(y_true, proba, metric=roc_auc_score, n=1000, seed=42):
    """95%-й доверительный интервал метрики по бутстрэпу тестовой выборки."""
    rng, y, p = np.random.default_rng(seed), np.asarray(y_true), np.asarray(proba)
    values = []
    while len(values) < n:
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(y):
            values.append(metric(y[i], p[i]))
    return tuple(np.percentile(values, [2.5, 97.5]))


def importance_table(mdi, permutation, names):
    """Сопоставление встроенной важности (MDI) и перестановочной важности."""
    return pd.DataFrame({"MDI": mdi, "Permutation": permutation}, index=names).sort_values(
        "MDI", ascending=False)
