"""Общие функции: загрузка данных, признаки, разбиение, графики, оценка моделей."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import plot_tree as sk_plot_tree

SEED = 42
ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "credit_card_fraud_2026.csv"
FIGURES = ROOT / "figures"
RESULTS = ROOT / "results"

TARGET = "is_fraud"
ID_COL = "transaction_id"
CLASS_NAMES = ["Легитимно", "Мошенничество"]
CATEGORICAL = ["merchant_category", "card_type", "auth_method", "channel", "device_type"]
BINARY = ["is_foreign_transaction", "is_new_merchant", "used_vpn", "ip_country_mismatch",
          "billing_shipping_mismatch", "is_ai_generated_scam_attempt"]
RISK_FLAGS = BINARY[:5]
NUMERIC = ["amount_usd", "hours_since_last_txn", "txn_count_last_24h", "distance_from_home_km",
           "card_age_months", "customer_age", "account_balance_usd", "cvv_retry_count",
           "velocity_score", "time_of_day_hour", "day_of_week", "merchant_risk_score",
           "prior_disputes"]
ENGINEERED = ["is_night", "risk_flags_count", "amount_to_balance"]


def load_data(path=DATA_FILE):
    """Читает CSV. Строка «None»/«NA» не считается пропуском, пропуск – только пустое поле."""
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    df[BINARY] = df[BINARY].astype(int)
    return df


def add_features(X):
    """Новые признаки. Считаются внутри одной строки, поэтому утечки между train и test нет."""
    X = X.copy()
    X["is_night"] = (X["time_of_day_hour"] < 6).astype(int)
    X["risk_flags_count"] = X[RISK_FLAGS].sum(axis=1)
    X["amount_to_balance"] = X["amount_usd"] / X["account_balance_usd"]
    return X


def split_data(df, test_size=0.2, engineered=True):
    """Стратифицированное разбиение train/test: выполняется ДО любой предобработки."""
    X, y = df.drop(columns=[TARGET, ID_COL], errors="ignore"), df[TARGET]
    if engineered:
        X = add_features(X)
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=SEED)


def make_cv(n_splits=5, seed=SEED):
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def build_preprocessor(scale=False):
    """OneHotEncoder для категорий; числа масштабируются только для линейных моделей."""
    numeric = StandardScaler() if scale else "passthrough"
    return ColumnTransformer(
        [("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
         ("num", numeric, lambda X: [c for c in X.columns if c not in CATEGORICAL])],
        verbose_feature_names_out=False)


def get_feature_names(pipeline):
    """Имена столбцов после ColumnTransformer в том же порядке, что и у модели."""
    return pipeline.named_steps["prep"].get_feature_names_out().tolist()


def save_figure(name):
    FIGURES.mkdir(exist_ok=True)
    plt.savefig(FIGURES / f"{name}.png", dpi=160, bbox_inches="tight")


def plot_tree(pipeline, title, figsize=(22, 10), fontsize=9):
    fig, ax = plt.subplots(figsize=figsize)
    sk_plot_tree(pipeline.named_steps["clf"], feature_names=get_feature_names(pipeline),
                 class_names=CLASS_NAMES, filled=True, rounded=True, impurity=True,
                 fontsize=fontsize, precision=3, ax=ax)
    ax.set_title(title)
    return ax


def plot_confusion(y_true, y_pred, title, ax=None):
    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 4))
    ConfusionMatrixDisplay.from_predictions(y_true, y_pred, display_labels=CLASS_NAMES,
                                            cmap="Blues", colorbar=False, ax=ax)
    ax.set(title=title, xlabel="Предсказанный класс", ylabel="Истинный класс")
    ax.grid(False)
    return ax


def plot_top_importances(importances, names, title, top_n=15):
    """Горизонтальная диаграмма топ-N важностей; возвращает таблицу по убыванию."""
    if len(importances) != len(names):
        raise ValueError(f"{len(importances)} важностей, но {len(names)} имён")
    fi = pd.Series(np.asarray(importances), index=names).sort_values(ascending=False)
    top = fi.head(top_n)[::-1]
    _, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.bar_label(ax.barh(top.index, top.values, color="tab:blue"), fmt="%.3f", padding=3, fontsize=8)
    ax.set(title=title, xlabel="Важность")
    ax.margins(x=0.1)
    return fi
