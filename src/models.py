"""Модели варианта 3: дерево решений, Random Forest, Gradient Boosting, Stacking."""
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from src.common import SEED, build_preprocessor, make_cv


class BalancedGradientBoosting(GradientBoostingClassifier):
    """GradientBoostingClassifier с весами классов.

    В sklearn у этой модели нет параметра class_weight, поэтому сбалансированные веса
    вычисляются внутри fit – отдельно на каждом фолде, по его обучающей части.
    """

    def fit(self, X, y, sample_weight=None, monitor=None):
        if sample_weight is None:
            sample_weight = compute_sample_weight("balanced", y)
        return super().fit(X, y, sample_weight=sample_weight, monitor=monitor)


def _pipe(clf, scale=False):
    return Pipeline([("prep", build_preprocessor(scale)), ("clf", clf)])


def smote_pipe(clf):
    """SMOTE стоит внутри imblearn.Pipeline, поэтому применяется только к обучающей части фолда."""
    return ImbPipeline([("prep", build_preprocessor(True)),
                        ("smote", SMOTE(random_state=SEED, k_neighbors=5)), ("clf", clf)])


def decision_tree(class_weight="balanced", **params):
    return _pipe(DecisionTreeClassifier(class_weight=class_weight, random_state=SEED, **params))


def random_forest(**params):
    """Случайный лес с весами классов.

    Используется "balanced_subsample", а не "balanced": в новых версиях sklearn веса "balanced"
    меняют вероятности бутстрэпа, редкий класс попадает почти в каждое дерево, и OOB-оценка
    для него теряет смысл. При "balanced_subsample" выборка равномерная, веса действуют в дереве.
    """
    params = {"n_estimators": 300, "class_weight": "balanced_subsample", "oob_score": True, **params}
    return _pipe(RandomForestClassifier(random_state=SEED, **params))


def gradient_boosting(**params):
    params = {"n_estimators": 150, "learning_rate": 0.05, "max_depth": 2, "subsample": 0.7, **params}
    return _pipe(BalancedGradientBoosting(random_state=SEED, **params))


def logistic_regression(**params):
    params = {"alpha": 10, "max_iter": 3000, "class_weight": "balanced", **params}
    return _pipe(LogisticRegression(**params), scale=True)


def stacking(estimators, n_jobs=None):
    """Мета-модель обучается на вневыборочных (out-of-fold) вероятностях базовых моделей."""
    return StackingClassifier(estimators, LogisticRegression(class_weight="balanced"),
                              cv=make_cv(), stack_method="predict_proba", n_jobs=n_jobs)
