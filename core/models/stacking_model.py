"""Stacking模型"""
import numpy as np
from collections import Counter
from sklearn.ensemble import StackingClassifier, RandomForestClassifier, ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from .base import BaseClassifierWrapper


class StackingWrapper(BaseClassifierWrapper):
    """Stacking集成分类器"""
    def __init__(self, random_state=42, cv=3):
        super().__init__()
        self._name = "Stacking"
        self.random_state = random_state
        self.cv = cv
        self._model = None

    def _build_model(self, cv: int):
        base_estimators = [
            ('rf', RandomForestClassifier(n_estimators=50, random_state=self.random_state)),
            ('svm', SVC(kernel='rbf', probability=True, random_state=self.random_state)),
            ('knn', KNeighborsClassifier(n_neighbors=1)),
        ]

        return StackingClassifier(
            estimators=base_estimators,
            final_estimator=LogisticRegression(max_iter=1000, random_state=self.random_state),
            cv=cv,
            n_jobs=-1
        )

    def fit(self, X: np.ndarray, y: np.ndarray):
        class_counts = Counter(y)
        min_class_count = min(class_counts.values()) if class_counts else 0
        actual_cv = min(self.cv, min_class_count)
        if actual_cv < 2:
            raise ValueError(f"Stacking需要每个类别至少2个样本，当前最小类别样本数={min_class_count}")
        self._model = self._build_model(actual_cv)
        self._model.fit(X, y)
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)
