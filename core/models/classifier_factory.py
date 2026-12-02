"""分类器工厂"""
import numpy as np
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.cross_decomposition import PLSRegression
from typing import Optional
import logging

from .base import BaseClassifierWrapper
from .stacking_model import StackingWrapper
from .optional_models import (XGBoostWrapper, LightGBMWrapper,
                              is_xgboost_available, is_lightgbm_available)

logger = logging.getLogger(__name__)


class PLSDAWrapper(BaseClassifierWrapper):
    """PLS-DA包装器"""
    def __init__(self, n_components=5, **kwargs):
        super().__init__()
        self._name = "PLS-DA"
        self.n_components = n_components
        self._classes = None

    def fit(self, X: np.ndarray, y: np.ndarray):
        self._classes = np.unique(y)
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_encoded = le.fit_transform(y)
        self._le = le

        n_classes = len(self._classes)
        Y = np.zeros((len(y), n_classes))
        for i, c in enumerate(y_encoded):
            Y[i, c] = 1

        n_comp = min(self.n_components, X.shape[1], X.shape[0] - 1)
        n_comp = max(1, n_comp)
        self._model = PLSRegression(n_components=n_comp)
        self._model.fit(X, Y)
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        Y_pred = self._model.predict(X)
        indices = np.argmax(Y_pred, axis=1)
        return self._le.inverse_transform(indices)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Y_pred = self._model.predict(X)
        exp_y = np.exp(Y_pred - Y_pred.max(axis=1, keepdims=True))
        return exp_y / exp_y.sum(axis=1, keepdims=True)


class SKLearnWrapper(BaseClassifierWrapper):
    """通用sklearn包装器"""
    def __init__(self, name: str, model):
        super().__init__()
        self._name = name
        self._model = model

    def fit(self, X: np.ndarray, y: np.ndarray):
        if hasattr(self._model, 'n_neighbors'):
            n_samples = X.shape[0]
            if self._model.n_neighbors > n_samples:
                self._model.set_params(n_neighbors=max(1, n_samples))
        self._model.fit(X, y)
        self._fitted = True

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self._model, 'predict_proba'):
            return self._model.predict_proba(X)
        return super().predict_proba(X)


class ClassifierFactory:
    """分类器工厂"""

    @staticmethod
    def create(name: str, random_state: int = 42, **kwargs) -> Optional[BaseClassifierWrapper]:
        """根据名称创建分类器"""
        try:
            if name == "PLS-DA":
                return PLSDAWrapper(n_components=kwargs.get('n_components', 5))

            elif name == "SVM_RBF":
                model = SVC(
                    kernel='rbf', probability=True, random_state=random_state,
                    C=kwargs.get('C', 1.0), gamma=kwargs.get('gamma', 'scale')
                )
                return SKLearnWrapper(name, model)

            elif name == "SVM_Linear":
                model = SVC(
                    kernel='linear', probability=True, random_state=random_state,
                    C=kwargs.get('C', 1.0)
                )
                return SKLearnWrapper(name, model)

            elif name == "RandomForest":
                model = RandomForestClassifier(
                    n_estimators=kwargs.get('n_estimators', 100),
                    max_depth=kwargs.get('max_depth', None),
                    min_samples_split=kwargs.get('min_samples_split', 2),
                    random_state=random_state, n_jobs=-1
                )
                return SKLearnWrapper(name, model)

            elif name == "ExtraTrees":
                model = ExtraTreesClassifier(
                    n_estimators=kwargs.get('n_estimators', 100),
                    max_depth=kwargs.get('max_depth', None),
                    min_samples_split=kwargs.get('min_samples_split', 2),
                    random_state=random_state, n_jobs=-1
                )
                return SKLearnWrapper(name, model)

            elif name == "GBDT":
                model = GradientBoostingClassifier(
                    n_estimators=kwargs.get('n_estimators', 100),
                    learning_rate=kwargs.get('learning_rate', 0.1),
                    max_depth=kwargs.get('max_depth', 3),
                    random_state=random_state
                )
                return SKLearnWrapper(name, model)

            elif name == "XGBoost":
                if not is_xgboost_available():
                    logger.warning("XGBoost未安装，跳过")
                    return None
                kwargs.setdefault('random_state', random_state)
                return XGBoostWrapper(**kwargs)

            elif name == "LightGBM":
                if not is_lightgbm_available():
                    logger.warning("LightGBM未安装，跳过")
                    return None
                kwargs.setdefault('random_state', random_state)
                return LightGBMWrapper(**kwargs)

            elif name == "KNN":
                model = KNeighborsClassifier(
                    n_neighbors=kwargs.get('n_neighbors', 5),
                    weights=kwargs.get('weights', 'uniform'),
                    metric=kwargs.get('metric', 'euclidean')
                )
                return SKLearnWrapper(name, model)

            elif name == "LDA":
                model = LinearDiscriminantAnalysis(
                    solver=kwargs.get('solver', 'lsqr'),
                    shrinkage=kwargs.get('shrinkage', 'auto')
                )
                return SKLearnWrapper(name, model)

            elif name == "LogisticRegression":
                model = LogisticRegression(
                    C=kwargs.get('C', 1.0),
                    solver=kwargs.get('solver', 'lbfgs'),
                    max_iter=kwargs.get('max_iter', 1000),
                    random_state=random_state
                )
                return SKLearnWrapper(name, model)

            elif name == "Stacking":
                return StackingWrapper(
                    random_state=random_state,
                    cv=kwargs.get('cv', 3)
                )

            else:
                logger.warning(f"未知模型: {name}")
                return None

        except Exception as e:
            logger.error(f"创建模型失败 [{name}]: {e}")
            return None

    @staticmethod
    def list_available() -> list:
        """列出可用模型"""
        models = [
            "PLS-DA", "SVM_RBF", "SVM_Linear", "RandomForest",
            "ExtraTrees", "GBDT", "KNN", "LDA", "LogisticRegression", "Stacking"
        ]
        if is_xgboost_available():
            models.append("XGBoost")
        if is_lightgbm_available():
            models.append("LightGBM")
        return models
