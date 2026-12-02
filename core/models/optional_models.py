"""可选模型: XGBoost, LightGBM (优雅处理缺失)"""
import logging
import numpy as np
from .base import BaseClassifierWrapper

logger = logging.getLogger(__name__)

# 尝试导入XGBoost
_xgboost_available = False
try:
    import xgboost as xgb
    _xgboost_available = True
except ImportError:
    logger.info("XGBoost未安装，将跳过该模型")

# 尝试导入LightGBM
_lightgbm_available = False
try:
    import lightgbm as lgb
    _lightgbm_available = True
except ImportError:
    logger.info("LightGBM未安装，将跳过该模型")


def is_xgboost_available() -> bool:
    return _xgboost_available


def is_lightgbm_available() -> bool:
    return _lightgbm_available


class XGBoostWrapper(BaseClassifierWrapper):
    """XGBoost包装器"""
    def __init__(self, **kwargs):
        super().__init__()
        self._name = "XGBoost"
        if not _xgboost_available:
            raise ImportError("XGBoost未安装")
        default_params = {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 5,
            "random_state": 42,
            "use_label_encoder": False,
            "eval_metric": "mlogloss"
        }
        default_params.update(kwargs)
        self._model = xgb.XGBClassifier(**default_params)
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        self._model.fit(X, y)
        self._fitted = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)


class LightGBMWrapper(BaseClassifierWrapper):
    """LightGBM包装器"""
    def __init__(self, **kwargs):
        super().__init__()
        self._name = "LightGBM"
        if not _lightgbm_available:
            raise ImportError("LightGBM未安装")
        default_params = {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "num_leaves": 31,
            "random_state": 42,
            "verbose": -1
        }
        default_params.update(kwargs)
        self._model = lgb.LGBMClassifier(**default_params)
    
    def fit(self, X: np.ndarray, y: np.ndarray):
        self._model.fit(X, y)
        self._fitted = True
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict(X)
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._model.predict_proba(X)
