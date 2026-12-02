"""模型基类"""
import numpy as np
from abc import ABC, abstractmethod
import joblib


class BaseClassifierWrapper(ABC):
    """分类器包装基类"""
    
    def __init__(self):
        self._name = "base"
        self._model = None
        self._fitted = False
        self._best_params = {}
        self._search_space = {}
    
    @property
    def name(self) -> str:
        return self._name
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray):
        pass
    
    @abstractmethod
    def predict(self, X: np.ndarray) -> np.ndarray:
        pass
    
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if hasattr(self._model, 'predict_proba'):
            return self._model.predict_proba(X)
        # 简易实现
        predictions = self.predict(X)
        classes = np.unique(predictions)
        proba = np.zeros((len(X), len(classes)))
        for i, pred in enumerate(predictions):
            idx = np.where(classes == pred)[0]
            if len(idx) > 0:
                proba[i, idx[0]] = 1.0
        return proba
    
    def get_params(self) -> dict:
        if self._model and hasattr(self._model, 'get_params'):
            return self._model.get_params()
        return {}
    
    def get_best_params(self) -> dict:
        return self._best_params
    
    def set_best_params(self, params: dict):
        self._best_params = params
    
    def get_search_space(self) -> dict:
        return self._search_space
    
    def save(self, path: str):
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path: str):
        return joblib.load(path)
