"""通用预处理方法: none, Normalize01, L2Norm, MeanCenter"""
import numpy as np
from .base import BasePreprocessor


class NonePreprocessor(BasePreprocessor):
    """不做任何处理"""
    def __init__(self):
        super().__init__()
        self._name = "none"
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        return X.copy()


class Normalize01Preprocessor(BasePreprocessor):
    """Min-Max归一化到[0,1]"""
    def __init__(self):
        super().__init__()
        self._name = "Normalize01"
        self._min = None
        self._max = None
    
    def fit(self, X: np.ndarray) -> "Normalize01Preprocessor":
        self._min = X.min(axis=1, keepdims=True)
        self._max = X.max(axis=1, keepdims=True)
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        row_min = X.min(axis=1, keepdims=True)
        row_max = X.max(axis=1, keepdims=True)
        denom = row_max - row_min
        denom[denom == 0] = 1.0
        return (X - row_min) / denom


class L2NormPreprocessor(BasePreprocessor):
    """L2范数归一化"""
    def __init__(self):
        super().__init__()
        self._name = "L2Norm"
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        norms = np.linalg.norm(X, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return X / norms


class MeanCenterPreprocessor(BasePreprocessor):
    """均值中心化"""
    def __init__(self):
        super().__init__()
        self._name = "MeanCenter"
        self._mean = None
    
    def fit(self, X: np.ndarray) -> "MeanCenterPreprocessor":
        self._mean = X.mean(axis=0)
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        if self._mean is not None:
            return X - self._mean
        return X - X.mean(axis=0)
