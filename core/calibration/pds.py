"""PDS和Piecewise DS"""
import numpy as np
from .base import BaseCalibrator
import logging

logger = logging.getLogger(__name__)


class PDSCalibrator(BaseCalibrator):
    """分段直接标准化(Piecewise Direct Standardization)"""
    def __init__(self, half_window=5, n_components=5):
        super().__init__()
        self._name = "pds"
        self.half_window = half_window
        self.n_components = n_components
        self._transfer_matrices = []
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        if X_paired_source is not None and X_paired_target is not None:
            Xs, Xt = X_paired_source, X_paired_target
        else:
            # 使用部分样本
            n = min(X_source.shape[0], X_target.shape[0], 20)
            Xs = X_source[:n]
            Xt = X_target[:n]
        
        n_features = Xs.shape[1]
        self._transfer_matrices = []
        
        for j in range(n_features):
            # 局部窗口
            start = max(0, j - self.half_window)
            end = min(n_features, j + self.half_window + 1)
            
            Xt_window = Xt[:, start:end]
            xs_j = Xs[:, j]
            
            # 局部PLS/回归
            try:
                coef = np.linalg.lstsq(Xt_window, xs_j, rcond=None)[0]
                self._transfer_matrices.append((start, end, coef))
            except Exception:
                self._transfer_matrices.append((j, j+1, np.array([1.0])))
        
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        n_features = len(self._transfer_matrices)
        result = np.zeros((n_samples, n_features))
        
        for j, (start, end, coef) in enumerate(self._transfer_matrices):
            window = X[:, start:end]
            result[:, j] = window @ coef
        
        return result
    
    def get_params(self) -> dict:
        return {"name": self._name, "half_window": self.half_window,
                "n_components": self.n_components}


class PiecewiseDSCalibrator(BaseCalibrator):
    """分段直接标准化"""
    def __init__(self, n_segments=5):
        super().__init__()
        self._name = "piecewise_ds"
        self.n_segments = n_segments
        self._transforms = []
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        if X_paired_source is not None and X_paired_target is not None:
            Xs, Xt = X_paired_source, X_paired_target
        else:
            n = min(X_source.shape[0], X_target.shape[0], 20)
            Xs = X_source[:n]
            Xt = X_target[:n]
        
        n_features = Xs.shape[1]
        segment_size = max(1, n_features // self.n_segments)
        self._transforms = []
        
        for i in range(0, n_features, segment_size):
            end = min(i + segment_size, n_features)
            Xt_seg = Xt[:, i:end]
            Xs_seg = Xs[:, i:end]
            
            try:
                F = np.linalg.lstsq(Xt_seg, Xs_seg, rcond=None)[0]
                self._transforms.append((i, end, F))
            except Exception:
                self._transforms.append((i, end, np.eye(end - i)))
        
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        result = np.zeros_like(X)
        for start, end, F in self._transforms:
            result[:, start:end] = X[:, start:end] @ F
        return result
