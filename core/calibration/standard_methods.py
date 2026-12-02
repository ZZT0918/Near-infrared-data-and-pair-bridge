"""标准校正方法: none, mean_std, coral, sbc, ds"""
import numpy as np
from .base import BaseCalibrator
import logging

logger = logging.getLogger(__name__)


class NoneCalibrator(BaseCalibrator):
    """不做校正"""
    def __init__(self):
        super().__init__()
        self._name = "none"
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        return X.copy()


class MeanStdCalibrator(BaseCalibrator):
    """均值-标准差校正"""
    def __init__(self):
        super().__init__()
        self._name = "mean_std"
        self._source_mean = None
        self._source_std = None
        self._target_mean = None
        self._target_std = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        self._source_mean = X_source.mean(axis=0)
        self._source_std = X_source.std(axis=0)
        self._source_std[self._source_std == 0] = 1.0
        self._target_mean = X_target.mean(axis=0)
        self._target_std = X_target.std(axis=0)
        self._target_std[self._target_std == 0] = 1.0
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        # 标准化到目标域 -> 转换到源域
        X_std = (X - self._target_mean) / self._target_std
        return X_std * self._source_std + self._source_mean


class CORALCalibrator(BaseCalibrator):
    """CORAL(Correlation Alignment)"""
    def __init__(self):
        super().__init__()
        self._name = "coral"
        self._A = None
        self._target_mean = None
        self._source_mean = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        self._source_mean = X_source.mean(axis=0)
        self._target_mean = X_target.mean(axis=0)
        
        # 协方差矩阵
        Cs = np.cov(X_source, rowvar=False) + np.eye(X_source.shape[1]) * 1e-6
        Ct = np.cov(X_target, rowvar=False) + np.eye(X_target.shape[1]) * 1e-6
        
        # 白化目标域 + 着色为源域
        # A = Ct^(-1/2) * Cs^(1/2)
        from scipy.linalg import sqrtm, inv
        try:
            Ct_inv_sqrt = np.real(inv(sqrtm(Ct)))
            Cs_sqrt = np.real(sqrtm(Cs))
            self._A = Ct_inv_sqrt @ Cs_sqrt
        except Exception:
            self._A = np.eye(X_source.shape[1])
        
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X_centered = X - self._target_mean
        X_transformed = X_centered @ self._A
        return X_transformed + self._source_mean


class SBCCalibrator(BaseCalibrator):
    """光谱偏差校正(Spectral Bias Correction)"""
    def __init__(self):
        super().__init__()
        self._name = "sbc"
        self._bias = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        # 计算源域和目标域均值的偏差
        self._bias = X_source.mean(axis=0) - X_target.mean(axis=0)
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        return X + self._bias


class DSCalibrator(BaseCalibrator):
    """直接标准化(Direct Standardization)"""
    def __init__(self):
        super().__init__()
        self._name = "ds"
        self._F = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        if X_paired_source is not None and X_paired_target is not None:
            # 有配对样本
            Xs, Xt = X_paired_source, X_paired_target
        else:
            # 使用均值作为配对
            Xs = X_source.mean(axis=0, keepdims=True)
            Xt = X_target.mean(axis=0, keepdims=True)
        
        # F = pinv(Xt) @ Xs
        try:
            self._F = np.linalg.pinv(Xt) @ Xs
        except Exception:
            self._F = np.eye(X_source.shape[1])
        
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        return X @ self._F
