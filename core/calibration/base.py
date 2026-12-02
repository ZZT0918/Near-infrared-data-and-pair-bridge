"""校正器基类"""
import numpy as np
from abc import ABC, abstractmethod
import joblib


class BaseCalibrator(ABC):
    """校正/迁移方法基类"""
    
    def __init__(self):
        self._name = "base"
        self._fitted = False
    
    @property
    def name(self) -> str:
        return self._name
    
    @abstractmethod
    def fit(self, X_source: np.ndarray, X_target: np.ndarray,
            X_paired_source: np.ndarray = None, X_paired_target: np.ndarray = None):
        """拟合校正模型"""
        pass
    
    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """将目标域数据变换到源域空间"""
        pass
    
    def fit_transform(self, X_source: np.ndarray, X_target: np.ndarray,
                     X_paired_source=None, X_paired_target=None) -> np.ndarray:
        self.fit(X_source, X_target, X_paired_source, X_paired_target)
        return self.transform(X_target)
    
    def save(self, path: str):
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path: str):
        return joblib.load(path)
    
    def get_params(self) -> dict:
        return {"name": self._name}
