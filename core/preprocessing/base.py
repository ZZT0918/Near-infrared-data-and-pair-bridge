"""预处理基类"""
import numpy as np
from abc import ABC, abstractmethod
import joblib


class BasePreprocessor(ABC):
    """预处理器基类"""
    
    def __init__(self):
        self._fitted = False
        self._name = "base"
    
    @property
    def name(self) -> str:
        return self._name
    
    def fit(self, X: np.ndarray) -> "BasePreprocessor":
        """拟合（如果需要）"""
        self._fitted = True
        return self
    
    @abstractmethod
    def transform(self, X: np.ndarray) -> np.ndarray:
        """变换数据"""
        pass
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """拟合并变换"""
        self.fit(X)
        return self.transform(X)
    
    def save(self, path: str):
        """保存预处理器"""
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path: str) -> "BasePreprocessor":
        """加载预处理器"""
        return joblib.load(path)
    
    def get_params(self) -> dict:
        """获取参数"""
        return {"name": self._name}
