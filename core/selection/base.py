"""波段筛选基类"""
import numpy as np
from abc import ABC, abstractmethod
from typing import List, Optional
import joblib


class BaseBandSelector(ABC):
    """波段筛选器基类"""
    
    def __init__(self, n_bands: int = 30):
        self.n_bands = n_bands
        self._name = "base"
        self._selected_indices: Optional[np.ndarray] = None
        self._fitted = False
    
    @property
    def name(self) -> str:
        return self._name
    
    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray) -> "BaseBandSelector":
        """拟合选择器"""
        pass
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """按选定波段过滤"""
        if self._selected_indices is None:
            return X
        return X[:, self._selected_indices]
    
    def fit_transform(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """拟合并变换"""
        self.fit(X, y)
        return self.transform(X)
    
    def get_selected_indices(self) -> List[int]:
        """获取选定的波段索引"""
        if self._selected_indices is None:
            return []
        return self._selected_indices.tolist()
    
    def get_selected_wavelengths(self, wavelengths: List[float]) -> List[float]:
        """获取选定波段对应的波长"""
        if self._selected_indices is None:
            return wavelengths
        return [wavelengths[i] for i in self._selected_indices if i < len(wavelengths)]
    
    def get_n_bands(self) -> int:
        """获取选定波段数"""
        if self._selected_indices is None:
            return 0
        return len(self._selected_indices)
    
    def save(self, path: str):
        """保存选择器"""
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path: str) -> "BaseBandSelector":
        """加载选择器"""
        return joblib.load(path)
    
    def get_params(self) -> dict:
        return {"name": self._name, "n_bands": self.n_bands}
