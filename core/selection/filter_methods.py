"""过滤式波段筛选: full_band, variance, correlation, mutual_info"""
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from .base import BaseBandSelector


class FullBandSelector(BaseBandSelector):
    """全波段保留（不筛选）"""
    def __init__(self, n_bands=None):
        super().__init__(n_bands=0)
        self._name = "full_band"
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "FullBandSelector":
        self._selected_indices = np.arange(X.shape[1])
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        return X


class VarianceSelector(BaseBandSelector):
    """基于方差的波段筛选"""
    def __init__(self, n_bands=30):
        super().__init__(n_bands=n_bands)
        self._name = "variance"
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "VarianceSelector":
        variances = np.var(X, axis=0)
        n = min(self.n_bands, X.shape[1])
        self._selected_indices = np.argsort(variances)[-n:]
        self._selected_indices = np.sort(self._selected_indices)
        self._fitted = True
        return self


class CorrelationSelector(BaseBandSelector):
    """基于相关性的波段筛选"""
    def __init__(self, n_bands=30):
        super().__init__(n_bands=n_bands)
        self._name = "correlation"
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "CorrelationSelector":
        from sklearn.preprocessing import LabelEncoder
        le = LabelEncoder()
        y_encoded = le.fit_transform(y).astype(float)
        
        correlations = np.abs([np.corrcoef(X[:, i], y_encoded)[0, 1] 
                              for i in range(X.shape[1])])
        correlations = np.nan_to_num(correlations)
        
        n = min(self.n_bands, X.shape[1])
        self._selected_indices = np.argsort(correlations)[-n:]
        self._selected_indices = np.sort(self._selected_indices)
        self._fitted = True
        return self


class MutualInfoSelector(BaseBandSelector):
    """基于互信息的波段筛选"""
    def __init__(self, n_bands=30):
        super().__init__(n_bands=n_bands)
        self._name = "mutual_info"
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "MutualInfoSelector":
        mi = mutual_info_classif(X, y, random_state=42)
        n = min(self.n_bands, X.shape[1])
        self._selected_indices = np.argsort(mi)[-n:]
        self._selected_indices = np.sort(self._selected_indices)
        self._fitted = True
        return self
