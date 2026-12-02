"""嵌入式波段筛选: rf_importance, lasso, pls_vip"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LassoCV
from sklearn.preprocessing import LabelEncoder
from .base import BaseBandSelector
from .vip import calculate_vip_scores
import logging

logger = logging.getLogger(__name__)


class RFImportanceSelector(BaseBandSelector):
    """随机森林特征重要性"""
    def __init__(self, n_bands=30):
        super().__init__(n_bands=n_bands)
        self._name = "rf_importance"
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "RFImportanceSelector":
        rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf.fit(X, y)
        importances = rf.feature_importances_
        
        n = min(self.n_bands, X.shape[1])
        self._selected_indices = np.argsort(importances)[-n:]
        self._selected_indices = np.sort(self._selected_indices)
        self._fitted = True
        return self


class LassoSelector(BaseBandSelector):
    """Lasso筛选"""
    def __init__(self, n_bands=30):
        super().__init__(n_bands=n_bands)
        self._name = "lasso"
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "LassoSelector":
        le = LabelEncoder()
        y_encoded = le.fit_transform(y).astype(float)
        
        try:
            lasso = LassoCV(cv=3, random_state=42, max_iter=5000)
            lasso.fit(X, y_encoded)
            coefs = np.abs(lasso.coef_)
        except Exception:
            # 退回到相关性
            coefs = np.abs([np.corrcoef(X[:, i], y_encoded)[0, 1] 
                          for i in range(X.shape[1])])
            coefs = np.nan_to_num(coefs)
        
        n = min(self.n_bands, X.shape[1])
        # 选择非零系数最大的n个
        nonzero = np.where(coefs > 0)[0]
        if len(nonzero) >= n:
            top_indices = nonzero[np.argsort(coefs[nonzero])[-n:]]
        else:
            top_indices = np.argsort(coefs)[-n:]
        
        self._selected_indices = np.sort(top_indices)
        self._fitted = True
        return self


class PLSVIPSelector(BaseBandSelector):
    """PLS VIP筛选"""
    def __init__(self, n_bands=30, n_components=5):
        super().__init__(n_bands=n_bands)
        self._name = "pls_vip"
        self.n_components = n_components
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLSVIPSelector":
        vip_scores = calculate_vip_scores(X, y, self.n_components)
        
        n = min(self.n_bands, X.shape[1])
        self._selected_indices = np.argsort(vip_scores)[-n:]
        self._selected_indices = np.sort(self._selected_indices)
        self._fitted = True
        return self
