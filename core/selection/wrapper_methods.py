"""包装式波段筛选: cars, spa, uve (稳定简化版)"""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import LabelEncoder
from .base import BaseBandSelector
import logging

logger = logging.getLogger(__name__)


class CARSSelector(BaseBandSelector):
    """竞争自适应重加权采样(CARS) - 稳定简化版"""
    def __init__(self, n_bands=30, n_iterations=50):
        super().__init__(n_bands=n_bands)
        self._name = "cars"
        self.n_iterations = n_iterations
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "CARSSelector":
        le = LabelEncoder()
        y_encoded = le.fit_transform(y).astype(float)
        
        n_features = X.shape[1]
        n_samples = X.shape[0]
        
        # 简化CARS: 使用PLS权重迭代筛选
        selected = np.arange(n_features)
        n_comp = min(5, n_features, n_samples - 1)
        
        for iteration in range(self.n_iterations):
            if len(selected) <= self.n_bands:
                break
            
            try:
                pls = PLSRegression(n_components=min(n_comp, len(selected), n_samples - 1))
                pls.fit(X[:, selected], y_encoded)
                weights = np.abs(pls.coef_.flatten())
                
                # 指数衰减淘汰
                ratio = 1.0 - (iteration + 1) / self.n_iterations
                n_keep = max(self.n_bands, int(len(selected) * (ratio ** 2)))
                
                if n_keep < len(selected):
                    keep_idx = np.argsort(weights)[-n_keep:]
                    selected = selected[np.sort(keep_idx)]
            except Exception:
                break
        
        # 最终选择
        if len(selected) > self.n_bands:
            try:
                pls = PLSRegression(n_components=min(n_comp, len(selected), n_samples - 1))
                pls.fit(X[:, selected], y_encoded)
                weights = np.abs(pls.coef_.flatten())
                keep_idx = np.argsort(weights)[-self.n_bands:]
                selected = selected[np.sort(keep_idx)]
            except Exception:
                selected = selected[:self.n_bands]
        
        self._selected_indices = np.sort(selected)
        self._fitted = True
        return self


class SPASelector(BaseBandSelector):
    """连续投影算法(SPA) - 稳定简化版"""
    def __init__(self, n_bands=30):
        super().__init__(n_bands=n_bands)
        self._name = "spa"
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "SPASelector":
        n_features = X.shape[1]
        n_select = min(self.n_bands, n_features)
        
        # SPA核心算法
        selected = []
        
        # 选择方差最大的作为第一个
        col_norms = np.linalg.norm(X, axis=0)
        first = np.argmax(col_norms)
        selected.append(first)
        
        # 迭代投影
        X_proj = X.copy().astype(np.float64)
        
        for _ in range(n_select - 1):
            # 对已选波段的正交投影
            ref_col = X_proj[:, selected[-1]]
            norm_sq = np.dot(ref_col, ref_col)
            
            if norm_sq < 1e-10:
                break
            
            for j in range(n_features):
                if j not in selected:
                    proj = np.dot(X_proj[:, j], ref_col) / norm_sq
                    X_proj[:, j] = X_proj[:, j] - proj * ref_col
            
            # 选择投影后范数最大的
            remaining = [j for j in range(n_features) if j not in selected]
            if not remaining:
                break
            
            norms = [np.linalg.norm(X_proj[:, j]) for j in remaining]
            best_idx = remaining[np.argmax(norms)]
            selected.append(best_idx)
        
        self._selected_indices = np.sort(np.array(selected))
        self._fitted = True
        return self


class UVESelector(BaseBandSelector):
    """无信息变量消除(UVE) - 稳定简化版"""
    def __init__(self, n_bands=30):
        super().__init__(n_bands=n_bands)
        self._name = "uve"
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "UVESelector":
        le = LabelEncoder()
        y_encoded = le.fit_transform(y).astype(float)
        
        n_features = X.shape[1]
        n_samples = X.shape[0]
        
        # 添加随机噪声变量
        noise = np.random.RandomState(42).randn(n_samples, n_features) * 1e-10
        X_extended = np.hstack([X, noise])
        
        # PLS回归获取系数稳定性
        n_comp = min(5, n_features, n_samples - 1)
        
        try:
            pls = PLSRegression(n_components=n_comp)
            pls.fit(X_extended, y_encoded)
            coefs = pls.coef_.flatten()
            
            # 计算各变量的稳定性（系数/标准差比值）
            real_coefs = coefs[:n_features]
            noise_coefs = coefs[n_features:]
            
            # 噪声变量的最大绝对值作为阈值
            threshold = np.max(np.abs(noise_coefs))
            
            # 选择超过阈值的变量
            reliability = np.abs(real_coefs)
            informative = np.where(reliability > threshold)[0]
            
            if len(informative) >= self.n_bands:
                # 从informative中选top n
                top_idx = np.argsort(reliability[informative])[-self.n_bands:]
                self._selected_indices = np.sort(informative[top_idx])
            elif len(informative) > 0:
                self._selected_indices = np.sort(informative)
            else:
                # 退回到选系数最大的
                self._selected_indices = np.sort(np.argsort(reliability)[-self.n_bands:])
        except Exception as e:
            logger.warning(f"UVE计算失败，使用方差筛选替代: {e}")
            variances = np.var(X, axis=0)
            n = min(self.n_bands, n_features)
            self._selected_indices = np.sort(np.argsort(variances)[-n:])
        
        self._fitted = True
        return self
