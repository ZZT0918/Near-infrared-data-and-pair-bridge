"""域适应方法: cca_align, tca (稳定版)"""
import numpy as np
from sklearn.decomposition import PCA
from .base import BaseCalibrator
import logging

logger = logging.getLogger(__name__)


class CCAAlignCalibrator(BaseCalibrator):
    """CCA对齐"""
    def __init__(self, n_components=10):
        super().__init__()
        self._name = "cca_align"
        self.n_components = n_components
        self._wx = None
        self._wy = None
        self._source_mean = None
        self._target_mean = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        n_comp = min(self.n_components, X_source.shape[1],
                    X_source.shape[0] - 1, X_target.shape[0] - 1)
        
        self._source_mean = X_source.mean(axis=0)
        self._target_mean = X_target.mean(axis=0)
        
        # 简化CCA：使用PCA降维后对齐
        pca_s = PCA(n_components=n_comp)
        pca_t = PCA(n_components=n_comp)
        
        S_reduced = pca_s.fit_transform(X_source - self._source_mean)
        T_reduced = pca_t.fit_transform(X_target - self._target_mean)
        
        # SVD对齐
        n = min(S_reduced.shape[0], T_reduced.shape[0])
        M = S_reduced[:n].T @ T_reduced[:n]
        U, _, Vt = np.linalg.svd(M, full_matrices=False)
        
        self._wx = pca_s.components_.T  # (n_features, n_comp)
        self._wy = pca_t.components_.T
        self._rotation = U @ Vt
        self._pca_s = pca_s
        
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X_centered = X - self._target_mean
        # 投影到目标PCA空间 -> 旋转 -> 逆变换
        scores = X_centered @ self._wy
        scores_aligned = scores @ self._rotation.T
        return scores_aligned @ self._pca_s.components_ + self._source_mean


class TCACalibrator(BaseCalibrator):
    """迁移分量分析(Transfer Component Analysis) - 稳定简化版"""
    def __init__(self, n_components=10, kernel='rbf', gamma=1.0, mu=1.0):
        super().__init__()
        self._name = "tca"
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.mu = mu
        self._W = None
        self._X_all = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        ns = X_source.shape[0]
        nt = X_target.shape[0]
        n = ns + nt
        
        # 合并数据
        X_all = np.vstack([X_source, X_target])
        self._X_all_mean = X_all.mean(axis=0)
        X_all_centered = X_all - self._X_all_mean
        
        # 简化TCA: 使用PCA + MMD最小化的近似
        n_comp = min(self.n_components, X_all.shape[1], n - 1)
        
        # 构造L矩阵 (MMD矩阵)
        L = np.zeros((n, n))
        L[:ns, :ns] = 1.0 / (ns * ns)
        L[ns:, ns:] = 1.0 / (nt * nt)
        L[:ns, ns:] = -1.0 / (ns * nt)
        L[ns:, :ns] = -1.0 / (ns * nt)
        
        # 核矩阵（使用线性核简化）
        K = X_all_centered @ X_all_centered.T
        
        # 优化: (K @ L @ K + mu * I)^-1 @ K @ H @ K
        H = np.eye(n) - np.ones((n, n)) / n
        
        try:
            A = K @ L @ K + self.mu * np.eye(n)
            B = K @ H @ K
            
            # 广义特征值问题
            eigvals, eigvecs = np.linalg.eigh(np.linalg.inv(A) @ B)
            idx = np.argsort(eigvals)[-n_comp:]
            self._W = eigvecs[:, idx]
            self._K_ref = K
            self._X_all = X_all_centered
        except Exception as e:
            logger.warning(f"TCA计算失败，使用PCA替代: {e}")
            pca = PCA(n_components=n_comp)
            pca.fit(X_all_centered)
            self._W = pca.components_.T
            self._X_all = X_all_centered
        
        self._ns = ns
        self._source_mean = X_source.mean(axis=0)
        self._target_mean = X_target.mean(axis=0)
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X_centered = X - self._X_all_mean
        # 线性核投影
        K_test = X_centered @ self._X_all.T
        transformed = K_test @ self._W
        
        # 简单的逆映射近似：投影回源域均值
        # 使用最近邻或线性映射
        source_transformed = (self._X_all[:self._ns] @ self._X_all.T @ self._W
                            if self._X_all is not None else transformed)
        
        # 缩放到源域范围
        return transformed @ np.linalg.pinv(self._W.T @ self._X_all.T).T + self._source_mean
