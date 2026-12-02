"""PCA校正方法: pca_source, pca_paired, pca_coral"""
import numpy as np
from sklearn.decomposition import PCA
from .base import BaseCalibrator
import logging

logger = logging.getLogger(__name__)


class PCASourceCalibrator(BaseCalibrator):
    """PCA源域投影"""
    def __init__(self, n_components=10):
        super().__init__()
        self._name = "pca_source"
        self.n_components = n_components
        self._pca = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        n_comp = min(self.n_components, X_source.shape[1], X_source.shape[0])
        self._pca = PCA(n_components=n_comp)
        self._pca.fit(X_source)
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X_pca = self._pca.transform(X)
        return self._pca.inverse_transform(X_pca)


class PCAPairedCalibrator(BaseCalibrator):
    """PCA配对校正

    两种模式：
    1) 有配对样本 (X_paired_source / X_paired_target 一一对应，逐行同一样品)：
       用配对样本分别拟合源域和目标域 PCA，并在得分空间用最小二乘学习
       目标域得分 -> 源域得分 的线性映射 (含偏置)。
    2) 无配对样本：退回 Procrustes 旋转对齐（无监督，仅按主成分方向对齐）。
    """
    def __init__(self, n_components=20):
        super().__init__()
        self._name = "pca_paired"
        self.n_components = n_components
        self._pca_source = None
        self._pca_target = None
        self._rotation = None      # 无监督模式：旋转矩阵
        self._W = None             # 配对模式：得分线性映射 (n_comp+1, n_comp)
        self._paired_mode = False

    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        # ---- 配对模式：逐行一一对应的监督映射 ----
        use_paired = (
            X_paired_source is not None and X_paired_target is not None
            and len(X_paired_source) > 0 and len(X_paired_target) > 0
        )
        if use_paired:
            Xps = np.atleast_2d(np.asarray(X_paired_source, dtype=float))
            Xpt = np.atleast_2d(np.asarray(X_paired_target, dtype=float))
            n = min(len(Xps), len(Xpt))  # 保证逐行一一对应
            Xps, Xpt = Xps[:n], Xpt[:n]
            X_fit_source, X_fit_target = Xps, Xpt
        else:
            X_fit_source = np.atleast_2d(np.asarray(X_source, dtype=float))
            X_fit_target = np.atleast_2d(np.asarray(X_target, dtype=float))

        n_comp = min(self.n_components, X_fit_source.shape[1],
                     X_fit_source.shape[0], X_fit_target.shape[0])
        n_comp = max(1, n_comp)

        self._pca_source = PCA(n_components=n_comp)
        self._pca_target = PCA(n_components=n_comp)
        self._pca_source.fit(X_fit_source)
        self._pca_target.fit(X_fit_target)

        if use_paired:
            try:
                S_scores = self._pca_source.transform(Xps)   # (n, n_comp) 源域得分
                T_scores = self._pca_target.transform(Xpt)   # (n, n_comp) 目标域得分
                # 在得分空间解 目标->源：加一列偏置项后最小二乘
                T_aug = np.hstack([T_scores, np.ones((T_scores.shape[0], 1))])
                self._W, _, _, _ = np.linalg.lstsq(T_aug, S_scores, rcond=None)
                self._paired_mode = True
                self._fitted = True
                return self
            except Exception:
                # 配对求解失败则退回无监督
                self._paired_mode = False

        # ---- 无监督模式：Procrustes 旋转对齐 ----
        S = self._pca_source.components_  # (n_comp, n_features)
        T = self._pca_target.components_
        M = S @ T.T
        U, _, Vt = np.linalg.svd(M)
        self._rotation = U @ Vt
        self._paired_mode = False
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        scores = self._pca_target.transform(X)
        if self._paired_mode and self._W is not None:
            # 目标域得分 -> 源域得分（含偏置）-> 逆投影回源域光谱
            scores_aug = np.hstack([scores, np.ones((scores.shape[0], 1))])
            scores_mapped = scores_aug @ self._W
            return self._pca_source.inverse_transform(scores_mapped)
        # 无监督：旋转后逆投影
        scores_rotated = scores @ self._rotation.T
        return self._pca_source.inverse_transform(scores_rotated)


class PCACoralCalibrator(BaseCalibrator):
    """PCA + CORAL"""
    def __init__(self, n_components=10):
        super().__init__()
        self._name = "pca_coral"
        self.n_components = n_components
        self._pca = None
        self._A = None
        self._source_mean_pca = None
        self._target_mean_pca = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        n_comp = min(self.n_components, X_source.shape[1], X_source.shape[0], X_target.shape[0])
        
        # 在PCA空间做CORAL
        self._pca = PCA(n_components=n_comp)
        all_data = np.vstack([X_source, X_target])
        self._pca.fit(all_data)
        
        S_pca = self._pca.transform(X_source)
        T_pca = self._pca.transform(X_target)
        
        self._source_mean_pca = S_pca.mean(axis=0)
        self._target_mean_pca = T_pca.mean(axis=0)
        
        Cs = np.cov(S_pca, rowvar=False) + np.eye(n_comp) * 1e-6
        Ct = np.cov(T_pca, rowvar=False) + np.eye(n_comp) * 1e-6
        
        from scipy.linalg import sqrtm, inv
        try:
            Ct_inv_sqrt = np.real(inv(sqrtm(Ct)))
            Cs_sqrt = np.real(sqrtm(Cs))
            self._A = Ct_inv_sqrt @ Cs_sqrt
        except Exception:
            self._A = np.eye(n_comp)
        
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X_pca = self._pca.transform(X)
        X_centered = X_pca - self._target_mean_pca
        X_aligned = X_centered @ self._A + self._source_mean_pca
        return self._pca.inverse_transform(X_aligned)
