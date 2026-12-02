"""基线校正: AsLSBaseline"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from .base import BasePreprocessor


class AsLSBaselinePreprocessor(BasePreprocessor):
    """非对称最小二乘基线校正(Asymmetric Least Squares)"""
    def __init__(self, lam=1e6, p=0.01, n_iter=10):
        super().__init__()
        self._name = "AsLSBaseline"
        self.lam = lam
        self.p = p
        self.n_iter = n_iter
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        result = np.zeros_like(X)
        for i in range(X.shape[0]):
            baseline = self._als_baseline(X[i])
            result[i] = X[i] - baseline
        return result
    
    def _als_baseline(self, y: np.ndarray) -> np.ndarray:
        """计算单条光谱的基线"""
        n = len(y)
        D = sparse.diags([1, -2, 1], [0, 1, 2], shape=(n-2, n))
        H = self.lam * D.T.dot(D)
        w = np.ones(n)
        
        for _ in range(self.n_iter):
            W = sparse.diags(w)
            Z = W + H
            z = spsolve(Z, w * y)
            w = self.p * (y > z) + (1 - self.p) * (y <= z)
        
        return z
    
    def get_params(self) -> dict:
        return {"name": self._name, "lam": self.lam, "p": self.p, "n_iter": self.n_iter}
