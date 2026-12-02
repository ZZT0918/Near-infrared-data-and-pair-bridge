"""光谱预处理方法: SNV, MSC, SG, SG1, SG2, Detrend, FirstDerivative"""
import numpy as np
from scipy.signal import savgol_filter
from .base import BasePreprocessor


class SNVPreprocessor(BasePreprocessor):
    """标准正态变量变换(Standard Normal Variate)"""
    def __init__(self):
        super().__init__()
        self._name = "SNV"
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        means = X.mean(axis=1, keepdims=True)
        stds = X.std(axis=1, keepdims=True)
        stds[stds == 0] = 1.0
        return (X - means) / stds


class MSCPreprocessor(BasePreprocessor):
    """多元散射校正(Multiplicative Scatter Correction)"""
    def __init__(self):
        super().__init__()
        self._name = "MSC"
        self._reference = None
    
    def fit(self, X: np.ndarray) -> "MSCPreprocessor":
        self._reference = X.mean(axis=0)
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        if self._reference is None:
            self._reference = X.mean(axis=0)
        
        result = np.zeros_like(X)
        for i in range(X.shape[0]):
            # 线性回归: X[i] = a * reference + b
            coef = np.polyfit(self._reference, X[i], 1)
            result[i] = (X[i] - coef[1]) / coef[0] if coef[0] != 0 else X[i]
        return result


class SGPreprocessor(BasePreprocessor):
    """Savitzky-Golay平滑"""
    def __init__(self, window_length=11, polyorder=2, deriv=0):
        super().__init__()
        self._name = "SG"
        self.window_length = window_length
        self.polyorder = polyorder
        self.deriv = deriv
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        wl = min(self.window_length, X.shape[1])
        if wl % 2 == 0:
            wl -= 1
        if wl < self.polyorder + 1:
            wl = self.polyorder + 2
            if wl % 2 == 0:
                wl += 1
        return savgol_filter(X, window_length=wl, polyorder=self.polyorder,
                           deriv=self.deriv, axis=1)
    
    def get_params(self) -> dict:
        return {"name": self._name, "window_length": self.window_length,
                "polyorder": self.polyorder, "deriv": self.deriv}


class SG1Preprocessor(SGPreprocessor):
    """Savitzky-Golay一阶导数"""
    def __init__(self, window_length=11, polyorder=2):
        super().__init__(window_length=window_length, polyorder=polyorder, deriv=1)
        self._name = "SG1"


class SG2Preprocessor(SGPreprocessor):
    """Savitzky-Golay二阶导数"""
    def __init__(self, window_length=11, polyorder=2):
        super().__init__(window_length=window_length, polyorder=polyorder, deriv=2)
        self._name = "SG2"


class DetrendPreprocessor(BasePreprocessor):
    """去趋势"""
    def __init__(self):
        super().__init__()
        self._name = "Detrend"
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        n_features = X.shape[1]
        x_axis = np.arange(n_features)
        
        result = np.zeros_like(X)
        for i in range(X.shape[0]):
            coef = np.polyfit(x_axis, X[i], 1)
            trend = np.polyval(coef, x_axis)
            result[i] = X[i] - trend
        return result


class FirstDerivativePreprocessor(BasePreprocessor):
    """一阶差分导数"""
    def __init__(self):
        super().__init__()
        self._name = "FirstDerivative"
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        return np.diff(X, n=1, axis=1)
