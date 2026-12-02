"""波长对齐与插值"""
import numpy as np
from scipy import interpolate
import joblib


class WavelengthAligner:
    """将数据插值到目标波长轴"""
    
    def __init__(self, target_wavelengths=None):
        self.target_wavelengths = target_wavelengths
    
    def fit(self, target_wavelengths):
        """设置目标波长"""
        self.target_wavelengths = np.array(target_wavelengths, dtype=float)
        return self
    
    def transform(self, X, source_wavelengths):
        """将X从source波长插值到target波长"""
        if self.target_wavelengths is None:
            return X
        
        source_wavelengths = np.array(source_wavelengths, dtype=float)
        
        # 如果波长完全一致则无需插值
        if len(source_wavelengths) == len(self.target_wavelengths):
            if np.allclose(source_wavelengths, self.target_wavelengths, atol=0.1):
                return X
        
        X = np.atleast_2d(X)
        n_samples = X.shape[0]
        n_target = len(self.target_wavelengths)
        X_aligned = np.zeros((n_samples, n_target))
        
        for i in range(n_samples):
            f = interpolate.interp1d(
                source_wavelengths, X[i], kind='linear',
                bounds_error=False, fill_value='extrapolate'
            )
            X_aligned[i] = f(self.target_wavelengths)
        
        return X_aligned
    
    def is_needed(self, source_wavelengths) -> bool:
        """检查是否需要对齐"""
        if self.target_wavelengths is None:
            return False
        source = np.array(source_wavelengths, dtype=float)
        if len(source) == len(self.target_wavelengths):
            return not np.allclose(source, self.target_wavelengths, atol=0.1)
        return True
    
    def save(self, path):
        joblib.dump(self, path)
    
    @classmethod
    def load(cls, path):
        return joblib.load(path)
