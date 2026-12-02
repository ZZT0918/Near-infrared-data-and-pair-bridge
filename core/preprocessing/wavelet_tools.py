"""小波去噪: WaveletDenoise"""
import numpy as np
from .base import BasePreprocessor
import logging

logger = logging.getLogger(__name__)


class WaveletDenoisePreprocessor(BasePreprocessor):
    """小波去噪"""
    def __init__(self, wavelet='db4', level=3, threshold_mode='soft'):
        super().__init__()
        self._name = "WaveletDenoise"
        self.wavelet = wavelet
        self.level = level
        self.threshold_mode = threshold_mode
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X = X.copy().astype(np.float64)
        try:
            import pywt
            result = np.zeros_like(X)
            for i in range(X.shape[0]):
                result[i] = self._denoise_single(X[i], pywt)
            return result
        except ImportError:
            logger.warning("PyWavelets未安装，跳过小波去噪")
            return X
    
    def _denoise_single(self, signal: np.ndarray, pywt) -> np.ndarray:
        """对单条光谱去噪"""
        coeffs = pywt.wavedec(signal, self.wavelet, level=self.level)
        
        # 使用通用阈值
        sigma = np.median(np.abs(coeffs[-1])) / 0.6745
        threshold = sigma * np.sqrt(2 * np.log(len(signal)))
        
        # 对细节系数阈值化
        new_coeffs = [coeffs[0]]
        for c in coeffs[1:]:
            if self.threshold_mode == 'soft':
                new_coeffs.append(pywt.threshold(c, threshold, mode='soft'))
            else:
                new_coeffs.append(pywt.threshold(c, threshold, mode='hard'))
        
        return pywt.waverec(new_coeffs, self.wavelet)[:len(signal)]
    
    def get_params(self) -> dict:
        return {"name": self._name, "wavelet": self.wavelet,
                "level": self.level, "threshold_mode": self.threshold_mode}
