"""数学工具"""
import numpy as np


def safe_normalize(x, axis=None):
    x = np.array(x, dtype=np.float64)
    vmin = x.min(axis=axis, keepdims=True)
    vmax = x.max(axis=axis, keepdims=True)
    denom = vmax - vmin
    denom[denom == 0] = 1.0
    return (x - vmin) / denom
