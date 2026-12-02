"""PLS VIP计算"""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.preprocessing import LabelEncoder


def calculate_vip_scores(X: np.ndarray, y: np.ndarray, n_components: int = 5) -> np.ndarray:
    """计算PLS VIP分数"""
    le = LabelEncoder()
    y_encoded = le.fit_transform(y).astype(float).reshape(-1, 1)
    
    n_comp = min(n_components, X.shape[1], X.shape[0] - 1)
    pls = PLSRegression(n_components=n_comp)
    pls.fit(X, y_encoded)
    
    # VIP计算
    t = pls.x_scores_  # (n_samples, n_components)
    w = pls.x_weights_  # (n_features, n_components)
    q = pls.y_loadings_  # (1, n_components)
    
    p = X.shape[1]
    
    # SS for each component
    ss = np.zeros(n_comp)
    for a in range(n_comp):
        ss[a] = (q[0, a] ** 2) * np.dot(t[:, a], t[:, a])
    
    ss_total = ss.sum()
    
    vip = np.zeros(p)
    for j in range(p):
        weighted_sum = 0.0
        for a in range(n_comp):
            weighted_sum += (w[j, a] ** 2) * ss[a]
        vip[j] = np.sqrt(p * weighted_sum / ss_total) if ss_total > 0 else 0
    
    return vip
