"""综合共识波段筛选"""
import numpy as np
from typing import List
from .base import BaseBandSelector
import logging

logger = logging.getLogger(__name__)


class ConsensusSelector(BaseBandSelector):
    """综合多个选择器的共识结果"""
    def __init__(self, n_bands=30, min_votes=2):
        super().__init__(n_bands=n_bands)
        self._name = "consensus"
        self.min_votes = min_votes
        self.selectors: List[BaseBandSelector] = []
    
    def fit(self, X: np.ndarray, y: np.ndarray) -> "ConsensusSelector":
        from .filter_methods import VarianceSelector, CorrelationSelector, MutualInfoSelector
        from .embedded_methods import RFImportanceSelector, PLSVIPSelector
        
        # 使用多种方法
        selectors = [
            VarianceSelector(n_bands=self.n_bands),
            CorrelationSelector(n_bands=self.n_bands),
            MutualInfoSelector(n_bands=self.n_bands),
            RFImportanceSelector(n_bands=self.n_bands),
            PLSVIPSelector(n_bands=self.n_bands),
        ]
        
        n_features = X.shape[1]
        vote_counts = np.zeros(n_features)
        
        for selector in selectors:
            try:
                selector.fit(X, y)
                indices = selector.get_selected_indices()
                for idx in indices:
                    if idx < n_features:
                        vote_counts[idx] += 1
            except Exception as e:
                logger.warning(f"共识选择器子方法失败: {e}")
        
        # 选择票数最多的波段
        n = min(self.n_bands, n_features)
        self._selected_indices = np.argsort(vote_counts)[-n:]
        self._selected_indices = np.sort(self._selected_indices)
        self._fitted = True
        return self
