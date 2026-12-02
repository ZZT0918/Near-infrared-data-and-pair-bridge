"""波段筛选方法注册中心"""
from typing import Optional, List
from .base import BaseBandSelector
from .filter_methods import FullBandSelector, VarianceSelector, CorrelationSelector, MutualInfoSelector
from .embedded_methods import RFImportanceSelector, LassoSelector, PLSVIPSelector
from .wrapper_methods import CARSSelector, SPASelector, UVESelector
from .consensus import ConsensusSelector


class BandSelectorRegistry:
    """波段筛选方法注册表"""
    
    def __init__(self, n_bands: int = 30):
        self.n_bands = n_bands
        self._registry = {
            "full_band": FullBandSelector,
            "variance": VarianceSelector,
            "correlation": CorrelationSelector,
            "mutual_info": MutualInfoSelector,
            "rf_importance": RFImportanceSelector,
            "lasso": LassoSelector,
            "pls_vip": PLSVIPSelector,
            "cars": CARSSelector,
            "spa": SPASelector,
            "uve": UVESelector,
            "consensus": ConsensusSelector,
        }
    
    def get(self, name: str, n_bands: int = None) -> Optional[BaseBandSelector]:
        """获取选择器实例"""
        cls = self._registry.get(name)
        if cls is not None:
            nb = n_bands or self.n_bands
            if name == "full_band":
                return cls()
            return cls(n_bands=nb)
        return None
    
    def list_all(self) -> List[str]:
        """列出所有可用方法"""
        return list(self._registry.keys())
