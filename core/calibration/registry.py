"""校正方法注册中心"""
from typing import Optional, List
from .base import BaseCalibrator
from .standard_methods import (NoneCalibrator, MeanStdCalibrator,
                               CORALCalibrator, SBCCalibrator, DSCalibrator)
from .pds import PDSCalibrator, PiecewiseDSCalibrator
from .pca_methods import (
    ISPATCalibrator,
    PCASourceCalibrator,
    PCACoralCalibrator,
)
from .domain_adaptation import CCAAlignCalibrator, TCACalibrator
from .paired_cv_methods import RidgeDSTransfer, DSPCRTransfer


class CalibrationRegistry:
    """校正方法注册表"""
    
    def __init__(self, **kwargs):
        self._kwargs = kwargs
        self._registry = {
            "none": NoneCalibrator,
            "mean_std": MeanStdCalibrator,
            "coral": CORALCalibrator,
            "sbc": SBCCalibrator,
            "ds": DSCalibrator,
            "pds": PDSCalibrator,
            "piecewise_ds": PiecewiseDSCalibrator,
            "pca_source": PCASourceCalibrator,
            "ispat": ISPATCalibrator,
            "pca_coral": PCACoralCalibrator,
            "cca_align": CCAAlignCalibrator,
            "tca": TCACalibrator,
            "ds_ridge_cv": RidgeDSTransfer,
            "ds_pcr_cv": DSPCRTransfer,
        }
    
    def get(self, name: str, **kwargs) -> Optional[BaseCalibrator]:
        """获取校正器实例"""
        cls = self._registry.get(name)
        if cls is not None:
            merged = {**self._kwargs, **kwargs}
            try:
                return cls(**{k: v for k, v in merged.items()
                           if k in cls.__init__.__code__.co_varnames})
            except TypeError:
                return cls()
        return None
    
    def list_all(self) -> List[str]:
        """列出所有方法"""
        return list(self._registry.keys())
