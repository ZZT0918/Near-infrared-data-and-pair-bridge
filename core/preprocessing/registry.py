"""预处理方法注册中心"""
from typing import Dict, List
from .base import BasePreprocessor
from .common import NonePreprocessor, Normalize01Preprocessor, L2NormPreprocessor, MeanCenterPreprocessor
from .spectral import (SNVPreprocessor, MSCPreprocessor, SGPreprocessor,
                       SG1Preprocessor, SG2Preprocessor, DetrendPreprocessor,
                       FirstDerivativePreprocessor)
from .baseline import AsLSBaselinePreprocessor
from .wavelet_tools import WaveletDenoisePreprocessor
from .composite import (CompositePreprocessor, create_snv_sg1,
                        create_msc_sg1, create_snv_detrend)


class PreprocessorRegistry:
    """预处理方法注册表"""
    
    def __init__(self):
        self._registry: Dict[str, type] = {}
        self._register_defaults()
    
    def _register_defaults(self):
        """注册所有默认方法"""
        self._registry = {
            "none": NonePreprocessor,
            "snv": SNVPreprocessor,
            "msc": MSCPreprocessor,
            "sg": SGPreprocessor,
            "sg1": SG1Preprocessor,
            "sg2": SG2Preprocessor,
            "detrend": DetrendPreprocessor,
            "normalize01": Normalize01Preprocessor,
            "l2norm": L2NormPreprocessor,
            "meancenter": MeanCenterPreprocessor,
            "firstderivative": FirstDerivativePreprocessor,
            "aslsbaseline": AsLSBaselinePreprocessor,
            "waveletdenoise": WaveletDenoisePreprocessor,
        }
        # 大小写别名映射
        self._aliases = {
            "SNV": "snv", "MSC": "msc", "SG": "sg",
            "SG1": "sg1", "SG2": "sg2", "Detrend": "detrend",
            "Normalize01": "normalize01", "L2Norm": "l2norm",
            "MeanCenter": "meancenter", "FirstDerivative": "firstderivative",
            "AsLSBaseline": "aslsbaseline", "WaveletDenoise": "waveletdenoise",
        }

    def _resolve_name(self, name: str) -> str:
        """将名称统一为注册表中的key（不区分大小写）"""
        if name in self._registry:
            return name
        if name in self._aliases:
            return self._aliases[name]
        # 尝试小写匹配
        lower = name.lower()
        if lower in self._registry:
            return lower
        return name

    def get(self, name: str) -> BasePreprocessor:
        """获取预处理器实例"""
        # 检查是否是固定组合（含+号）
        if '+' in name:
            # 先检查预定义组合
            upper_name = name.upper()
            if upper_name == "SNV+SG1" or name == "SNV+SG1" or name == "snv+sg1":
                return create_snv_sg1()
            elif upper_name == "MSC+SG1" or name == "MSC+SG1" or name == "msc+sg1":
                return create_msc_sg1()
            elif upper_name == "SNV+DETREND" or name == "SNV+Detrend" or name == "snv+detrend":
                return create_snv_detrend()
            # 自定义组合
            return self._create_composite(name)

        resolved = self._resolve_name(name)
        cls = self._registry.get(resolved)
        if cls is not None:
            return cls()
        raise KeyError(f"未知预处理方法: {name}")
    
    def _create_composite(self, name: str) -> CompositePreprocessor:
        """根据+号分隔的名称创建组合"""
        parts = [p.strip() for p in name.split('+')]
        steps = []
        for part in parts:
            resolved = self._resolve_name(part)
            cls = self._registry.get(resolved)
            if cls is not None:
                steps.append((part, cls()))
            else:
                raise KeyError(f"组合预处理中未知方法: {part}")
        return CompositePreprocessor(steps=steps, name=name)
    
    def list_all(self) -> List[str]:
        """列出所有可用方法名"""
        display_names = ["none", "SNV", "MSC", "SG", "SG1", "SG2", "Detrend",
                        "Normalize01", "L2Norm", "MeanCenter", "FirstDerivative",
                        "AsLSBaseline", "WaveletDenoise"]
        combos = ["SNV+SG1", "MSC+SG1", "SNV+Detrend"]
        return display_names + combos

    def list_base_methods(self) -> List[str]:
        """列出基础方法（可用于自由组合）"""
        return ["none", "SNV", "MSC", "SG", "SG1", "SG2", "Detrend",
                "Normalize01", "L2Norm", "MeanCenter", "FirstDerivative",
                "AsLSBaseline", "WaveletDenoise"]
    
    def register(self, name: str, cls: type):
        """注册新方法"""
        self._registry[name] = cls
