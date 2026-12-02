"""组合预处理链"""
import numpy as np
import json
import joblib
from typing import List, Tuple
from pathlib import Path
from .base import BasePreprocessor
import logging

logger = logging.getLogger(__name__)


class CompositePreprocessor(BasePreprocessor):
    """组合预处理链，支持多个预处理器按顺序执行"""
    
    def __init__(self, steps: List[Tuple[str, BasePreprocessor]] = None, name: str = None):
        super().__init__()
        self.steps = steps or []
        self._name = name or self._generate_name()
    
    def _generate_name(self) -> str:
        """根据步骤生成名称"""
        if not self.steps:
            return "Custom"
        return "+".join(s[0] for s in self.steps)
    
    @property
    def name(self) -> str:
        return self._name
    
    @name.setter
    def name(self, value: str):
        self._name = value
    
    def add_step(self, name: str, preprocessor: BasePreprocessor):
        """添加预处理步骤"""
        self.steps.append((name, preprocessor))
        self._name = self._generate_name()
    
    def remove_step(self, index: int):
        """删除指定步骤"""
        if 0 <= index < len(self.steps):
            self.steps.pop(index)
            self._name = self._generate_name()
    
    def move_up(self, index: int):
        """上移步骤"""
        if 1 <= index < len(self.steps):
            self.steps[index], self.steps[index-1] = self.steps[index-1], self.steps[index]
            self._name = self._generate_name()
    
    def move_down(self, index: int):
        """下移步骤"""
        if 0 <= index < len(self.steps) - 1:
            self.steps[index], self.steps[index+1] = self.steps[index+1], self.steps[index]
            self._name = self._generate_name()
    
    def fit(self, X: np.ndarray) -> "CompositePreprocessor":
        """拟合所有步骤"""
        X_current = X.copy()
        for name, prep in self.steps:
            X_current = prep.fit_transform(X_current)
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """按顺序变换"""
        X_current = X.copy().astype(np.float64)
        for name, prep in self.steps:
            X_current = prep.transform(X_current)
        return X_current
    
    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        """拟合并变换"""
        X_current = X.copy().astype(np.float64)
        for name, prep in self.steps:
            X_current = prep.fit_transform(X_current)
        self._fitted = True
        return X_current
    
    def get_params(self) -> dict:
        return {
            "name": self._name,
            "steps": [(n, p.get_params()) for n, p in self.steps],
            "chain": [n for n, _ in self.steps]
        }
    
    def save_scheme(self, path: str):
        """保存组合方案为JSON"""
        scheme = {
            "name": self._name,
            "chain": [n for n, _ in self.steps],
            "params": {n: p.get_params() for n, p in self.steps}
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(scheme, f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load_scheme(cls, path: str, registry=None) -> "CompositePreprocessor":
        """从JSON加载组合方案"""
        with open(path, 'r', encoding='utf-8') as f:
            scheme = json.load(f)
        
        if registry is None:
            from .registry import PreprocessorRegistry
            registry = PreprocessorRegistry()
        
        steps = []
        for method_name in scheme.get("chain", []):
            prep = registry.get(method_name)
            if prep is not None:
                steps.append((method_name, prep))
        
        composite = cls(steps=steps, name=scheme.get("name"))
        return composite


# 预定义的固定组合
def create_snv_sg1() -> CompositePreprocessor:
    """SNV+SG1组合"""
    from .spectral import SNVPreprocessor, SG1Preprocessor
    steps = [("SNV", SNVPreprocessor()), ("SG1", SG1Preprocessor())]
    return CompositePreprocessor(steps=steps, name="SNV+SG1")


def create_msc_sg1() -> CompositePreprocessor:
    """MSC+SG1组合"""
    from .spectral import MSCPreprocessor, SG1Preprocessor
    steps = [("MSC", MSCPreprocessor()), ("SG1", SG1Preprocessor())]
    return CompositePreprocessor(steps=steps, name="MSC+SG1")


def create_snv_detrend() -> CompositePreprocessor:
    """SNV+Detrend组合"""
    from .spectral import SNVPreprocessor, DetrendPreprocessor
    steps = [("SNV", SNVPreprocessor()), ("Detrend", DetrendPreprocessor())]
    return CompositePreprocessor(steps=steps, name="SNV+Detrend")
