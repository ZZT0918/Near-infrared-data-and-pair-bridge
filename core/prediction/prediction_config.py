"""预测配置"""
from dataclasses import dataclass
from typing import List


@dataclass
class PredictionParams:
    mode: str = "table"
    auto_detect_wavelength: bool = True
    enable_wavelength_align: bool = True
    output_probability: bool = True
    output_class_detail: bool = True
    rgb_bands: List[int] = None
