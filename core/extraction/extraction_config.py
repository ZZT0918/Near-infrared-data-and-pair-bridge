"""提取参数配置"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class ExtractionParams:
    """提取参数结构"""
    reference_band: int = 50
    threshold_method: str = "otsu"
    fixed_threshold: float = 0.10
    min_area: int = 100
    max_area: int = 50000
    open_kernel: int = 0
    close_kernel: int = 0
    fill_holes: bool = False
    remove_edge: bool = False
    distance_threshold: float = 0.5
    items_per_row: int = 10
    allow_gaps: bool = False
    region_filter: str = "area"
    smooth_method: str = "none"
    preview_mode: str = "single_band"
    rgb_bands: List[int] = field(default_factory=lambda: [30, 60, 90])
    downsample_ratio: float = 0.5
    fast_preview: bool = True
