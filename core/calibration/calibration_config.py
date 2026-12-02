"""校正参数结构"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class CalibrationParams:
    """校正参数"""
    pds_half_window: int = 5
    pds_n_components: int = 10
    auto_wavelength_align: bool = True
    use_paired_supervised: bool = False
    cv_folds: int = 5
    top_n: int = 10
    ridge_alpha_grid: List[float] = field(
        default_factory=lambda: [
            1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0
        ]
    )
    ds_pcr_component_grid: List[int] = field(
        default_factory=lambda: [10, 20, 30, 40, 50]
    )
