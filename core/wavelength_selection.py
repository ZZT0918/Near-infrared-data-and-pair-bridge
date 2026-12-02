"""自定义波段范围选择。

用户输入的起止波长不要求与仪器波长完全一致。每个端点分别匹配
最接近的实际波段，再选择两个匹配端点之间的全部波段。
"""
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class WavelengthSelection:
    """波段范围筛选结果。"""

    X: np.ndarray
    wavelengths: np.ndarray
    indices: np.ndarray
    enabled: bool
    requested_min: Optional[float] = None
    requested_max: Optional[float] = None
    matched_min: Optional[float] = None
    matched_max: Optional[float] = None
    lower_exact: bool = False
    upper_exact: bool = False

    @property
    def n_bands(self) -> int:
        return int(len(self.wavelengths))

    @property
    def summary(self) -> str:
        if not self.enabled:
            return f"未启用自定义波段范围，使用全部{self.n_bands}个波段"
        lower_note = "精确匹配" if self.lower_exact else "最近波段"
        upper_note = "精确匹配" if self.upper_exact else "最近波段"
        return (
            f"自定义波段范围 {self.requested_min:g}-{self.requested_max:g} nm "
            f"匹配为 {self.matched_min:g}-{self.matched_max:g} nm "
            f"（下限{lower_note}，上限{upper_note}），"
            f"共{self.n_bands}个波段"
        )

    def metadata(self) -> dict:
        """返回可写入模型或校正包元数据的 JSON 安全字段。"""
        return {
            "wavelength_range_enabled": bool(self.enabled),
            "requested_wavelength_min": self.requested_min,
            "requested_wavelength_max": self.requested_max,
            "matched_wavelength_min": self.matched_min,
            "matched_wavelength_max": self.matched_max,
            "wavelength_lower_exact": bool(self.lower_exact),
            "wavelength_upper_exact": bool(self.upper_exact),
            "n_wavelengths": self.n_bands,
        }


def select_wavelength_bands(
    X,
    wavelengths,
    requested_min: Optional[float] = None,
    requested_max: Optional[float] = None,
    enabled: bool = False,
) -> WavelengthSelection:
    """按请求范围筛选光谱矩阵。

    端点匹配规则是各自选择绝对值距离最近的实际波长。选中结果按波长
    升序排列，确保后续线性插值和保存的波长轴保持一致。
    """
    X = np.asarray(X, dtype=np.float64)
    wl = np.asarray(wavelengths, dtype=np.float64).reshape(-1)
    if X.ndim != 2:
        raise ValueError("光谱数据必须是二维矩阵")
    if X.shape[1] != len(wl):
        raise ValueError(
            f"光谱矩阵与波长数量不一致: {X.shape[1]}列, {len(wl)}个波长"
        )

    if not enabled:
        return WavelengthSelection(
            X=X.copy(),
            wavelengths=wl.copy(),
            indices=np.arange(len(wl), dtype=int),
            enabled=False,
        )

    if requested_min is None or requested_max is None:
        raise ValueError("启用自定义波段范围时必须同时填写下限和上限")
    try:
        requested_min = float(requested_min)
        requested_max = float(requested_max)
    except (TypeError, ValueError) as exc:
        raise ValueError("自定义波段范围必须是数字") from exc
    if not np.isfinite(requested_min) or not np.isfinite(requested_max):
        raise ValueError("自定义波段范围必须是有限数字")
    if requested_min > requested_max:
        raise ValueError("自定义波段范围下限不能大于上限")

    finite_mask = np.isfinite(wl)
    if not np.any(finite_mask):
        raise ValueError("未检测到有效波长")
    valid_indices = np.flatnonzero(finite_mask)
    valid_wl = wl[finite_mask]

    def nearest_position(requested: float) -> int:
        distances = np.abs(valid_wl - requested)
        candidates = np.flatnonzero(np.isclose(distances, distances.min()))
        # 距离相同时固定选择较小的波长，保证结果不受列顺序影响。
        return int(candidates[np.argmin(valid_wl[candidates])])

    lower_pos = nearest_position(requested_min)
    upper_pos = nearest_position(requested_max)
    lower_index = int(valid_indices[lower_pos])
    upper_index = int(valid_indices[upper_pos])
    matched_min = float(wl[lower_index])
    matched_max = float(wl[upper_index])

    actual_min = min(matched_min, matched_max)
    actual_max = max(matched_min, matched_max)
    selected_mask = finite_mask & (wl >= actual_min) & (wl <= actual_max)
    selected_indices = np.flatnonzero(selected_mask)
    if len(selected_indices) < 2:
        raise ValueError(
            f"请求范围 {requested_min:g}-{requested_max:g} nm 仅匹配到"
            "不足两个实际波段，请扩大范围"
        )

    order = np.argsort(wl[selected_indices], kind="stable")
    selected_indices = selected_indices[order]
    selected_wl = wl[selected_indices]

    tolerance = max(1e-9, np.finfo(float).eps * 100)
    return WavelengthSelection(
        X=X[:, selected_indices].copy(),
        wavelengths=selected_wl.copy(),
        indices=selected_indices.astype(int),
        enabled=True,
        requested_min=requested_min,
        requested_max=requested_max,
        matched_min=float(selected_wl[0]),
        matched_max=float(selected_wl[-1]),
        lower_exact=bool(abs(selected_wl[0] - requested_min) <= tolerance),
        upper_exact=bool(abs(selected_wl[-1] - requested_max) <= tolerance),
    )


def select_from_config(X, wavelengths, config: dict) -> WavelengthSelection:
    """根据工作线程配置执行范围筛选。"""
    return select_wavelength_bands(
        X,
        wavelengths,
        requested_min=config.get("wavelength_min"),
        requested_max=config.get("wavelength_max"),
        enabled=bool(config.get("wavelength_range_enabled", False)),
    )
