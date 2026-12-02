"""Pipeline元数据"""
from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional
import json


@dataclass
class PipelineMetadata:
    """训练元信息"""
    task_id: str = ""
    created_at: str = ""
    model_name: str = ""
    preprocessing_name: str = ""
    preprocessing_chain: List[str] = field(default_factory=list)
    selection_name: str = ""
    calibration_name: str = ""
    wavelengths: List[float] = field(default_factory=list)
    n_wavelengths: int = 0
    wavelength_range_enabled: bool = False
    requested_wavelength_min: Optional[float] = None
    requested_wavelength_max: Optional[float] = None
    matched_wavelength_min: Optional[float] = None
    matched_wavelength_max: Optional[float] = None
    wavelength_lower_exact: bool = False
    wavelength_upper_exact: bool = False
    wavelength_range_details: Dict[str, Any] = field(default_factory=dict)
    selected_band_indices: List[int] = field(default_factory=list)
    selected_wavelengths: List[float] = field(default_factory=list)
    n_selected_bands: int = 0
    class_labels: List[str] = field(default_factory=list)
    class_mapping: Dict[str, int] = field(default_factory=dict)
    cv_folds: int = 5
    random_seed: int = 42
    accuracy: float = 0.0
    balanced_accuracy: float = 0.0
    f1_macro: float = 0.0
    composite: float = 0.0
    best_params: Dict[str, Any] = field(default_factory=dict)
    search_space: Dict[str, Any] = field(default_factory=dict)
    training_data_available: bool = False
    review_count: int = 0
    review_sample_weight: int = 20
    review_fit_sample_count: int = 0
    last_reviewed_at: str = ""
    last_retrained_at: str = ""
    
    def to_dict(self) -> dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: dict) -> "PipelineMetadata":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
    
    def save(self, path):
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)
    
    @classmethod
    def load(cls, path) -> "PipelineMetadata":
        with open(path, 'r', encoding='utf-8') as f:
            return cls.from_dict(json.load(f))
