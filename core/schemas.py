"""数据结构定义"""
from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any
from pathlib import Path


@dataclass
class ExtractionConfig:
    """数据提取参数"""
    input_dir: str = ""
    output_dir: str = ""
    image_type: str = "auto"
    reference_band: int = 50
    threshold_method: str = "otsu"
    fixed_threshold: float = 0.3
    min_area: int = 100
    max_area: int = 50000
    open_kernel: int = 3
    close_kernel: int = 5
    fill_holes: bool = True
    remove_edge: bool = True
    distance_threshold: float = 0.5
    items_per_row: int = 10
    region_filter: str = "area"
    smooth_method: str = "none"
    preview_mode: str = "single_band"
    rgb_bands: List[int] = field(default_factory=lambda: [30, 60, 90])
    downsample_ratio: float = 0.5
    fast_preview: bool = True
    recursive_search: bool = True
    save_visualization: bool = True
    save_numbered_image: bool = True
    export_excel: bool = True
    export_csv: bool = True


@dataclass
class TrainingConfig:
    """模型训练参数"""
    data_file: str = ""
    output_dir: str = ""
    label_col: str = ""
    group_col: str = ""
    id_col: str = ""
    feature_mode: str = "auto"
    feature_range: Optional[List[int]] = None
    preprocessing_methods: List[str] = field(default_factory=list)
    custom_preprocessing_chains: List[List[str]] = field(default_factory=list)
    selection_methods: List[str] = field(default_factory=list)
    model_names: List[str] = field(default_factory=list)
    cv_folds: int = 5
    inner_cv_folds: int = 3
    random_seed: int = 42
    top_n: int = 10
    enable_standardization: bool = False
    save_confusion_matrix: bool = True
    save_visualization: bool = True
    save_all_models: bool = False


@dataclass
class CalibrationConfig:
    """数据校正参数"""
    source_file: str = ""
    target_file1: str = ""
    target_file2: str = ""
    paired_file: str = ""
    output_dir: str = ""
    calibration_methods: List[str] = field(default_factory=list)
    preprocessing_methods: List[str] = field(default_factory=list)
    selection_methods: List[str] = field(default_factory=list)
    model_names: List[str] = field(default_factory=list)
    pds_half_window: int = 5
    pds_n_components: int = 10
    auto_wavelength_align: bool = True
    use_paired_supervised: bool = False
    link_training: bool = False
    evaluate_instrument2_3: bool = False
    link_mode: str = "search_only"
    cv_folds: int = 5
    top_n: int = 10
    save_all_confusion: bool = True
    save_best_confusion: bool = True
    generate_comparison_plots: bool = True
    label_col: str = ""
    group_col: str = ""


@dataclass
class PredictionConfig:
    """预测参数"""
    data_file: str = ""
    model_file: str = ""
    calibration_file: str = ""
    output_dir: str = ""
    mode: str = "table"
    auto_detect_wavelength: bool = True
    enable_wavelength_align: bool = True
    use_saved_pipeline_order: bool = True
    batch_mode: bool = False
    output_probability: bool = True
    output_class_detail: bool = True
    rgb_bands: List[int] = field(default_factory=lambda: [30, 60, 90])


@dataclass
class TrainingResult:
    """单个训练结果"""
    run_id: str = ""
    preprocessing: str = ""
    selection: str = ""
    model_name: str = ""
    accuracy: float = 0.0
    balanced_accuracy: float = 0.0
    f1_macro: float = 0.0
    composite: float = 0.0
    best_params: Dict[str, Any] = field(default_factory=dict)
    search_space: Dict[str, Any] = field(default_factory=dict)
    selected_bands_indices: List[int] = field(default_factory=list)
    selected_bands_wavelengths: List[float] = field(default_factory=list)
    n_selected_bands: int = 0
    preprocessing_chain: List[str] = field(default_factory=list)


@dataclass
class CalibrationResult:
    """校正结果"""
    run_id: str = ""
    selection: str = ""
    preprocessing: str = ""
    model_name: str = ""
    calibration_method: str = ""
    cv_accuracy: float = 0.0
    cv_balanced_accuracy: float = 0.0
    cv_f1_macro: float = 0.0
    cv_composite: float = 0.0
    ext1_accuracy: float = 0.0
    ext1_balanced_accuracy: float = 0.0
    ext1_f1_macro: float = 0.0
    ext1_composite: float = 0.0
    ext2_accuracy: float = 0.0
    ext2_balanced_accuracy: float = 0.0
    ext2_f1_macro: float = 0.0
    ext2_composite: float = 0.0
    overall: float = 0.0


@dataclass
class PredictionResult:
    """预测结果"""
    sample_id: Any = None
    predicted_class: str = ""
    probabilities: Dict[str, float] = field(default_factory=dict)
    group: str = ""
