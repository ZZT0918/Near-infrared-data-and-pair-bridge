"""训练配置"""
from dataclasses import dataclass, field
from typing import List


@dataclass  
class ModelTrainingConfig:
    """模型训练详细配置"""
    cv_folds: int = 5
    inner_cv_folds: int = 3
    random_seed: int = 42
    top_n: int = 10
    n_iter_search: int = 10
    scoring: str = "accuracy"
    enable_standardization: bool = False
