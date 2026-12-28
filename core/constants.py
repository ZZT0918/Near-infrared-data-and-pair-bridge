"""全局常量定义"""

APP_NAME = "光谱数据提取与跨仪器建模分析系统V1.0"

RANDOM_SEED = 42
CV_FOLDS = 5
INNER_CV_FOLDS = 3
TOP_N_MODELS = 10

# 预处理方法名集合
PREPROCESSING_METHODS = [
    "none", "SNV", "MSC", "SG", "SG1", "SG2", "Detrend",
    "Normalize01", "L2Norm", "MeanCenter", "FirstDerivative",
    "AsLSBaseline", "WaveletDenoise", "SNV+SG1", "MSC+SG1", "SNV+Detrend"
]

BASE_PREPROCESSING_METHODS = [
    "none", "SNV", "MSC", "SG", "SG1", "SG2", "Detrend",
    "Normalize01", "L2Norm", "MeanCenter", "FirstDerivative",
    "AsLSBaseline", "WaveletDenoise"
]

# 波段筛选方法名集合
SELECTION_METHODS = [
    "full_band", "variance", "correlation", "mutual_info",
    "rf_importance", "lasso", "pls_vip", "cars", "spa", "uve", "consensus"
]

# 模型名集合
MODEL_NAMES = [
    "PLS-DA", "SVM_RBF", "SVM_Linear", "RandomForest", "ExtraTrees",
    "GBDT", "XGBoost", "LightGBM", "KNN", "LDA", "LogisticRegression", "Stacking"
]

# 校正/迁移方法名集合
CALIBRATION_METHODS = [
    "none", "mean_std", "coral", "sbc", "ds", "pds", "piecewise_ds",
    "pca_source", "ispat", "pca_coral", "cca_align", "tca",
    "ds_ridge_cv", "ds_pcr_cv",
]

CALIBRATION_METHOD_LABELS = {
    "none": "无校正",
    "mean_std": "Mean-Std",
    "coral": "CORAL",
    "sbc": "SBC",
    "ds": "DS（最小范数）",
    "pds": "PDS",
    "piecewise_ds": "分段DS",
    "pca_source": "PCA-source",
    "ispat": "IS-PAT",
    "pca_coral": "PCA-CORAL",
    "cca_align": "CCA",
    "tca": "TCA",
    "ds_ridge_cv": "DS（岭正则，CV选参）",
    "ds_pcr_cv": "DS-PCR（CV选主成分）",
}


def calibration_method_label(name: str) -> str:
    """Return a stable user-facing calibration method name."""
    return CALIBRATION_METHOD_LABELS.get(str(name), str(name))


IS_PAT_K_MIN = 10
IS_PAT_K_MAX = 30
IS_PAT_CV_FOLDS = 5
IS_PAT_CV_REPEATS = 5

# 评估指标
METRICS = ["Accuracy", "Balanced_Accuracy", "F1_Macro", "Composite"]

# Composite评分权重
COMPOSITE_WEIGHTS = {"Accuracy": 0.3, "Balanced_Accuracy": 0.3, "F1_Macro": 0.4}

# 阈值方法
THRESHOLD_METHODS = ["otsu", "fixed", "adaptive"]

# 图像类型
IMAGE_TYPES = ["auto", "envi_hdr_spe", "nir_multiband"]
