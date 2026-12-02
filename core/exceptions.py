"""自定义异常类"""


class HyperSpecError(Exception):
    """基础异常"""
    pass


class FileFormatError(HyperSpecError):
    """文件格式错误"""
    pass


class DataValidationError(HyperSpecError):
    """数据验证错误"""
    pass


class ExtractionError(HyperSpecError):
    """数据提取错误"""
    pass


class TrainingError(HyperSpecError):
    """模型训练错误"""
    pass


class CalibrationError(HyperSpecError):
    """数据校正错误"""
    pass


class PredictionError(HyperSpecError):
    """预测错误"""
    pass


class PipelineError(HyperSpecError):
    """Pipeline错误"""
    pass


class ModelNotAvailableError(HyperSpecError):
    """模型不可用"""
    pass


class TaskCancelledError(HyperSpecError):
    """任务已取消"""
    pass
