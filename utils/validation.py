"""参数校验"""
from pathlib import Path


def validate_file_exists(path: str) -> bool:
    return Path(path).exists()


def validate_directory(path: str) -> bool:
    return Path(path).is_dir()


def validate_positive_int(value, min_val=1) -> bool:
    return isinstance(value, int) and value >= min_val


def validate_float_range(value, min_val=0.0, max_val=1.0) -> bool:
    return min_val <= value <= max_val
