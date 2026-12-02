"""时间工具"""
from datetime import datetime


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def timestamp_ms() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def readable_time() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
