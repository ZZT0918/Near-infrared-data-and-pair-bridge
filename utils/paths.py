"""路径工具"""
import os
from pathlib import Path
from datetime import datetime


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def create_task_output_dir(base_dir: str, category: str) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    task_dir = Path(base_dir) / category / ts
    for sub in ["tables", "figures", "models", "calibration", "preview", "configs", "logs"]:
        (task_dir / sub).mkdir(parents=True, exist_ok=True)
    return task_dir


def get_project_root() -> Path:
    return Path(__file__).parent.parent
