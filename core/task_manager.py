"""统一任务管理"""
import threading
from datetime import datetime
from pathlib import Path
from typing import Optional


class TaskManager:
    """任务ID管理、状态管理、取消标志"""
    
    def __init__(self, outputs_dir: Path):
        self.outputs_dir = outputs_dir
        self._cancel_flags = {}
        self._lock = threading.Lock()
    
    def generate_task_id(self, prefix: str = "task") -> str:
        """生成唯一任务ID"""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        return f"{prefix}_{ts}"
    
    def create_task_dir(self, category: str, task_id: str) -> Path:
        """创建任务输出目录及子目录"""
        task_dir = self.outputs_dir / category / task_id
        for sub in ["tables", "figures", "models", "calibration", "preview", "configs", "logs"]:
            (task_dir / sub).mkdir(parents=True, exist_ok=True)
        return task_dir
    
    def request_cancel(self, task_id: str):
        """请求取消任务"""
        with self._lock:
            self._cancel_flags[task_id] = True
    
    def is_cancelled(self, task_id: str) -> bool:
        """检查任务是否已取消"""
        with self._lock:
            return self._cancel_flags.get(task_id, False)
    
    def clear_cancel(self, task_id: str):
        """清除取消标志"""
        with self._lock:
            self._cancel_flags.pop(task_id, None)
