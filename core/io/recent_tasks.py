"""最近任务记录"""
import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class RecentTasks:
    """保存与加载最近任务记录"""
    
    def __init__(self, storage_dir: str):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.records_file = self.storage_dir / "recent_tasks.json"
        self.records: List[Dict] = []
        self._load()
    
    def _load(self):
        """加载记录"""
        if self.records_file.exists():
            try:
                with open(self.records_file, 'r', encoding='utf-8') as f:
                    self.records = json.load(f)
            except Exception:
                self.records = []
    
    def _save(self):
        """保存记录"""
        with open(self.records_file, 'w', encoding='utf-8') as f:
            json.dump(self.records, f, ensure_ascii=False, indent=2, default=str)
    
    def add(self, category: str, task_id: str, params: dict, output_dir: str):
        """添加任务记录"""
        record = {
            "category": category,
            "task_id": task_id,
            "timestamp": datetime.now().isoformat(),
            "params": params,
            "output_dir": output_dir
        }
        self.records.insert(0, record)
        # 只保留最近50条
        self.records = self.records[:50]
        self._save()
    
    def get_recent(self, category: str = None, limit: int = 10) -> List[Dict]:
        """获取最近任务"""
        if category:
            filtered = [r for r in self.records if r["category"] == category]
        else:
            filtered = self.records
        return filtered[:limit]
    
    def clear(self):
        """清空记录"""
        self.records = []
        self._save()
