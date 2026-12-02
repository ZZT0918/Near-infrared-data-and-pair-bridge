"""包清单结构"""
from dataclasses import dataclass, field, asdict
from typing import Dict, List
import json
from pathlib import Path


@dataclass
class PackageManifest:
    package_type: str = ""  # "model", "calibration", "pipeline"
    version: str = "1.0"
    task_id: str = ""
    model_name: str = ""
    preprocessing: str = ""
    selection: str = ""
    calibration: str = ""
    class_labels: List[str] = field(default_factory=list)
    wavelengths: List[float] = field(default_factory=list)
    metrics: Dict[str, float] = field(default_factory=dict)
    files: List[str] = field(default_factory=list)
    review_count: int = 0
    last_reviewed_at: str = ""
    last_retrained_at: str = ""
    
    def save(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(asdict(self), f, ensure_ascii=False, indent=2, default=str)
    
    @classmethod
    def load(cls, path: str) -> "PackageManifest":
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})
