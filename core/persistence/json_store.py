"""JSON存储"""
import json
from pathlib import Path


class JsonStore:
    @staticmethod
    def save(data: dict, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
    
    @staticmethod
    def load(path: str) -> dict:
        with open(path, 'r', encoding='utf-8') as f:
            return json.load(f)
