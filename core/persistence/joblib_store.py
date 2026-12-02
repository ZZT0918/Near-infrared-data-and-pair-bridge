"""Joblib存储"""
import joblib
from pathlib import Path


class JoblibStore:
    @staticmethod
    def save(obj, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(obj, path)
    
    @staticmethod
    def load(path: str):
        return joblib.load(path)
