"""模型包/校正包管理"""
import shutil
import json
from pathlib import Path
from typing import Optional
import joblib
import logging

from .manifest import PackageManifest
from core.pipeline.full_pipeline import FullPipeline

logger = logging.getLogger(__name__)


class PackageManager:
    """打包与解包pipeline"""
    
    @staticmethod
    def pack_pipeline(pipeline: FullPipeline, output_path: str,
                     manifest: PackageManifest = None):
        """打包完整pipeline"""
        out = Path(output_path)
        out.mkdir(parents=True, exist_ok=True)
        
        pipeline.save(out)
        
        if manifest:
            manifest.files = [f.name for f in out.iterdir() if f.is_file()]
            manifest.save(str(out / "manifest.json"))
    
    @staticmethod
    def unpack_pipeline(package_path: str) -> Optional[FullPipeline]:
        """解包pipeline"""
        path = Path(package_path)
        if path.is_dir():
            return FullPipeline.load(path)
        return None
    
    @staticmethod
    def load_manifest(package_path: str) -> Optional[PackageManifest]:
        """加载包清单"""
        manifest_path = Path(package_path) / "manifest.json"
        if manifest_path.exists():
            return PackageManifest.load(str(manifest_path))
        
        # 尝试从metadata加载
        meta_path = Path(package_path) / "metadata.json"
        if meta_path.exists():
            with open(meta_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            manifest = PackageManifest()
            manifest.model_name = data.get("model_name", "")
            manifest.preprocessing = data.get("preprocessing_name", "")
            manifest.selection = data.get("selection_name", "")
            manifest.class_labels = data.get("class_labels", [])
            manifest.wavelengths = data.get("wavelengths", [])
            manifest.metrics = {
                "accuracy": data.get("accuracy", 0),
                "composite": data.get("composite", 0)
            }
            manifest.review_count = data.get("review_count", 0)
            manifest.last_reviewed_at = data.get("last_reviewed_at", "")
            manifest.last_retrained_at = data.get("last_retrained_at", "")
            return manifest
        return None
