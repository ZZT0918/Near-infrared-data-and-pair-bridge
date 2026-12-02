"""模型包扫描、快照与回滚。"""
import json
import shutil
from datetime import datetime
from pathlib import Path


class ModelPackageManager:
    """管理模型元数据、审阅状态和本地快照。"""

    STATE_ENTRIES = (
        "metadata.json",
        "manifest.json",
        "wavelength_aligner.joblib",
        "classifier.joblib",
        "preprocessor.joblib",
        "band_selector.joblib",
        "calibrator.joblib",
        "training_data.joblib",
        "review_corrections.joblib",
        "review_history.json",
        "domain_transfer",
    )
    SNAPSHOT_DIR = "model_backups"
    EXCLUDED_DIRS = {SNAPSHOT_DIR, "review_backups"}

    @classmethod
    def scan(cls, root):
        root = Path(root)
        if not root.exists():
            return []
        packages = []
        for metadata_path in root.rglob("metadata.json"):
            if any(
                directory in metadata_path.parts
                for directory in cls.EXCLUDED_DIRS
            ):
                continue
            model_dir = metadata_path.parent
            try:
                metadata = json.loads(
                    metadata_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError):
                continue
            packages.append({
                "path": str(model_dir),
                "name": model_dir.name,
                "model": metadata.get("model_name", ""),
                "created_at": metadata.get("created_at", ""),
                "accuracy": metadata.get("accuracy", 0),
                "composite": metadata.get("composite", 0),
                "n_wavelengths": metadata.get("n_wavelengths", 0),
                "class_labels": metadata.get("class_labels", []),
                "review_count": metadata.get("review_count", 0),
                "last_retrained_at": metadata.get("last_retrained_at", ""),
            })
        return sorted(
            packages,
            key=lambda item: (
                item.get("composite") or 0,
                item.get("created_at") or "",
            ),
            reverse=True,
        )

    @classmethod
    def create_snapshot(cls, model_dir):
        model_dir = Path(model_dir)
        snapshot_root = model_dir / cls.SNAPSHOT_DIR
        snapshot_root.mkdir(parents=True, exist_ok=True)
        target = snapshot_root / datetime.now().strftime(
            "snapshot_%Y%m%d_%H%M%S_%f"
        )
        target.mkdir(parents=True)
        for name in cls.STATE_ENTRIES:
            source = model_dir / name
            if source.is_dir():
                shutil.copytree(source, target / name)
            elif source.exists():
                shutil.copy2(source, target / name)
        return target

    @classmethod
    def list_snapshots(cls, model_dir):
        root = Path(model_dir) / cls.SNAPSHOT_DIR
        if not root.exists():
            return []
        return sorted(
            (path for path in root.iterdir() if path.is_dir()),
            key=lambda path: path.name,
            reverse=True,
        )

    @classmethod
    def restore_snapshot(cls, model_dir, snapshot_dir):
        model_dir = Path(model_dir)
        snapshot_dir = Path(snapshot_dir)
        if model_dir.resolve() not in snapshot_dir.resolve().parents:
            raise ValueError("快照目录不在当前模型包内")
        safety = cls.create_snapshot(model_dir)
        for name in cls.STATE_ENTRIES:
            current = model_dir / name
            source = snapshot_dir / name
            if current.is_dir():
                shutil.rmtree(current)
            elif current.exists():
                current.unlink()
            if source.is_dir():
                shutil.copytree(source, current)
            elif source.exists():
                shutil.copy2(source, current)
        return safety
