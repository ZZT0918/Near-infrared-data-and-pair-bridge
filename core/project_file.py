"""轻量项目文件读写。"""
import json
from datetime import datetime
from pathlib import Path


PROJECT_SUFFIX = ".hsproj"


def save_project(path, state: dict):
    path = Path(path)
    if path.suffix.lower() != PROJECT_SUFFIX:
        path = path.with_suffix(PROJECT_SUFFIX)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": "HyperSpec-NIR-Project",
        "version": 1,
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "state": state,
    }
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    return path


def load_project(path):
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("format") != "HyperSpec-NIR-Project":
        raise ValueError("不是有效的 HyperSpec NIR 项目文件")
    return payload.get("state") or {}
