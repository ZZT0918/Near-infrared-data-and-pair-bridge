"""用户工作区数据：参数预设、最近项目和最近路径。"""
import json
from datetime import datetime
from pathlib import Path


class WorkspaceStore:
    """以单个 JSON 文件保存可跨会话复用的工作区状态。"""

    def __init__(self, storage_dir):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.storage_dir / "workspace.json"
        self.data = {
            "version": 1,
            "presets": {},
            "recent_projects": [],
            "recent_paths": {},
        }
        self.load()

    def load(self):
        if not self.path.exists():
            return self.data
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                self.data.update(loaded)
        except (OSError, ValueError):
            pass
        return self.data

    def save(self):
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        temp.replace(self.path)

    def list_presets(self, stage: str):
        return sorted((self.data.get("presets", {}).get(stage) or {}).keys())

    def get_preset(self, stage: str, name: str):
        return (
            self.data.get("presets", {})
            .get(stage, {})
            .get(name)
        )

    def save_preset(self, stage: str, name: str, config: dict):
        name = str(name).strip()
        if not name:
            raise ValueError("预设名称不能为空")
        presets = self.data.setdefault("presets", {})
        stage_presets = presets.setdefault(stage, {})
        stage_presets[name] = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "config": config,
        }
        self.save()

    def delete_preset(self, stage: str, name: str):
        stage_presets = self.data.get("presets", {}).get(stage, {})
        if name in stage_presets:
            del stage_presets[name]
            self.save()

    def remember_path(self, category: str, path: str):
        if not path:
            return
        paths = self.data.setdefault("recent_paths", {})
        values = [
            str(path),
            *[item for item in paths.get(category, []) if item != str(path)],
        ]
        paths[category] = values[:15]
        self.save()

    def recent_paths(self, category: str):
        return list(
            self.data.get("recent_paths", {}).get(category, [])
        )

    def add_recent_project(self, project_path: str, name: str = ""):
        project_path = str(Path(project_path).resolve())
        records = [
            item for item in self.data.get("recent_projects", [])
            if item.get("path") != project_path
        ]
        records.insert(0, {
            "path": project_path,
            "name": name or Path(project_path).stem,
            "opened_at": datetime.now().isoformat(timespec="seconds"),
        })
        self.data["recent_projects"] = records[:20]
        self.save()

    def recent_projects(self):
        return list(self.data.get("recent_projects", []))
