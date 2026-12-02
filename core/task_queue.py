"""可持久化的后台任务队列。"""
import json
import uuid
from datetime import datetime
from pathlib import Path


class TaskQueueStore:
    """保存任务配置与状态，支持失败重试和中断恢复。"""

    ACTIVE_STATUSES = {"pending", "running"}
    FINAL_STATUSES = {"completed", "failed", "cancelled"}

    def __init__(self, storage_dir):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.storage_dir / "task_queue.json"
        self.data = {"version": 1, "tasks": []}
        self.load()
        self._recover_interrupted()

    def load(self):
        if not self.path.exists():
            return self.data
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(
                payload.get("tasks"), list
            ):
                self.data = payload
        except (OSError, ValueError):
            pass
        return self.data

    def save(self):
        temp = self.path.with_suffix(".tmp")
        temp.write_text(
            json.dumps(self.data, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        temp.replace(self.path)

    def _recover_interrupted(self):
        changed = False
        for task in self.data.get("tasks", []):
            if task.get("status") == "running":
                task["status"] = "pending"
                task["message"] = "上次退出时未完成，已恢复为待执行"
                task["updated_at"] = self._now()
                changed = True
        if changed:
            self.save()

    @staticmethod
    def _now():
        return datetime.now().isoformat(timespec="seconds")

    def add_task(self, name, stage, config, output_dir=""):
        task = {
            "id": uuid.uuid4().hex,
            "name": str(name).strip() or stage,
            "stage": stage,
            "config": config or {},
            "output_dir": str(output_dir or ""),
            "status": "pending",
            "message": "",
            "created_at": self._now(),
            "updated_at": self._now(),
            "started_at": "",
            "finished_at": "",
        }
        self.data.setdefault("tasks", []).append(task)
        self.save()
        return task

    def tasks(self, statuses=None):
        records = list(self.data.get("tasks", []))
        if statuses is None:
            return records
        allowed = set(statuses)
        return [
            task for task in records if task.get("status") in allowed
        ]

    def get(self, task_id):
        return next(
            (
                task for task in self.data.get("tasks", [])
                if task.get("id") == task_id
            ),
            None,
        )

    def update(self, task_id, **changes):
        task = self.get(task_id)
        if task is None:
            raise KeyError(f"任务不存在: {task_id}")
        task.update(changes)
        task["updated_at"] = self._now()
        self.save()
        return task

    def mark_running(self, task_id):
        return self.update(
            task_id,
            status="running",
            message="正在执行",
            started_at=self._now(),
        )

    def mark_completed(self, task_id, message=""):
        return self.update(
            task_id,
            status="completed",
            message=message or "执行完成",
            finished_at=self._now(),
        )

    def mark_failed(self, task_id, message):
        return self.update(
            task_id,
            status="failed",
            message=str(message),
            finished_at=self._now(),
        )

    def mark_cancelled(self, task_id, message="用户取消"):
        return self.update(
            task_id,
            status="cancelled",
            message=str(message),
            finished_at=self._now(),
        )

    def retry(self, task_id):
        task = self.update(
            task_id,
            status="pending",
            message="等待重试",
            started_at="",
            finished_at="",
        )
        return task

    def remove(self, task_id):
        task = self.get(task_id)
        if task and task.get("status") == "running":
            raise ValueError("正在执行的任务不能删除")
        self.data["tasks"] = [
            item for item in self.data.get("tasks", [])
            if item.get("id") != task_id
        ]
        self.save()

    def clear_finished(self):
        self.data["tasks"] = [
            task for task in self.data.get("tasks", [])
            if task.get("status") not in self.FINAL_STATUSES
        ]
        self.save()

    def next_pending(self):
        tasks = self.tasks({"pending"})
        return tasks[0] if tasks else None
