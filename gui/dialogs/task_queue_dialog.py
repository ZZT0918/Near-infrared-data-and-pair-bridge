"""持久化任务队列管理窗口。"""
import pandas as pd
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from gui.widgets.pandas_table_widget import PandasTableWidget


class TaskQueueDialog(QDialog):
    """添加当前页面配置，并按顺序执行待处理任务。"""

    add_current_requested = Signal()
    run_next_requested = Signal()
    cancel_requested = Signal()

    STATUS_TEXT = {
        "pending": "待执行",
        "running": "执行中",
        "completed": "已完成",
        "failed": "失败",
        "cancelled": "已取消",
    }

    def __init__(self, store, parent=None):
        super().__init__(parent)
        self.store = store
        self.setWindowTitle("任务队列")
        self.resize(980, 560)
        self._visible_tasks = []

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("后台任务按队列顺序执行"))
        self.table = PandasTableWidget()
        layout.addWidget(self.table, 1)

        buttons = QHBoxLayout()
        self.add_btn = QPushButton("添加当前页面")
        self.run_btn = QPushButton("开始执行队列")
        self.cancel_btn = QPushButton("取消当前任务")
        self.retry_btn = QPushButton("失败重试")
        self.remove_btn = QPushButton("删除")
        self.clear_btn = QPushButton("清理已结束")
        self.close_btn = QPushButton("关闭")
        buttons.addWidget(self.add_btn)
        buttons.addWidget(self.run_btn)
        buttons.addWidget(self.cancel_btn)
        buttons.addWidget(self.retry_btn)
        buttons.addWidget(self.remove_btn)
        buttons.addWidget(self.clear_btn)
        buttons.addStretch()
        buttons.addWidget(self.close_btn)
        layout.addLayout(buttons)

        self.add_btn.clicked.connect(self.add_current_requested)
        self.run_btn.clicked.connect(self.run_next_requested)
        self.cancel_btn.clicked.connect(self.cancel_requested)
        self.retry_btn.clicked.connect(self._retry_selected)
        self.remove_btn.clicked.connect(self._remove_selected)
        self.clear_btn.clicked.connect(self._clear_finished)
        self.close_btn.clicked.connect(self.close)
        self.refresh()

    def refresh(self):
        tasks = self.store.tasks()
        self._visible_tasks = tasks
        rows = [{
            "名称": task.get("name", ""),
            "阶段": task.get("stage", ""),
            "状态": self.STATUS_TEXT.get(
                task.get("status", ""), task.get("status", "")
            ),
            "创建时间": task.get("created_at", ""),
            "更新时间": task.get("updated_at", ""),
            "说明": task.get("message", ""),
        } for task in tasks]
        dataframe = pd.DataFrame(rows)
        self.table.set_dataframe(dataframe, max_rows=1000)
        has_running = any(
            task.get("status") == "running" for task in tasks
        )
        has_pending = any(
            task.get("status") == "pending" for task in tasks
        )
        self.run_btn.setEnabled(has_pending and not has_running)
        self.cancel_btn.setEnabled(has_running)

    def _selected_task(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self._visible_tasks):
            return None
        return self._visible_tasks[row]

    def _retry_selected(self):
        task = self._selected_task()
        if task is None:
            return
        if task.get("status") not in {"failed", "cancelled"}:
            QMessageBox.information(
                self, "任务队列", "只有失败或已取消的任务可以重试。"
            )
            return
        self.store.retry(task["id"])
        self.refresh()

    def _remove_selected(self):
        task = self._selected_task()
        if task is None:
            return
        try:
            self.store.remove(task["id"])
        except ValueError as exc:
            QMessageBox.warning(self, "任务队列", str(exc))
            return
        self.refresh()

    def _clear_finished(self):
        self.store.clear_finished()
        self.refresh()
