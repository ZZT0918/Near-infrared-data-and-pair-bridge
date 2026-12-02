"""模型包浏览、快照与回滚。"""
import os
from pathlib import Path

import pandas as pd
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt, Signal

from core.model_package_manager import ModelPackageManager
from gui.widgets.file_selector import FileSelector
from gui.widgets.pandas_table_widget import PandasTableWidget


class ModelManagerDialog(QDialog):
    """扫描模型目录并执行使用、快照和回滚操作。"""

    model_selected = Signal(str)

    def __init__(self, initial_root, parent=None):
        super().__init__(parent)
        self.setWindowTitle("模型包管理")
        self.resize(1100, 700)
        self.packages = []
        self.selected_model = ""

        layout = QVBoxLayout(self)
        root_row = QHBoxLayout()
        self.root_selector = FileSelector(
            "模型扫描目录", mode="directory"
        )
        self.root_selector.set_path(str(initial_root))
        self.scan_btn = QPushButton("扫描模型")
        root_row.addWidget(self.root_selector, 1)
        root_row.addWidget(self.scan_btn)
        layout.addLayout(root_row)

        splitter = QSplitter(Qt.Horizontal)
        self.table = PandasTableWidget()
        splitter.addWidget(self.table)
        detail_widget = QWidget()
        detail_layout = QVBoxLayout(detail_widget)
        detail_layout.setContentsMargins(0, 0, 0, 0)
        detail_layout.addWidget(QLabel("模型详情"))
        self.detail_text = QTextEdit()
        self.detail_text.setReadOnly(True)
        detail_layout.addWidget(self.detail_text)
        splitter.addWidget(detail_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        actions = QHBoxLayout()
        self.use_btn = QPushButton("使用选中模型")
        self.snapshot_btn = QPushButton("创建快照")
        self.restore_btn = QPushButton("回滚快照")
        self.open_btn = QPushButton("打开目录")
        actions.addWidget(self.use_btn)
        actions.addWidget(self.snapshot_btn)
        actions.addWidget(self.restore_btn)
        actions.addWidget(self.open_btn)
        actions.addStretch()
        layout.addLayout(actions)

        self.scan_btn.clicked.connect(self.scan)
        self.table.itemSelectionChanged.connect(self._show_details)
        self.table.itemDoubleClicked.connect(
            lambda _item: self._use_selected()
        )
        self.use_btn.clicked.connect(self._use_selected)
        self.snapshot_btn.clicked.connect(self._create_snapshot)
        self.restore_btn.clicked.connect(self._restore_snapshot)
        self.open_btn.clicked.connect(self._open_directory)
        self.scan()

    def scan(self):
        root = self.root_selector.get_path()
        self.packages = ModelPackageManager.scan(root)
        rows = [{
            "模型目录": item["path"],
            "模型": item["model"],
            "准确率": item["accuracy"],
            "Composite": item["composite"],
            "波段数": item["n_wavelengths"],
            "审阅数": item["review_count"],
            "创建时间": item["created_at"],
        } for item in self.packages]
        self.table.set_dataframe(pd.DataFrame(rows))

    def _selected_package(self):
        row = self.table.currentRow()
        if row < 0 or row >= len(self.packages):
            return None
        return self.packages[row]

    def _show_details(self):
        package = self._selected_package()
        if not package:
            self.detail_text.clear()
            return
        self.detail_text.setPlainText(
            f"路径: {package['path']}\n"
            f"模型: {package['model']}\n"
            f"创建时间: {package['created_at']}\n"
            f"Accuracy: {package['accuracy']}\n"
            f"Composite: {package['composite']}\n"
            f"类别: {', '.join(map(str, package['class_labels']))}\n"
            f"最近重训: {package['last_retrained_at'] or '-'}\n"
            f"审阅修订: {package['review_count']}\n"
        )

    def _use_selected(self):
        package = self._selected_package()
        if not package:
            QMessageBox.warning(self, "模型包管理", "请先选择模型")
            return
        self.selected_model = package["path"]
        self.model_selected.emit(self.selected_model)
        self.accept()

    def _create_snapshot(self):
        package = self._selected_package()
        if not package:
            return
        try:
            path = ModelPackageManager.create_snapshot(package["path"])
            QMessageBox.information(
                self, "快照完成", f"已创建模型快照:\n{path}"
            )
        except Exception as exc:
            QMessageBox.warning(self, "快照失败", str(exc))

    def _restore_snapshot(self):
        package = self._selected_package()
        if not package:
            return
        snapshots = ModelPackageManager.list_snapshots(package["path"])
        if not snapshots:
            QMessageBox.information(
                self, "回滚模型", "当前模型没有可用快照"
            )
            return
        names = [path.name for path in snapshots]
        name, accepted = QInputDialog.getItem(
            self, "回滚模型", "选择快照:", names, 0, False
        )
        if not accepted:
            return
        snapshot = snapshots[names.index(name)]
        answer = QMessageBox.question(
            self,
            "确认回滚",
            "回滚前会自动保存当前状态。是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return
        try:
            safety = ModelPackageManager.restore_snapshot(
                package["path"], snapshot
            )
            QMessageBox.information(
                self,
                "回滚完成",
                f"模型已恢复。\n回滚前状态保存在:\n{safety}",
            )
            self.scan()
        except Exception as exc:
            QMessageBox.warning(self, "回滚失败", str(exc))

    def _open_directory(self):
        package = self._selected_package()
        if not package:
            return
        path = package["path"]
        if os.name == "nt":
            os.startfile(path)
        else:
            os.system(f'xdg-open "{path}"')
