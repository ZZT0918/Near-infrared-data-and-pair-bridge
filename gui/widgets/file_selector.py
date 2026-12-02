"""文件与目录选择组件"""
from pathlib import Path

from PySide6.QtWidgets import (QWidget, QHBoxLayout, QLineEdit, 
                                QPushButton, QFileDialog)
from PySide6.QtCore import QSettings, Signal
from gui.i18n import tr


class FileSelector(QWidget):
    """文件/目录选择器"""
    path_changed = Signal(str)
    
    def __init__(self, label="", mode="directory", filters="", parent=None):
        super().__init__(parent)
        self.mode = mode
        self.filters = filters
        self.settings = QSettings(
            "HyperSpec NIR Lab", "HyperSpec_NIR_System"
        )
        self.setAcceptDrops(True)
        
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        
        self.line_edit = QLineEdit()
        self.line_edit.setPlaceholderText(label or "选择路径...")
        self.line_edit.setAcceptDrops(False)
        layout.addWidget(self.line_edit)
        
        self.browse_btn = QPushButton("浏览")
        self.browse_btn.setFixedWidth(60)
        self.browse_btn.clicked.connect(self._browse)
        layout.addWidget(self.browse_btn)
    
    def _browse(self):
        start_dir = self.settings.value(
            f"paths/{self.mode}", str(Path.home())
        )
        if self.mode == "directory":
            path = QFileDialog.getExistingDirectory(
                self, tr("选择目录"), start_dir
            )
        elif self.mode == "open":
            path, _ = QFileDialog.getOpenFileName(
                self, tr("选择文件"), start_dir, tr(self.filters)
            )
        elif self.mode == "save":
            path, _ = QFileDialog.getSaveFileName(
                self, tr("保存文件"), start_dir, tr(self.filters)
            )
        else:
            path = QFileDialog.getExistingDirectory(
                self, tr("选择目录"), start_dir
            )
        
        if path:
            self.line_edit.setText(path)
            self._remember_path(path)
            self.path_changed.emit(path)

    def _remember_path(self, path):
        target = Path(path)
        directory = target if target.is_dir() else target.parent
        self.settings.setValue(f"paths/{self.mode}", str(directory))

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dropEvent(self, event):
        urls = event.mimeData().urls()
        if not urls:
            event.ignore()
            return
        path = Path(urls[0].toLocalFile())
        if self.mode == "directory" and not path.is_dir():
            event.ignore()
            return
        if self.mode in {"open", "save"} and not path.exists():
            event.ignore()
            return
        self.line_edit.setText(str(path))
        self._remember_path(str(path))
        self.path_changed.emit(str(path))
        event.acceptProposedAction()
    
    def get_path(self) -> str:
        return self.line_edit.text().strip()
    
    def set_path(self, path: str):
        self.line_edit.setText(path)
