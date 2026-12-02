"""方法多选列表"""
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout,
                                QListWidget, QListWidgetItem, QPushButton)
from PySide6.QtCore import Qt, Signal
from typing import List


class MethodChecklist(QWidget):
    """方法多选列表，支持全选、清空、推荐"""
    selection_changed = Signal(list)
    
    def __init__(self, title="", methods=None, parent=None, label_map=None):
        super().__init__(parent)
        self.label_map = dict(label_map or {})
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        
        # 按钮区
        btn_layout = QHBoxLayout()
        btn_layout.setSpacing(2)
        
        select_all_btn = QPushButton("全选")
        select_all_btn.setFixedHeight(22)
        select_all_btn.clicked.connect(self._select_all)
        btn_layout.addWidget(select_all_btn)
        
        clear_btn = QPushButton("清空")
        clear_btn.setFixedHeight(22)
        clear_btn.clicked.connect(self._clear_all)
        btn_layout.addWidget(clear_btn)
        
        recommend_btn = QPushButton("推荐")
        recommend_btn.setFixedHeight(22)
        recommend_btn.clicked.connect(self._select_recommended)
        btn_layout.addWidget(recommend_btn)
        
        layout.addLayout(btn_layout)
        
        # 列表
        self.list_widget = QListWidget()
        self.list_widget.setMinimumHeight(80)
        layout.addWidget(self.list_widget)
        
        if methods:
            self.set_methods(methods)
        
        self.list_widget.itemChanged.connect(self._on_changed)
    
    def set_methods(self, methods: List[str]):
        """设置方法列表"""
        self.list_widget.clear()
        for method in methods:
            item = QListWidgetItem(self.label_map.get(method, method))
            item.setData(Qt.UserRole, method)
            item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Unchecked)
            self.list_widget.addItem(item)

    def set_selected(self, methods):
        """按名称设置勾选状态，忽略不存在的旧 preset 方法。"""
        selected = {str(method) for method in (methods or [])}
        self.list_widget.blockSignals(True)
        try:
            for index in range(self.list_widget.count()):
                item = self.list_widget.item(index)
                method = item.data(Qt.UserRole) or item.text()
                item.setCheckState(
                    Qt.Checked if method in selected else Qt.Unchecked
                )
        finally:
            self.list_widget.blockSignals(False)
        self.selection_changed.emit(self.get_selected())
    
    def get_selected(self) -> List[str]:
        """获取已选方法"""
        selected = []
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if item.checkState() == Qt.Checked:
                selected.append(item.data(Qt.UserRole) or item.text())
        return selected
    
    def _select_all(self):
        for i in range(self.list_widget.count()):
            self.list_widget.item(i).setCheckState(Qt.Checked)
    
    def _clear_all(self):
        for i in range(self.list_widget.count()):
            self.list_widget.item(i).setCheckState(Qt.Unchecked)
    
    def _select_recommended(self):
        """选择推荐的方法"""
        recommended = {"none", "SNV", "MSC", "SG1", "SNV+SG1",
                      "full_band", "variance", "rf_importance", "pls_vip",
                      "SVM_RBF", "RandomForest", "PLS-DA", "KNN",
                      "mean_std", "coral", "pds"}
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            method = item.data(Qt.UserRole) or item.text()
            if method in recommended:
                item.setCheckState(Qt.Checked)
            else:
                item.setCheckState(Qt.Unchecked)
    
    def add_method(self, method: str, checked: bool = False):
        """添加单个方法到列表"""
        # 检查是否已存在
        for i in range(self.list_widget.count()):
            item = self.list_widget.item(i)
            if (item.data(Qt.UserRole) or item.text()) == method:
                if checked:
                    item.setCheckState(Qt.Checked)
                return
        item = QListWidgetItem(self.label_map.get(method, method))
        item.setData(Qt.UserRole, method)
        item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
        item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
        self.list_widget.addItem(item)

    def _on_changed(self):
        self.selection_changed.emit(self.get_selected())
