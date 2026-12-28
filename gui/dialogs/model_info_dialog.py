"""模型信息对话框"""
from PySide6.QtWidgets import (QDialog, QVBoxLayout, QFormLayout, 
                                QLabel, QPushButton, QGroupBox)
from PySide6.QtCore import Qt
from core.constants import calibration_method_label


class ModelInfoDialog(QDialog):
    """显示模型详细信息"""
    
    def __init__(self, metadata: dict = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("模型信息")
        self.setMinimumWidth(400)
        
        layout = QVBoxLayout(self)
        
        group = QGroupBox("模型详情")
        form = QFormLayout(group)
        
        if metadata:
            fields = [
                ("模型名称", metadata.get("model_name", "-")),
                ("预处理方法", metadata.get("preprocessing_name", "-")),
                ("波段筛选", metadata.get("selection_name", "-")),
                (
                    "校正方法",
                    calibration_method_label(
                        metadata.get("calibration_name", "-")
                    ),
                ),
                ("波长轴长度", str(metadata.get("n_wavelengths", "-"))),
                ("选定波段数", str(metadata.get("n_selected_bands", "-"))),
                ("类别列表", str(metadata.get("class_labels", []))),
                ("Accuracy", f"{metadata.get('accuracy', 0):.4f}"),
                ("Composite", f"{metadata.get('composite', 0):.4f}"),
                ("任务ID", metadata.get("task_id", "-")),
                ("创建时间", metadata.get("created_at", "-")),
            ]
            for label, value in fields:
                form.addRow(label + ":", QLabel(str(value)))
        
        layout.addWidget(group)
        
        btn = QPushButton("关闭")
        btn.clicked.connect(self.accept)
        layout.addWidget(btn, alignment=Qt.AlignCenter)
