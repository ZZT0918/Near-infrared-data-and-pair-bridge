"""五阶段分析流程向导。"""
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
)
from gui.i18n import retranslate_widget


class WorkflowWizardDialog(QDialog):
    """显示处理流程、完成状态并跳转到对应页面。"""

    page_requested = Signal(int)

    STEPS = [
        ("数据提取", "扫描高光谱图像，完成分割、编号并输出光谱表。"),
        ("模型训练", "加载光谱表，选择预处理、波段和模型组合。"),
        ("数据校正", "比较多仪器迁移方法并生成跨仪器模型。"),
        ("训练校正包", "训练独立的 B→A 校正包，供新仪器数据使用。"),
        ("模型判断", "查看、审阅或批量快速判断新数据。"),
    ]

    def __init__(self, statuses=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("分析流程向导")
        self.resize(680, 480)
        self.statuses = list(statuses or [False] * len(self.STEPS))

        layout = QVBoxLayout(self)
        title = QLabel("分析流程")
        title.setStyleSheet("font-size: 17px; font-weight: 600;")
        layout.addWidget(title)

        self.step_list = QListWidget()
        for index, (name, description) in enumerate(self.STEPS):
            item = QListWidgetItem()
            item.setData(Qt.UserRole, index)
            self.step_list.addItem(item)
        layout.addWidget(self.step_list, 1)

        self.detail_label = QLabel()
        self.detail_label.setWordWrap(True)
        self.detail_label.setMinimumHeight(70)
        layout.addWidget(self.detail_label)

        buttons = QHBoxLayout()
        self.open_btn = QPushButton("进入当前步骤")
        self.close_btn = QPushButton("关闭")
        buttons.addStretch()
        buttons.addWidget(self.open_btn)
        buttons.addWidget(self.close_btn)
        layout.addLayout(buttons)

        self.step_list.currentRowChanged.connect(self._update_details)
        self.open_btn.clicked.connect(self._open_current)
        self.close_btn.clicked.connect(self.accept)
        self._refresh_items()
        self.step_list.setCurrentRow(0)

    def set_statuses(self, statuses):
        self.statuses = list(statuses)
        self._refresh_items()

    def _refresh_items(self):
        for index, (name, _description) in enumerate(self.STEPS):
            done = bool(
                self.statuses[index] if index < len(self.statuses) else False
            )
            item = self.step_list.item(index)
            item.setText(
                f"{index + 1}. {name}    {'已完成' if done else '待完成'}"
            )
        retranslate_widget(self.step_list)

    def _update_details(self, index):
        if index < 0 or index >= len(self.STEPS):
            self.detail_label.clear()
            return
        name, description = self.STEPS[index]
        done = bool(
            self.statuses[index] if index < len(self.statuses) else False
        )
        self.detail_label.setText(
            f"{name}\n{description}\n当前状态："
            f"{'已有可用结果' if done else '尚未完成'}"
        )
        retranslate_widget(self.detail_label)

    def retranslate_language(self):
        self._refresh_items()
        self._update_details(self.step_list.currentRow())

    def _open_current(self):
        index = self.step_list.currentRow()
        if index >= 0:
            self.page_requested.emit(index)
