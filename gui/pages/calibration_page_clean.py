"""数据校正页面"""
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
                                QGroupBox, QFormLayout, QSpinBox, QDoubleSpinBox,
                                QComboBox, QCheckBox, QTabWidget, QPushButton, QLabel)
from PySide6.QtCore import Qt, Signal
from gui.widgets.file_selector import FileSelector
from gui.widgets.log_text_edit import LogTextEdit
from gui.widgets.pandas_table_widget import PandasTableWidget
from gui.widgets.method_checklist import MethodChecklist
from gui.widgets.image_viewer import ImageViewer
from gui.controllers.calibration_controller import CalibrationController
from core.constants import (
    CALIBRATION_METHODS,
    CALIBRATION_METHOD_LABELS,
    PREPROCESSING_METHODS,
    SELECTION_METHODS,
    MODEL_NAMES,
)


class CalibrationPage(QWidget):
    """数据校正页面"""
    send_to_prediction = Signal(str, str)

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._setup_ui()
        self.controller = CalibrationController(self, ctx)

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(4)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # 顶部输入区
        input_group = QGroupBox("数据输入")
        input_layout = QFormLayout(input_group)

        self.source_selector = FileSelector("源域数据", mode="open", filters="表格 (*.xlsx *.csv)")
        input_layout.addRow("源域数据:", self.source_selector)

        self.target1_selector = FileSelector("目标域数据1", mode="open", filters="表格 (*.xlsx *.csv)")
        input_layout.addRow("目标域1:", self.target1_selector)

        self.target2_selector = FileSelector("目标域数据2", mode="open", filters="表格 (*.xlsx *.csv)")
        input_layout.addRow("目标域2:", self.target2_selector)

        self.output_selector = FileSelector("输出目录", mode="directory")
        input_layout.addRow("输出目录:", self.output_selector)

        col_layout = QHBoxLayout()
        self.label_col_combo = QComboBox()
        col_layout.addWidget(QLabel("标签列:"))
        col_layout.addWidget(self.label_col_combo)
        self.load_btn = QPushButton("加载表头")
        col_layout.addWidget(self.load_btn)
        input_layout.addRow("列设置:", col_layout)

        main_layout.addWidget(input_group)

        # 中间区域
        splitter = QSplitter(Qt.Horizontal)

        # 左侧方法区
        methods_widget = QWidget()
        methods_layout = QVBoxLayout(methods_widget)
        methods_layout.setContentsMargins(0, 0, 0, 0)

        self.cal_checklist = MethodChecklist(
            "迁移方法",
            CALIBRATION_METHODS,
            label_map=CALIBRATION_METHOD_LABELS,
        )
        methods_layout.addWidget(QLabel("迁移方法:"))
        methods_layout.addWidget(self.cal_checklist)

        self.prep_checklist = MethodChecklist("预处理", PREPROCESSING_METHODS)
        methods_layout.addWidget(QLabel("预处理:"))
        methods_layout.addWidget(self.prep_checklist)

        self.model_checklist = MethodChecklist("模型", MODEL_NAMES)
        methods_layout.addWidget(QLabel("模型:"))
        methods_layout.addWidget(self.model_checklist)

        splitter.addWidget(methods_widget)
