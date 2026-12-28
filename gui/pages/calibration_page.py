"""数据校正页面"""
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
                                QGroupBox, QFormLayout, QSpinBox,
                                QComboBox, QCheckBox, QTabWidget, QPushButton, QLabel)
from PySide6.QtCore import Qt, Signal
from gui.widgets.file_selector import FileSelector
from gui.widgets.log_text_edit import LogTextEdit
from gui.widgets.pandas_table_widget import PandasTableWidget
from gui.widgets.method_checklist import MethodChecklist
from gui.widgets.image_viewer import ImageViewer
from gui.widgets.wavelength_range_selector import WavelengthRangeSelector
from gui.widgets.preset_bar import PresetBar
from gui.controllers.calibration_controller import CalibrationController
from core.constants import (
    CALIBRATION_METHODS,
    CALIBRATION_METHOD_LABELS,
    IS_PAT_CV_FOLDS,
    IS_PAT_CV_REPEATS,
    IS_PAT_K_MAX,
    IS_PAT_K_MIN,
    PREPROCESSING_METHODS,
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

        # 右侧设置区
        settings_widget = QWidget()
        settings_layout = QVBoxLayout(settings_widget)
        settings_layout.setContentsMargins(0, 0, 0, 0)

        self.preset_bar = PresetBar()
        settings_layout.addWidget(self.preset_bar)

        cal_group = QGroupBox("校正设置")
        cf = QFormLayout(cal_group)

        self.pds_window_spin = QSpinBox()
        self.pds_window_spin.setRange(1, 20)
        self.pds_window_spin.setValue(5)
        cf.addRow("PDS半窗口:", self.pds_window_spin)

        self.cv_folds_spin = QSpinBox()
        self.cv_folds_spin.setRange(2, 20)
        self.cv_folds_spin.setValue(IS_PAT_CV_FOLDS)
        cf.addRow("CV折数:", self.cv_folds_spin)

        self.auto_k_check = QCheckBox(
            f"IS-PAT 自动选择 K ({IS_PAT_K_MIN}-{IS_PAT_K_MAX}，"
            f"{IS_PAT_CV_REPEATS} 次重复 CV)"
        )
        self.auto_k_check.setChecked(True)
        self.auto_k_check.setToolTip(
            "自动搜索 K=10-30，并按验证集分类准确率选择；"
            "同分时选择较小 K。"
        )
        self.cal_checklist.selection_changed.connect(
            self._sync_auto_k_control
        )
        self._sync_auto_k_control(self.cal_checklist.get_selected())
        cf.addRow("", self.auto_k_check)

        self.pca_comp_spin = QSpinBox()
        self.pca_comp_spin.setRange(1, 100)
        self.pca_comp_spin.setValue(20)
        self.pca_comp_spin.setToolTip(
            "IS-PAT 关闭自动选择时使用此 K；PCA-source、PCA-CORAL "
            "和 DS-PCR 始终使用此 K。"
        )
        cf.addRow("主成分数 K:", self.pca_comp_spin)

        self.topn_spin = QSpinBox()
        self.topn_spin.setRange(1, 50)
        self.topn_spin.setValue(10)
        cf.addRow("TopN保存:", self.topn_spin)

        # 数据分割设置
        self.external_test_spin = QSpinBox()
        self.external_test_spin.setRange(0, 100)
        self.external_test_spin.setValue(0)
        self.external_test_spin.setToolTip("每个类别分出x个样本作为外部测试集（不参与训练）")
        cf.addRow("外部测试集(x/类):", self.external_test_spin)

        self.calibration_spin = QSpinBox()
        self.calibration_spin.setRange(0, 100)
        self.calibration_spin.setValue(3)
        self.calibration_spin.setToolTip("每个类别选前y个样本用于校正（不参与训练）")
        cf.addRow("校正样本(y/类):", self.calibration_spin)

        self.auto_align_check = QCheckBox("自动波长对齐")
        self.auto_align_check.setChecked(True)
        cf.addRow("", self.auto_align_check)

        self.wavelength_range = WavelengthRangeSelector()
        cf.addRow("自定义波段:", self.wavelength_range)

        settings_layout.addWidget(cal_group)

        # 按钮
        self.start_btn = QPushButton("开始校正搜索")
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        self.send_btn = QPushButton("发送到预测页")
        self.send_btn.setEnabled(False)

        settings_layout.addWidget(self.start_btn)
        settings_layout.addWidget(self.stop_btn)
        settings_layout.addWidget(self.send_btn)
        settings_layout.addStretch()

        splitter.addWidget(settings_widget)
        main_layout.addWidget(splitter, 1)

        # 底部结果区
        self.result_tabs = QTabWidget()

        self.result_table = PandasTableWidget()
        self.result_tabs.addTab(self.result_table, "结果总表")

        self.ranking_viewer = ImageViewer()
        self.result_tabs.addTab(self.ranking_viewer, "方法对比图")

        self.cm_viewer = ImageViewer()
        self.result_tabs.addTab(self.cm_viewer, "混淆矩阵")

        self.log_edit = LogTextEdit()
        self.result_tabs.addTab(self.log_edit, "日志")

        main_layout.addWidget(self.result_tabs)

    def _sync_auto_k_control(self, selected_methods):
        self.auto_k_check.setEnabled("ispat" in (selected_methods or []))

    def set_from_training(self, config: dict):
        """从训练页接收配置"""
        if config.get("data_file"):
            self.source_selector.set_path(config["data_file"])
            self.controller._load_columns()
        self.controller.apply_config(config)
        self.log_edit.append_log("已接收训练配置", "INFO")
