"""训练校正包页面

输入仪器 A(源域) 与 B(目标域) 两台仪器数据，训练一个 B→A 的校正包。
校正方法与「模型校正」一致，可勾选 IS-PAT 逐行配对，可保存校正包。
"""
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QSplitter,
                                QGroupBox, QFormLayout, QSpinBox, QComboBox,
                                QCheckBox, QTabWidget, QPushButton, QLabel)
from PySide6.QtCore import Qt, Signal
from gui.widgets.file_selector import FileSelector
from gui.widgets.log_text_edit import LogTextEdit
from gui.widgets.pandas_table_widget import PandasTableWidget
from gui.widgets.wavelength_range_selector import WavelengthRangeSelector
from gui.widgets.preset_bar import PresetBar
from gui.controllers.calibration_package_controller import CalibrationPackageController
from core.constants import (
    CALIBRATION_METHODS,
    CALIBRATION_METHOD_LABELS,
    IS_PAT_CV_FOLDS,
    IS_PAT_CV_REPEATS,
    IS_PAT_K_MAX,
    IS_PAT_K_MIN,
)


class CalibrationPackagePage(QWidget):
    """训练校正包页面"""
    send_to_prediction = Signal(str)  # 校正包目录

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._setup_ui()
        self.controller = CalibrationPackageController(self, ctx)

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(4)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # ---- 顶部数据输入区 ----
        input_group = QGroupBox("数据输入 (A=源域, B=目标域；训练 B→A 校正包)")
        input_layout = QFormLayout(input_group)

        self.source_selector = FileSelector("仪器A 源域数据", mode="open",
                                            filters="表格 (*.xlsx *.csv)")
        input_layout.addRow("仪器A(源域):", self.source_selector)

        self.target_selector = FileSelector("仪器B 目标域数据", mode="open",
                                            filters="表格 (*.xlsx *.csv)")
        input_layout.addRow("仪器B(目标域):", self.target_selector)

        self.output_selector = FileSelector("输出目录", mode="directory")
        input_layout.addRow("输出目录:", self.output_selector)

        main_layout.addWidget(input_group)

        # ---- 中间区域 ----
        splitter = QSplitter(Qt.Horizontal)

        # 左侧：校正设置
        settings_widget = QWidget()
        settings_layout = QVBoxLayout(settings_widget)
        settings_layout.setContentsMargins(0, 0, 0, 0)

        self.preset_bar = PresetBar()
        settings_layout.addWidget(self.preset_bar)

        method_group = QGroupBox("校正设置")
        mf = QFormLayout(method_group)

        self.method_combo = QComboBox()
        for method in CALIBRATION_METHODS:
            self.method_combo.addItem(
                CALIBRATION_METHOD_LABELS.get(method, method), method
            )
        # 默认选一个常用的有效方法
        idx = self.method_combo.findData("mean_std")
        if idx >= 0:
            self.method_combo.setCurrentIndex(idx)
        mf.addRow("校正方法:", self.method_combo)

        self.paired_check = QCheckBox("IS-PAT 逐行配对 (A、B 每行一一对应)")
        mf.addRow("", self.paired_check)

        self.auto_k_check = QCheckBox(
            f"IS-PAT 自动选择 K ({IS_PAT_K_MIN}-{IS_PAT_K_MAX}，"
            f"{IS_PAT_CV_REPEATS} 次重复 CV)"
        )
        self.auto_k_check.setChecked(True)
        self.auto_k_check.setToolTip(
            "配对样本上自动搜索 K=10-30；同分时选择较小 K。"
            "模型校正流程按验证集分类准确率选 K；独立校正包按重构 RMSE 选 K。"
        )
        mf.addRow("", self.auto_k_check)

        self.pca_comp_spin = QSpinBox()
        self.pca_comp_spin.setRange(1, 100)
        self.pca_comp_spin.setValue(20)
        mf.addRow("主成分数 K:", self.pca_comp_spin)
        self.auto_k_check.toggled.connect(
            self._sync_k_controls
        )
        self.paired_check.toggled.connect(self._sync_k_controls)
        self.method_combo.currentIndexChanged.connect(
            self._sync_k_controls
        )
        self._sync_k_controls()

        self.pds_window_spin = QSpinBox()
        self.pds_window_spin.setRange(1, 20)
        self.pds_window_spin.setValue(5)
        mf.addRow("PDS窗口:", self.pds_window_spin)

        self.cv_folds_spin = QSpinBox()
        self.cv_folds_spin.setRange(2, 20)
        self.cv_folds_spin.setValue(IS_PAT_CV_FOLDS)
        self.cv_folds_spin.setToolTip(
            "IS-PAT 自动 K、岭正则DS与DS-PCR仅使用配对校正样本选择超参数；"
            f"IS-PAT 自动 K 重复 {IS_PAT_CV_REPEATS} 次。"
        )
        mf.addRow("选参CV折数:", self.cv_folds_spin)

        self.wavelength_range = WavelengthRangeSelector()
        mf.addRow("自定义波段:", self.wavelength_range)

        settings_layout.addWidget(method_group)

        # 说明
        hint = QLabel(
            "说明：\n"
            "· 校正方法与「模型校正」使用同一套算法。\n"
            "· A、B 波长可不同，将自动把 B 插值到 A 的波长轴。\n"
            "· 勾选逐行配对时，A、B 前 N 行按同一样品一一对应做监督校正\n"
            "  (对 IS-PAT、DS、岭正则DS、DS-PCR 等配对方法生效)。\n"
            "· IS-PAT 默认在 K=10-30 上执行 5×5 重复交叉验证，同分取较小 K。\n"
            "· 岭正则DS选择正则强度，DS-PCR选择主成分数；两者均只使用\n"
            "  当前配对校正样本完成交叉验证，独立测试数据不参与选参。\n"
            "· 保存的校正包可在「模型判断」页加载：先把待判断数据迁移到\n"
            "  源域 A，再进行模型判断。"
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #555; font-size: 12px;")
        settings_layout.addWidget(hint)

        # 按钮
        self.start_btn = QPushButton("开始训练校正包")
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        self.send_btn = QPushButton("发送到模型判断页")
        self.send_btn.setEnabled(False)

        settings_layout.addWidget(self.start_btn)
        settings_layout.addWidget(self.stop_btn)
        settings_layout.addWidget(self.send_btn)
        settings_layout.addStretch()

        splitter.addWidget(settings_widget)

        # 右侧：结果表
        result_widget = QWidget()
        result_layout = QVBoxLayout(result_widget)
        result_layout.setContentsMargins(0, 0, 0, 0)
        result_layout.addWidget(QLabel("校正包摘要:"))
        self.summary_table = PandasTableWidget()
        result_layout.addWidget(self.summary_table)
        splitter.addWidget(result_widget)

        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)

        main_layout.addWidget(splitter, 1)

        # ---- 底部日志 ----
        self.result_tabs = QTabWidget()
        self.log_edit = LogTextEdit()
        self.result_tabs.addTab(self.log_edit, "日志")
        main_layout.addWidget(self.result_tabs)

    def _sync_k_controls(self, *_args):
        """仅在 IS-PAT 配对自动选 K 时禁用固定 K 输入。"""
        is_ispat = self.method_combo.currentData() == "ispat"
        self.auto_k_check.setEnabled(is_ispat)
        auto_k_active = (
            is_ispat
            and self.paired_check.isChecked()
            and self.auto_k_check.isChecked()
        )
        self.pca_comp_spin.setEnabled(not auto_k_active)

    # ------------------------------------------------------------------
    def set_from_calibration(self, source_file: str = "", target_file: str = ""):
        """从其它页面接收输入路径（预留联动接口）"""
        if source_file:
            self.source_selector.set_path(source_file)
        if target_file:
            self.target_selector.set_path(target_file)
        self.log_edit.append_log("已接收数据输入路径", "INFO")
