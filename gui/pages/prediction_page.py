"""模型判断页面"""
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
                                QGroupBox, QFormLayout, QSpinBox, QComboBox,
                                QCheckBox, QTabWidget, QPushButton, QLabel,
                                QTextEdit, QTabBar, QStackedWidget,
                                QDoubleSpinBox)
from PySide6.QtCore import Qt, Signal
from gui.widgets.file_selector import FileSelector
from gui.widgets.log_text_edit import LogTextEdit
from gui.widgets.pandas_table_widget import PandasTableWidget
from gui.widgets.image_viewer import ImageViewer
from gui.controllers.prediction_controller import PredictionController


class PredictionPage(QWidget):
    """模型判断页面"""
    
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._setup_ui()
        self.controller = PredictionController(self, ctx)
    
    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(4)
        main_layout.setContentsMargins(4, 4, 4, 4)
        
        # 顶部输入区
        input_group = QGroupBox("输入设置")
        input_layout = QFormLayout(input_group)
        
        self.data_selector = FileSelector("待预测数据", mode="open",
                                         filters="数据文件 (*.xlsx *.csv *.hdr)")
        input_layout.addRow("数据/图像:", self.data_selector)
        self.data_label = input_layout.labelForField(self.data_selector)
        
        self.model_selector = FileSelector("模型包", mode="directory")
        input_layout.addRow("模型包:", self.model_selector)
        
        self.cal_selector = FileSelector("校正包(可选)", mode="directory")
        input_layout.addRow("校正包:", self.cal_selector)
        
        self.output_selector = FileSelector("输出目录", mode="directory")
        input_layout.addRow("输出目录:", self.output_selector)
        
        main_layout.addWidget(input_group)

        # 查看与审阅入口
        entry_group = QGroupBox("判断入口")
        entry_layout = QHBoxLayout(entry_group)
        self.entry_tabs = QTabBar()
        self.entry_tabs.setExpanding(False)
        self.entry_tabs.addTab("查看")
        self.entry_tabs.addTab("审阅")
        self.entry_tabs.addTab("快速判断")
        self.entry_tabs.setCurrentIndex(0)
        entry_layout.addWidget(self.entry_tabs)
        self.quick_recursive_check = QCheckBox("包含子文件夹")
        self.quick_recursive_check.setChecked(True)
        self.quick_recursive_check.setVisible(False)
        entry_layout.addWidget(self.quick_recursive_check)
        entry_layout.addStretch()
        main_layout.addWidget(entry_group)
        
        # 中间区域
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧配置区
        config_widget = QWidget()
        config_layout = QVBoxLayout(config_widget)
        config_layout.setContentsMargins(0, 0, 0, 0)
        
        pred_group = QGroupBox("预测配置")
        pf = QFormLayout(pred_group)
        
        self.mode_combo = QComboBox()
        for label, value in (
            ("表格预测", "表格预测"),
            ("图像预测", "图像预测"),
            ("自动识别", "自动识别"),
        ):
            self.mode_combo.addItem(label, value)
        pf.addRow("预测模式:", self.mode_combo)
        
        self.auto_wavelength_check = QCheckBox("自动识别波长列")
        self.auto_wavelength_check.setChecked(True)
        pf.addRow("", self.auto_wavelength_check)
        
        self.align_check = QCheckBox("启用波长对齐")
        self.align_check.setChecked(True)
        pf.addRow("", self.align_check)
        
        self.prob_check = QCheckBox("输出概率")
        self.prob_check.setChecked(True)
        pf.addRow("", self.prob_check)
        
        config_layout.addWidget(pred_group)
        
        # 模型信息
        info_group = QGroupBox("模型信息")
        self.model_info_text = QTextEdit()
        self.model_info_text.setReadOnly(True)
        self.model_info_text.setProperty("_i18n_translate_content", True)
        self.model_info_text.setMaximumHeight(150)
        info_layout = QVBoxLayout(info_group)
        info_layout.addWidget(self.model_info_text)
        config_layout.addWidget(info_group)

        # 审阅修订
        self.review_group = QGroupBox("种子审阅")
        review_layout = QFormLayout(self.review_group)
        self.seed_combo = QComboBox()
        self.seed_combo.setMinimumWidth(180)
        review_layout.addRow("种子:", self.seed_combo)

        self.review_label_combo = QComboBox()
        self.review_label_combo.setEditable(True)
        review_layout.addRow("标号:", self.review_label_combo)

        self.apply_review_btn = QPushButton("加入模型并重新建模")
        review_layout.addRow("", self.apply_review_btn)
        self.review_group.setEnabled(False)
        self.review_group.setVisible(False)
        config_layout.addWidget(self.review_group)
        
        # 按钮
        self.load_model_btn = QPushButton("加载模型信息")
        self.model_manager_btn = QPushButton("模型包管理")
        self.start_btn = QPushButton("开始预测")
        self.export_btn = QPushButton("导出结果")
        self.export_btn.setEnabled(False)
        self.export_report_btn = QPushButton("生成分析报告")
        self.export_report_btn.setEnabled(False)
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        
        config_layout.addWidget(self.load_model_btn)
        config_layout.addWidget(self.model_manager_btn)
        config_layout.addWidget(self.start_btn)
        config_layout.addWidget(self.export_btn)
        config_layout.addWidget(self.export_report_btn)
        config_layout.addWidget(self.stop_btn)
        config_layout.addStretch()
        
        splitter.addWidget(config_widget)
        
        # 右侧显示区
        display_widget = QWidget()
        display_layout = QVBoxLayout(display_widget)
        display_layout.setContentsMargins(0, 0, 0, 0)

        self.display_stack = QStackedWidget()
        self.image_viewer = ImageViewer()
        self.display_stack.addWidget(self.image_viewer)

        quick_widget = QWidget()
        quick_layout = QVBoxLayout(quick_widget)
        quick_layout.setContentsMargins(0, 0, 0, 0)
        quick_layout.setSpacing(4)

        overview_group = QGroupBox("快速判断概况")
        overview_layout = QFormLayout(overview_group)
        self.quick_files_value = QLabel("-")
        self.quick_success_value = QLabel("-")
        self.quick_failure_value = QLabel("-")
        self.quick_records_value = QLabel("-")
        self.quick_output_value = QLabel("-")
        self.quick_output_value.setWordWrap(True)
        self.quick_output_value.setTextInteractionFlags(
            Qt.TextSelectableByMouse
        )
        overview_layout.addRow("扫描文件:", self.quick_files_value)
        overview_layout.addRow("成功:", self.quick_success_value)
        overview_layout.addRow("失败:", self.quick_failure_value)
        overview_layout.addRow("判断记录:", self.quick_records_value)
        overview_layout.addRow("汇总文件:", self.quick_output_value)
        quick_layout.addWidget(overview_group)

        filter_group = QGroupBox("结果筛选")
        filter_layout = QHBoxLayout(filter_group)
        self.quick_class_combo = QComboBox()
        self.quick_class_combo.setMinimumWidth(120)
        self.quick_failed_check = QCheckBox("仅失败文件")
        self.quick_low_confidence_check = QCheckBox("仅低置信度")
        self.quick_confidence_spin = QDoubleSpinBox()
        self.quick_confidence_spin.setRange(0.0, 1.0)
        self.quick_confidence_spin.setDecimals(2)
        self.quick_confidence_spin.setSingleStep(0.05)
        self.quick_confidence_spin.setValue(0.60)
        self.quick_open_source_btn = QPushButton("打开源文件")
        self.quick_open_output_btn = QPushButton("打开输出目录")
        filter_layout.addWidget(QLabel("类别:"))
        filter_layout.addWidget(self.quick_class_combo)
        filter_layout.addWidget(self.quick_failed_check)
        filter_layout.addWidget(self.quick_low_confidence_check)
        filter_layout.addWidget(self.quick_confidence_spin)
        filter_layout.addWidget(self.quick_open_source_btn)
        filter_layout.addWidget(self.quick_open_output_btn)
        filter_layout.addStretch()
        quick_layout.addWidget(filter_group)

        self.quick_result_tabs = QTabWidget()
        self.quick_summary_table = PandasTableWidget()
        self.quick_result_tabs.addTab(
            self.quick_summary_table, "识别汇总"
        )
        self.quick_detail_table = PandasTableWidget()
        self.quick_result_tabs.addTab(
            self.quick_detail_table, "文件明细"
        )
        self.quick_statistics_table = PandasTableWidget()
        self.quick_result_tabs.addTab(
            self.quick_statistics_table, "类别统计"
        )
        self.quick_condition_table = PandasTableWidget()
        self.quick_result_tabs.addTab(
            self.quick_condition_table, "判断条件"
        )
        quick_layout.addWidget(self.quick_result_tabs, 1)

        self.quick_widget = quick_widget
        self.display_stack.addWidget(self.quick_widget)
        display_layout.addWidget(self.display_stack)
        
        splitter.addWidget(display_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 2)
        
        main_layout.addWidget(splitter, 1)
        
        # 底部结果区
        self.result_tabs = QTabWidget()
        
        self.result_table = PandasTableWidget()
        self.result_tabs.addTab(self.result_table, "预测结果表")
        
        self.prob_table = PandasTableWidget()
        self.result_tabs.addTab(self.prob_table, "类别概率明细")

        self.insight_text = QTextEdit()
        self.insight_text.setReadOnly(True)
        self.insight_text.setProperty("_i18n_translate_content", True)
        self.result_tabs.addTab(self.insight_text, "结果解释")

        self.low_confidence_table = PandasTableWidget()
        self.result_tabs.addTab(
            self.low_confidence_table, "低置信度记录"
        )
        
        self.log_edit = LogTextEdit()
        self.result_tabs.addTab(self.log_edit, "日志")
        
        main_layout.addWidget(self.result_tabs)
    
    def set_model_and_calibration(self, model_path: str, cal_path: str):
        """设置模型和校正路径"""
        self.model_selector.set_path(model_path)
        if cal_path:
            self.cal_selector.set_path(cal_path)
        self.log_edit.append_log(f"已接收模型: {model_path}", "INFO")
