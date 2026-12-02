"""模型训练页面"""
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
                                QGroupBox, QFormLayout, QSpinBox, QComboBox,
                                QCheckBox, QTabWidget, QPushButton, QLabel,
                                QListWidget)
from PySide6.QtCore import Qt, Signal
from gui.widgets.file_selector import FileSelector
from gui.widgets.log_text_edit import LogTextEdit
from gui.widgets.pandas_table_widget import PandasTableWidget
from gui.widgets.method_checklist import MethodChecklist
from gui.widgets.image_viewer import ImageViewer
from gui.widgets.wavelength_range_selector import WavelengthRangeSelector
from gui.widgets.preset_bar import PresetBar
from gui.controllers.training_controller import TrainingController
from core.constants import PREPROCESSING_METHODS, SELECTION_METHODS, MODEL_NAMES


class TrainingPage(QWidget):
    """模型训练页面"""
    send_to_calibration = Signal(dict)
    
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._setup_ui()
        self.controller = TrainingController(self, ctx)
    
    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(4)
        main_layout.setContentsMargins(4, 4, 4, 4)
        
        # 顶部数据区
        data_group = QGroupBox("数据设置")
        data_layout = QFormLayout(data_group)
        
        self.data_selector = FileSelector("数据文件", mode="open",
                                         filters="表格文件 (*.xlsx *.csv)")
        data_layout.addRow("数据文件:", self.data_selector)
        
        self.output_selector = FileSelector("输出目录", mode="directory")
        data_layout.addRow("输出目录:", self.output_selector)
        
        col_layout = QHBoxLayout()
        self.label_col_combo = QComboBox()
        self.label_col_combo.setMinimumWidth(100)
        col_layout.addWidget(QLabel("标签列:"))
        col_layout.addWidget(self.label_col_combo)
        self.group_col_combo = QComboBox()
        col_layout.addWidget(QLabel("分组列:"))
        col_layout.addWidget(self.group_col_combo)
        self.load_header_btn = QPushButton("加载表头")
        col_layout.addWidget(self.load_header_btn)
        self.data_preview_btn = QPushButton("数据体检/光谱预览")
        col_layout.addWidget(self.data_preview_btn)
        data_layout.addRow("列设置:", col_layout)
        
        main_layout.addWidget(data_group)
        
        # 中间区域
        splitter = QSplitter(Qt.Horizontal)
        
        # 左侧方法区
        methods_widget = QWidget()
        methods_layout = QVBoxLayout(methods_widget)
        methods_layout.setContentsMargins(0, 0, 0, 0)
        
        self.prep_checklist = MethodChecklist("预处理", PREPROCESSING_METHODS)
        methods_layout.addWidget(QLabel("预处理方法:"))
        methods_layout.addWidget(self.prep_checklist)
        
        self.sel_checklist = MethodChecklist("波段筛选", SELECTION_METHODS)
        methods_layout.addWidget(QLabel("波段筛选:"))
        methods_layout.addWidget(self.sel_checklist)
        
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
        
        train_group = QGroupBox("训练设置")
        tf = QFormLayout(train_group)
        
        self.cv_folds_spin = QSpinBox()
        self.cv_folds_spin.setRange(2, 20)
        self.cv_folds_spin.setValue(5)
        tf.addRow("CV折数:", self.cv_folds_spin)
        
        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(0, 99999)
        self.seed_spin.setValue(42)
        tf.addRow("随机种子:", self.seed_spin)
        
        self.topn_spin = QSpinBox()
        self.topn_spin.setRange(1, 100)
        self.topn_spin.setValue(10)
        tf.addRow("TopN保存数:", self.topn_spin)

        self.wavelength_range = WavelengthRangeSelector()
        tf.addRow("自定义波段:", self.wavelength_range)
        
        self.save_cm_check = QCheckBox("保存混淆矩阵")
        self.save_cm_check.setChecked(True)
        tf.addRow("", self.save_cm_check)
        
        self.save_vis_check = QCheckBox("保存可视化图")
        self.save_vis_check.setChecked(True)
        tf.addRow("", self.save_vis_check)
        
        settings_layout.addWidget(train_group)
        
        # 自定义预处理链区
        custom_group = QGroupBox("自定义预处理链")
        custom_layout = QVBoxLayout(custom_group)
        self.custom_chain_list = QListWidget()
        self.custom_chain_list.setMaximumHeight(80)
        custom_layout.addWidget(self.custom_chain_list)
        
        chain_btn_layout = QHBoxLayout()
        self.add_chain_btn = QPushButton("添加")
        self.remove_chain_btn = QPushButton("删除")
        self.save_chain_btn = QPushButton("保存方案")
        chain_btn_layout.addWidget(self.add_chain_btn)
        chain_btn_layout.addWidget(self.remove_chain_btn)
        chain_btn_layout.addWidget(self.save_chain_btn)
        custom_layout.addLayout(chain_btn_layout)
        
        settings_layout.addWidget(custom_group)
        
        # 按钮
        self.start_btn = QPushButton("开始训练")
        self.stop_btn = QPushButton("停止训练")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        self.send_btn = QPushButton("发送到校正页")
        self.send_btn.setEnabled(False)
        
        settings_layout.addWidget(self.start_btn)
        settings_layout.addWidget(self.stop_btn)
        settings_layout.addWidget(self.send_btn)
        settings_layout.addStretch()
        
        splitter.addWidget(settings_widget)
        splitter.setStretchFactor(0, 1)
        splitter.setStretchFactor(1, 1)
        
        main_layout.addWidget(splitter, 1)
        
        # 底部结果区
        self.result_tabs = QTabWidget()
        
        self.result_table = PandasTableWidget()
        self.result_tabs.addTab(self.result_table, "训练结果表")
        
        self.params_table = PandasTableWidget()
        self.result_tabs.addTab(self.params_table, "参数结果表")
        
        self.ranking_viewer = ImageViewer()
        self.result_tabs.addTab(self.ranking_viewer, "排行图")
        
        self.cm_viewer = ImageViewer()
        self.result_tabs.addTab(self.cm_viewer, "混淆矩阵")
        
        self.log_edit = LogTextEdit()
        self.result_tabs.addTab(self.log_edit, "日志")
        
        main_layout.addWidget(self.result_tabs)
    
    def set_data_file(self, path: str):
        """设置数据文件路径"""
        self.data_selector.set_path(path)
        self.log_edit.append_log(f"已接收数据文件: {path}", "INFO")
        if hasattr(self, "controller"):
            self.controller._load_header()
