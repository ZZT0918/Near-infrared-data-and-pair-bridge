"""数据提取页面"""
from PySide6.QtWidgets import (QWidget, QVBoxLayout, QHBoxLayout, QSplitter,
                                QGroupBox, QFormLayout, QSpinBox, QDoubleSpinBox,
                                QComboBox, QCheckBox, QTabWidget, QPushButton,
                                QLabel, QListWidget, QListWidgetItem)
from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QIcon, QPixmap
from gui.widgets.file_selector import FileSelector
from gui.widgets.log_text_edit import LogTextEdit
from gui.widgets.image_grid_viewer import ImageGridViewer
from gui.widgets.pandas_table_widget import PandasTableWidget
from gui.widgets.task_toolbar import TaskToolbar
from gui.widgets.status_panel import StatusPanel
from gui.dialogs.image_viewer_dialog import ImageViewerDialog
from gui.controllers.extraction_controller import ExtractionController


class ExtractionPage(QWidget):
    """数据提取页面"""
    send_to_training = Signal(str)

    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._setup_ui()
        self.controller = ExtractionController(self, ctx)

    def _setup_ui(self):
        main_layout = QVBoxLayout(self)
        main_layout.setSpacing(4)
        main_layout.setContentsMargins(4, 4, 4, 4)

        # 顶部文件区
        file_group = QGroupBox("文件设置")
        file_layout = QFormLayout(file_group)

        self.input_selector = FileSelector("输入根目录", mode="directory")
        file_layout.addRow("输入目录:", self.input_selector)

        self.output_selector = FileSelector("输出目录", mode="directory")
        file_layout.addRow("输出目录:", self.output_selector)

        self.image_type_combo = QComboBox()
        for label, value in (
            ("自动识别", "auto"),
            ("高光谱 ENVI(.hdr+.raw)", "envi_hdr_spe"),
            ("近红外多波段图像", "nir_multiband"),
        ):
            self.image_type_combo.addItem(label, value)
        file_layout.addRow("图像类型:", self.image_type_combo)

        # 勾选项
        check_layout = QHBoxLayout()
        self.recursive_check = QCheckBox("递归搜索")
        self.recursive_check.setChecked(True)
        self.save_vis_check = QCheckBox("保存可视化图")
        self.save_vis_check.setChecked(True)
        self.export_excel_check = QCheckBox("导出Excel")
        self.export_excel_check.setChecked(True)
        self.export_csv_check = QCheckBox("导出CSV")
        self.export_csv_check.setChecked(True)
        check_layout.addWidget(self.recursive_check)
        check_layout.addWidget(self.save_vis_check)
        check_layout.addWidget(self.export_excel_check)
        check_layout.addWidget(self.export_csv_check)
        file_layout.addRow("选项:", check_layout)

        main_layout.addWidget(file_group)

        # 中间区域: 参数 + 文件预览 + 右侧(图片预览+结果/日志)
        splitter = QSplitter(Qt.Horizontal)

        # 左侧参数区
        params_widget = QWidget()
        params_layout = QVBoxLayout(params_widget)
        params_layout.setContentsMargins(0, 0, 0, 0)

        params_group = QGroupBox("分割参数")
        pf = QFormLayout(params_group)

        # 参考波段改为波长输入(nm)
        self.ref_band_spin = QDoubleSpinBox()
        self.ref_band_spin.setRange(0, 25000)
        self.ref_band_spin.setValue(800.0)
        self.ref_band_spin.setSuffix(" nm")
        self.ref_band_spin.setDecimals(1)
        self.ref_band_spin.setToolTip("输入目标波长(nm)，将自动匹配最近的波段索引")
        pf.addRow("参考波长:", self.ref_band_spin)

        self.threshold_combo = QComboBox()
        for label, value in (
            ("Otsu", "otsu"),
            ("固定阈值", "fixed"),
            ("自适应阈值", "adaptive"),
        ):
            self.threshold_combo.addItem(label, value)
        pf.addRow("阈值方式:", self.threshold_combo)

        self.fixed_threshold_spin = QDoubleSpinBox()
        self.fixed_threshold_spin.setRange(0, 1)
        self.fixed_threshold_spin.setValue(0.10)
        self.fixed_threshold_spin.setSingleStep(0.05)
        pf.addRow("固定阈值:", self.fixed_threshold_spin)

        self.min_area_spin = QSpinBox()
        self.min_area_spin.setRange(1, 100000)
        self.min_area_spin.setValue(100)
        pf.addRow("最小面积:", self.min_area_spin)

        self.max_area_spin = QSpinBox()
        self.max_area_spin.setRange(100, 500000)
        self.max_area_spin.setValue(50000)
        pf.addRow("最大面积:", self.max_area_spin)

        self.open_kernel_spin = QSpinBox()
        self.open_kernel_spin.setRange(0, 15)
        self.open_kernel_spin.setValue(0)
        pf.addRow("开运算核:", self.open_kernel_spin)

        self.close_kernel_spin = QSpinBox()
        self.close_kernel_spin.setRange(0, 15)
        self.close_kernel_spin.setValue(0)
        pf.addRow("闭运算核:", self.close_kernel_spin)

        self.fill_holes_check = QCheckBox("填孔")
        self.fill_holes_check.setChecked(False)
        self.remove_edge_check = QCheckBox("去除边缘")
        self.remove_edge_check.setChecked(False)
        edge_layout = QHBoxLayout()
        edge_layout.addWidget(self.fill_holes_check)
        edge_layout.addWidget(self.remove_edge_check)
        pf.addRow("", edge_layout)

        self.distance_spin = QDoubleSpinBox()
        self.distance_spin.setRange(0, 1)
        self.distance_spin.setValue(0.5)
        self.distance_spin.setSingleStep(0.05)
        pf.addRow("距离阈值:", self.distance_spin)

        self.items_per_row_spin = QSpinBox()
        self.items_per_row_spin.setRange(1, 50)
        self.items_per_row_spin.setValue(10)
        self.allow_gaps_check = QCheckBox("允许空缺位")
        self.allow_gaps_check.setChecked(False)
        self.allow_gaps_check.setToolTip(
            "开启后按实际行间距分组；某行少于设定数量时保持该行独立，"
            "不对空缺位补号。"
        )
        items_per_row_layout = QHBoxLayout()
        items_per_row_layout.setContentsMargins(0, 0, 0, 0)
        items_per_row_layout.addWidget(self.items_per_row_spin)
        items_per_row_layout.addWidget(self.allow_gaps_check)
        pf.addRow("每行数量:", items_per_row_layout)

        # 预览设置
        self.preview_mode_combo = QComboBox()
        self.preview_mode_combo.addItems(["单波段", "RGB三波段"])
        pf.addRow("预览模式:", self.preview_mode_combo)

        self.downsample_spin = QDoubleSpinBox()
        self.downsample_spin.setRange(0.1, 1.0)
        self.downsample_spin.setValue(0.5)
        self.downsample_spin.setSingleStep(0.1)
        pf.addRow("下采样比:", self.downsample_spin)

        self.fast_preview_check = QCheckBox("快速预览")
        self.fast_preview_check.setChecked(True)
        pf.addRow("", self.fast_preview_check)

        params_layout.addWidget(params_group)

        # 按钮
        btn_layout = QVBoxLayout()
        self.scan_btn = QPushButton("扫描文件")
        self.single_extract_btn = QPushButton("提取单张图像")
        self.preview_btn = QPushButton("预览分割")
        self.start_btn = QPushButton("开始批量提取")
        self.stop_btn = QPushButton("停止")
        self.stop_btn.setObjectName("stopBtn")
        self.stop_btn.setEnabled(False)
        self.send_btn = QPushButton("发送到训练页")
        self.send_btn.setEnabled(False)

        btn_layout.addWidget(self.scan_btn)
        btn_layout.addWidget(self.single_extract_btn)
        btn_layout.addWidget(self.preview_btn)
        btn_layout.addWidget(self.start_btn)
        btn_layout.addWidget(self.stop_btn)
        btn_layout.addWidget(self.send_btn)
        btn_layout.addStretch()
        params_layout.addLayout(btn_layout)

        splitter.addWidget(params_widget)

        # 中间: 文件预览列表区
        file_preview_widget = QWidget()
        file_preview_layout = QVBoxLayout(file_preview_widget)
        file_preview_layout.setContentsMargins(0, 0, 0, 0)

        file_preview_label = QLabel("扫描文件列表 (点击预览)")
        file_preview_label.setStyleSheet("font-weight: bold; color: #333;")
        file_preview_layout.addWidget(file_preview_label)

        self.file_list = QListWidget()
        self.file_list.setMinimumWidth(200)
        self.file_list.itemClicked.connect(self._on_file_item_clicked)
        file_preview_layout.addWidget(self.file_list)

        self.status_panel = StatusPanel()
        file_preview_layout.addWidget(self.status_panel)

        splitter.addWidget(file_preview_widget)

        # 右侧: 上下分割 —— 上部图片预览，下部结果/日志
        right_splitter = QSplitter(Qt.Vertical)

        # 上部: 图片预览区
        preview_widget = QWidget()
        preview_layout = QVBoxLayout(preview_widget)
        preview_layout.setContentsMargins(0, 0, 0, 0)

        preview_title = QLabel("图片预览 (点击放大)")
        preview_title.setStyleSheet("font-weight: bold; color: #333;")
        preview_layout.addWidget(preview_title)

        self.image_grid = ImageGridViewer()
        preview_layout.addWidget(self.image_grid)

        right_splitter.addWidget(preview_widget)

        # 下部: 提取结果预览 + 运行日志
        self.result_tabs = QTabWidget()

        self.result_table = PandasTableWidget()
        self.result_tabs.addTab(self.result_table, "提取结果预览")

        self.log_edit = LogTextEdit()
        self.result_tabs.addTab(self.log_edit, "运行日志")

        right_splitter.addWidget(self.result_tabs)

        # 上部占60%，下部占40%
        right_splitter.setStretchFactor(0, 6)
        right_splitter.setStretchFactor(1, 4)

        splitter.addWidget(right_splitter)
        splitter.setStretchFactor(0, 2)
        splitter.setStretchFactor(1, 2)
        splitter.setStretchFactor(2, 5)

        main_layout.addWidget(splitter, 1)

        # 连接图像查看信号 - 单击也放大
        self.image_grid.image_clicked.connect(self._open_image_dialog)
        self.image_grid.image_double_clicked.connect(self._open_image_dialog)

    def _on_file_item_clicked(self, item: QListWidgetItem):
        """点击文件列表项，触发预览"""
        # 通过 controller 进行预览指定文件
        data = item.data(Qt.UserRole)
        if data and self.controller:
            hdr_path, data_path = data
            self.controller._preview_file(hdr_path, data_path)

    def _open_image_dialog(self, index):
        """点击/双击打开大图"""
        img = self.image_grid.get_image(index)
        if img is not None:
            titles = ["参考波段图", "二值化结果", "分割轮廓图", "编号结果图"]
            dlg = ImageViewerDialog(titles[index] if index < len(titles) else "图像", self)
            dlg.set_image(img)
            dlg.exec()
