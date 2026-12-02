"""数据体检与光谱波段预览。"""
from pathlib import Path

import matplotlib
import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QLabel,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from core.data_quality import analyze_table, format_health_report, load_table
from gui.widgets.wavelength_range_selector import WavelengthRangeSelector

matplotlib.rcParams["font.sans-serif"] = [
    "Microsoft YaHei",
    "SimHei",
    "Arial Unicode MS",
    "DejaVu Sans",
]
matplotlib.rcParams["axes.unicode_minus"] = False


class DataPreviewDialog(QDialog):
    """显示光谱分布、数据问题和自定义波段范围。"""

    def __init__(self, file_path, label_column="", parent=None,
                 range_config=None):
        super().__init__(parent)
        self.setWindowTitle(f"数据体检与波段预览 - {Path(file_path).name}")
        self.resize(1100, 700)
        self.report = {}
        self.range_config_data = dict(range_config or {})

        layout = QVBoxLayout(self)
        splitter = QSplitter(Qt.Horizontal)

        plot_widget = QWidget()
        plot_layout = QVBoxLayout(plot_widget)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        self.figure = Figure(figsize=(6, 4), tight_layout=True)
        self.canvas = FigureCanvasQTAgg(self.figure)
        plot_layout.addWidget(self.canvas)
        splitter.addWidget(plot_widget)

        side_widget = QWidget()
        side_layout = QVBoxLayout(side_widget)
        side_layout.setContentsMargins(0, 0, 0, 0)
        side_layout.addWidget(QLabel("数据体检报告"))
        self.report_text = QTextEdit()
        self.report_text.setReadOnly(True)
        side_layout.addWidget(self.report_text, 1)
        self.range_selector = WavelengthRangeSelector()
        if self.range_config_data:
            self.range_selector.set_config(
                self.range_config_data.get(
                    "wavelength_range_enabled", False
                ),
                self.range_config_data.get("wavelength_min", 800.0),
                self.range_config_data.get("wavelength_max", 2500.0),
            )
        self.range_selector.range_changed.connect(self._draw)
        side_layout.addWidget(self.range_selector)
        splitter.addWidget(side_widget)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)
        layout.addWidget(splitter, 1)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Ok | QDialogButtonBox.Cancel
        )
        buttons.button(QDialogButtonBox.Ok).setText("应用范围")
        buttons.button(QDialogButtonBox.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        try:
            dataframe = load_table(file_path)
            self.report = analyze_table(dataframe, label_column)
            self.report_text.setPlainText(format_health_report(self.report))
            self._draw()
        except Exception as exc:
            self.report_text.setPlainText(f"数据体检失败: {exc}")

    def _draw(self):
        wavelengths = np.asarray(
            self.report.get("wavelengths", []), dtype=float
        )
        mean = np.asarray(
            self.report.get("mean_spectrum", []), dtype=float
        )
        if wavelengths.size < 2 or mean.size != wavelengths.size:
            self.figure.clear()
            axis = self.figure.add_subplot(111)
            axis.text(
                0.5, 0.5, "没有足够的波长数据用于绘图",
                ha="center", va="center", transform=axis.transAxes,
            )
            self.canvas.draw()
            return

        order = np.argsort(wavelengths)
        wavelengths = wavelengths[order]
        mean = mean[order]
        q25 = np.asarray(
            self.report.get("q25_spectrum", mean), dtype=float
        )[order]
        q75 = np.asarray(
            self.report.get("q75_spectrum", mean), dtype=float
        )[order]

        self.figure.clear()
        axis = self.figure.add_subplot(111)
        axis.plot(
            wavelengths, mean, color="#1d4ed8", linewidth=1.8,
            label="平均光谱",
        )
        axis.fill_between(
            wavelengths, q25, q75, color="#93c5fd", alpha=0.35,
            label="25%-75%",
        )
        if self.range_selector.is_enabled():
            lower, upper = self.range_selector.get_range()
            axis.axvspan(
                lower, upper, color="#f59e0b", alpha=0.15,
                label="请求范围",
            )
        axis.set_xlabel("Wavelength (nm)")
        axis.set_ylabel("Reflectance")
        axis.grid(True, alpha=0.25)
        axis.legend(loc="best")
        self.canvas.draw()

    def range_config(self):
        return self.range_selector.config()
