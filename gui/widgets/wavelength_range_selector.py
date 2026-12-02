"""可复用的自定义波段范围控件。"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)


class WavelengthRangeSelector(QWidget):
    """带启停开关的波段范围输入。"""

    range_changed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)

        self.enabled_check = QCheckBox("启用自定义波段范围")
        self.enabled_check.setToolTip(
            "上下限没有完全对应的波长时，分别自动选择最近的可用波段"
        )
        layout.addWidget(self.enabled_check)

        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(3)
        self.min_spin = QDoubleSpinBox()
        self.min_spin.setRange(0.0, 100000.0)
        self.min_spin.setDecimals(2)
        self.min_spin.setSuffix(" nm")
        self.min_spin.setValue(800.0)
        self.max_spin = QDoubleSpinBox()
        self.max_spin.setRange(0.0, 100000.0)
        self.max_spin.setDecimals(2)
        self.max_spin.setSuffix(" nm")
        self.max_spin.setValue(2500.0)
        form.addRow("下限:", self.min_spin)
        form.addRow("上限:", self.max_spin)
        layout.addLayout(form)

        hint = QLabel("端点无完全对应波段时自动选择最近波段")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666; font-size: 11px;")
        layout.addWidget(hint)

        self.enabled_check.toggled.connect(self._update_enabled)
        self.enabled_check.toggled.connect(self.range_changed)
        self.min_spin.valueChanged.connect(self.range_changed)
        self.max_spin.valueChanged.connect(self.range_changed)
        self._update_enabled(False)

    def _update_enabled(self, enabled: bool):
        self.min_spin.setEnabled(enabled)
        self.max_spin.setEnabled(enabled)

    def is_enabled(self) -> bool:
        return self.enabled_check.isChecked()

    def get_range(self) -> tuple[float, float]:
        return self.min_spin.value(), self.max_spin.value()

    def validate(self) -> str:
        if not self.is_enabled():
            return ""
        lower, upper = self.get_range()
        if lower > upper:
            return "自定义波段范围下限不能大于上限"
        return ""

    def set_config(self, enabled: bool, lower: float, upper: float):
        self.min_spin.setValue(float(lower))
        self.max_spin.setValue(float(upper))
        self.enabled_check.setChecked(bool(enabled))

    def config(self) -> dict:
        lower, upper = self.get_range()
        return {
            "wavelength_range_enabled": self.is_enabled(),
            "wavelength_min": lower,
            "wavelength_max": upper,
        }
