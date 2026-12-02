"""页面配置的项目文件序列化辅助。"""
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QListWidget,
    QSpinBox,
    QTabBar,
)

from gui.widgets.file_selector import FileSelector
from gui.widgets.method_checklist import MethodChecklist
from gui.widgets.wavelength_range_selector import WavelengthRangeSelector


def collect_page_state(page):
    """从页面控件提取可安全恢复的标量配置。"""
    state = {
        "selectors": {},
        "values": {},
        "checks": {},
        "combos": {},
        "ranges": {},
        "methods": {},
        "lists": {},
        "tabs": {},
    }
    for name, widget in vars(page).items():
        if name.startswith("_"):
            continue
        if isinstance(widget, FileSelector):
            state["selectors"][name] = widget.get_path()
        elif isinstance(widget, WavelengthRangeSelector):
            state["ranges"][name] = widget.config()
        elif isinstance(widget, MethodChecklist):
            state["methods"][name] = widget.get_selected()
        elif isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            state["values"][name] = widget.value()
        elif isinstance(widget, QCheckBox):
            state["checks"][name] = widget.isChecked()
        elif isinstance(widget, QComboBox):
            state["combos"][name] = {
                "text": widget.currentText(),
                "index": widget.currentIndex(),
            }
        elif isinstance(widget, QTabBar):
            state["tabs"][name] = widget.currentIndex()
        elif isinstance(widget, QListWidget):
            if name == "custom_chain_list":
                state["lists"][name] = [
                    widget.item(index).text()
                    for index in range(widget.count())
                ]
    return state


def restore_page_state(page, state):
    """恢复项目文件中的页面配置；不存在的控件会自动跳过。"""
    if not isinstance(state, dict):
        return

    for name, path in state.get("selectors", {}).items():
        widget = getattr(page, name, None)
        if isinstance(widget, FileSelector):
            widget.set_path(str(path or ""))

    for name, config in state.get("ranges", {}).items():
        widget = getattr(page, name, None)
        if isinstance(widget, WavelengthRangeSelector):
            widget.set_config(
                config.get("wavelength_range_enabled", False),
                config.get("wavelength_min", 800.0),
                config.get("wavelength_max", 2500.0),
            )

    for name, methods in state.get("methods", {}).items():
        widget = getattr(page, name, None)
        if isinstance(widget, MethodChecklist):
            widget.set_selected(methods)

    for name, value in state.get("values", {}).items():
        widget = getattr(page, name, None)
        if isinstance(widget, (QSpinBox, QDoubleSpinBox)):
            widget.setValue(value)

    for name, checked in state.get("checks", {}).items():
        widget = getattr(page, name, None)
        if isinstance(widget, QCheckBox):
            widget.setChecked(bool(checked))

    for name, config in state.get("combos", {}).items():
        widget = getattr(page, name, None)
        if not isinstance(widget, QComboBox):
            continue
        index = widget.findText(str(config.get("text", "")))
        if index < 0:
            index = int(config.get("index", -1))
        if 0 <= index < widget.count():
            widget.setCurrentIndex(index)

    for name, items in state.get("lists", {}).items():
        widget = getattr(page, name, None)
        if not isinstance(widget, QListWidget):
            continue
        widget.clear()
        for item in items:
            widget.addItem(str(item))

    for name, index in state.get("tabs", {}).items():
        widget = getattr(page, name, None)
        if isinstance(widget, QTabBar) and 0 <= int(index) < widget.count():
            widget.setCurrentIndex(int(index))
