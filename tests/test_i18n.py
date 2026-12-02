"""Integration test for runtime Chinese/English switching."""
import os
from pathlib import Path
import subprocess
import sys


def test_language_toggle_in_isolated_gui(tmp_path):
    project_root = Path(__file__).resolve().parents[1]
    script = """
from types import SimpleNamespace
from pathlib import Path

import pandas as pd
from PySide6.QtWidgets import QApplication

from core.workspace_store import WorkspaceStore
from gui.i18n import LANGUAGE_ZH, get_language_manager
from gui.main_window import MainWindow

app = QApplication([])
manager = get_language_manager()
manager.set_language(LANGUAGE_ZH)
workspace = WorkspaceStore(Path(r"__WORKSPACE__"))
ctx = SimpleNamespace(
    outputs_dir=Path(r"__OUTPUT__"), workspace=workspace
)
window = MainWindow(ctx)
window.show()
app.processEvents()

assert window.nav_list.item(0).text() == "数据提取"
window.language_button.click()
app.processEvents()
assert window.nav_list.item(0).text() == "Data Extraction"
assert window.nav_list.item(4).text() == "Model Prediction"
assert window.windowTitle() == "Pair Bridge"

threshold = window.extraction_page.threshold_combo
assert threshold.itemText(1) == "Fixed Threshold"
assert threshold.itemData(1) == "fixed"
prediction_mode = window.prediction_page.mode_combo
assert prediction_mode.itemText(0) == "Tabular Prediction"
assert prediction_mode.itemData(0) == "表格预测"
calibration_method = window.calibration_package_page.method_combo
assert calibration_method.itemText(0) == "No Calibration"
assert calibration_method.itemData(0) == "none"

page = window.prediction_page
page.log_edit.append_log("请选择模型包目录")
assert page.log_edit.toPlainText().strip() == (
    "Select a model package folder"
)
page.result_table.set_dataframe(
    pd.DataFrame({"预测类别": ["成功"], "最大概率": [0.95]})
)
assert page.result_table.horizontalHeaderItem(0).text() == (
    "Predicted Class"
)
assert page.result_table.item(0, 0).text() == "Succeeded"

window.language_button.click()
app.processEvents()
assert window.nav_list.item(0).text() == "数据提取"
assert threshold.itemText(1) == "固定阈值"
assert threshold.itemData(1) == "fixed"
assert "请选择模型包目录" in page.log_edit.toPlainText()
assert page.result_table.horizontalHeaderItem(0).text() == "预测类别"
assert page.result_table.item(0, 0).text() == "成功"

window.close()
manager.set_language(LANGUAGE_ZH)
"""
    script = script.replace(
        "__WORKSPACE__", str(tmp_path / "workspace")
    ).replace("__OUTPUT__", str(tmp_path))
    env = os.environ.copy()
    env["QT_QPA_PLATFORM"] = "offscreen"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=project_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr
