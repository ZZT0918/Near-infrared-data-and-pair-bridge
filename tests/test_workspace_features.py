"""工作区、数据体检、项目、任务队列与结果报告测试。"""
import json
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pandas as pd

from core.data_quality import analyze_table, format_health_report
from core.model_package_manager import ModelPackageManager
from core.prediction.report_exporter import PredictionReportExporter
from core.prediction.result_insights import build_result_insights
from core.project_file import load_project, save_project
from core.task_queue import TaskQueueStore
from core.workspace_store import WorkspaceStore


def _qapp():
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_workspace_store_presets_and_recent_projects(tmp_path):
    store = WorkspaceStore(tmp_path / "workspace")
    store.save_preset(
        "training",
        "常用组合",
        {"models": ["PLS-DA"], "cv_folds": 5},
    )
    store.remember_path("training", str(tmp_path / "train.xlsx"))
    store.add_recent_project(tmp_path / "demo.hsproj")

    reloaded = WorkspaceStore(tmp_path / "workspace")
    assert reloaded.list_presets("training") == ["常用组合"]
    assert reloaded.get_preset("training", "常用组合")["config"][
        "cv_folds"
    ] == 5
    assert reloaded.recent_paths("training")
    assert reloaded.recent_projects()[0]["name"] == "demo"

    reloaded.delete_preset("training", "常用组合")
    assert reloaded.list_presets("training") == []


def test_data_quality_detects_missing_duplicate_and_class_imbalance():
    dataframe = pd.DataFrame({
        "label": ["A", "A", "A", "B"],
        "800": [1.0, 1.0, None, 4.0],
        "900": [2.0, 2.0, 2.0, 5.0],
        "900.0": [3.0, 3.0, 3.0, 6.0],
    })
    report = analyze_table(dataframe, "label")

    assert report["n_samples"] == 4
    assert report["n_wavelengths"] == 3
    assert report["missing_values"] == 1
    assert report["duplicate_wavelengths"] == [900.0]
    assert report["imbalance_ratio"] == 3.0
    assert report["mean_spectrum"]
    assert "类别样本不平衡" in format_health_report(report)


def test_result_insights_and_html_report(tmp_path):
    result = {
        "predictions_df": pd.DataFrame({
            "样本ID": ["a", "b", "c"],
            "预测类别": ["0", "1", "1"],
            "最大概率": [0.95, 0.55, 0.80],
        }),
        "probabilities_df": pd.DataFrame({
            "概率_0": [0.95, 0.45, 0.20],
            "概率_1": [0.05, 0.55, 0.80],
        }),
    }
    insights = build_result_insights(result, 0.6)
    assert insights["n_results"] == 3
    assert insights["low_confidence_count"] == 1
    assert insights["class_distribution"] == {"1": 2, "0": 1}

    path = PredictionReportExporter.export_html(
        result,
        tmp_path / "report.html",
        {"model_dir": "", "data_file": "sample.xlsx"},
    )
    text = path.read_text(encoding="utf-8")
    assert "结果解释" in text
    assert "低置信度记录" in text
    assert "sample.xlsx" in text


def test_model_manager_scan_snapshot_and_restore(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "metadata.json").write_text(
        json.dumps({
            "model_name": "KNN",
            "class_labels": ["A", "B"],
            "composite": 0.9,
        }),
        encoding="utf-8",
    )
    classifier = model_dir / "classifier.joblib"
    classifier.write_bytes(b"version-1")

    review_backup = model_dir / "review_backups" / "old"
    review_backup.mkdir(parents=True)
    (review_backup / "metadata.json").write_text("{}", encoding="utf-8")

    packages = ModelPackageManager.scan(tmp_path)
    assert [item["path"] for item in packages] == [str(model_dir)]

    snapshot = ModelPackageManager.create_snapshot(model_dir)
    classifier.write_bytes(b"version-2")
    safety = ModelPackageManager.restore_snapshot(model_dir, snapshot)
    assert classifier.read_bytes() == b"version-1"
    assert safety.is_dir()
    assert ModelPackageManager.list_snapshots(model_dir)


def test_project_file_and_task_queue_recovery(tmp_path):
    project_path = save_project(
        tmp_path / "project",
        {"current_page": 2, "pages": {"模型训练": {"values": {}}}},
    )
    assert project_path.suffix == ".hsproj"
    assert load_project(project_path)["current_page"] == 2

    store = TaskQueueStore(tmp_path / "workspace")
    task = store.add_task(
        "训练任务", "模型训练", {"data_file": "train.xlsx"}
    )
    store.mark_running(task["id"])
    recovered = TaskQueueStore(tmp_path / "workspace")
    assert recovered.get(task["id"])["status"] == "pending"
    assert "恢复为待执行" in recovered.get(task["id"])["message"]
    recovered.retry(task["id"])
    assert recovered.next_pending()["id"] == task["id"]


def test_main_window_project_state_presets_and_queue(tmp_path):
    from gui.main_window import MainWindow
    from PySide6.QtGui import QPalette

    _qapp()
    workspace = WorkspaceStore(tmp_path / "workspace")
    ctx = SimpleNamespace(outputs_dir=tmp_path, workspace=workspace)
    window = MainWindow(ctx)
    available = window.screen().availableGeometry()
    assert window.width() <= available.width()
    assert window.height() <= available.height()
    assert window.page_scroll.widget() is window.stack
    assert (
        window.page_scroll.viewport().palette().color(QPalette.Window).name()
        == "#f5f5f5"
    )
    assert (
        window.stack.palette().color(QPalette.Window).name()
        == "#f5f5f5"
    )
    assert all(page.autoFillBackground() for page in window.pages)

    training = window.training_page
    training.data_selector.set_path(str(tmp_path / "train.xlsx"))
    training.label_col_combo.addItem("label")
    training.cv_folds_spin.setValue(7)
    training.wavelength_range.set_config(True, 900.0, 1100.0)
    state = window._collect_project_state()
    training.cv_folds_spin.setValue(2)
    window._apply_project_state(state)
    assert training.cv_folds_spin.value() == 7
    assert training.wavelength_range.is_enabled() is True

    workspace.save_preset(
        "training", "七折", {"cv_folds": 7, "models": ["KNN"]}
    )
    training.controller._refresh_presets()
    assert training.preset_bar.combo.findData("七折") >= 0

    window.nav_list.setCurrentRow(1)
    training.output_selector.set_path(str(tmp_path / "training_output"))
    window._add_current_to_queue()
    tasks = window._task_store.tasks()
    assert tasks and tasks[-1]["stage"] == "模型训练"
    window.close()


def test_prediction_quick_filters_and_report_export(tmp_path):
    from PySide6.QtWidgets import QApplication

    from gui.pages.prediction_page import PredictionPage

    app = _qapp()
    page = PredictionPage(
        SimpleNamespace(outputs_dir=tmp_path, workspace=None)
    )
    page.entry_tabs.setCurrentIndex(2)
    app.processEvents()
    result = {
        "mode": "quick",
        "predictions_df": pd.DataFrame({
            "文件类型": ["表格数据", "表格数据"],
            "文件": ["a.xlsx", "b.xlsx"],
            "相对路径": ["a.xlsx", "b.xlsx"],
            "样本/种子编号": [1, 2],
            "预测类别": ["A", "B"],
            "最大概率": [0.90, 0.45],
        }),
        "quick_detail_df": pd.DataFrame({
            "文件": ["a.xlsx", "b.xlsx"],
            "相对路径": ["a.xlsx", "b.xlsx"],
            "状态": ["成功", "失败"],
        }),
        "quick_statistics_df": pd.DataFrame(),
        "quick_condition_df": pd.DataFrame({
            "项目": ["模型包"],
            "内容": ["model"],
        }),
        "n_files": 2,
        "successful_files": 1,
        "failed_files": 1,
        "n_samples": 2,
        "class_labels": ["A", "B"],
    }
    page.controller._on_result(result)
    app.processEvents()
    assert page.quick_summary_table.rowCount() == 2

    page.quick_class_combo.setCurrentIndex(
        page.quick_class_combo.findData("A")
    )
    app.processEvents()
    assert page.quick_summary_table.rowCount() == 1
    page.quick_class_combo.setCurrentIndex(0)
    page.quick_failed_check.setChecked(True)
    app.processEvents()
    assert page.quick_detail_table.rowCount() == 1
    assert page.export_report_btn.isEnabled() is True
    assert page.insight_text.toPlainText()


def test_data_preview_dialog_loads_spectra(tmp_path):
    from gui.dialogs.data_preview_dialog import DataPreviewDialog

    _qapp()
    path = tmp_path / "spectra.csv"
    pd.DataFrame({
        "label": ["A", "B"],
        "800": [0.1, 0.8],
        "900": [0.2, 0.7],
        "1000": [0.3, 0.6],
    }).to_csv(path, index=False, encoding="utf-8-sig")
    dialog = DataPreviewDialog(
        str(path), "label", range_config={
            "wavelength_range_enabled": True,
            "wavelength_min": 850.0,
            "wavelength_max": 950.0,
        }
    )
    assert dialog.report["n_wavelengths"] == 3
    assert dialog.report["mean_spectrum"]
    assert dialog.range_config()["wavelength_min"] == 850.0
    dialog.close()
