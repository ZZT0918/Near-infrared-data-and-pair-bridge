"""训练校正包页控制器"""
from pathlib import Path

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QInputDialog, QMessageBox
from core.constants import IS_PAT_CV_REPEATS
from core.workspace_store import WorkspaceStore
from utils.paths import create_task_output_dir
import logging

logger = logging.getLogger(__name__)


class CalibrationPackageController(QObject):
    """训练校正包页与后台任务联动"""

    task_finished = Signal(bool, str)

    def __init__(self, page, ctx):
        super().__init__(page)
        self.page = page
        self.ctx = ctx
        self.workspace = getattr(ctx, "workspace", None) or WorkspaceStore(
            Path(ctx.outputs_dir) / "workspace"
        )
        self.worker = None
        self._output_dir = ""
        self._package_dir = ""
        self.last_success = False
        self.last_message = ""

        page.start_btn.clicked.connect(self._start)
        page.stop_btn.clicked.connect(self._stop)
        page.send_btn.clicked.connect(self._send_to_prediction)
        page.preset_bar.preset_selected.connect(self._load_preset)
        page.preset_bar.save_requested.connect(self._save_preset)
        page.preset_bar.delete_requested.connect(self._delete_preset)
        self._refresh_presets()

    def _refresh_presets(self):
        self.page.preset_bar.set_names(
            self.workspace.list_presets("calibration_package")
        )

    def _save_preset(self):
        name, accepted = QInputDialog.getText(
            self.page, "保存校正包预设", "预设名称:"
        )
        if not accepted or not name.strip():
            return
        try:
            self.workspace.save_preset(
                "calibration_package", name.strip(), self._get_config()
            )
            self._refresh_presets()
            self.page.log_edit.append_log(
                f"校正包参数预设已保存: {name.strip()}", "SUCCESS"
            )
        except Exception as exc:
            QMessageBox.warning(self.page, "保存预设失败", str(exc))

    def _load_preset(self, name):
        preset = self.workspace.get_preset(
            "calibration_package", name
        )
        if not preset:
            return
        self.apply_config(preset.get("config") or {})
        self.page.log_edit.append_log(
            f"已加载校正包参数预设: {name}", "SUCCESS"
        )

    def _delete_preset(self):
        name = self.page.preset_bar.current_name()
        if not name:
            return
        answer = QMessageBox.question(
            self.page,
            "删除预设",
            f"删除校正包参数预设“{name}”？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.workspace.delete_preset(
                "calibration_package", name
            )
            self._refresh_presets()

    def apply_config(self, config):
        """将校正包参数配置应用到页面。"""
        p = self.page
        if not config:
            return
        method = str(config.get("calibration_method", ""))
        method_index = p.method_combo.findData(method)
        if method_index < 0:
            method_index = p.method_combo.findText(method)
        if method_index >= 0:
            p.method_combo.setCurrentIndex(method_index)
        p.paired_check.setChecked(bool(config.get("paired", False)))
        auto_select_k = bool(config.get("auto_select_k", True))
        p.auto_k_check.setChecked(auto_select_k)
        p.pca_comp_spin.setValue(int(config.get("n_components", 20)))
        p._sync_k_controls()
        p.pds_window_spin.setValue(int(config.get("pds_window", 5)))
        p.cv_folds_spin.setValue(int(config.get("cv_folds", 5)))
        p.wavelength_range.set_config(
            bool(config.get("wavelength_range_enabled", False)),
            float(config.get("wavelength_min", 800.0)),
            float(config.get("wavelength_max", 2500.0)),
        )

    def _get_config(self) -> dict:
        p = self.page
        config = {
            "calibration_method": p.method_combo.currentData(),
            "paired": p.paired_check.isChecked(),
            "auto_select_k": p.auto_k_check.isChecked(),
            "n_components": p.pca_comp_spin.value(),
            "pds_window": p.pds_window_spin.value(),
            "cv_folds": p.cv_folds_spin.value(),
            "cv_repeats": IS_PAT_CV_REPEATS,
        }
        config.update(p.wavelength_range.config())
        return config

    def _start(self):
        source_file = self.page.source_selector.get_path()
        target_file = self.page.target_selector.get_path()

        if not source_file:
            self.page.log_edit.append_log("请选择仪器A(源域)数据", "WARNING")
            return
        if not target_file:
            self.page.log_edit.append_log("请选择仪器B(目标域)数据", "WARNING")
            return

        range_error = self.page.wavelength_range.validate()
        if range_error:
            self.page.log_edit.append_log(range_error, "WARNING")
            return

        output_dir = self.page.output_selector.get_path()
        if not output_dir:
            output_dir = str(create_task_output_dir(
                str(self.ctx.outputs_dir), "calibration_package"))
            self.page.output_selector.set_path(output_dir)

        self._output_dir = output_dir
        config = self._get_config()
        self._launch_worker(source_file, target_file, output_dir, config)

    def _launch_worker(self, source_file, target_file, output_dir,
                       config):
        """使用已解析配置启动校正包训练线程。"""
        self.last_success = False
        self.last_message = "校正包未完成"
        self._output_dir = output_dir

        from workers.calibration_package_worker import CalibrationPackageWorker
        self.worker = CalibrationPackageWorker(
            source_file, target_file, output_dir, config)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self.page.log_edit.append_log)
        self.worker.result.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.finished_signal.connect(self._on_finished)

        self.page.start_btn.setEnabled(False)
        self.page.stop_btn.setEnabled(True)
        self.page.send_btn.setEnabled(False)
        self.page.log_edit.clear()
        self.page.log_edit.append_log("训练校正包开始...", "INFO")
        self.worker.start()
        return True

    def run_task(self, config):
        """供任务队列按保存的配置直接启动。"""
        config = dict(config or {})
        source_file = config.get("source_file", "")
        target_file = config.get("target_file", "")
        output_dir = config.get("output_dir") or str(
            create_task_output_dir(
                str(self.ctx.outputs_dir), "calibration_package"
            )
        )
        if not source_file or not target_file:
            self.page.log_edit.append_log(
                "队列任务缺少仪器A或仪器B数据", "ERROR"
            )
            return False
        self.apply_config(config)
        self.page.source_selector.set_path(source_file)
        self.page.target_selector.set_path(target_file)
        self.page.output_selector.set_path(output_dir)
        return self._launch_worker(
            source_file, target_file, output_dir, config
        )

    def _on_error(self, message):
        self.last_success = False
        self.last_message = str(message)
        self.page.log_edit.append_log(f"错误: {message}", "ERROR")

    def _stop(self):
        if self.worker:
            self.worker.cancel()

    def _on_progress(self, percent, msg):
        self.page.log_edit.append_log(f"[{percent}%] {msg}", "INFO")

    def _on_result(self, result):
        if not result:
            return
        self.page.log_edit.append_log("校正包训练完成!", "SUCCESS")
        self.last_success = True
        self.last_message = "校正包训练完成"

        summary_df = result.get("summary_df")
        if summary_df is not None:
            self.page.summary_table.set_dataframe(summary_df)

        self._package_dir = result.get("package_dir", "")
        if self._package_dir:
            self.page.send_btn.setEnabled(True)

    def _on_finished(self):
        self.page.start_btn.setEnabled(True)
        self.page.stop_btn.setEnabled(False)
        self.task_finished.emit(self.last_success, self.last_message)

    def _send_to_prediction(self):
        if self._package_dir:
            self.page.send_to_prediction.emit(self._package_dir)
            self.page.log_edit.append_log(
                f"已发送校正包到模型判断页: {self._package_dir}", "INFO")
