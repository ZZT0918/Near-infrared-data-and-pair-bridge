"""校准页控制器"""
from pathlib import Path
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QInputDialog, QMessageBox
from core.constants import IS_PAT_CV_REPEATS
from core.workspace_store import WorkspaceStore
from utils.paths import create_task_output_dir
import logging

logger = logging.getLogger(__name__)


class CalibrationController(QObject):
    """校准页与后台任务联动"""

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
        self._model_dir = ""
        self.last_success = False
        self.last_message = ""

        page.start_btn.clicked.connect(self._start_calibration)
        page.stop_btn.clicked.connect(self._stop)
        page.load_btn.clicked.connect(self._load_columns)
        page.send_btn.clicked.connect(self._send_to_prediction)
        page.preset_bar.preset_selected.connect(self._load_preset)
        page.preset_bar.save_requested.connect(self._save_preset)
        page.preset_bar.delete_requested.connect(self._delete_preset)
        self._refresh_presets()

    def _refresh_presets(self):
        self.page.preset_bar.set_names(
            self.workspace.list_presets("calibration")
        )

    def _save_preset(self):
        name, accepted = QInputDialog.getText(
            self.page, "保存校正预设", "预设名称:"
        )
        if not accepted or not name.strip():
            return
        try:
            self.workspace.save_preset(
                "calibration", name.strip(), self._get_config()
            )
            self._refresh_presets()
            self.page.log_edit.append_log(
                f"校正参数预设已保存: {name.strip()}", "SUCCESS"
            )
        except Exception as exc:
            QMessageBox.warning(self.page, "保存预设失败", str(exc))

    def _load_preset(self, name):
        preset = self.workspace.get_preset("calibration", name)
        if not preset:
            return
        self.apply_config(preset.get("config") or {})
        self.page.log_edit.append_log(
            f"已加载校正参数预设: {name}", "SUCCESS"
        )

    def _delete_preset(self):
        name = self.page.preset_bar.current_name()
        if not name:
            return
        answer = QMessageBox.question(
            self.page,
            "删除预设",
            f"删除校正参数预设“{name}”？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.workspace.delete_preset("calibration", name)
            self._refresh_presets()

    def apply_config(self, config):
        """将校正参数配置应用到页面。"""
        p = self.page
        if not config:
            return
        p.cal_checklist.set_selected(config.get("calibration_methods", []))
        p.prep_checklist.set_selected(
            config.get("preprocessing_methods", [])
        )
        p.model_checklist.set_selected(config.get("models", []))
        if config.get("label_column"):
            index = p.label_col_combo.findText(config["label_column"])
            if index >= 0:
                p.label_col_combo.setCurrentIndex(index)
        p.cv_folds_spin.setValue(int(config.get("cv_folds", 5)))
        p.auto_k_check.setChecked(
            bool(config.get("auto_select_k", True))
        )
        p.pca_comp_spin.setValue(int(config.get("n_components", 20)))
        p.topn_spin.setValue(int(config.get("topn", 10)))
        p.pds_window_spin.setValue(int(config.get("pds_window", 5)))
        p.external_test_spin.setValue(
            int(config.get("external_test_per_class", 0))
        )
        p.calibration_spin.setValue(
            int(config.get("calibration_per_class", 3))
        )
        p.auto_align_check.setChecked(
            bool(config.get("auto_align", True))
        )
        p.wavelength_range.set_config(
            bool(config.get("wavelength_range_enabled", False)),
            float(config.get("wavelength_min", 800.0)),
            float(config.get("wavelength_max", 2500.0)),
        )

    def _load_columns(self):
        """加载源域数据表头到标签列下拉框"""
        source_file = self.page.source_selector.get_path()
        if not source_file:
            self.page.log_edit.append_log("请先选择源域数据文件", "WARNING")
            return

        try:
            import pandas as pd
            if source_file.endswith('.csv'):
                df = pd.read_csv(source_file, nrows=5, encoding='utf-8-sig')
            else:
                df = pd.read_excel(source_file, nrows=5)

            all_cols = list(df.columns)
            # 非数值列（可能是标签或分组）
            non_numeric = [c for c in all_cols
                          if not str(c).replace('.', '').replace('-', '').replace('+', '').replace('e', '').isdigit()]

            self.page.label_col_combo.clear()

            if non_numeric:
                self.page.label_col_combo.addItems(non_numeric)
            else:
                self.page.label_col_combo.addItems(all_cols[:5])

            n_wl = len(all_cols) - len(non_numeric)
            self.page.log_edit.append_log(
                f"表头加载成功: {len(all_cols)}列, "
                f"其中{len(non_numeric)}个属性列, {n_wl}个波长列", "SUCCESS")

        except Exception as e:
            logger.error(f"加载表头失败: {e}")
            self.page.log_edit.append_log(f"加载表头失败: {e}", "ERROR")

    def _get_config(self) -> dict:
        """从GUI获取校准配置"""
        p = self.page

        # 校准方法（使用 get_selected() 正确判断勾选状态）
        calibration_methods = p.cal_checklist.get_selected()
        if not calibration_methods:
            calibration_methods = ["none"]

        # 预处理方法
        preprocessing_methods = p.prep_checklist.get_selected()
        if not preprocessing_methods:
            preprocessing_methods = ["none"]

        # 模型
        models = p.model_checklist.get_selected()
        if not models:
            models = ["PLS-DA"]

        config = {
            "calibration_methods": calibration_methods,
            "preprocessing_methods": preprocessing_methods,
            "models": models,
            "label_column": p.label_col_combo.currentText(),
            "cv_folds": p.cv_folds_spin.value(),
            "cv_repeats": IS_PAT_CV_REPEATS,
            "auto_select_k": p.auto_k_check.isChecked(),
            "n_components": p.pca_comp_spin.value(),
            "topn": p.topn_spin.value(),
            "pds_window": p.pds_window_spin.value(),
            "external_test_per_class": p.external_test_spin.value(),
            "calibration_per_class": p.calibration_spin.value(),
            "auto_align": p.auto_align_check.isChecked(),
        }
        config.update(p.wavelength_range.config())
        return config
    
    def _start_calibration(self):
        """开始校准评估"""
        source_file = self.page.source_selector.get_path()
        target1_file = self.page.target1_selector.get_path()
        target2_file = self.page.target2_selector.get_path()

        if not source_file:
            self.page.log_edit.append_log("请选择源域数据", "WARNING")
            return
        if not target1_file and not target2_file:
            self.page.log_edit.append_log("请至少选择一个目标域数据", "WARNING")
            return

        range_error = self.page.wavelength_range.validate()
        if range_error:
            self.page.log_edit.append_log(range_error, "WARNING")
            return

        output_dir = self.page.output_selector.get_path()
        if not output_dir:
            output_dir = str(create_task_output_dir(str(self.ctx.outputs_dir), "calibration"))
            self.page.output_selector.set_path(output_dir)

        self._output_dir = output_dir
        config = self._get_config()

        # 收集目标域文件列表
        target_files = []
        if target1_file:
            target_files.append(target1_file)
        if target2_file:
            target_files.append(target2_file)

        self._launch_worker(source_file, target_files, output_dir, config)

    def _launch_worker(self, source_file, target_files, output_dir,
                       config):
        """使用已解析配置启动校正线程。"""
        self.last_success = False
        self.last_message = "校正未完成"
        self._output_dir = output_dir

        from workers.calibration_worker import CalibrationWorker
        self.worker = CalibrationWorker(
            source_file, target_files, output_dir, config)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self.page.log_edit.append_log)
        self.worker.result.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.finished_signal.connect(self._on_finished)

        self.page.start_btn.setEnabled(False)
        self.page.stop_btn.setEnabled(True)
        self.page.log_edit.clear()
        self.page.log_edit.append_log("校准搜索开始...", "INFO")
        self.worker.start()
        return True

    def run_task(self, config):
        """供任务队列按保存的配置直接启动。"""
        config = dict(config or {})
        source_file = config.get("source_file", "")
        target_files = [
            path for path in config.get("target_files", []) if path
        ]
        output_dir = config.get("output_dir") or str(
            create_task_output_dir(
                str(self.ctx.outputs_dir), "calibration"
            )
        )
        if not source_file or not target_files:
            self.page.log_edit.append_log(
                "队列任务缺少源域或目标域数据", "ERROR"
            )
            return False
        self.apply_config(config)
        self.page.source_selector.set_path(source_file)
        self.page.target1_selector.set_path(target_files[0])
        self.page.target2_selector.set_path(
            target_files[1] if len(target_files) > 1 else ""
        )
        self.page.output_selector.set_path(output_dir)
        return self._launch_worker(
            source_file, target_files, output_dir, config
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

        self.page.log_edit.append_log("校正搜索完成!", "SUCCESS")
        self.last_success = True
        self.last_message = "校正搜索完成"

        # 显示排名结果
        rankings_df = result.get("rankings_df")
        if rankings_df is not None:
            self.page.result_table.set_dataframe(rankings_df)

        # 显示排名图
        ranking_plot = result.get("ranking_plot")
        if ranking_plot:
            self.page.ranking_viewer.set_image_from_file(ranking_plot)

        # 显示混淆矩阵
        cm_paths = result.get("cm_paths", [])
        if cm_paths:
            self.page.cm_viewer.set_image_from_file(cm_paths[0])

        self._model_dir = self._find_best_model_dir()
        self.page.send_btn.setEnabled(bool(self._model_dir))
        if not self._model_dir:
            self.page.log_edit.append_log(
                "未找到可发送的模型目录，请检查校正保存结果",
                "WARNING",
            )
    
    def _on_finished(self):
        self.page.start_btn.setEnabled(True)
        self.page.stop_btn.setEnabled(False)
        self.task_finished.emit(self.last_success, self.last_message)

    def _find_best_model_dir(self) -> str:
        """查找本次校正结果中平均准确率排行第一的模型包。"""
        models_dir = Path(self._output_dir) / "models"
        if not models_dir.exists():
            return ""

        preferred = sorted(
            (models_dir / "top_平均准确率").glob("rank_01_*")
        )
        if preferred:
            return str(preferred[0])

        fallback = sorted(
            path for path in models_dir.glob("**/rank_01_*")
            if path.is_dir()
        )
        return str(fallback[0]) if fallback else ""

    def _send_to_prediction(self):
        """把本次校正得到的最佳模型发送到模型判断页。"""
        if not self._model_dir:
            self.page.log_edit.append_log("没有可发送的模型", "WARNING")
            return
        self.page.send_to_prediction.emit(self._model_dir, "")
        self.page.log_edit.append_log(
            f"已发送最佳模型到模型判断页: {self._model_dir}", "INFO"
        )
