"""训练页控制器"""
from pathlib import Path
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QDialog, QInputDialog, QMessageBox
from gui.dialogs.data_preview_dialog import DataPreviewDialog
from core.workspace_store import WorkspaceStore
from workers.training_worker import TrainingWorker
from utils.paths import create_task_output_dir
import logging

logger = logging.getLogger(__name__)


class TrainingController(QObject):
    """训练页与后台任务联动"""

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
        self.last_success = False
        self.last_message = ""

        # 连接按钮
        page.start_btn.clicked.connect(self._start_training)
        page.stop_btn.clicked.connect(self._stop)
        page.load_header_btn.clicked.connect(self._load_header)
        page.data_preview_btn.clicked.connect(self._show_data_preview)
        page.add_chain_btn.clicked.connect(self._add_chain)
        page.remove_chain_btn.clicked.connect(self._remove_chain)
        page.save_chain_btn.clicked.connect(self._save_chain)
        page.send_btn.clicked.connect(self._send_to_calibration)
        page.preset_bar.preset_selected.connect(self._load_preset)
        page.preset_bar.save_requested.connect(self._save_preset)
        page.preset_bar.delete_requested.connect(self._delete_preset)
        self._refresh_presets()

    def _refresh_presets(self):
        self.page.preset_bar.set_names(
            self.workspace.list_presets("training")
        )

    def _save_preset(self):
        name, accepted = QInputDialog.getText(
            self.page, "保存训练预设", "预设名称:"
        )
        if not accepted or not name.strip():
            return
        try:
            self.workspace.save_preset(
                "training", name.strip(), self._get_config()
            )
            self._refresh_presets()
            self.page.log_edit.append_log(
                f"训练参数预设已保存: {name.strip()}", "SUCCESS"
            )
        except Exception as exc:
            QMessageBox.warning(self.page, "保存预设失败", str(exc))

    def _load_preset(self, name):
        preset = self.workspace.get_preset("training", name)
        if not preset:
            return
        self.apply_config(preset.get("config") or {})
        self.page.log_edit.append_log(
            f"已加载训练参数预设: {name}", "SUCCESS"
        )

    def _delete_preset(self):
        name = self.page.preset_bar.current_name()
        if not name:
            return
        answer = QMessageBox.question(
            self.page,
            "删除预设",
            f"删除训练参数预设“{name}”？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer == QMessageBox.Yes:
            self.workspace.delete_preset("training", name)
            self._refresh_presets()

    def apply_config(self, config):
        """将训练参数配置应用到页面。"""
        p = self.page
        if not config:
            return
        p.prep_checklist.set_selected(config.get("preprocessing", []))
        p.sel_checklist.set_selected(config.get("band_selection", []))
        p.model_checklist.set_selected(config.get("models", []))
        if "cv_folds" in config:
            p.cv_folds_spin.setValue(int(config["cv_folds"]))
        if "random_seed" in config:
            p.seed_spin.setValue(int(config["random_seed"]))
        if "top_n" in config:
            p.topn_spin.setValue(int(config["top_n"]))
        if config.get("label_column"):
            index = p.label_col_combo.findText(config["label_column"])
            if index >= 0:
                p.label_col_combo.setCurrentIndex(index)
        if "group_column" in config:
            index = p.group_col_combo.findData(
                config.get("group_column") or ""
            )
            if index < 0:
                index = p.group_col_combo.findText(
                    config.get("group_column") or "(无)"
                )
            if index >= 0:
                p.group_col_combo.setCurrentIndex(index)
        p.save_cm_check.setChecked(
            bool(config.get("save_confusion_matrix", True))
        )
        p.save_vis_check.setChecked(
            bool(config.get("save_visualization", True))
        )
        p.wavelength_range.set_config(
            bool(config.get("wavelength_range_enabled", False)),
            float(config.get("wavelength_min", 800.0)),
            float(config.get("wavelength_max", 2500.0)),
        )

    def _show_data_preview(self):
        data_file = self.page.data_selector.get_path()
        if not data_file:
            self.page.log_edit.append_log(
                "请先选择训练数据文件", "WARNING"
            )
            return
        dialog = DataPreviewDialog(
            data_file,
            self.page.label_col_combo.currentText(),
            self.page,
            range_config=self.page.wavelength_range.config(),
        )
        if dialog.exec() == QDialog.Accepted:
            config = dialog.range_config()
            self.page.wavelength_range.set_config(
                config["wavelength_range_enabled"],
                config["wavelength_min"],
                config["wavelength_max"],
            )
            self.page.log_edit.append_log(
                "数据体检完成，已应用自定义波段范围", "SUCCESS"
            )

    def _load_header(self):
        """加载表头到标签列和分组列下拉框"""
        data_file = self.page.data_selector.get_path()
        if not data_file:
            self.page.log_edit.append_log("请先选择数据文件", "WARNING")
            return

        try:
            import pandas as pd
            if data_file.endswith('.csv'):
                df = pd.read_csv(data_file, nrows=5, encoding='utf-8-sig')
            else:
                df = pd.read_excel(data_file, nrows=5)

            all_cols = list(df.columns)
            # 非数值列（可能是标签或分组）
            non_numeric = [c for c in all_cols
                          if not str(c).replace('.', '').replace('-', '').replace('+', '').replace('e', '').isdigit()]

            self.page.label_col_combo.clear()
            self.page.group_col_combo.clear()

            if non_numeric:
                self.page.label_col_combo.addItems(non_numeric)
                group_columns = non_numeric
            else:
                self.page.label_col_combo.addItems(all_cols[:5])
                group_columns = all_cols[:5]
            self.page.group_col_combo.addItem("(无)", "")
            for column in group_columns:
                self.page.group_col_combo.addItem(
                    str(column), column
                )

            n_wl = len(all_cols) - len(non_numeric)
            self.page.log_edit.append_log(
                f"表头加载成功: {len(all_cols)}列, "
                f"其中{len(non_numeric)}个属性列, {n_wl}个波长列", "SUCCESS")

        except Exception as e:
            self.page.log_edit.append_log(f"加载表头失败: {e}", "ERROR")

    def _add_chain(self):
        """添加自定义预处理链"""
        from core.preprocessing.registry import PreprocessorRegistry
        registry = PreprocessorRegistry()
        base_methods = registry.list_base_methods()

        text, ok = QInputDialog.getText(
            self.page, "添加自定义预处理链",
            f"输入预处理组合（用+连接）:\n可用: {', '.join(base_methods)}\n例如: SNV+SG1+Detrend")
        if ok and text.strip():
            chain_name = text.strip()
            # 验证每个部分是否有效
            parts = [p.strip() for p in chain_name.split('+')]
            valid = True
            for part in parts:
                try:
                    registry.get(part)
                except KeyError:
                    self.page.log_edit.append_log(f"无效方法: {part}", "ERROR")
                    valid = False
                    break

            if valid:
                self.page.custom_chain_list.addItem(chain_name)
                # 同时添加到预处理方法列表中并自动勾选
                self.page.prep_checklist.add_method(chain_name, checked=True)
                self.page.log_edit.append_log(f"已添加自定义链: {chain_name}", "SUCCESS")

    def _remove_chain(self):
        """删除选中的自定义链"""
        current = self.page.custom_chain_list.currentRow()
        if current >= 0:
            item = self.page.custom_chain_list.takeItem(current)
            self.page.log_edit.append_log(f"已删除: {item.text()}", "INFO")
        else:
            self.page.log_edit.append_log("请先选中要删除的项", "WARNING")

    def _save_chain(self):
        """保存自定义链方案到文件"""
        chains = []
        for i in range(self.page.custom_chain_list.count()):
            chains.append(self.page.custom_chain_list.item(i).text())

        if not chains:
            self.page.log_edit.append_log("无自定义链可保存", "WARNING")
            return

        import json
        output_dir = self.page.output_selector.get_path()
        if not output_dir:
            output_dir = str(self.ctx.outputs_dir)

        save_path = Path(output_dir) / "custom_chains.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(chains, f, ensure_ascii=False, indent=2)
        self.page.log_edit.append_log(f"已保存方案到: {save_path}", "SUCCESS")

    def _get_config(self) -> dict:
        """从GUI获取训练配置"""
        p = self.page

        # 预处理方法（从MethodChecklist获取，已包含自定义链）
        prep_methods = p.prep_checklist.get_selected()

        # 自定义链也在custom_chain_list中，但已合并到prep_checklist，去重
        custom_chains = []
        for i in range(p.custom_chain_list.count()):
            chain = p.custom_chain_list.item(i).text()
            if chain not in prep_methods:
                custom_chains.append(chain)

        all_prep = prep_methods + custom_chains
        if not all_prep:
            all_prep = ["none"]

        # 波段选择
        selection_methods = p.sel_checklist.get_selected()
        if not selection_methods:
            selection_methods = ["full_band"]

        # 模型
        model_methods = p.model_checklist.get_selected()
        if not model_methods:
            model_methods = ["PLS-DA"]

        # 标签列
        label_col = p.label_col_combo.currentText()
        group_col = p.group_col_combo.currentData()
        if group_col is None:
            group_col = p.group_col_combo.currentText()
            if group_col in {"(无)", "(None)"}:
                group_col = ""

        config = {
            "preprocessing": all_prep,
            "band_selection": selection_methods,
            "models": model_methods,
            "cv_folds": p.cv_folds_spin.value(),
            "random_seed": p.seed_spin.value(),
            "top_n": p.topn_spin.value(),
            "label_column": label_col,
            "group_column": group_col,
            "save_confusion_matrix": p.save_cm_check.isChecked(),
            "save_visualization": p.save_vis_check.isChecked(),
        }
        config.update(p.wavelength_range.config())
        return config

    def _start_training(self):
        """开始训练"""
        input_file = self.page.data_selector.get_path()
        if not input_file:
            self.page.log_edit.append_log("请先选择数据文件", "WARNING")
            return

        if not self.page.label_col_combo.currentText():
            self.page.log_edit.append_log("请先加载表头并选择标签列", "WARNING")
            return

        range_error = self.page.wavelength_range.validate()
        if range_error:
            self.page.log_edit.append_log(range_error, "WARNING")
            return

        output_dir = self.page.output_selector.get_path()
        if not output_dir:
            output_dir = str(create_task_output_dir(str(self.ctx.outputs_dir), "training"))
            self.page.output_selector.set_path(output_dir)

        config = self._get_config()
        self._output_dir = output_dir
        self._launch_worker(input_file, output_dir, config)

    def _launch_worker(self, input_file, output_dir, config):
        """使用已解析的配置启动训练线程。"""
        self.last_success = False
        self.last_message = "训练未完成"
        self._output_dir = output_dir

        if config["wavelength_range_enabled"]:
            self.page.log_edit.append_log(
                f"自定义波段范围: {config['wavelength_min']:g}-"
                f"{config['wavelength_max']:g} nm，端点将匹配最近波段",
                "INFO",
            )

        self.page.log_edit.append_log(
            f"训练配置: {len(config['preprocessing'])}种预处理 × "
            f"{len(config['band_selection'])}种波段选择 × "
            f"{len(config['models'])}种模型 = "
            f"{len(config['preprocessing']) * len(config['band_selection']) * len(config['models'])}种组合",
            "INFO")

        self.worker = TrainingWorker(input_file, output_dir, config)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self.page.log_edit.append_log)
        self.worker.result.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.finished_signal.connect(self._on_finished)

        self.page.start_btn.setEnabled(False)
        self.page.stop_btn.setEnabled(True)
        self.page.log_edit.append_log("训练开始...", "INFO")
        self.worker.start()
        return True

    def run_task(self, config):
        """供任务队列按保存的配置直接启动。"""
        config = dict(config or {})
        data_file = config.get("data_file") or config.get("input_file")
        output_dir = config.get("output_dir") or str(
            create_task_output_dir(
                str(self.ctx.outputs_dir), "training"
            )
        )
        if not data_file:
            self.page.log_edit.append_log(
                "队列任务缺少训练数据文件", "ERROR"
            )
            return False
        self.apply_config(config)
        self.page.data_selector.set_path(data_file)
        self.page.output_selector.set_path(output_dir)
        return self._launch_worker(data_file, output_dir, config)

    def _on_error(self, message):
        self.last_success = False
        self.last_message = str(message)
        self.page.log_edit.append_log(f"错误: {message}", "ERROR")

    def _stop(self):
        if self.worker:
            self.worker.cancel()
            self.page.log_edit.append_log("正在停止...", "WARNING")

    def _on_progress(self, percent, msg):
        self.page.log_edit.append_log(f"[{percent}%] {msg}", "INFO")

    def _on_result(self, result):
        if not result:
            return

        self.page.log_edit.append_log("训练完成!", "SUCCESS")
        self.last_success = True
        self.last_message = "训练完成"

        # 显示训练结果排名表
        rankings = result.get("rankings", [])
        if rankings:
            import pandas as pd
            df = pd.DataFrame(rankings[:50])
            self.page.result_table.set_dataframe(df)

        # 显示参数结果表
        params_df = result.get("params_df")
        if params_df is not None and not params_df.empty:
            self.page.params_table.set_dataframe(params_df)

        # 显示排行图
        plots_dir = Path(self._output_dir) / "plots"
        if plots_dir.exists():
            ranking_files = list(plots_dir.glob("ranking*.png"))
            if ranking_files:
                self.page.ranking_viewer.set_image_from_file(str(ranking_files[0]))

        # 显示混淆矩阵图
        cm_paths = result.get("cm_paths", [])
        if cm_paths:
            self.page.cm_viewer.set_image_from_file(cm_paths[0])

        self.page.send_btn.setEnabled(True)

    def _on_finished(self):
        self.page.start_btn.setEnabled(True)
        self.page.stop_btn.setEnabled(False)
        self.task_finished.emit(self.last_success, self.last_message)

    def _send_to_calibration(self):
        """把当前训练配置和数据文件发送到数据校正页。"""
        data_file = self.page.data_selector.get_path()
        if not data_file:
            self.page.log_edit.append_log("当前没有可发送的数据文件", "WARNING")
            return

        config = self._get_config()
        config["data_file"] = data_file
        config["output_dir"] = self._output_dir
        self.page.send_to_calibration.emit(config)
        self.page.log_edit.append_log(
            "训练配置已发送到数据校正页", "SUCCESS"
        )

    def receive_data(self, data_path: str):
        """接收来自提取页的数据"""
        self.page.data_selector.set_path(data_path)
        self.page.log_edit.append_log(f"已接收数据: {data_path}", "INFO")
        # 自动加载表头
        self._load_header()
