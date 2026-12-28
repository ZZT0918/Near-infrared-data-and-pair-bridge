"""预测页控制器"""
import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from pathlib import Path
from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog, QMessageBox
from PySide6.QtGui import QDesktopServices
from PySide6.QtCore import QUrl
from core.constants import calibration_method_label
from core.prediction.result_exporter import PredictionResultExporter
from core.prediction.report_exporter import PredictionReportExporter
from core.prediction.result_insights import build_result_insights
from gui.dialogs.model_manager_dialog import ModelManagerDialog
from gui.i18n import retranslate_widget, set_translatable_text
from workers.prediction_worker import PredictionWorker
from workers.quick_prediction_worker import QuickPredictionWorker
from workers.review_worker import ReviewUpdateWorker
from utils.paths import create_task_output_dir
import logging

logger = logging.getLogger(__name__)


class PredictionController(QObject):
    """预测页与后台任务联动"""

    task_finished = Signal(bool, str)
    
    def __init__(self, page, ctx):
        super().__init__(page)
        self.page = page
        self.ctx = ctx
        self.worker = None
        self.review_worker = None
        self._output_dir = ""
        self._review_result = None
        self._latest_result = None
        self._last_config = {}
        self._current_seed_id = None
        self._syncing_selection = False
        self._quick_result = None
        self._quick_filters_updating = False
        self.last_success = False
        self.last_message = ""
        self._view_mode_index = page.mode_combo.currentIndex()
        
        page.start_btn.clicked.connect(self._start_prediction)
        page.stop_btn.clicked.connect(self._stop)
        page.load_model_btn.clicked.connect(self._load_model_info)
        page.export_btn.clicked.connect(self._export_results)
        page.export_report_btn.clicked.connect(self._export_report)
        page.model_manager_btn.clicked.connect(self._open_model_manager)
        page.entry_tabs.currentChanged.connect(self._on_entry_changed)
        page.result_table.itemSelectionChanged.connect(
            self._on_table_selection_changed
        )
        page.seed_combo.currentIndexChanged.connect(
            self._on_seed_combo_changed
        )
        page.image_viewer.point_clicked.connect(self._on_image_point_clicked)
        page.apply_review_btn.clicked.connect(self._apply_review)
        page.quick_class_combo.currentIndexChanged.connect(
            self._apply_quick_filters
        )
        page.quick_failed_check.toggled.connect(
            self._apply_quick_filters
        )
        page.quick_low_confidence_check.toggled.connect(
            self._apply_quick_filters
        )
        page.quick_confidence_spin.valueChanged.connect(
            self._apply_quick_filters
        )
        page.quick_open_source_btn.clicked.connect(
            lambda: self._open_quick_source()
        )
        page.quick_open_output_btn.clicked.connect(
            lambda: self._open_quick_output()
        )
        page.quick_summary_table.itemDoubleClicked.connect(
            lambda _item: self._open_quick_source(
                page.quick_summary_table
            )
        )
        page.quick_detail_table.itemDoubleClicked.connect(
            lambda _item: self._open_quick_source(
                page.quick_detail_table
            )
        )
        self._on_entry_changed(0)

    def _is_review_mode(self) -> bool:
        return self.page.entry_tabs.currentIndex() == 1

    def _is_quick_mode(self) -> bool:
        return self.page.entry_tabs.currentIndex() == 2

    def _set_data_label(self, text):
        self.page.data_label.setText(text)
        retranslate_widget(self.page.data_label)

    def _set_data_placeholder(self, text):
        self.page.data_selector.line_edit.setPlaceholderText(text)
        retranslate_widget(self.page.data_selector.line_edit)

    def _on_entry_changed(self, index: int):
        """切换查看/审阅入口"""
        review_mode = index == 1
        quick_mode = index == 2
        if quick_mode:
            self.page.data_selector.mode = "directory"
            self._set_data_placeholder(
                "选择包含高光谱图像或表格的文件夹"
            )
            self._set_data_label("输入文件夹:")
            self.page.quick_recursive_check.setVisible(True)
            self.page.mode_combo.setCurrentIndex(2)
            self.page.mode_combo.setEnabled(False)
            self.page.image_viewer.clear_image()
            self.page.display_stack.setCurrentWidget(
                self.page.quick_widget
            )
        elif review_mode:
            self.page.data_selector.mode = "open"
            self._set_data_placeholder("待预测数据")
            self._set_data_label("数据/图像:")
            self.page.quick_recursive_check.setVisible(False)
            if self.page.mode_combo.isEnabled():
                self._view_mode_index = self.page.mode_combo.currentIndex()
            self.page.mode_combo.setCurrentIndex(1)
            self.page.mode_combo.setEnabled(False)
            self.page.display_stack.setCurrentWidget(
                self.page.image_viewer
            )
        else:
            self.page.data_selector.mode = "open"
            self._set_data_placeholder("待预测数据")
            self._set_data_label("数据/图像:")
            self.page.quick_recursive_check.setVisible(False)
            self.page.mode_combo.setEnabled(True)
            self.page.mode_combo.setCurrentIndex(self._view_mode_index)
            self.page.display_stack.setCurrentWidget(
                self.page.image_viewer
            )
        self.page.review_group.setVisible(review_mode)
        self.page.review_group.setEnabled(
            review_mode and self._review_result is not None
        )
        self.page.start_btn.setText(
            "开始快速判断" if quick_mode
            else ("开始审阅" if review_mode else "开始查看")
        )
        retranslate_widget(self.page.start_btn)
        if not review_mode:
            self.page.image_viewer.clear_selection_points()

    def _load_model_info(self):
        """加载并显示模型信息"""
        model_dir = self.page.model_selector.get_path()
        if not model_dir:
            self.page.log_edit.append_log("请先选择模型包目录", "WARNING")
            return

        try:
            model_path = Path(model_dir)

            # 检查是否是训练生成的模型包目录（包含metadata.json）
            metadata_file = model_path / "metadata.json"
            if not metadata_file.exists():
                self.page.log_edit.append_log("未找到模型元数据文件(metadata.json)", "WARNING")
                return

            # 读取元数据
            with open(metadata_file, 'r', encoding='utf-8') as f:
                metadata = json.load(f)

            # 显示模型信息
            review_count = int(metadata.get("review_count", 0) or 0)
            review_line = f"审阅修订: {review_count} 个"
            if review_count:
                review_line += (
                    f"（每条权重 "
                    f"{metadata.get('review_sample_weight', 1)} 倍）"
                )
            info_text = f"""模型信息：
模型: {metadata.get('model_name', 'N/A')}
预处理: {metadata.get('preprocessing_name', 'N/A')}
校正方法: {calibration_method_label(metadata.get('calibration_name', 'none'))}
训练样本: {'已保存' if metadata.get('training_data_available', False) else '未保存'}
{review_line}

性能指标:
  Accuracy: {metadata.get('accuracy', 0):.4f}
  Balanced Accuracy: {metadata.get('balanced_accuracy', 0):.4f}
  F1 Macro: {metadata.get('f1_macro', 0):.4f}
  Composite: {metadata.get('composite', 0):.4f}

波段数: {len(metadata.get('wavelengths', []))}
类别数: {len(metadata.get('class_labels', []))}
类别: {', '.join(str(c) for c in metadata.get('class_labels', []))}
"""
            set_translatable_text(
                self.page.model_info_text, info_text
            )
            self.page.log_edit.append_log("模型信息加载成功", "SUCCESS")

        except Exception as e:
            logger.error(f"加载模型信息失败: {e}")
            self.page.log_edit.append_log(f"加载模型信息失败: {e}", "ERROR")

    def _open_model_manager(self):
        """扫描模型包并选择当前判断模型。"""
        initial_root = (
            Path(self.page.model_selector.get_path()).parent
            if self.page.model_selector.get_path()
            else Path(self.ctx.outputs_dir)
        )
        dialog = ModelManagerDialog(initial_root, self.page)
        dialog.model_selected.connect(self._set_model_from_manager)
        dialog.exec()

    def _set_model_from_manager(self, model_path):
        self.page.model_selector.set_path(model_path)
        self.page.log_edit.append_log(
            f"已选择模型包: {model_path}", "SUCCESS"
        )
        self._load_model_info()

    def _get_config(self) -> dict:
        """从GUI获取预测配置"""
        p = self.page

        config = {
            "data_file": p.data_selector.get_path(),
            "model_dir": p.model_selector.get_path(),
            "calibration_dir": p.cal_selector.get_path(),
            "mode": p.mode_combo.currentData(),
            "auto_wavelength": p.auto_wavelength_check.isChecked(),
            "align_wavelength": p.align_check.isChecked(),
            "output_probability": p.prob_check.isChecked(),
            "review_mode": self._is_review_mode(),
        }

        return config
    
    def _start_prediction(self):
        """开始预测"""
        if self.worker is not None and self.worker.isRunning():
            return False
        if self._is_quick_mode():
            return self._start_quick_prediction()
        config = self._get_config()
        model_dir = config.get("model_dir", "")
        data_file = config.get("data_file", "")

        if not model_dir:
            self.page.log_edit.append_log("请选择模型包目录", "WARNING")
            return False

        if not data_file:
            self.page.log_edit.append_log("请选择待预测数据文件", "WARNING")
            return False
        if (self._is_review_mode()
                and not str(data_file).lower().endswith(".hdr")):
            self.page.log_edit.append_log(
                "审阅模式仅支持ENVI高光谱图像(.hdr)", "WARNING"
            )
            return False

        output_dir = self.page.output_selector.get_path()
        if not output_dir:
            output_dir = str(create_task_output_dir(str(self.ctx.outputs_dir), "prediction"))
            self.page.output_selector.set_path(output_dir)

        self._output_dir = output_dir
        self.last_success = False
        self.last_message = "判断未完成"
        self._last_config = dict(config)
        self._review_result = None
        self._latest_result = None
        self._current_seed_id = None
        self.page.export_btn.setEnabled(False)
        self.page.export_report_btn.setEnabled(False)
        self.page.review_group.setEnabled(False)
        self.page.seed_combo.clear()
        self.page.review_label_combo.clear()
        self.page.result_table.clear_table()
        self.page.prob_table.clear_table()
        self.page.image_viewer.clear_image()
        self._clear_quick_display()

        self.worker = PredictionWorker(config, output_dir)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self.page.log_edit.append_log)
        self.worker.result.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.finished_signal.connect(self._on_finished)

        self.page.start_btn.setEnabled(False)
        self.page.stop_btn.setEnabled(True)
        self.page.log_edit.clear()
        self.page.log_edit.append_log("预测开始...", "INFO")
        self.worker.start()
        return True

    def _start_quick_prediction(self):
        """批量判断文件夹中的高光谱图像和表格数据。"""
        input_dir = self.page.data_selector.get_path()
        model_dir = self.page.model_selector.get_path()
        if not input_dir or not Path(input_dir).is_dir():
            self.page.log_edit.append_log(
                "请选择快速判断输入文件夹", "WARNING"
            )
            return False
        if not model_dir:
            self.page.log_edit.append_log("请选择模型包目录", "WARNING")
            return False

        output_dir = self.page.output_selector.get_path()
        if not output_dir:
            output_dir = str(create_task_output_dir(
                str(self.ctx.outputs_dir), "prediction"
            ))
            self.page.output_selector.set_path(output_dir)

        config = {
            "quick_input_dir": input_dir,
            "quick_recursive": self.page.quick_recursive_check.isChecked(),
            "model_dir": model_dir,
            "calibration_dir": self.page.cal_selector.get_path(),
            "align_wavelength": self.page.align_check.isChecked(),
            "output_probability": self.page.prob_check.isChecked(),
            "review_mode": False,
            "mode": "快速判断",
        }
        self._output_dir = output_dir
        self.last_success = False
        self.last_message = "快速判断未完成"
        self._last_config = dict(config)
        self._review_result = None
        self._latest_result = None
        self._current_seed_id = None
        self.page.export_btn.setEnabled(False)
        self.page.export_report_btn.setEnabled(False)
        self.page.review_group.setEnabled(False)
        self.page.result_table.clear_table()
        self.page.prob_table.clear_table()
        self.page.image_viewer.clear_image()
        self._clear_quick_display()

        self.worker = QuickPredictionWorker(config, output_dir)
        self.worker.progress.connect(self._on_progress)
        self.worker.log.connect(self.page.log_edit.append_log)
        self.worker.result.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.finished_signal.connect(self._on_finished)

        self.page.start_btn.setEnabled(False)
        self.page.stop_btn.setEnabled(True)
        self.page.log_edit.clear()
        self.page.log_edit.append_log("快速判断开始...", "INFO")
        self.worker.start()
        return True

    def run_task(self, config):
        """供任务队列恢复界面状态并启动判断。"""
        config = dict(config or {})
        quick_mode = (
            config.get("mode") == "快速判断"
            or bool(config.get("quick_input_dir"))
        )
        self.page.model_selector.set_path(config.get("model_dir", ""))
        self.page.cal_selector.set_path(
            config.get("calibration_dir", "")
        )
        self.page.output_selector.set_path(config.get("output_dir", ""))
        self.page.align_check.setChecked(
            bool(config.get("align_wavelength", True))
        )
        self.page.prob_check.setChecked(
            bool(config.get("output_probability", True))
        )
        if quick_mode:
            self.page.entry_tabs.setCurrentIndex(2)
            self.page.data_selector.set_path(
                config.get("quick_input_dir", "")
            )
            self.page.quick_recursive_check.setChecked(
                bool(config.get("quick_recursive", True))
            )
        else:
            self.page.entry_tabs.setCurrentIndex(
                1 if config.get("review_mode") else 0
            )
            self.page.data_selector.set_path(
                config.get("data_file", "")
            )
            mode = str(config.get("mode", "表格预测"))
            index = self.page.mode_combo.findData(mode)
            if index < 0:
                index = self.page.mode_combo.findText(mode)
            if index >= 0:
                self.page.mode_combo.setCurrentIndex(index)
        return self._start_prediction()

    def _on_error(self, message):
        self.last_success = False
        self.last_message = str(message)
        self.page.log_edit.append_log(f"错误: {message}", "ERROR")
    
    def _stop(self):
        if self.review_worker and self.review_worker.isRunning():
            self.review_worker.cancel()
        if self.worker:
            self.worker.cancel()
    
    def _on_progress(self, percent, msg):
        self.page.log_edit.append_log(f"[{percent}%] {msg}", "INFO")

    def _on_result(self, result):
        if not result:
            return

        self._latest_result = result
        self.last_success = True
        self.last_message = (
            "快速判断完成" if result.get("mode") == "quick"
            else "判断完成"
        )
        self.page.export_btn.setEnabled(
            result.get("predictions_df") is not None
        )
        self.page.export_report_btn.setEnabled(
            result.get("predictions_df") is not None
        )
        finished_message = (
            "审阅模型更新并重判完成!" if result.get("review_updated")
            else ("快速判断完成!" if result.get("mode") == "quick"
                  else "预测完成!")
        )
        self.page.log_edit.append_log(finished_message, "SUCCESS")

        # 显示预测结果表
        pred_df = result.get("predictions_df")
        if pred_df is not None:
            self.page.result_table.set_dataframe(pred_df)

        # 显示概率表
        prob_df = result.get("probabilities_df")
        if prob_df is not None:
            self.page.prob_table.set_dataframe(prob_df)

        insights = build_result_insights(
            result,
            self.page.quick_confidence_spin.value(),
        )
        set_translatable_text(
            self.page.insight_text, insights.get("text", "")
        )
        self.page.low_confidence_table.set_dataframe(
            insights.get("low_confidence_df")
        )

        # 图像预测模式：在右侧空白区显示分类掩膜图
        if result.get("mode") == "image":
            cls_img = result.get("classification_image")
            cls_png = result.get("classification_png")
            try:
                if self._is_review_mode() and cls_img is not None:
                    # 审阅模式使用原始像素图，便于将点击位置映射到种子质心。
                    self.page.image_viewer.set_image(cls_img)
                elif cls_png:
                    # 优先显示带编号与图例的渲染图
                    self.page.image_viewer.set_image_from_file(cls_png)
                elif cls_img is not None:
                    self.page.image_viewer.set_image(cls_img)
            except Exception as e:
                self.page.log_edit.append_log(f"显示分类图失败: {e}", "WARNING")

            dist = result.get("class_distribution") or {}
            if dist:
                dist_str = ", ".join(f"类别{k}:{v}个" for k, v in dist.items())
                self.page.log_edit.append_log(
                    f"共 {result.get('n_regions', 0)} 个种子 → {dist_str}", "SUCCESS"
                )

            if self._is_review_mode() and result.get("review_data"):
                self._review_result = result
                self._prepare_review_controls(result)
            else:
                self._review_result = None
                self.page.review_group.setEnabled(False)

            summary = result.get("review_summary")
            if summary:
                self.page.log_edit.append_log(
                    f"增量建模样本: 原训练{summary['n_base_samples']} + "
                    f"审阅{summary['n_review_samples']} = "
                    f"{summary['n_total_samples']}，"
                    f"修订权重{summary.get('review_sample_weight', 1)}倍",
                    "SUCCESS",
                )

        if result.get("mode") == "quick":
            self._show_quick_result(result)
            self.page.log_edit.append_log(
                f"处理文件: {result.get('n_files', 0)} 个，"
                f"成功 {result.get('successful_files', 0)} 个，"
                f"失败 {result.get('failed_files', 0)} 个",
                "INFO",
            )
            if result.get("quick_output_path"):
                self.page.log_edit.append_log(
                    f"汇总 Excel: {result['quick_output_path']}",
                    "SUCCESS",
                )

    def _clear_quick_display(self):
        """清空快速判断数据面板。"""
        self._quick_result = None
        self.page.quick_files_value.setText("-")
        self.page.quick_success_value.setText("-")
        self.page.quick_failure_value.setText("-")
        self.page.quick_records_value.setText("-")
        self.page.quick_output_value.setText("-")
        self._quick_filters_updating = True
        try:
            self.page.quick_class_combo.clear()
            self.page.quick_class_combo.addItem("全部类别", "")
            retranslate_widget(self.page.quick_class_combo)
            self.page.quick_failed_check.setChecked(False)
            self.page.quick_low_confidence_check.setChecked(False)
        finally:
            self._quick_filters_updating = False
        self.page.quick_summary_table.clear_table()
        self.page.quick_detail_table.clear_table()
        self.page.quick_statistics_table.clear_table()
        self.page.quick_condition_table.clear_table()
        self.page.quick_result_tabs.setCurrentIndex(0)

    def _show_quick_result(self, result):
        """在图像显示区展示快速判断的数据结果。"""
        self._quick_result = result
        self.page.display_stack.setCurrentWidget(self.page.quick_widget)
        self.page.quick_files_value.setText(
            str(result.get("n_files", 0))
        )
        self.page.quick_success_value.setText(
            str(result.get("successful_files", 0))
        )
        self.page.quick_failure_value.setText(
            str(result.get("failed_files", 0))
        )
        self.page.quick_records_value.setText(
            str(result.get("n_samples", 0))
        )
        output_path = result.get("quick_output_path")
        self.page.quick_output_value.setText(
            str(output_path) if output_path else "-"
        )

        labels = {
            str(label) for label in result.get("class_labels", [])
        }
        predictions = result.get("predictions_df")
        if predictions is not None and "预测类别" in predictions.columns:
            labels.update(
                str(value) for value in predictions["预测类别"].dropna()
            )
        self._quick_filters_updating = True
        try:
            self.page.quick_class_combo.clear()
            self.page.quick_class_combo.addItem("全部类别", "")
            retranslate_widget(self.page.quick_class_combo)
            for label in sorted(labels):
                self.page.quick_class_combo.addItem(label, label)
        finally:
            self._quick_filters_updating = False
        self._apply_quick_filters()

    def _apply_quick_filters(self, *_args):
        """按类别、失败文件和置信度筛选快速判断结果。"""
        result = self._quick_result
        if result is None or self._quick_filters_updating:
            return

        summary = result.get("predictions_df")
        detail = result.get("quick_detail_df")
        statistics = result.get("quick_statistics_df")
        conditions = result.get("quick_condition_df")
        class_label = str(
            self.page.quick_class_combo.currentData() or ""
        )
        only_failed = self.page.quick_failed_check.isChecked()
        only_low = self.page.quick_low_confidence_check.isChecked()
        threshold = self.page.quick_confidence_spin.value()

        failed_paths = set()
        if detail is not None and not detail.empty:
            has_status = "状态" in detail.columns
            has_relative = "相对路径" in detail.columns
            if has_status and has_relative:
                failed_paths = set(
                    detail.loc[
                        detail["状态"].astype(str) == "失败",
                        "相对路径",
                    ].astype(str)
                )
            if only_failed and has_status:
                filtered_detail = detail.loc[
                    detail["状态"].astype(str) == "失败"
                ].copy()
            elif only_failed:
                filtered_detail = detail.iloc[0:0].copy()
            else:
                filtered_detail = detail.copy()
        else:
            filtered_detail = detail

        if summary is not None:
            filtered_summary = summary.copy()
            if class_label and "预测类别" in filtered_summary.columns:
                filtered_summary = filtered_summary.loc[
                    filtered_summary["预测类别"].astype(str)
                    == class_label
                ]
            if only_failed:
                if "相对路径" in filtered_summary.columns:
                    filtered_summary = filtered_summary.loc[
                        filtered_summary["相对路径"].astype(str).isin(
                            failed_paths
                        )
                    ]
                else:
                    filtered_summary = filtered_summary.iloc[0:0]
            if only_low and "最大概率" in filtered_summary.columns:
                confidence = pd.to_numeric(
                    filtered_summary["最大概率"], errors="coerce"
                )
                filtered_summary = filtered_summary.loc[
                    confidence < threshold
                ]
        else:
            filtered_summary = summary

        if (
            filtered_summary is not None
            and not filtered_summary.empty
            and "预测类别" in filtered_summary.columns
            and all(
                column in filtered_summary.columns
                for column in ("文件类型", "文件", "预测类别")
            )
        ):
            filtered_statistics = (
                filtered_summary.groupby(
                    ["文件类型", "文件", "预测类别"], dropna=False
                )
                .size()
                .reset_index(name="数量")
            )
        elif (
            summary is not None
            and not summary.empty
            and all(
                column in summary.columns
                for column in ("文件类型", "文件", "预测类别")
            )
        ):
            filtered_statistics = (
                statistics.iloc[0:0].copy()
                if statistics is not None
                else None
            )
        elif summary is not None and not summary.empty:
            filtered_statistics = statistics
        else:
            filtered_statistics = statistics

        self.page.quick_summary_table.set_dataframe(filtered_summary)
        self.page.quick_detail_table.set_dataframe(filtered_detail)
        self.page.quick_statistics_table.set_dataframe(
            filtered_statistics
        )
        self.page.quick_condition_table.set_dataframe(conditions)

        if self._latest_result is not None:
            insights = build_result_insights(
                self._latest_result, threshold
            )
            set_translatable_text(
                self.page.insight_text, insights.get("text", "")
            )
            self.page.low_confidence_table.set_dataframe(
                insights.get("low_confidence_df")
            )

    def _open_quick_source(self, table=None):
        """打开快速结果当前行对应的原始文件。"""
        target_table = table or (
            self.page.quick_detail_table
            if self.page.quick_result_tabs.currentIndex() == 1
            else self.page.quick_summary_table
        )
        row = target_table.currentRow()
        dataframe = getattr(target_table, "dataframe", None)
        if row < 0 or dataframe is None or row >= len(dataframe):
            self.page.log_edit.append_log(
                "请先在结果表中选择一行", "WARNING"
            )
            return
        record = dataframe.iloc[row]
        relative = str(record.get("相对路径", "")).strip()
        base_dir = Path(
            (self._last_config or {}).get("quick_input_dir", "")
        )
        if not relative or not base_dir.is_dir():
            self.page.log_edit.append_log(
                "当前结果没有可定位的源文件", "WARNING"
            )
            return
        source = (base_dir / relative).resolve()
        if not source.is_file():
            self.page.log_edit.append_log(
                f"源文件不存在: {source}", "WARNING"
            )
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(source)))

    def _open_quick_output(self):
        """打开快速判断结果目录。"""
        output_path = (
            self._quick_result or {}
        ).get("quick_output_path")
        directory = (
            Path(output_path).parent
            if output_path
            else Path(self._output_dir)
        )
        if not directory.is_dir():
            self.page.log_edit.append_log(
                "当前还没有可打开的输出目录", "WARNING"
            )
            return
        QDesktopServices.openUrl(
            QUrl.fromLocalFile(str(directory.resolve()))
        )

    def _export_report(self):
        """导出单文件 HTML 分析报告。"""
        if self._latest_result is None:
            self.page.log_edit.append_log(
                "当前没有可生成报告的判断结果", "WARNING"
            )
            return
        default_dir = (
            Path(self._output_dir)
            if self._output_dir
            else Path(self.ctx.outputs_dir)
        )
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        default_path = default_dir / f"模型判断报告_{timestamp}.html"
        path, _selected_filter = QFileDialog.getSaveFileName(
            self.page,
            tr("导出模型判断分析报告"),
            str(default_path),
            tr("HTML 报告 (*.html)"),
        )
        if not path:
            return
        if Path(path).suffix.lower() != ".html":
            path = str(Path(path).with_suffix(".html"))
        try:
            exported = PredictionReportExporter.export_html(
                self._latest_result,
                path,
                context=self._last_config or self._get_config(),
            )
            self.page.log_edit.append_log(
                f"分析报告已生成: {exported}", "SUCCESS"
            )
            QMessageBox.information(
                self.page,
                "报告已生成",
                f"分析报告已保存到:\n{exported}",
            )
        except Exception as exc:
            logger.error("生成分析报告失败: %s", exc)
            QMessageBox.warning(self.page, "生成报告失败", str(exc))

    def _export_results(self):
        """将当前判断结果导出为 Excel 或 CSV。"""
        if (self._latest_result is None
                or self._latest_result.get("predictions_df") is None):
            self.page.log_edit.append_log(
                "当前没有可导出的模型判断结果", "WARNING"
            )
            return

        config = self._last_config or self._get_config()
        data_file = Path(config.get("data_file", ""))
        default_dir = (
            Path(self._output_dir)
            if self._output_dir
            else data_file.parent
        )
        if not default_dir.exists():
            default_dir = Path.cwd()

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = data_file.stem or "模型判断"
        default_path = (
            default_dir / f"{base_name}_模型判断_{timestamp}.xlsx"
        )
        path, selected_filter = QFileDialog.getSaveFileName(
            self.page,
            tr("导出模型判断结果"),
            str(default_path),
            tr("Excel 工作簿 (*.xlsx);;CSV 数据 (*.csv)"),
        )
        if not path:
            return

        suffix = Path(path).suffix.lower()
        if suffix not in {".xlsx", ".csv"}:
            suffix = ".csv" if "CSV" in selected_filter else ".xlsx"
            path = str(Path(path).with_suffix(suffix))

        try:
            exported = PredictionResultExporter.export(
                self._latest_result,
                path,
                context=config,
            )
            exported_text = "、".join(item.name for item in exported)
            self.page.log_edit.append_log(
                f"结果已导出: {exported_text}", "SUCCESS"
            )
            QMessageBox.information(
                self.page,
                "导出完成",
                f"模型判断结果已导出到:\n{Path(path).parent}",
            )
        except Exception as e:
            logger.error("导出模型判断结果失败: %s", e)
            self.page.log_edit.append_log(
                f"导出结果失败: {e}", "ERROR"
            )
            QMessageBox.warning(
                self.page,
                "导出失败",
                str(e),
            )

    def _prepare_review_controls(self, result):
        """填充审阅种子与类别选项"""
        review_data = result.get("review_data") or {}
        seed_ids = review_data.get("seed_ids", [])
        predicted = review_data.get("predicted_labels", [])
        class_labels = result.get("class_labels") or []

        selected_seed = self._current_seed_id
        self._syncing_selection = True
        try:
            self.page.seed_combo.clear()
            for index, seed_id in enumerate(seed_ids):
                label = predicted[index] if index < len(predicted) else ""
                self.page.seed_combo.addItem(
                    f"{seed_id} | {label}", int(seed_id)
                )

            self.page.review_label_combo.clear()
            if class_labels:
                self.page.review_label_combo.addItems(
                    [str(label) for label in class_labels]
                )

            if selected_seed is not None:
                match = self.page.seed_combo.findData(int(selected_seed))
                if match >= 0:
                    self.page.seed_combo.setCurrentIndex(match)
            if self.page.seed_combo.currentIndex() < 0:
                self.page.seed_combo.setCurrentIndex(0)
        finally:
            self._syncing_selection = False

        self.page.review_group.setEnabled(self._is_review_mode())
        self._on_seed_combo_changed(self.page.seed_combo.currentIndex())

    def _on_table_selection_changed(self):
        """结果表单选种子时同步审阅控件"""
        if (self._syncing_selection or not self._is_review_mode()
                or self._review_result is None):
            return
        row = self.page.result_table.currentRow()
        if row < 0:
            return
        item = self.page.result_table.item(row, 0)
        if item is None:
            return
        try:
            seed_id = int(item.text())
        except ValueError:
            return

        index = self.page.seed_combo.findData(seed_id)
        if index >= 0 and index != self.page.seed_combo.currentIndex():
            self._syncing_selection = True
            try:
                self.page.seed_combo.setCurrentIndex(index)
            finally:
                self._syncing_selection = False
            self._on_seed_combo_changed(index)

    def _on_seed_combo_changed(self, index: int):
        if (self._syncing_selection or index < 0
                or self._review_result is None):
            return

        seed_id = self.page.seed_combo.currentData()
        if seed_id is None:
            return
        seed_id = int(seed_id)
        self._current_seed_id = seed_id

        review_data = self._review_result.get("review_data") or {}
        seed_ids = review_data.get("seed_ids", [])
        predicted = review_data.get("predicted_labels", [])
        centroids = review_data.get("centroids", [])
        try:
            data_index = seed_ids.index(seed_id)
        except ValueError:
            data_index = -1

        if data_index >= 0:
            current_label = (
                predicted[data_index] if data_index < len(predicted) else ""
            )
            self.page.review_label_combo.setCurrentText(current_label)
            if data_index < len(centroids):
                x, y = centroids[data_index]
                self.page.image_viewer.set_selection_points(
                    [(float(x), float(y), str(seed_id))]
                )

        self._select_table_seed(seed_id)

    def _select_table_seed(self, seed_id: int):
        if self._syncing_selection:
            return
        self._syncing_selection = True
        try:
            for row in range(self.page.result_table.rowCount()):
                item = self.page.result_table.item(row, 0)
                if item is None:
                    continue
                try:
                    if int(item.text()) == int(seed_id):
                        self.page.result_table.selectRow(row)
                        break
                except ValueError:
                    continue
        finally:
            self._syncing_selection = False

    def _on_image_point_clicked(self, image_x: float, image_y: float):
        """在分类图上点击后单选最近的种子"""
        if not self._is_review_mode() or self._review_result is None:
            return
        review_data = self._review_result.get("review_data") or {}
        centroids = review_data.get("centroids", [])
        seed_ids = review_data.get("seed_ids", [])
        if not centroids or not seed_ids:
            return

        points = np.asarray(centroids, dtype=float)
        distances = np.sum(
            (points[:, :2] - np.array([image_x, image_y])) ** 2, axis=1
        )
        nearest = int(np.argmin(distances))
        index = self.page.seed_combo.findData(int(seed_ids[nearest]))
        if index >= 0:
            self.page.seed_combo.setCurrentIndex(index)

    def _apply_review(self):
        """提交单个种子的标号并触发重训"""
        if not self._is_review_mode() or self._review_result is None:
            self.page.log_edit.append_log(
                "请先在审阅入口完成一次图像预测", "WARNING"
            )
            return

        review_data = self._review_result.get("review_data") or {}
        seed_id = self.page.seed_combo.currentData()
        label = self.page.review_label_combo.currentText().strip()
        if seed_id is None or not label:
            self.page.log_edit.append_log(
                "请选择种子并填写标号", "WARNING"
            )
            return

        seed_ids = review_data.get("seed_ids", [])
        try:
            data_index = seed_ids.index(int(seed_id))
        except ValueError:
            self.page.log_edit.append_log("未找到选中种子的光谱", "ERROR")
            return

        answer = QMessageBox.question(
            self.page,
            "确认审阅",
            f"将种子 {seed_id} 标为 {label}，更新并保存当前模型，"
            "随后自动重新判别当前图像。是否继续？",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.No,
        )
        if answer != QMessageBox.Yes:
            return

        spectra = review_data.get("spectra")
        if spectra is None or data_index >= len(spectra):
            self.page.log_edit.append_log("审阅光谱数据不可用", "ERROR")
            return

        config = self._get_config()
        review_sample = {
            "spectrum": np.asarray(spectra[data_index], dtype=float),
            "source_wavelengths": review_data.get("source_wavelengths"),
            "label": label,
            "source_file": review_data.get("source_file", ""),
            "seed_id": int(seed_id),
            "already_in_source_space": bool(
                review_data.get("already_in_source_space", False)
            ),
        }
        self._current_seed_id = int(seed_id)

        self.review_worker = ReviewUpdateWorker(
            config, review_sample, self._output_dir
        )
        self.review_worker.progress.connect(self._on_progress)
        self.review_worker.log.connect(self.page.log_edit.append_log)
        self.review_worker.result.connect(self._on_review_result)
        self.review_worker.error.connect(self._on_review_error)
        self.review_worker.finished_signal.connect(self._on_review_finished)

        self.page.start_btn.setEnabled(False)
        self.page.stop_btn.setEnabled(True)
        self.page.review_group.setEnabled(False)
        self.review_worker.start()

    def _on_review_result(self, result):
        self._on_result(result)

    def _on_review_error(self, message):
        self.page.log_edit.append_log(message, "ERROR")
        QMessageBox.warning(self.page, "审阅更新失败", message)

    def _on_review_finished(self):
        self.page.start_btn.setEnabled(True)
        self.page.stop_btn.setEnabled(False)
        self.page.review_group.setEnabled(
            self._is_review_mode() and self._review_result is not None
        )
    
    def _on_finished(self):
        self.page.start_btn.setEnabled(True)
        self.page.stop_btn.setEnabled(False)
        self.page.review_group.setEnabled(
            self._is_review_mode() and self._review_result is not None
        )
        self.task_finished.emit(self.last_success, self.last_message)
