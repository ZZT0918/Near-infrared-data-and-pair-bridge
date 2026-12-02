"""文件夹快速判断工作线程。"""
from datetime import datetime
from pathlib import Path

import pandas as pd

from .base_worker import BaseWorker
from .prediction_worker import PredictionWorker


class QuickPredictionWorker(BaseWorker):
    """批量判断文件夹中的高光谱图像与表格，并汇总为 Excel。"""

    SUPPORTED_SUFFIXES = {".hdr", ".xlsx", ".csv"}
    SUMMARY_COLUMNS = [
        "文件类型", "文件", "相对路径", "样本/种子编号",
        "预测类别", "最大概率",
    ]

    def __init__(self, config: dict, output_dir: str, parent=None):
        super().__init__(parent)
        self.config = config
        self.output_dir = output_dir

    def do_work(self):
        """扫描输入文件夹并生成一份汇总结果。"""
        input_dir = Path(self.config.get("quick_input_dir", ""))
        model_dir = Path(self.config.get("model_dir", ""))
        if not input_dir.is_dir():
            self.error.emit(f"快速判断输入文件夹不存在: {input_dir}")
            return
        if not model_dir.is_dir():
            self.error.emit(f"模型目录不存在: {model_dir}")
            return

        recursive = bool(self.config.get("quick_recursive", True))
        files = self._discover_files(
            input_dir, recursive, Path(self.output_dir)
        )
        if not files:
            self.error.emit(
                "输入文件夹中未找到支持的文件"
                "（高光谱 .hdr、Excel .xlsx 或 .csv）"
            )
            return

        self.emit_log(
            f"快速判断扫描完成: 共 {len(files)} 个文件"
            f"（{'包含' if recursive else '不包含'}子文件夹）",
            "INFO",
        )

        summary_rows = []
        detail_rows = []
        for index, file_path in enumerate(files, 1):
            if self.is_cancelled():
                self.emit_log("快速判断已取消", "WARNING")
                return

            progress = 5 + int((index - 1) / len(files) * 80)
            relative_path = file_path.relative_to(input_dir)
            file_type = (
                "高光谱图像"
                if file_path.suffix.lower() == ".hdr"
                else "表格数据"
            )
            self.emit_progress(
                progress,
                f"[{index}/{len(files)}] {relative_path}",
            )
            self.emit_log(f"正在判断: {relative_path}", "INFO")

            detail_dir = (
                Path(self.output_dir) / "quick_details"
                / f"{index:04d}_{self._safe_stem(file_path.stem)}"
            )
            mode = "图像预测" if file_type == "高光谱图像" else "表格预测"
            file_config = dict(self.config)
            file_config.update({
                "data_file": str(file_path),
                "mode": mode,
                "review_mode": False,
            })

            result, error = self._predict_file(file_config, detail_dir)
            if error or result is None:
                message = error or "预测未返回结果"
                self.emit_log(f"跳过 {relative_path}: {message}", "WARNING")
                detail_rows.append({
                    "文件类型": file_type,
                    "文件": file_path.name,
                    "相对路径": str(relative_path),
                    "状态": "失败",
                    "结果数量": 0,
                    "说明": message,
                    "明细目录": str(detail_dir),
                })
                continue

            file_rows = self._build_summary_rows(
                result, file_type, file_path, relative_path
            )
            summary_rows.extend(file_rows)
            detail_rows.append({
                "文件类型": file_type,
                "文件": file_path.name,
                "相对路径": str(relative_path),
                "状态": "成功",
                "结果数量": len(file_rows),
                "说明": "",
                "明细目录": str(detail_dir),
            })

        self.emit_progress(88, "生成汇总 Excel...")
        (
            summary_df, detail_df, statistics_df, condition_df, excel_path
        ) = self._write_workbook(
            summary_rows, detail_rows, input_dir, files
        )
        class_distribution = (
            summary_df.groupby("预测类别").size().to_dict()
            if not summary_df.empty else {}
        )
        successful_files = sum(
            row["状态"] == "成功" for row in detail_rows
        )
        failed_files = len(detail_rows) - successful_files

        self.emit_progress(100, "完成")
        self.emit_log(
            f"快速判断完成: {successful_files} 个文件成功，"
            f"{failed_files} 个文件失败，共 {len(summary_df)} 条结果",
            "SUCCESS",
        )
        self.emit_log(f"汇总 Excel 已保存: {excel_path}", "SUCCESS")
        self.result.emit({
            "mode": "quick",
            "predictions_df": summary_df,
            "probabilities_df": None,
            "n_samples": len(summary_df),
            "n_files": len(files),
            "successful_files": successful_files,
            "failed_files": failed_files,
            "class_distribution": class_distribution,
            "class_labels": sorted(
                str(value) for value in summary_df["预测类别"].unique()
            ) if not summary_df.empty else [],
            "quick_output_path": str(excel_path),
            "quick_detail_df": detail_df,
            "quick_statistics_df": statistics_df,
            "quick_condition_df": condition_df,
        })

    def _predict_file(self, config: dict, output_dir: Path):
        """复用单文件预测流程，返回结果或错误信息。"""
        runner = PredictionWorker(config, str(output_dir))
        captured = {}
        errors = []

        runner.log.connect(
            lambda message, level="INFO": self.emit_log(
                f"  {message}", level
            )
        )
        runner.progress.connect(
            lambda percent, message: self.emit_log(
                f"  [{percent}%] {message}", "INFO"
            )
        )
        runner.result.connect(
            lambda result: captured.setdefault("result", result)
        )
        runner.error.connect(errors.append)
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            runner.do_work()
        except Exception as exc:
            return None, str(exc)
        return captured.get("result"), errors[-1] if errors else ""

    def _build_summary_rows(self, result, file_type, file_path,
                            relative_path):
        """从单文件预测结果提取统一汇总列。"""
        predictions = result.get("predictions_df")
        if predictions is None:
            return []
        probabilities = result.get("probabilities_df")
        rows = []

        for index, (_, row) in enumerate(predictions.iterrows(), 1):
            predicted = str(row.get("预测类别", ""))
            summary = {
                "文件类型": file_type,
                "文件": file_path.name,
                "相对路径": str(relative_path),
                "样本/种子编号": self._result_id(row, index),
                "预测类别": predicted,
                "最大概率": self._max_probability(
                    row, probabilities, index - 1
                ),
            }

            for column, value in row.items():
                column_text = str(column)
                if column_text.startswith("概率_"):
                    summary[column_text] = value
            if probabilities is not None and index - 1 < len(probabilities):
                probability_row = probabilities.iloc[index - 1]
                for column, value in probability_row.items():
                    column_text = str(column)
                    if column_text.startswith("概率_"):
                        summary.setdefault(column_text, value)
            rows.append(summary)
        return rows

    @staticmethod
    def _result_id(row, default_index):
        for column in ("种子编号", "样本ID", "样本编号", "编号"):
            if column in row and pd.notna(row[column]):
                return row[column]
        return default_index

    @staticmethod
    def _max_probability(row, probabilities, probability_index):
        if "最大概率" in row and pd.notna(row["最大概率"]):
            return float(row["最大概率"])
        if probabilities is None or probability_index >= len(probabilities):
            return None
        probability_columns = [
            column for column in probabilities.columns
            if str(column).startswith("概率_")
        ]
        if not probability_columns:
            return None
        values = pd.to_numeric(
            probabilities.iloc[probability_index][probability_columns],
            errors="coerce",
        ).dropna()
        return float(values.max()) if not values.empty else None

    def _write_workbook(self, summary_rows, detail_rows, input_dir, files):
        """写出快速判断汇总工作簿。"""
        output_dir = Path(self.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        excel_path = output_dir / (
            "快速判断结果_"
            f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx"
        )

        summary_df = pd.DataFrame(summary_rows)
        detail_df = pd.DataFrame(detail_rows)
        if not summary_df.empty:
            extra_columns = [
                column for column in summary_df.columns
                if column not in self.SUMMARY_COLUMNS
            ]
            summary_df = summary_df[
                self.SUMMARY_COLUMNS + sorted(extra_columns)
            ]
            statistics_df = (
                summary_df.groupby(
                    ["文件类型", "文件", "预测类别"], dropna=False
                )
                .size()
                .reset_index(name="数量")
            )
        else:
            summary_df = pd.DataFrame(columns=self.SUMMARY_COLUMNS)
            statistics_df = pd.DataFrame(
                columns=["文件类型", "文件", "预测类别", "数量"]
            )

        condition_df = pd.DataFrame([
            ("导出时间", datetime.now().isoformat(timespec="seconds")),
            ("输入文件夹", str(input_dir)),
            ("模型包", self.config.get("model_dir", "")),
            ("校正包", self.config.get("calibration_dir", "")),
            (
                "包含子文件夹",
                "是" if self.config.get("quick_recursive", True) else "否",
            ),
            ("扫描文件数", len(files)),
            ("成功文件数", len(detail_df[detail_df["状态"] == "成功"])
             if not detail_df.empty else 0),
            ("失败文件数", len(detail_df[detail_df["状态"] == "失败"])
             if not detail_df.empty else 0),
        ], columns=["项目", "内容"])

        with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:
            summary_df.to_excel(writer, sheet_name="识别汇总", index=False)
            statistics_df.to_excel(
                writer, sheet_name="类别统计", index=False
            )
            detail_df.to_excel(writer, sheet_name="处理明细", index=False)
            condition_df.to_excel(
                writer, sheet_name="判断条件", index=False
            )
            for worksheet in writer.book.worksheets:
                worksheet.freeze_panes = "A2"
                worksheet.sheet_view.showGridLines = False

        return (
            summary_df,
            detail_df,
            statistics_df,
            condition_df,
            excel_path,
        )

    @classmethod
    def _discover_files(cls, input_dir: Path, recursive: bool,
                        output_dir: Path = None):
        candidates = (
            input_dir.rglob("*") if recursive else input_dir.glob("*")
        )
        input_resolved = input_dir.resolve()
        output_resolved = output_dir.resolve() if output_dir else None
        files = []
        for path in candidates:
            if (not path.is_file()
                    or path.suffix.lower() not in cls.SUPPORTED_SUFFIXES
                    or path.name.startswith("~$")):
                continue
            if output_resolved is not None:
                try:
                    relative = path.resolve().relative_to(output_resolved)
                except ValueError:
                    relative = None
                if relative is not None:
                    if output_resolved != input_resolved:
                        continue
                    if (path.name.startswith("快速判断结果_")
                            or relative.parts[0] == "quick_details"):
                        continue
            files.append(path)
        return sorted(
            files,
            key=lambda path: path.relative_to(input_dir).as_posix().lower(),
        )

    @staticmethod
    def _safe_stem(stem: str):
        safe = "".join(
            character if character.isalnum() or character in "-_" else "_"
            for character in stem
        ).strip("_")
        return safe[:80] or "file"
