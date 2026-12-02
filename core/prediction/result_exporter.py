"""模型判断结果导出。"""
import json
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


class PredictionResultExporter:
    """导出预测表、概率明细、判断说明和图像分类结果。"""

    @classmethod
    def export(cls, result: dict, output_path: str, context: dict = None):
        """按文件后缀导出结果，返回本次实际生成的文件列表。"""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        suffix = path.suffix.lower()

        if suffix == ".xlsx":
            return cls.export_excel(result, path, context)
        if suffix == ".csv":
            return cls.export_csv(result, path, context)
        raise ValueError("导出格式仅支持 .xlsx 或 .csv")

    @classmethod
    def export_excel(cls, result: dict, path: Path,
                     context: dict = None):
        """导出多工作表 Excel，并嵌入图像分类图。"""
        predictions = result.get("predictions_df")
        if predictions is None:
            raise ValueError("当前没有可导出的预测结果表")

        probabilities = result.get("probabilities_df")
        info = cls._build_info_dataframe(result, context)
        exported = [Path(path)]
        image_source, temporary_image = cls._classification_image_source(
            result
        )
        try:
            with pd.ExcelWriter(path, engine="openpyxl") as writer:
                predictions.to_excel(
                    writer, sheet_name="判断结果", index=False
                )
                if probabilities is not None and not probabilities.empty:
                    probabilities.to_excel(
                        writer, sheet_name="类别概率", index=False
                    )
                info.to_excel(writer, sheet_name="判断说明", index=False)

                for worksheet in writer.book.worksheets:
                    worksheet.freeze_panes = "A2"
                    worksheet.sheet_view.showGridLines = False

                if image_source is not None:
                    from openpyxl.drawing.image import Image as ExcelImage

                    image_sheet = writer.book.create_sheet("分类图")
                    excel_image = ExcelImage(str(image_source))
                    image_sheet.add_image(excel_image, "A1")
                    image_sheet.sheet_view.showGridLines = False
        finally:
            if temporary_image and image_source is not None:
                image_source.unlink(missing_ok=True)

        return exported

    @classmethod
    def export_csv(cls, result: dict, path: Path,
                   context: dict = None):
        """导出主表，并生成概率、分类图和说明配套文件。"""
        predictions = result.get("predictions_df")
        if predictions is None:
            raise ValueError("当前没有可导出的预测结果表")

        path.parent.mkdir(parents=True, exist_ok=True)
        exported = [Path(path)]
        predictions.to_csv(path, index=False, encoding="utf-8-sig")

        probabilities = result.get("probabilities_df")
        if probabilities is not None and not probabilities.empty:
            probability_path = path.with_name(
                f"{path.stem}_类别概率.csv"
            )
            probabilities.to_csv(
                probability_path, index=False, encoding="utf-8-sig"
            )
            exported.append(probability_path)

        image_source, temporary_image = cls._classification_image_source(
            result
        )
        if image_source is not None:
            image_path = path.with_name(f"{path.stem}_分类图.png")
            image_path.write_bytes(Path(image_source).read_bytes())
            exported.append(image_path)
            if temporary_image:
                image_source.unlink(missing_ok=True)

        info_path = path.with_name(f"{path.stem}_判断说明.json")
        info = cls._build_info_dataframe(result, context)
        info_path.write_text(
            json.dumps(
                info.to_dict(orient="records"),
                ensure_ascii=False,
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        exported.append(info_path)
        return exported

    @classmethod
    def _classification_image_source(cls, result: dict):
        """返回可嵌入的分类图文件，必要时从数组生成临时 PNG。"""
        png_path = result.get("classification_png")
        if png_path and Path(png_path).is_file():
            return Path(png_path), False

        image = result.get("classification_image")
        if image is None:
            return None, False

        image_array = np.asarray(image)
        if image_array.dtype != np.uint8:
            image_array = np.clip(image_array, 0, 255).astype(np.uint8)

        temp_file = tempfile.NamedTemporaryFile(
            suffix=".png", delete=False
        )
        temp_file.close()
        try:
            from PIL import Image

            Image.fromarray(image_array).save(temp_file.name)
        except Exception:
            Path(temp_file.name).unlink(missing_ok=True)
            raise
        return Path(temp_file.name), True

    @staticmethod
    def _build_info_dataframe(result: dict, context: dict = None):
        """生成判断条件与统计说明。"""
        context = context or {}
        predictions = result.get("predictions_df")
        n_results = (
            result.get("n_samples")
            or result.get("n_regions")
            or (len(predictions) if predictions is not None else 0)
        )
        review_summary = result.get("review_summary") or {}
        class_distribution = result.get("class_distribution") or {}

        rows = [
            ("导出时间", datetime.now().isoformat(timespec="seconds")),
            (
                "判断入口",
                "审阅" if context.get("review_mode") else "查看",
            ),
            ("判断模式", context.get("mode", result.get("mode", ""))),
            ("数据文件", context.get("data_file", "")),
            ("模型包", context.get("model_dir", "")),
            ("校正包", context.get("calibration_dir", "")),
            ("结果数量", int(n_results) if n_results else 0),
            (
                "类别分布",
                json.dumps(
                    class_distribution, ensure_ascii=False, default=str
                ),
            ),
            (
                "审阅更新",
                "是" if result.get("review_updated") else "否",
            ),
        ]
        if review_summary:
            rows.extend([
                ("原训练样本数", review_summary.get("n_base_samples", 0)),
                ("审阅修订数", review_summary.get("n_review_samples", 0)),
                ("重新建模样本数", review_summary.get("n_total_samples", 0)),
            ])

        return pd.DataFrame(rows, columns=["项目", "内容"])
