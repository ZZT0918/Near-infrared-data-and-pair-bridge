"""生成可直接浏览或打印的 HTML 模型判断报告。"""
import base64
import html
import io
import json
from datetime import datetime
from pathlib import Path

import numpy as np

from .result_insights import build_result_insights


class PredictionReportExporter:
    """输出包含数据、统计、判断条件和图像的单文件 HTML。"""

    @classmethod
    def export_html(cls, result: dict, output_path, context=None):
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        context = context or {}
        insights = build_result_insights(result)

        sections = []
        sections.append(
            cls._table(
                "判断条件",
                {
                    "生成时间": datetime.now().isoformat(timespec="seconds"),
                    "判断入口": (
                        "审阅" if context.get("review_mode")
                        else "快速判断"
                        if result.get("mode") == "quick"
                        else "查看"
                    ),
                    "数据": (
                        context.get("data_file")
                        or context.get("quick_input_dir")
                        or ""
                    ),
                    "模型包": context.get("model_dir", ""),
                    "校正包": context.get("calibration_dir", ""),
                },
            )
        )
        sections.append(cls._pre("结果解释", insights["text"]))

        dataframe_sections = (
            ("识别汇总", "predictions_df"),
            ("文件明细", "quick_detail_df"),
            ("类别统计", "quick_statistics_df"),
            ("判断条件明细", "quick_condition_df"),
            ("类别概率", "probabilities_df"),
        )
        for title, key in dataframe_sections:
            dataframe = result.get(key)
            if dataframe is not None and not dataframe.empty:
                sections.append(cls._dataframe(title, dataframe))

        low_confidence = insights.get("low_confidence_df")
        if low_confidence is not None and not low_confidence.empty:
            sections.append(
                cls._dataframe("低置信度记录", low_confidence)
            )

        image_data = cls._image_data_uri(result)
        if image_data:
            sections.append(
                '<section><h2>分类图</h2>'
                f'<img class="result-image" src="{image_data}" />'
                "</section>"
            )

        metadata = cls._load_model_metadata(context.get("model_dir"))
        if metadata:
            sections.append(
                cls._pre(
                    "模型元数据",
                    json.dumps(metadata, ensure_ascii=False, indent=2),
                )
            )

        document = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>HyperSpec NIR 模型判断报告</title>
<style>
body {{ font-family: "Microsoft YaHei", Arial, sans-serif;
        margin: 28px; color: #1f2933; background: #fff; }}
h1 {{ font-size: 24px; border-bottom: 3px solid #2563eb;
      padding-bottom: 8px; }}
h2 {{ font-size: 17px; margin-top: 24px; color: #174ea6; }}
table {{ border-collapse: collapse; width: 100%; font-size: 12px; }}
th, td {{ border: 1px solid #d7dde5; padding: 6px 8px; text-align: left; }}
th {{ background: #eef4ff; }}
pre {{ white-space: pre-wrap; background: #f6f8fa;
       border: 1px solid #d7dde5; padding: 12px; font-size: 12px; }}
.result-image {{ max-width: 100%; border: 1px solid #d7dde5; }}
.meta {{ color: #667085; font-size: 11px; }}
@media print {{ body {{ margin: 10mm; }} h2 {{ page-break-after: avoid; }} }}
</style>
</head>
<body>
<h1>HyperSpec NIR 模型判断报告</h1>
<div class="meta">本报告由 HyperSpec NIR System 自动生成</div>
{''.join(sections)}
</body>
</html>
"""
        path.write_text(document, encoding="utf-8")
        return path

    @staticmethod
    def _table(title, values):
        rows = "".join(
            f"<tr><th>{html.escape(str(key))}</th>"
            f"<td>{html.escape(str(value))}</td></tr>"
            for key, value in values.items()
        )
        return (
            f"<section><h2>{html.escape(title)}</h2>"
            f"<table>{rows}</table></section>"
        )

    @staticmethod
    def _pre(title, text):
        return (
            f"<section><h2>{html.escape(title)}</h2>"
            f"<pre>{html.escape(str(text))}</pre></section>"
        )

    @staticmethod
    def _dataframe(title, dataframe):
        table = dataframe.to_html(
            index=False, border=0, classes="result-table", escape=True
        )
        return f"<section><h2>{html.escape(title)}</h2>{table}</section>"

    @staticmethod
    def _image_data_uri(result):
        image_path = result.get("classification_png")
        if image_path and Path(image_path).is_file():
            payload = Path(image_path).read_bytes()
            return "data:image/png;base64," + base64.b64encode(
                payload
            ).decode("ascii")
        image = result.get("classification_image")
        if image is None:
            return ""
        array = np.asarray(image)
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)
        try:
            from PIL import Image

            buffer = io.BytesIO()
            Image.fromarray(array).save(buffer, format="PNG")
        except Exception:
            return ""
        return "data:image/png;base64," + base64.b64encode(
            buffer.getvalue()
        ).decode("ascii")

    @staticmethod
    def _load_model_metadata(model_dir):
        if not model_dir:
            return {}
        path = Path(model_dir) / "metadata.json"
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
