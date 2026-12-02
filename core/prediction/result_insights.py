"""模型判断结果的置信度与类别解释。"""
import pandas as pd


def build_result_insights(result: dict, confidence_threshold=0.6):
    predictions = result.get("predictions_df")
    probabilities = result.get("probabilities_df")
    report = {
        "n_results": 0,
        "class_distribution": {},
        "mean_confidence": None,
        "low_confidence_count": 0,
        "low_confidence_df": pd.DataFrame(),
        "text": "",
    }
    if predictions is None:
        return report

    predictions = predictions.copy()
    report["n_results"] = int(len(predictions))
    if "预测类别" in predictions.columns:
        distribution = predictions["预测类别"].astype(str).value_counts()
        report["class_distribution"] = {
            str(label): int(count)
            for label, count in distribution.items()
        }

    confidence = pd.Series(dtype=float)
    if "最大概率" in predictions.columns:
        confidence = pd.to_numeric(
            predictions["最大概率"], errors="coerce"
        )
    elif probabilities is not None and not probabilities.empty:
        probability_columns = [
            column for column in probabilities.columns
            if str(column).startswith("概率_")
        ]
        if probability_columns:
            confidence = pd.to_numeric(
                probabilities[probability_columns].max(axis=1),
                errors="coerce",
            )
            if len(confidence) == len(predictions):
                predictions["最大概率"] = confidence.to_numpy()

    if not confidence.empty:
        values = confidence.dropna()
        if not values.empty:
            report["mean_confidence"] = float(values.mean())
            low_mask = confidence < float(confidence_threshold)
            report["low_confidence_count"] = int(low_mask.fillna(False).sum())
            report["low_confidence_df"] = predictions.loc[
                low_mask.fillna(False)
            ].copy()

    lines = [
        f"判断记录: {report['n_results']}",
        "类别分布: " + (
            ", ".join(
                f"{label}:{count}"
                for label, count in report["class_distribution"].items()
            ) or "-"
        ),
    ]
    if report["mean_confidence"] is not None:
        lines.append(f"平均置信度: {report['mean_confidence']:.4f}")
        lines.append(
            f"置信度低于{confidence_threshold:.2f}的记录: "
            f"{report['low_confidence_count']}"
        )
    else:
        lines.append("当前结果未包含概率信息")
    report["text"] = "\n".join(lines)
    return report
