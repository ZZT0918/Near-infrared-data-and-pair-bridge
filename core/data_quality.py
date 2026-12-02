"""光谱表格数据体检与绘图摘要。"""
from pathlib import Path

import numpy as np
import pandas as pd


def load_table(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, encoding="utf-8-sig")
    return pd.read_excel(path)


def wavelength_columns(df):
    columns, wavelengths = [], []
    for column in df.columns:
        try:
            wavelength = float(column)
        except (TypeError, ValueError):
            continue
        columns.append(column)
        wavelengths.append(wavelength)
    return columns, np.asarray(wavelengths, dtype=float)


def analyze_table(df, label_column=""):
    wl_columns, wavelengths = wavelength_columns(df)
    report = {
        "n_samples": int(len(df)),
        "n_wavelengths": int(len(wl_columns)),
        "wavelength_min": None,
        "wavelength_max": None,
        "missing_values": 0,
        "nonfinite_values": 0,
        "duplicate_wavelengths": [],
        "negative_ratio": 0.0,
        "constant_bands": 0,
        "class_distribution": {},
        "imbalance_ratio": 1.0,
        "warnings": [],
        "wavelengths": wavelengths.tolist(),
        "mean_spectrum": [],
        "q25_spectrum": [],
        "q75_spectrum": [],
    }
    if not wl_columns:
        report["warnings"].append("未检测到数值型波长列")
        return report

    X = df[wl_columns].apply(pd.to_numeric, errors="coerce").to_numpy(
        dtype=float
    )
    finite_wavelengths = wavelengths[np.isfinite(wavelengths)]
    if finite_wavelengths.size:
        report["wavelength_min"] = float(np.min(finite_wavelengths))
        report["wavelength_max"] = float(np.max(finite_wavelengths))

    report["missing_values"] = int(np.isnan(X).sum())
    report["nonfinite_values"] = int((~np.isfinite(X)).sum())
    unique, counts = np.unique(
        wavelengths[np.isfinite(wavelengths)], return_counts=True
    )
    report["duplicate_wavelengths"] = [
        float(value) for value, count in zip(unique, counts) if count > 1
    ]
    finite_values = X[np.isfinite(X)]
    if finite_values.size:
        report["negative_ratio"] = float(np.mean(finite_values < 0))
    if X.shape[1]:
        report["constant_bands"] = int(
            np.sum(np.nanstd(X, axis=0) <= 1e-12)
        )
        report["mean_spectrum"] = np.nanmean(X, axis=0).tolist()
        report["q25_spectrum"] = np.nanpercentile(X, 25, axis=0).tolist()
        report["q75_spectrum"] = np.nanpercentile(X, 75, axis=0).tolist()

    if label_column and label_column in df.columns:
        counts = df[label_column].astype(str).value_counts(dropna=False)
        report["class_distribution"] = {
            str(label): int(count) for label, count in counts.items()
        }
        if len(counts):
            report["imbalance_ratio"] = float(counts.max() / counts.min())

    warnings = report["warnings"]
    if report["missing_values"]:
        warnings.append(f"存在{report['missing_values']}个缺失值")
    if report["nonfinite_values"]:
        warnings.append(f"存在{report['nonfinite_values']}个非有限值")
    if report["duplicate_wavelengths"]:
        warnings.append(
            f"存在{len(report['duplicate_wavelengths'])}个重复波长"
        )
    if report["constant_bands"]:
        warnings.append(f"存在{report['constant_bands']}个恒定波段")
    if report["imbalance_ratio"] >= 3:
        warnings.append(
            f"类别样本不平衡，最大/最小比例为"
            f"{report['imbalance_ratio']:.1f}"
        )
    if report["negative_ratio"] >= 0.05:
        warnings.append(
            f"负值占有效数据的{report['negative_ratio']:.1%}"
        )
    if len(wl_columns) < 2:
        warnings.append("有效波段少于2个，无法进行光谱建模")
    if not warnings:
        warnings.append("未发现明显的数据质量问题")
    return report


def format_health_report(report):
    lines = [
        "数据概况",
        f"样本数: {report.get('n_samples', 0)}",
        f"波段数: {report.get('n_wavelengths', 0)}",
    ]
    wl_min = report.get("wavelength_min")
    wl_max = report.get("wavelength_max")
    if wl_min is not None and wl_max is not None:
        lines.append(f"波长范围: {wl_min:.2f}-{wl_max:.2f} nm")
    lines.extend([
        "",
        "质量检查",
        f"缺失值: {report.get('missing_values', 0)}",
        f"非有限值: {report.get('nonfinite_values', 0)}",
        f"重复波长: {len(report.get('duplicate_wavelengths', []))}",
        f"恒定波段: {report.get('constant_bands', 0)}",
    ])
    distribution = report.get("class_distribution") or {}
    if distribution:
        lines.append(
            "类别分布: "
            + ", ".join(
                f"{label}:{count}"
                for label, count in distribution.items()
            )
        )
    lines.extend(["", "检查结论"])
    lines.extend(f"- {warning}" for warning in report.get("warnings", []))
    return "\n".join(lines)
