"""训练校正包工作线程

输入仪器 A(源域) 与 B(目标域) 两台仪器的数据，训练一个 B→A 的校正包：
    - A、B 波长可相同也可不同；若不同，先把 B 插值到 A 的波长轴。
    - 用与「模型校正」完全一致的校正方法(CalibrationRegistry)训练校正器。
    - 若勾选「IS-PAT 逐行配对」，把 A、B 的每一行一一对应作为配对样本，
      供 IS-PAT（内部键 ispat）及其它配对方法做逐行监督校正。
    - 保存为独立校正包目录，可在「模型判断」页加载。
"""
import numpy as np
import pandas as pd
from pathlib import Path
from .base_worker import BaseWorker
from core.constants import calibration_method_label
from core.wavelength_selection import select_from_config
import logging

logger = logging.getLogger(__name__)


class CalibrationPackageWorker(BaseWorker):
    """训练 B→A 校正包后台线程"""

    def __init__(self, source_file: str, target_file: str,
                 output_dir: str, config: dict, parent=None):
        super().__init__(parent)
        self.source_file = source_file      # 仪器A（源域）
        self.target_file = target_file      # 仪器B（目标域）
        self.output_dir = output_dir
        self.config = config

    # ------------------------------------------------------------------
    @staticmethod
    def _load_table(path):
        if str(path).endswith(".csv"):
            return pd.read_csv(path, encoding="utf-8-sig")
        return pd.read_excel(path)

    @staticmethod
    def _extract_spectra(df):
        """从表格中识别数值型波长列，返回 (X, wavelengths, wl_cols)"""
        wl_cols, wavelengths = [], []
        for col in df.columns:
            try:
                wl = float(col)
                wl_cols.append(col)
                wavelengths.append(wl)
            except (ValueError, TypeError):
                pass
        if not wl_cols:
            return None, [], []
        X = df[wl_cols].values.astype(np.float64)
        return X, wavelengths, wl_cols

    @staticmethod
    def _extract_labels(df, preferred=""):
        """读取配对标签列，用于 IS-PAT 自动 K 的分层交叉验证。"""
        candidates = [
            preferred,
            "分组",
            "类别",
            "标签",
            "label",
            "Label",
            "class",
            "Class",
        ]
        column_lookup = {
            str(column).strip().lower(): column for column in df.columns
        }
        for candidate in candidates:
            key = str(candidate or "").strip().lower()
            column = column_lookup.get(key)
            if column is not None:
                return df[column].to_numpy()
        return None

    # ------------------------------------------------------------------
    def do_work(self):
        self.emit_log("开始训练校正包...", "INFO")
        self.emit_progress(0, "加载数据...")

        try:
            if not self.source_file or not Path(self.source_file).exists():
                self.error.emit("源域(A)数据文件不存在")
                return
            if not self.target_file or not Path(self.target_file).exists():
                self.error.emit("目标域(B)数据文件不存在")
                return

            # ---- 读取 A / B ----
            df_a = self._load_table(self.source_file)
            df_b = self._load_table(self.target_file)

            X_a, wl_a, _ = self._extract_spectra(df_a)
            X_b, wl_b, _ = self._extract_spectra(df_b)

            if X_a is None:
                self.error.emit("源域(A)未检测到波长列（数值列名）")
                return
            if X_b is None:
                self.error.emit("目标域(B)未检测到波长列（数值列名）")
                return

            original_wl_a = list(wl_a)
            original_wl_b = list(wl_b)
            selection_a = select_from_config(X_a, wl_a, self.config)
            selection_b = select_from_config(X_b, wl_b, self.config)
            X_a = selection_a.X
            X_b = selection_b.X
            wl_a = selection_a.wavelengths.tolist()
            wl_b = selection_b.wavelengths.tolist()
            self.emit_log(f"源域A{selection_a.summary}", "INFO")
            self.emit_log(f"目标域B{selection_b.summary}", "INFO")

            self.emit_log(
                f"源域A: {X_a.shape[0]}样本, {X_a.shape[1]}波段 "
                f"[{wl_a[0]:.2f}-{wl_a[-1]:.2f}]", "INFO")
            self.emit_log(
                f"目标域B: {X_b.shape[0]}样本, {X_b.shape[1]}波段 "
                f"[{wl_b[0]:.2f}-{wl_b[-1]:.2f}]", "INFO")

            cal_name = self.config.get("calibration_method", "mean_std")
            method_label = calibration_method_label(cal_name)
            paired = bool(self.config.get("paired", False))
            pds_window = int(self.config.get("pds_window", 5))
            n_components = int(self.config.get("n_components", 20))
            cv_folds = int(self.config.get("cv_folds", 5))
            cv_repeats = int(self.config.get("cv_repeats", 5))
            auto_select_k = bool(
                self.config.get("auto_select_k", cal_name == "ispat")
            )

            self.emit_progress(20, "波长对齐...")

            # ---- 波长对齐：把 B 插值到 A 的波长轴 ----
            from core.pipeline.wavelength_aligner import WavelengthAligner
            aligner = WavelengthAligner()
            aligner.fit(wl_a)

            wl_match = (
                len(wl_a) == len(wl_b)
                and all(abs(a - b) < 0.01 for a, b in zip(wl_a, wl_b))
            )
            if wl_match:
                X_b_aligned = X_b
                self.emit_log("A、B 波长完全一致，无需插值", "INFO")
            else:
                # 提示重叠度
                a_min, a_max = min(wl_a), max(wl_a)
                b_min, b_max = min(wl_b), max(wl_b)
                overlap = max(0.0, min(a_max, b_max) - max(a_min, b_min))
                a_range = (a_max - a_min) or 1.0
                self.emit_log(
                    f"A、B 波长不同，将 B 插值到 A 波长轴 "
                    f"(B:{len(wl_b)}→A:{len(wl_a)}波段, 重叠度{overlap / a_range:.1%})",
                    "INFO")
                X_b_aligned = aligner.transform(X_b, wl_b)

            if self.is_cancelled():
                return

            self.emit_progress(50, "拟合校正器...")

            # ---- 逐行配对（1:1）----
            X_paired_source = None
            X_paired_target = None
            y_paired_source = None
            if paired:
                n_pair = min(X_a.shape[0], X_b_aligned.shape[0])
                if n_pair < 1:
                    self.emit_log("配对模式：A/B 样本数为 0，改用非配对", "WARNING")
                else:
                    X_paired_source = X_a[:n_pair]
                    X_paired_target = X_b_aligned[:n_pair]
                    labels_a = self._extract_labels(
                        df_a, self.config.get("label_column", "")
                    )
                    if labels_a is not None:
                        y_paired_source = np.asarray(labels_a)[:n_pair]
                    self.emit_log(
                        f"逐行配对启用: A、B 前 {n_pair} 行一一对应", "INFO")
                    if X_a.shape[0] != X_b_aligned.shape[0]:
                        self.emit_log(
                            f"注意: A({X_a.shape[0]})与B({X_b_aligned.shape[0]})"
                            f"行数不同，按前 {n_pair} 行对齐", "WARNING")
            elif cal_name == "ispat" and auto_select_k:
                self.emit_log(
                    "IS-PAT 自动 K 需要逐行配对；本次将回退为固定 K",
                    "WARNING",
                )

            # ---- 用与模型校正一致的方法拟合校正器 ----
            from core.calibration.registry import CalibrationRegistry
            calib_registry = CalibrationRegistry(
                pds_window=pds_window,
                n_components=n_components,
                cv_folds=cv_folds,
                cv_repeats=cv_repeats,
                auto_select_k=auto_select_k,
                random_state=42,
            )
            calibrator = calib_registry.get(cal_name)
            if calibrator is None:
                self.error.emit(f"校正方法不存在: {method_label}")
                return

            try:
                fit_kwargs = {}
                if cal_name == "ispat" and y_paired_source is not None:
                    fit_kwargs["y_paired_source"] = y_paired_source
                calibrator.fit(
                    X_a, X_b_aligned,
                    X_paired_source=X_paired_source,
                    X_paired_target=X_paired_target,
                    **fit_kwargs,
                )
            except Exception as e:
                import traceback
                logger.error(traceback.format_exc())
                self.error.emit(f"校正器拟合失败 [{method_label}]: {e}")
                return

            self.emit_log(f"校正器拟合完成: {method_label}"
                          + ("（逐行配对）" if X_paired_source is not None else ""),
                          "SUCCESS")
            calibration_params = calibrator.get_params()
            if cal_name == "ds_ridge_cv":
                self.emit_log(
                    "岭正则DS选参: "
                    f"alpha={calibration_params.get('selected_alpha')}, "
                    f"校正集折外得分={calibration_params.get('cv_score')}",
                    "INFO",
                )
            elif cal_name == "ds_pcr_cv":
                self.emit_log(
                    "DS-PCR选参: "
                    f"K={calibration_params.get('selected_n_components')}, "
                    f"校正集折外得分={calibration_params.get('cv_score')}",
                    "INFO",
                )
            elif cal_name == "ispat":
                selected_k = calibration_params.get(
                    "selected_n_components"
                )
                if selected_k is not None:
                    metric_label = (
                        "重构RMSE"
                        if calibration_params.get("selection_metric")
                        == "negative_rmse"
                        else "分类准确率"
                    )
                    self.emit_log(
                        "IS-PAT 自动选参: "
                        f"K={selected_k}, "
                        f"准则={metric_label}, "
                        f"CV得分={calibration_params.get('cv_score')}",
                        "INFO",
                    )
                else:
                    self.emit_log(
                        f"IS-PAT 使用固定 K={calibration_params.get('n_components')}",
                        "INFO",
                    )

            if self.is_cancelled():
                return

            self.emit_progress(70, "评估校正效果...")

            # ---- 评估：B 迁移到 A 后，与 A 的分布差异应下降 ----
            try:
                X_b_cal = calibrator.transform(X_b_aligned)
                before = float(np.linalg.norm(
                    X_a.mean(axis=0) - X_b_aligned.mean(axis=0)))
                after = float(np.linalg.norm(
                    X_a.mean(axis=0) - X_b_cal.mean(axis=0)))
                self.emit_log(
                    f"均值谱差异(L2): 校正前 {before:.4f} → 校正后 {after:.4f}",
                    "INFO")

                paired_rmse = None
                if X_paired_source is not None:
                    n_pair = X_paired_source.shape[0]
                    X_bc_pair = calibrator.transform(X_paired_target)
                    paired_rmse = float(np.sqrt(
                        np.mean((X_paired_source - X_bc_pair) ** 2)))
                    self.emit_log(
                        f"配对样本迁移后 RMSE(vs A): {paired_rmse:.6f}", "INFO")
            except Exception as e:
                self.emit_log(f"评估校正效果时出错: {e}", "WARNING")
                before = after = paired_rmse = None

            self.emit_progress(85, "保存校正包...")

            # ---- 保存校正包 ----
            from core.calibration.calibration_package import CalibrationPackage
            from datetime import datetime

            package = CalibrationPackage(
                source_wavelengths=wl_a,
                target_wavelengths=wl_b,
                aligner=aligner,
                calibrator=calibrator,
                calibration_name=cal_name,
                paired=(X_paired_source is not None),
                calibration_params=calibration_params,
                metadata={
                    "created_at": datetime.now().isoformat(timespec="seconds"),
                    "source_file": str(Path(self.source_file).name),
                    "target_file": str(Path(self.target_file).name),
                    "n_source_samples": int(X_a.shape[0]),
                    "n_target_samples": int(X_b.shape[0]),
                    "source_selection": selection_a.metadata(),
                    "target_selection": selection_b.metadata(),
                    "source_original_wavelengths": original_wl_a,
                    "target_original_wavelengths": original_wl_b,
                    "n_components": n_components,
                    "selected_n_components": calibration_params.get(
                        "selected_n_components"
                    ),
                    "auto_select_k": auto_select_k,
                    "pds_window": pds_window,
                    "cv_folds": cv_folds,
                    "cv_repeats": cv_repeats,
                    "calibration_params": calibration_params,
                    "mean_diff_before": before,
                    "mean_diff_after": after,
                    "paired_rmse": paired_rmse,
                },
            )

            out_dir = Path(self.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            pkg_dir = package.save(out_dir)
            self.emit_log(f"校正包已保存: {pkg_dir}", "SUCCESS")

            self.emit_progress(100, "完成")

            # 生成一个可展示的摘要表
            summary = pd.DataFrame([{
                "校正方法": method_label,
                "逐行配对": "是" if package.paired else "否",
                "选中超参数": (
                    f"alpha={calibration_params.get('selected_alpha')}"
                    if cal_name == "ds_ridge_cv"
                    else (
                        (
                            f"K={calibration_params.get('selected_n_components')}"
                            if calibration_params.get(
                                "selected_n_components"
                            ) is not None
                            else (
                                f"固定K={calibration_params.get('n_components')}"
                                if cal_name == "ispat"
                                else "-"
                            )
                        )
                        if cal_name in {"ds_pcr_cv", "ispat"}
                        else "-"
                    )
                ),
                "A原始波段数": len(original_wl_a),
                "B原始波段数": len(original_wl_b),
                "A参与校正波段数": len(wl_a),
                "B参与校正波段数": len(wl_b),
                "A实际范围(nm)": f"{wl_a[0]:.2f}-{wl_a[-1]:.2f}",
                "B实际范围(nm)": f"{wl_b[0]:.2f}-{wl_b[-1]:.2f}",
                "A样本数": int(X_a.shape[0]),
                "B样本数": int(X_b.shape[0]),
                "均值谱差异_校正前": round(before, 6) if before is not None else "-",
                "均值谱差异_校正后": round(after, 6) if after is not None else "-",
                "配对RMSE": round(paired_rmse, 6) if paired_rmse is not None else "-",
                "校正包路径": pkg_dir,
            }])

            self.result.emit({
                "summary_df": summary,
                "package_dir": pkg_dir,
                "calibration_method": cal_name,
            })

        except Exception as e:
            import traceback
            logger.error(traceback.format_exc())
            self.error.emit(str(e))
