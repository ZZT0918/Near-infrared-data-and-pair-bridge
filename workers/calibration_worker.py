"""数据校正工作线程 - 支持域适应和校正包生成"""
import numpy as np
import pandas as pd
from pathlib import Path
from collections import Counter
from .base_worker import BaseWorker
from core.constants import calibration_method_label
from core.preprocessing.registry import PreprocessorRegistry
from core.models.classifier_factory import ClassifierFactory
from core.evaluation.plots import PlotGenerator
from core.wavelength_selection import select_from_config
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from core.models.search_spaces import get_search_space
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder
import json
import logging

logger = logging.getLogger(__name__)


class CalibrationWorker(BaseWorker):
    """数据校正后台线程 - 域适应与迁移学习"""

    def __init__(self, source_file: str, target_files: list, output_dir: str, config: dict, parent=None):
        super().__init__(parent)
        self.source_file = source_file
        self.target_files = target_files  # 可能有多个目标域
        self.output_dir = output_dir
        self.config = config

    def do_work(self):
        self.emit_log("开始校正搜索...", "INFO")
        self.emit_progress(0, "加载源域数据...")

        try:
            # 读取源域数据
            if self.source_file.endswith('.csv'):
                df_source = pd.read_csv(self.source_file, encoding='utf-8-sig')
            else:
                df_source = pd.read_excel(self.source_file)

            label_col = self.config.get("label_column", "")
            if not label_col or label_col not in df_source.columns:
                self.error.emit(f"标签列 '{label_col}' 不存在")
                return

            # 分离标签和光谱数据
            y_source = df_source[label_col].values

            # 识别波长列
            wavelength_cols = []
            wavelengths = []
            for col in df_source.columns:
                try:
                    wl = float(col)
                    wavelength_cols.append(col)
                    wavelengths.append(wl)
                except (ValueError, TypeError):
                    pass

            if not wavelength_cols:
                self.error.emit("源域未检测到波长列（数值列名）")
                return

            X_source = df_source[wavelength_cols].values.astype(np.float64)
            source_selection = select_from_config(
                X_source, wavelengths, self.config
            )
            X_source = source_selection.X
            wavelengths = source_selection.wavelengths.tolist()
            self.emit_log(f"源域{source_selection.summary}", "INFO")
            selection_metadata = source_selection.metadata()

            # 编码标签
            le = LabelEncoder()
            y_source_encoded = le.fit_transform(y_source)
            class_names = list(le.classes_)

            # 显示各类别样本数
            class_dist = Counter(y_source)
            dist_str = ", ".join(f"{k}:{v}" for k, v in sorted(class_dist.items(), key=lambda x: -x[1]))
            self.emit_log(
                f"源域数据: {X_source.shape[0]}样本, {X_source.shape[1]}波段, "
                f"{len(class_names)}类别", "INFO")
            self.emit_log(f"各类别样本分布: {dist_str}", "INFO")

            # ============ 数据分割 ============
            external_test_per_class = self.config.get("external_test_per_class", 0)
            calibration_per_class = self.config.get("calibration_per_class", 0)

            # 分割外部测试集和校正集
            X_train, y_train, X_external, y_external, X_calib, y_calib = self._split_data(
                X_source, y_source_encoded, class_names,
                external_test_per_class, calibration_per_class
            )

            self.emit_log(
                f"数据分割: 训练={X_train.shape[0]}, 外部测试={X_external.shape[0] if X_external is not None else 0}, "
                f"校正={X_calib.shape[0] if X_calib is not None else 0}", "INFO")

            # ============ 加载目标域数据 ============
            target_data_list = []
            auto_align = self.config.get("auto_align", False)

            for i, target_file in enumerate(self.target_files):
                if not target_file:
                    self.emit_log(f"目标域{i+1}文件路径为空，跳过", "INFO")
                    continue
                try:
                    self.emit_log(f"正在加载目标域{i+1}: {target_file}", "INFO")
                    if target_file.endswith('.csv'):
                        df_target = pd.read_csv(target_file, encoding='utf-8-sig')
                    else:
                        df_target = pd.read_excel(target_file)

                    if label_col not in df_target.columns:
                        self.emit_log(f"目标域{i+1}缺少标签列'{label_col}'，跳过", "WARNING")
                        continue

                    y_target = df_target[label_col].values

                    # 识别目标域波长列
                    target_wavelength_cols = []
                    target_wavelengths = []
                    for col in df_target.columns:
                        try:
                            wl = float(col)
                            target_wavelength_cols.append(col)
                            target_wavelengths.append(wl)
                        except (ValueError, TypeError):
                            pass

                    if not target_wavelength_cols:
                        self.emit_log(f"目标域{i+1}未检测到波长列，跳过", "WARNING")
                        continue

                    X_target_raw = df_target[target_wavelength_cols].values.astype(np.float64)
                    original_target_wavelengths = list(target_wavelengths)
                    target_selection = select_from_config(
                        X_target_raw, target_wavelengths, self.config
                    )
                    X_target_selected = target_selection.X
                    target_wavelengths = target_selection.wavelengths.tolist()
                    self.emit_log(
                        f"目标域{i+1}{target_selection.summary}", "INFO"
                    )

                    # 波长对齐检查
                    wavelengths_match = (len(target_wavelengths) == len(wavelengths) and
                                        all(abs(tw - sw) < 0.01 for tw, sw in zip(target_wavelengths, wavelengths)))

                    if wavelengths_match:
                        # 波长完全匹配
                        X_target = X_target_selected
                        self.emit_log(f"目标域{i+1}波长完全匹配源域", "INFO")
                    elif auto_align:
                        # 启用自动对齐：直接将目标域插值到源域波长
                        self.emit_log(
                            f"目标域{i+1}开始波长对齐: 源域{len(wavelengths)}波段[{wavelengths[0]:.2f}-{wavelengths[-1]:.2f}], "
                            f"目标{len(target_wavelengths)}波段[{target_wavelengths[0]:.2f}-{target_wavelengths[-1]:.2f}]",
                            "INFO")

                        try:
                            # 检查波长范围重叠度
                            source_min, source_max = min(wavelengths), max(wavelengths)
                            target_min, target_max = min(target_wavelengths), max(target_wavelengths)

                            overlap_min = max(source_min, target_min)
                            overlap_max = min(source_max, target_max)

                            if overlap_max <= overlap_min:
                                self.emit_log(f"目标域{i+1}与源域波长范围无重叠，跳过", "WARNING")
                                continue

                            overlap_range = overlap_max - overlap_min
                            source_range = source_max - source_min
                            overlap_ratio = overlap_range / source_range if source_range > 0 else 0

                            if overlap_ratio < 0.7:
                                self.emit_log(
                                    f"目标域{i+1}与源域波长重叠度不足({overlap_ratio:.1%})，跳过",
                                    "WARNING")
                                continue

                            # 使用scipy插值将目标域对齐到源域波长
                            from scipy.interpolate import interp1d
                            X_target = np.zeros((X_target_selected.shape[0], len(wavelengths)), dtype=np.float64)

                            for sample_idx in range(X_target_selected.shape[0]):
                                # 为每个样本创建插值函数
                                f = interp1d(target_wavelengths, X_target_selected[sample_idx],
                                           kind='linear', fill_value='extrapolate', bounds_error=False)
                                X_target[sample_idx] = f(wavelengths)

                            self.emit_log(
                                f"目标域{i+1}波长对齐完成: {len(target_wavelengths)}波段 → {len(wavelengths)}波段 (重叠度{overlap_ratio:.1%})",
                                "SUCCESS")

                        except Exception as e:
                            self.emit_log(f"目标域{i+1}波长对齐失败: {e}", "WARNING")
                            import traceback
                            logger.error(traceback.format_exc())
                            continue
                    else:
                        # 未启用自动对齐，但波长不匹配
                        self.emit_log(
                            f"目标域{i+1}波长与源域不匹配，且未启用自动对齐，跳过",
                            "WARNING")
                        self.emit_log(
                            f"  源域: {len(wavelengths)}波段 [{wavelengths[0]:.2f}-{wavelengths[-1]:.2f}]",
                            "WARNING")
                        self.emit_log(
                            f"  目标: {len(target_wavelengths)}波段 [{target_wavelengths[0]:.2f}-{target_wavelengths[-1]:.2f}]",
                            "WARNING")
                        continue

                    y_target_encoded = le.transform(y_target)
                    target_data_list.append({
                        "name": f"目标域{i+1}",
                        "X": X_target,                       # 已对齐到源域(224)的数据
                        "y": y_target_encoded,
                        "X_raw": X_target_raw,               # 原始波段数(156/300)的数据
                        "orig_wavelengths": original_target_wavelengths,
                        "selected_wavelengths": list(target_wavelengths),
                        "n_bands": len(original_target_wavelengths),
                    })
                    self.emit_log(
                        f"目标域{i+1}数据加载成功: {X_target.shape[0]}样本, "
                        f"原始{len(original_target_wavelengths)}波段，"
                        f"参与校正{len(target_wavelengths)}波段",
                        "SUCCESS",
                    )

                except Exception as e:
                    self.emit_log(f"加载目标域{i+1}失败: {e}", "WARNING")
                    import traceback
                    logger.error(traceback.format_exc())

            if target_data_list:
                self.emit_log(f"共加载{len(target_data_list)}个目标域数据", "INFO")
            else:
                self.emit_log("未加载任何目标域数据", "WARNING")

            if self.is_cancelled():
                return

            self.emit_progress(10, "开始组合遍历...")

            # 执行训练和评估
            results = []
            calibration_methods = self.config.get("calibration_methods", ["none"])
            preprocessing_methods = self.config.get("preprocessing_methods", ["none"])
            models = self.config.get("models", ["PLS-DA"])
            cv_folds = self.config.get("cv_folds", 5)
            cv_repeats = int(self.config.get("cv_repeats", 5))
            pds_window = self.config.get("pds_window", 5)
            n_components = int(self.config.get("n_components", 20))
            auto_select_k = bool(self.config.get("auto_select_k", True))

            total_combos = len(calibration_methods) * len(preprocessing_methods) * len(models)
            current = 0

            prep_registry = PreprocessorRegistry()
            from core.calibration.registry import CalibrationRegistry
            calib_registry = CalibrationRegistry(
                pds_window=pds_window,
                n_components=n_components,
                cv_folds=cv_folds,
                cv_repeats=cv_repeats,
                auto_select_k=auto_select_k,
                random_state=42,
            )

            self.emit_log(
                f"组合空间: {len(calibration_methods)}迁移 × {len(preprocessing_methods)}预处理 × {len(models)}模型 = {total_combos}",
                "INFO")

            for cal_name in calibration_methods:
                method_label = calibration_method_label(cal_name)
                # 获取校正器实例（用于验证名称有效性）
                try:
                    calibrator_check = calib_registry.get(cal_name)
                    if calibrator_check is None:
                        self.emit_log(
                            f"迁移方法不存在 [{method_label}]，跳过",
                            "WARNING",
                        )
                        current += len(preprocessing_methods) * len(models)
                        continue
                except Exception as e:
                    self.emit_log(
                        f"迁移方法初始化失败 [{method_label}]: {e}",
                        "WARNING",
                    )
                    current += len(preprocessing_methods) * len(models)
                    continue

                for prep_name in preprocessing_methods:
                    try:
                        preprocessor = prep_registry.get(prep_name)
                    except Exception as e:
                        logger.warning(f"预处理方法不存在 [{prep_name}]: {e}")
                        current += len(models)
                        continue

                    try:
                        X_prep = preprocessor.fit_transform(X_train.copy())
                    except Exception as e:
                        logger.warning(f"预处理失败 [{prep_name}]: {e}")
                        current += len(models)
                        continue

                    for model_name in models:
                        if self.is_cancelled():
                            return

                        current += 1
                        pct = 10 + int(current / total_combos * 80)
                        self.emit_progress(
                            pct,
                            f"[{current}/{total_combos}] "
                            f"{method_label}|{prep_name}|{model_name}",
                        )

                        try:
                            classifier = ClassifierFactory.create(model_name, 42)
                        except Exception as e:
                            logger.warning(f"创建模型失败 [{model_name}]: {e}")
                            continue

                        # 交叉验证（在源域上评估）
                        try:
                            metrics, best_params = self._cross_validate(X_prep, y_train, classifier, cv_folds, model_name)
                        except Exception as e:
                            logger.warning(
                                f"训练失败 [{method_label}|{prep_name}|"
                                f"{model_name}]: {e}"
                            )
                            continue

                        # 在目标域上测试（顺序：波长对齐→校准→预处理→分类，与FullPipeline一致）
                        target_accuracies = {}
                        calibrator_fitted = None
                        if target_data_list:
                            try:
                                # 预处理器在原始源域上拟合；分类器在预处理后的源域上训练
                                test_prep = prep_registry.get(prep_name)
                                test_clf = ClassifierFactory.create(model_name, 42, **best_params)
                                X_train_prep = test_prep.fit_transform(X_train.copy())
                                test_clf.fit(X_train_prep, y_train)

                                # 配对源域样本（原始光谱，供有监督迁移方法使用）
                                X_paired_source = X_calib.copy() if (X_calib is not None and len(X_calib) > 0) else None

                                for target_data in target_data_list:
                                    X_target_raw = target_data["X"]

                                    # 先在原始光谱空间应用迁移/校正（target→source）
                                    if cal_name != "none":
                                        try:
                                            cal_instance = calib_registry.get(cal_name)
                                            X_paired_target = None
                                            X_ps = X_paired_source
                                            if X_paired_source is not None:
                                                n_paired = min(len(X_paired_source), len(X_target_raw))
                                                X_paired_target = X_target_raw[:n_paired]
                                                X_ps = X_paired_source[:n_paired]

                                            fit_kwargs = {}
                                            if ((
                                                    cal_name in {
                                                        "ds_ridge_cv",
                                                        "ds_pcr_cv",
                                                    }
                                                    or (
                                                        cal_name
                                                        == "ispat"
                                                        and auto_select_k
                                                    )
                                                )
                                                    and X_ps is not None
                                                    and y_calib is not None):
                                                y_ps = y_calib[:len(X_ps)]

                                                def cv_score(
                                                        calibrated,
                                                        labels,
                                                        prep=test_prep,
                                                        clf=test_clf):
                                                    return accuracy_score(
                                                        labels,
                                                        clf.predict(
                                                            prep.transform(
                                                                calibrated
                                                            )
                                                        ),
                                                    )

                                                fit_kwargs.update(
                                                    y_paired_source=y_ps,
                                                    cv_evaluator=cv_score,
                                                )
                                            cal_instance.fit(
                                                X_train, X_target_raw,
                                                X_paired_source=X_ps,
                                                X_paired_target=X_paired_target,
                                                **fit_kwargs,
                                            )
                                            X_target_cal = cal_instance.transform(X_target_raw)
                                            calibrator_fitted = cal_instance
                                            if cal_name == "ispat":
                                                cal_params = cal_instance.get_params()
                                                selected_k = cal_params.get(
                                                    "selected_n_components"
                                                )
                                                if selected_k is not None:
                                                    self.emit_log(
                                                        f"{target_data['name']} "
                                                        "IS-PAT 自动选参: "
                                                        f"K={selected_k}, "
                                                        "准则=分类准确率, "
                                                        f"CV得分={cal_params.get('cv_score')}",
                                                        "INFO",
                                                    )
                                        except Exception as e:
                                            self.emit_log(
                                                f"迁移方法应用失败 [{method_label}] "
                                                f"在{target_data['name']}: {e}",
                                                "WARNING")
                                            X_target_cal = X_target_raw
                                    else:
                                        X_target_cal = X_target_raw

                                    # 校准后再预处理，最后预测
                                    X_target_prep = test_prep.transform(X_target_cal)
                                    y_target_pred = test_clf.predict(X_target_prep)
                                    target_acc = accuracy_score(target_data["y"], y_target_pred)
                                    target_accuracies[target_data["name"]] = round(target_acc, 4)
                                    self.emit_log(
                                        f"{method_label}|{prep_name}|{model_name} "
                                        f"在{target_data['name']}上准确率: "
                                        f"{target_acc:.4f}",
                                        "INFO")
                            except Exception as e:
                                self.emit_log(
                                    f"目标域测试失败 [{method_label}|"
                                    f"{prep_name}|{model_name}]: {e}",
                                    "WARNING",
                                )
                                import traceback
                                logger.error(traceback.format_exc())

                        # 记录结果
                        result = {
                            "迁移方法": method_label,
                            "预处理": prep_name,
                            "模型": model_name,
                            "源域_Accuracy": metrics["accuracy"],
                            "源域_Balanced_Acc": metrics["balanced_accuracy"],
                            "源域_F1_Macro": metrics["f1_macro"],
                            "Composite": metrics["composite"],
                            "_calibrator": calibrator_fitted,
                            "_calibration_method": cal_name,
                            "_preprocessor": preprocessor,
                            "_classifier": classifier,
                            "_best_params": best_params,
                        }
                        if (
                            cal_name == "ispat"
                            and calibrator_fitted is not None
                        ):
                            ispat_params = calibrator_fitted.get_params()
                            result["选中K"] = ispat_params.get(
                                "selected_n_components"
                            )
                            if result["选中K"] is None:
                                result["选中K"] = ispat_params.get(
                                    "n_components"
                                )
                            result["选参方式"] = (
                                "自动CV"
                                if ispat_params.get(
                                    "selected_n_components"
                                ) is not None
                                else "固定K"
                            )
                            result["选参CV得分"] = ispat_params.get(
                                "cv_score"
                            )
                        # 添加目标域准确率
                        for target_name, target_acc in target_accuracies.items():
                            result[f"{target_name}_Accuracy"] = target_acc

                        # 计算本源域 + 各目标域的平均准确率
                        acc_values = [metrics["accuracy"]]
                        acc_values.extend(target_accuracies.values())
                        result["平均准确率"] = round(float(np.mean(acc_values)), 4)

                        results.append(result)

            if not results:
                self.error.emit("所有组合均失败")
                return

            self.emit_progress(90, "生成报告...")

            # 主排序：按“平均准确率”（本源+各目标域的平均）降序，
            # 平均准确率相同时用 Composite 作为次级排序键
            results = sorted(
                results,
                key=lambda r: (r.get("平均准确率", 0), r.get("Composite", 0)),
                reverse=True
            )

            # 保存结果
            results_dir = Path(self.output_dir) / "results"
            results_dir.mkdir(parents=True, exist_ok=True)

            # 创建结果DataFrame
            rankings_df = pd.DataFrame(results)
            # 移除内部字段
            display_cols = [col for col in rankings_df.columns if not col.startswith("_")]
            rankings_df = rankings_df[display_cols]

            # 保存结果表（默认按平均准确率排序）
            rankings_df.to_excel(str(results_dir / "rankings.xlsx"),
                                index=False, engine='openpyxl')
            rankings_df.to_csv(str(results_dir / "rankings.csv"),
                              index=False, encoding='utf-8-sig')

            self.emit_log(f"已保存结果表: {results_dir / 'rankings.xlsx'}", "INFO")

            # ============ 额外排行：目标域一 / 目标域二 各自准确率最高 ============
            # 检测实际存在的目标域准确率列（如 目标域1_Accuracy / 目标域2_Accuracy）
            target_acc_cols = [c for c in rankings_df.columns
                               if c.endswith("_Accuracy") and c.startswith("目标域")]
            target_acc_cols = sorted(target_acc_cols)

            for col in target_acc_cols:
                try:
                    df_by_target = rankings_df.sort_values(
                        by=[col, "平均准确率"], ascending=[False, False]
                    )
                    safe_col = col.replace("_Accuracy", "")
                    df_by_target.to_csv(
                        str(results_dir / f"rankings_按{safe_col}.csv"),
                        index=False, encoding='utf-8-sig'
                    )
                    self.emit_log(f"已保存排行表: rankings_按{safe_col}.csv", "INFO")
                except Exception as e:
                    self.emit_log(f"保存{col}排行表失败: {e}", "WARNING")

            # 生成图表
            plots_dir = Path(self.output_dir) / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)

            ranking_plot_path = None
            try:
                ranking_plot_path = str(plots_dir / "ranking.png")
                # 使用Composite列作为排序指标
                plot_df = rankings_df.copy()
                if "Composite" in plot_df.columns:
                    PlotGenerator.ranking_plot(plot_df, save_path=ranking_plot_path)
                    self.emit_log("已生成方法对比图", "INFO")
            except Exception as e:
                self.emit_log(f"生成排行图时出错: {e}", "WARNING")
                import traceback
                logger.error(traceback.format_exc())

            # 生成Top1混淆矩阵
            cm_paths = []
            if results:
                top_result = results[0]
                try:
                    prep = top_result["_preprocessor"]
                    clf = top_result["_classifier"]

                    X_p = prep.fit_transform(X_train.copy())
                    clf.fit(X_p, y_train)
                    y_pred_all = clf.predict(X_p)

                    cm_class_indices = sorted(np.unique(y_train))
                    cm_class_names = [str(class_names[i]) for i in cm_class_indices]

                    cm_path = str(plots_dir / "confusion_matrix_top1.png")
                    PlotGenerator.confusion_matrix_plot(
                        y_train, y_pred_all,
                        class_names=cm_class_names,
                        title=f"Top1: {top_result['迁移方法']}|{top_result['模型']}|{top_result['预处理']}",
                        save_path=cm_path)
                    cm_paths.append(cm_path)
                    self.emit_log("已生成Top1混淆矩阵", "INFO")
                except Exception as e:
                    self.emit_log(f"生成混淆矩阵出错: {e}", "WARNING")
                    import traceback
                    logger.error(traceback.format_exc())

            # ============ 保存Top N模型和校正包（含多目标域迁移库） ============
            topn = self.config.get("topn", 10)
            pds_window = self.config.get("pds_window", 5)

            # (1) 平均准确率最高的 Top N（results 已按平均准确率排序）
            self._save_top_models_and_calibration(
                results[:topn],
                X_train, y_train, X_calib, y_calib,
                wavelengths, class_names, target_data_list,
                pds_window=pds_window,
                subdir="top_平均准确率",
                wavelength_selection_metadata=selection_metadata,
            )
            self.emit_log(f"已保存【平均准确率最高】Top{topn}模型", "INFO")

            # (2) 各目标域各自准确率最高的 Top N（目标域一 / 目标域二）
            for col in target_acc_cols:
                safe_col = col.replace("_Accuracy", "")
                try:
                    results_by_target = sorted(
                        results,
                        key=lambda r: (r.get(col, 0), r.get("平均准确率", 0)),
                        reverse=True
                    )
                    self._save_top_models_and_calibration(
                        results_by_target[:topn],
                        X_train, y_train, X_calib, y_calib,
                        wavelengths, class_names, target_data_list,
                        pds_window=pds_window,
                        subdir=f"top_{safe_col}",
                        wavelength_selection_metadata=selection_metadata,
                    )
                    self.emit_log(f"已保存【{safe_col}准确率最高】Top{topn}模型", "INFO")
                except Exception as e:
                    self.emit_log(f"保存{safe_col}Top模型失败: {e}", "WARNING")

            self.emit_progress(100, "完成")
            self.emit_log(f"校正搜索完成: {len(results)}个组合", "SUCCESS")

            result_data = {
                "rankings_df": rankings_df,
                "ranking_plot": ranking_plot_path,
                "cm_paths": cm_paths,
            }
            self.result.emit(result_data)

        except Exception as e:
            import traceback
            logger.error(traceback.format_exc())
            self.error.emit(str(e))

    def _split_data(self, X, y, class_names, external_per_class, calib_per_class):
        """分割训练集、外部测试集、校正集"""
        X_train_list = []
        y_train_list = []
        X_external_list = []
        y_external_list = []
        X_calib_list = []
        y_calib_list = []

        unique_classes = np.unique(y)

        for cls in unique_classes:
            cls_mask = (y == cls)
            X_cls = X[cls_mask]
            y_cls = y[cls_mask]

            n_cls = len(y_cls)
            idx = 0

            # 1. 取前calib_per_class个作为校正集
            if calib_per_class > 0 and n_cls >= calib_per_class:
                X_calib_list.append(X_cls[idx:idx+calib_per_class])
                y_calib_list.append(y_cls[idx:idx+calib_per_class])
                idx += calib_per_class
                self.emit_log(f"类别 {class_names[cls]}: 前{calib_per_class}个样本用于校正", "INFO")

            # 2. 取接下来的external_per_class个作为外部测试集
            if external_per_class > 0 and (n_cls - idx) >= external_per_class:
                X_external_list.append(X_cls[idx:idx+external_per_class])
                y_external_list.append(y_cls[idx:idx+external_per_class])
                idx += external_per_class
                self.emit_log(f"类别 {class_names[cls]}: {external_per_class}个样本用于外部测试", "INFO")

            # 3. 剩余的作为训练集
            if idx < n_cls:
                X_train_list.append(X_cls[idx:])
                y_train_list.append(y_cls[idx:])

        X_train = np.vstack(X_train_list) if X_train_list else X
        y_train = np.hstack(y_train_list) if y_train_list else y

        X_external = np.vstack(X_external_list) if X_external_list else None
        y_external = np.hstack(y_external_list) if y_external_list else None

        X_calib = np.vstack(X_calib_list) if X_calib_list else None
        y_calib = np.hstack(y_calib_list) if y_calib_list else None

        return X_train, y_train, X_external, y_external, X_calib, y_calib

    def _cross_validate(self, X, y, classifier, cv_folds, model_name=""):
        """交叉验证（含超参搜索，与单独训练ModelTrainer口径一致）。

        返回 (metrics_dict, best_params)。
        """
        class_counts = Counter(y)
        min_class_count = min(class_counts.values())
        n_splits = min(cv_folds, min_class_count)
        if n_splits < 2:
            n_splits = 2

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

        # ---- 超参搜索 ----
        best_params = {}
        search_space = get_search_space(model_name)
        if search_space and hasattr(classifier, "_model") and classifier._model is not None:
            try:
                n_comb = 1
                for v in search_space.values():
                    if isinstance(v, list):
                        n_comb *= len(v)
                search = RandomizedSearchCV(
                    classifier._model, search_space,
                    n_iter=min(10, n_comb),
                    cv=min(3, n_splits),
                    scoring="accuracy", random_state=42,
                    n_jobs=-1, error_score=0
                )
                search.fit(X, y)
                best_params = search.best_params_
                classifier._model = search.best_estimator_
                classifier._best_params = best_params
            except Exception as e:
                logger.debug(f"超参搜索失败，使用默认参数: {e}")
        elif model_name == "PLS-DA":
            best_score, best_n = -1, None
            for n_comp in search_space.get("n_components", [2, 3, 5, 7, 10, 15]):
                cand = ClassifierFactory.create(model_name, 42, n_components=n_comp)
                if cand is None:
                    continue
                fold_scores = []
                for tr, va in skf.split(X, y):
                    try:
                        cand.fit(X[tr], y[tr])
                        fold_scores.append(accuracy_score(y[va], cand.predict(X[va])))
                    except Exception:
                        continue
                if fold_scores and np.mean(fold_scores) > best_score:
                    best_score, best_n = np.mean(fold_scores), n_comp
            if best_n is not None:
                best_params = {"n_components": best_n}
                classifier.n_components = best_n

        accuracies = []
        bal_accs = []
        f1s = []

        for train_idx, val_idx in skf.split(X, y):
            X_tr, X_val = X[train_idx], X[val_idx]
            y_tr, y_val = y[train_idx], y[val_idx]
            try:
                classifier.fit(X_tr, y_tr)
                y_pred = classifier.predict(X_val)
                accuracies.append(accuracy_score(y_val, y_pred))
                bal_accs.append(balanced_accuracy_score(y_val, y_pred))
                f1s.append(f1_score(y_val, y_pred, average='macro', zero_division=0))
            except Exception as e:
                logger.debug(f"CV fold失败: {e}")
                continue

        if not accuracies:
            raise ValueError("所有CV fold均失败")

        acc = np.mean(accuracies)
        bal = np.mean(bal_accs)
        f1 = np.mean(f1s)
        composite = 0.3 * acc + 0.3 * bal + 0.4 * f1

        return ({
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal, 4),
            "f1_macro": round(f1, 4),
            "composite": round(composite, 4)
        }, best_params)

    def _save_top_models_and_calibration(self, top_results, X_train, y_train,
                                         X_calib, y_calib, wavelengths, class_names,
                                         target_data_list=None, pds_window=5,
                                         subdir="",
                                         wavelength_selection_metadata=None):
        """保存Top N为可直接加载预测的FullPipeline，并附带域迁移库。

        预测顺序：波长对齐(源域波长) -> 校准(目标域→源域) -> 预处理 -> 分类，
        与 core.pipeline.full_pipeline.FullPipeline.transform 完全一致。
        分类器用原始字符串标签重新训练，保证预测输出为可读类别名。

        域迁移库(DomainTransferStore)：对每个目标域，按【波段数】保存
        原始波长轴 + 波长对齐器(原始→源域224) + 校正器(对齐后→源域)。
        预测时若输入是 156 或 300 波段，自动调用对应迁移参数迁移到源域再预测。
        """
        from core.pipeline.full_pipeline import FullPipeline
        from core.pipeline.wavelength_aligner import WavelengthAligner as PipelineAligner
        from core.pipeline.domain_transfer import DomainTransferStore
        from core.calibration.registry import CalibrationRegistry
        from datetime import datetime

        target_data_list = target_data_list or []
        models_dir = Path(self.output_dir) / "models"
        if subdir:
            models_dir = models_dir / subdir
        models_dir.mkdir(parents=True, exist_ok=True)

        # 将编码标签还原为原始类别名，供保存的分类器输出可读结果
        y_train_str = np.array([str(class_names[int(i)]) for i in y_train])

        # 源域波长对齐器：新样本波长与源域不一致时先插值到源域轴
        aligner = None
        if wavelengths:
            aligner = PipelineAligner()
            aligner.fit(wavelengths)

        prep_registry = PreprocessorRegistry()
        calib_registry = CalibrationRegistry(
            pds_window=pds_window,
            n_components=int(self.config.get("n_components", 20)),
            cv_folds=int(self.config.get("cv_folds", 5)),
            cv_repeats=int(self.config.get("cv_repeats", 5)),
            auto_select_k=bool(
                self.config.get("auto_select_k", True)
            ),
            random_state=42,
        )

        # 配对源域样本（原始光谱，供有监督迁移方法使用）
        X_paired_source = X_calib.copy() if (X_calib is not None and len(X_calib) > 0) else None

        for rank, result in enumerate(top_results, 1):
            cal_name = result.get("_calibration_method", "none")
            method_label = calibration_method_label(cal_name)
            prep_name = result.get("预处理", "none")
            model_name = result.get("模型", "")
            best_params = result.get("_best_params", {}) or {}
            model_dir = (
                models_dir
                / f"rank_{rank:02d}_{method_label}_{model_name}"
            )
            model_dir.mkdir(parents=True, exist_ok=True)

            try:
                # 预处理器在原始源域上拟合
                preprocessor = prep_registry.get(prep_name)
                X_train_prep = preprocessor.fit_transform(X_train.copy())

                # 分类器用最优参数，在预处理后的源域上以原始标签训练
                classifier = ClassifierFactory.create(model_name, 42, **best_params)
                classifier.fit(X_train_prep, y_train_str)

                pipeline = FullPipeline()
                pipeline.wavelength_aligner = aligner
                pipeline.calibrator = result.get("_calibrator")
                pipeline.preprocessor = preprocessor
                pipeline.band_selector = None
                pipeline.classifier = classifier

                # ===== 构建域迁移库：为每个目标域按波段数保存迁移参数 =====
                store = DomainTransferStore(source_wavelengths=list(wavelengths) if wavelengths else [])
                for target_data in target_data_list:
                    # 注意: target_data 由 do_work 填充，键为 orig_wavelengths / n_bands
                    tw_orig = (target_data.get("orig_wavelengths")
                               or target_data.get("wavelengths_orig") or [])
                    n_bands_orig = int(
                        target_data.get("n_bands",
                                        target_data.get("n_bands_orig", len(tw_orig))))
                    X_aligned = target_data.get("X")            # 已对齐到源域224
                    if X_aligned is None or not tw_orig:
                        continue

                    # 若该目标域波段数与源域相同且波长一致，无需登记（走通用路径即可）
                    if (wavelengths and n_bands_orig == len(wavelengths)
                            and len(tw_orig) == len(wavelengths)
                            and all(abs(a - b) < 0.01 for a, b in zip(tw_orig, wavelengths))):
                        continue

                    # 该目标域专用对齐器：原始波长 -> 源域224
                    dom_aligner = PipelineAligner()
                    dom_aligner.fit(wavelengths)

                    # 该目标域专用校正器：用当前rank的迁移方法，在(源域, 对齐后目标域)上拟合
                    dom_calibrator = None
                    if cal_name != "none":
                        try:
                            dom_calibrator = calib_registry.get(cal_name)
                            X_pt = None
                            X_ps = X_paired_source
                            if X_paired_source is not None:
                                n_paired = min(len(X_paired_source), len(X_aligned))
                                X_pt = X_aligned[:n_paired]
                                X_ps = X_paired_source[:n_paired]
                            fit_kwargs = {}
                            if ((
                                    cal_name in {
                                        "ds_ridge_cv",
                                        "ds_pcr_cv",
                                    }
                                    or (
                                        cal_name == "ispat"
                                        and bool(
                                            self.config.get(
                                                "auto_select_k", True
                                            )
                                        )
                                    )
                                )
                                    and X_ps is not None
                                    and y_calib is not None):
                                y_ps = y_calib[:len(X_ps)]

                                def cv_score(
                                        calibrated,
                                        labels,
                                        prep=preprocessor,
                                        clf=classifier):
                                    return accuracy_score(
                                        labels,
                                        clf.predict(
                                            prep.transform(calibrated)
                                        ),
                                    )

                                fit_kwargs.update(
                                    y_paired_source=y_ps,
                                    cv_evaluator=cv_score,
                                )
                            dom_calibrator.fit(
                                X_train, X_aligned,
                                X_paired_source=X_ps,
                                X_paired_target=X_pt,
                                **fit_kwargs,
                            )
                        except Exception as e:
                            self.emit_log(
                                f"域迁移库: {target_data.get('name','?')} "
                                f"校正器拟合失败[{method_label}]: {e}",
                                "WARNING")
                            dom_calibrator = None

                    store.add_domain(
                        name=target_data.get("name", ""),
                        target_wavelengths=tw_orig,
                        aligner=dom_aligner,
                        calibrator=dom_calibrator,
                        calibration_name=cal_name,
                    )

                if store.domains:
                    pipeline.domain_transfer = store
                    dom_summary = ", ".join(
                        f"{d['name']}({d['n_bands']}波段)" for d in store.list_domains()
                    )
                    self.emit_log(f"  域迁移库已登记: {dom_summary}", "INFO")

                meta = pipeline.metadata
                meta.created_at = datetime.now().isoformat(timespec="seconds")
                meta.model_name = model_name
                meta.preprocessing_name = prep_name
                meta.preprocessing_chain = [prep_name]
                meta.calibration_name = method_label
                meta.wavelengths = list(wavelengths) if wavelengths else []
                meta.n_wavelengths = len(meta.wavelengths)
                for key, value in (wavelength_selection_metadata or {}).items():
                    if hasattr(meta, key):
                        setattr(meta, key, value)
                if wavelength_selection_metadata:
                    meta.wavelength_range_details = {
                        "source": dict(wavelength_selection_metadata),
                        "targets": {
                            item.get("name", ""): {
                                "n_original_bands": int(item.get("n_bands", 0)),
                                "selected_wavelengths": list(
                                    item.get("selected_wavelengths", [])
                                ),
                            }
                            for item in target_data_list
                        },
                    }
                meta.class_labels = [str(c) for c in class_names]
                meta.random_seed = 42
                meta.accuracy = result.get("源域_Accuracy", 0)
                meta.balanced_accuracy = result.get("源域_Balanced_Acc", 0)
                meta.f1_macro = result.get("源域_F1_Macro", 0)
                meta.composite = result.get("Composite", 0)
                meta.best_params = best_params

                # 校正模型同样保存源域训练样本，供审阅修订后重新拟合。
                pipeline.set_training_data(X_train, y_train_str, wavelengths)

                pipeline.save(model_dir)

                metrics = {k: v for k, v in result.items() if not k.startswith("_")}
                with open(str(model_dir / "metrics.json"), 'w', encoding='utf-8') as f:
                    json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)

                self.emit_log(f"已保存模型包: {model_dir.name}", "INFO")
            except Exception as e:
                import traceback
                logger.error(f"保存模型包失败 [rank {rank}]: {e}")
                logger.error(traceback.format_exc())
