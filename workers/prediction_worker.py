"""模型判断工作线程 - 使用 FullPipeline 统一加载"""
import numpy as np
import pandas as pd
from pathlib import Path
from .base_worker import BaseWorker
from core.constants import calibration_method_label
import logging

logger = logging.getLogger(__name__)


class PredictionWorker(BaseWorker):
    """预测后台线程"""

    def __init__(self, config: dict, output_dir: str, parent=None):
        super().__init__(parent)
        self.config = config
        self.output_dir = output_dir

    def do_work(self):
        self.emit_log("开始预测...", "INFO")
        self.emit_progress(0, "加载模型...")

        try:
            model_dir = Path(self.config.get("model_dir", ""))
            data_file = self.config.get("data_file", "")
            mode = self.config.get("mode", "表格预测")
            is_image = ((mode == "图像预测")
                        or str(data_file).lower().endswith(".hdr"))
            review_mode = bool(self.config.get("review_mode", False))

            if not model_dir.exists():
                self.error.emit(f"模型目录不存在: {model_dir}")
                return

            if not Path(data_file).exists():
                self.error.emit(f"数据文件不存在: {data_file}")
                return
            if review_mode and not is_image:
                self.error.emit("审阅模式仅支持ENVI高光谱图像(.hdr)")
                return

            # ============ 加载 FullPipeline ============
            try:
                from core.pipeline.full_pipeline import FullPipeline
                pipeline = FullPipeline.load(model_dir)
                meta = pipeline.metadata

                class_labels = meta.class_labels or []
                wavelengths = meta.wavelengths or []

                self.emit_log(f"已加载模型: {meta.model_name or 'N/A'}", "INFO")
                self.emit_log(f"预处理: {meta.preprocessing_name or 'N/A'}", "INFO")
                self.emit_log(
                    "校正方法: "
                    f"{calibration_method_label(meta.calibration_name or 'none')}",
                    "INFO",
                )
                if wavelengths:
                    self.emit_log(
                        f"模型波长范围: [{wavelengths[0]:.2f}-{wavelengths[-1]:.2f}], "
                        f"{len(wavelengths)}波段", "INFO"
                    )
                if meta.wavelength_range_enabled and wavelengths:
                    requested_min = meta.requested_wavelength_min
                    requested_max = meta.requested_wavelength_max
                    if requested_min is not None and requested_max is not None:
                        self.emit_log(
                            "模型由自定义波段范围训练: "
                            f"请求 {requested_min:.2f}-{requested_max:.2f} nm，"
                            f"实际 {wavelengths[0]:.2f}-{wavelengths[-1]:.2f} nm",
                            "INFO",
                        )
                if class_labels:
                    self.emit_log(f"类别: {', '.join(str(c) for c in class_labels)}", "INFO")

            except Exception as e:
                self.error.emit(f"加载模型失败: {e}")
                return

            # ============ 加载校正包（可选）============
            # 若提供了校正包目录，则把待判断数据(目标域B)先迁移到源域A，
            # 再交给模型判断。为避免重复校正，外部校正包优先：命中后
            # 跳过模型包内自带的校正器与域迁移库（外部校正包优先策略）。
            self._cal_package = None
            cal_dir = self.config.get("calibration_dir", "") or ""
            if cal_dir:
                try:
                    from core.calibration.calibration_package import CalibrationPackage
                    if CalibrationPackage.is_package(cal_dir):
                        self._cal_package = CalibrationPackage.load(cal_dir)
                        if self._cal_package is not None:
                            cal_params = (
                                self._cal_package.calibration_params or {}
                            )
                            selected = (
                                f"alpha={cal_params.get('selected_alpha')}"
                                if self._cal_package.calibration_name
                                == "ds_ridge_cv"
                                else (
                                    "K={}".format(
                                        cal_params.get(
                                            "selected_n_components"
                                        )
                                        if cal_params.get(
                                            "selected_n_components"
                                        ) is not None
                                        else cal_params.get(
                                            "n_components"
                                        )
                                    )
                                    if self._cal_package.calibration_name
                                    in {"ds_pcr_cv", "ispat"}
                                    else ""
                                )
                            )
                            self.emit_log(
                                "已加载校正包: 方法="
                                f"{calibration_method_label(self._cal_package.calibration_name)}, "
                                f"逐行配对={'是' if self._cal_package.paired else '否'}, "
                                f"B{self._cal_package.metadata.get('n_target_bands', len(self._cal_package.target_wavelengths))}"
                                f"波段→A{len(self._cal_package.source_wavelengths)}波段"
                                + (f", {selected}" if selected else ""),
                                "INFO")
                            # 外部校正包优先：禁用模型自带校正，避免重复校正
                            if pipeline.calibrator is not None or pipeline.domain_transfer is not None:
                                self.emit_log(
                                    "外部校正包优先：已跳过模型包内自带校正/域迁移", "INFO")
                            pipeline.calibrator = None
                            pipeline.domain_transfer = None
                    else:
                        self.emit_log(f"校正包目录无效(缺少index.json)，忽略: {cal_dir}", "WARNING")
                except Exception as e:
                    self.emit_log(f"加载校正包失败，忽略: {e}", "WARNING")
                    self._cal_package = None

            # ============ 图像模式：提取有效种子反射率并按类别掩膜显示 ============
            if is_image:
                self._predict_image(pipeline, data_file, class_labels)
                return

            self.emit_progress(20, "加载待预测数据...")

            # ============ 加载待预测数据 ============
            try:
                if data_file.endswith('.csv'):
                    df = pd.read_csv(data_file, encoding='utf-8-sig')
                else:
                    df = pd.read_excel(data_file)

                data_wavelength_cols = []
                data_wavelengths = []
                for col in df.columns:
                    try:
                        wl = float(col)
                        data_wavelength_cols.append(col)
                        data_wavelengths.append(wl)
                    except (ValueError, TypeError):
                        pass

                if not data_wavelength_cols:
                    self.error.emit("待预测数据未检测到波长列（数值列名）")
                    return

                X_data = df[data_wavelength_cols].values.astype(np.float64)
                self.emit_log(
                    f"待预测数据: {X_data.shape[0]}样本, {X_data.shape[1]}波段", "INFO"
                )

            except Exception as e:
                self.error.emit(f"加载待预测数据失败: {e}")
                return

            if self.is_cancelled():
                return

            self.emit_progress(50, "执行预测...")

            # ============ 校正包：先把待判断数据(B域)迁移到源域(A) ============
            # 外部校正包优先：命中时跳过模型内置校正/域迁移，避免二次校正。
            X_data, src_wl_override = self._apply_calibration_package(
                pipeline, X_data, data_wavelengths, wavelengths
            )

            # ============ 预测（FullPipeline 内部含波长对齐+校准+预处理）============
            try:
                if src_wl_override is not None:
                    # 校正包已把数据迁移到源域波长轴，用源域波长让对齐器识别为已对齐
                    src_wl = src_wl_override
                else:
                    src_wl = data_wavelengths if self.config.get("align_wavelength", True) else None
                y_pred = pipeline.predict(X_data, source_wavelengths=src_wl)

                if y_pred is None:
                    self.error.emit("预测失败：pipeline 未包含分类器")
                    return

                y_proba = None
                if self.config.get("output_probability", True):
                    try:
                        y_proba = pipeline.predict_proba(X_data, source_wavelengths=src_wl)
                    except Exception:
                        y_proba = None
                        self.emit_log("该模型不支持概率输出", "WARNING")

                self.emit_log(f"预测完成: {len(y_pred)}个样本", "SUCCESS")

            except Exception as e:
                self.error.emit(f"预测失败: {e}")
                return

            self.emit_progress(80, "保存结果...")

            # ============ 保存结果 ============
            output_dir = Path(self.output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)

            # 预测类别放在最左列，方便第一时间查看结果
            # y_pred 已是字符串类别名（FullPipeline 分类器用 string labels 训练）
            pred_col = pd.DataFrame({"预测类别": [str(v) for v in y_pred]})
            result_df = pd.concat(
                [pred_col, df.reset_index(drop=True)], axis=1
            )

            # 概率表
            prob_df = None
            if y_proba is not None and class_labels:
                prob_data = {"样本ID": list(range(len(y_proba)))}
                for i, cls_name in enumerate(class_labels):
                    if i < y_proba.shape[1]:
                        prob_data[f"概率_{cls_name}"] = y_proba[:, i]
                prob_df = pd.DataFrame(prob_data)
                prob_df.to_excel(
                    str(output_dir / "probabilities.xlsx"), index=False, engine="openpyxl"
                )
                prob_df.to_csv(
                    str(output_dir / "probabilities.csv"), index=False, encoding="utf-8-sig"
                )

            result_df.to_excel(
                str(output_dir / "predictions.xlsx"), index=False, engine="openpyxl"
            )
            result_df.to_csv(
                str(output_dir / "predictions.csv"), index=False, encoding="utf-8-sig"
            )

            self.emit_progress(100, "完成")
            self.emit_log(f"结果已保存到: {output_dir}", "SUCCESS")

            result_data = {
                "predictions_df": result_df,
                "probabilities_df": prob_df,
                "n_samples": len(y_pred),
                "class_labels": class_labels,
            }
            self.result.emit(result_data)

        except Exception as e:
            import traceback
            logger.error(traceback.format_exc())
            self.error.emit(str(e))

    # ==================================================================
    #  校正包应用：把目标域(B)数据迁移到源域(A)空间
    # ==================================================================
    def _apply_calibration_package(self, pipeline, X_data, data_wavelengths,
                                   model_wavelengths):
        """若加载了校正包，把 X_data 从 B 域迁移到 A(源域)空间。

        Returns:
            (X_out, src_wl_override)
            - 未加载校正包：原样返回 (X_data, None)
            - 已加载：返回迁移后的数据；src_wl_override 为源域波长轴，
              用于让 pipeline 的波长对齐器识别为“已对齐”，避免二次插值。
        """
        pkg = getattr(self, "_cal_package", None)
        if pkg is None:
            return X_data, None
        try:
            wl_in = data_wavelengths if data_wavelengths else None
            X_out = pkg.apply(X_data, source_wavelengths=wl_in)
            src_override = (list(pkg.source_wavelengths)
                            if pkg.source_wavelengths else model_wavelengths)
            self.emit_log(
                f"校正包已应用: {X_data.shape[1]}波段 → 源域{X_out.shape[1]}波段, "
                f"数据已迁移到源域A", "SUCCESS")
            return X_out, src_override
        except Exception as e:
            self.emit_log(f"校正包应用失败，改用原始数据: {e}", "WARNING")
            return X_data, None

    # ==================================================================
    #  图像预测：提取图像中有效种子的反射率 → 预测类别 → 掩膜着色显示
    # ==================================================================
    def _find_data_file(self, hdr_path: str):
        """根据.hdr路径找到配对的二进制数据文件"""
        p = Path(hdr_path)
        for ext in [".spe", ".raw", ".dat", ".img", ".bin", ".hyp",
                    ".bsq", ".bil", ".bip"]:
            cand = p.with_suffix(ext)
            if cand.exists():
                return str(cand)
        for f in p.parent.iterdir():
            if f.is_file() and f.stem == p.stem and f.suffix.lower() != ".hdr":
                return str(f)
        return None

    def _predict_image(self, pipeline, hdr_path: str, class_labels):
        """图像模式预测：分割→提取有效种子光谱→预测→掩膜着色"""
        try:
            self.emit_progress(20, "定位图像数据文件...")
            data_file = self._find_data_file(hdr_path)
            if data_file is None:
                self.error.emit(f"未找到与 {Path(hdr_path).name} 配对的数据文件")
                return
            self.emit_log(f"图像数据文件: {Path(data_file).name}", "INFO")

            self.emit_progress(30, "分割并提取有效种子...")
            from core.io.envi_reader import EnviReader
            from core.io.image_reader import ImageReader
            from core.extraction.segmentation import Segmenter
            from core.extraction.region_filter import RegionFilter
            from core.extraction.sorter import RegionSorter
            from core.extraction.spectrum_extractor import SpectrumExtractor

            reader = EnviReader()
            reader.read_header(hdr_path, data_path=data_file)
            wavelengths = reader.wavelengths
            n_bands = reader.n_bands
            self.emit_log(f"图像波段数: {n_bands}", "INFO")

            data_issue = reader.inspect_data_file(data_file)
            if data_issue:
                self.error.emit(
                    f"{data_issue['message']}。该文件不能用于正式图像预测；"
                    "请从原始采集数据重新导出 float32 ENVI 文件。"
                )
                return

            ref_band = min(50, n_bands - 1)
            band_image = reader.read_band(data_file, ref_band)

            segmenter = Segmenter()
            binary, labeled = segmenter.segment(band_image)

            region_filter = RegionFilter(min_area=100, max_area=50000)
            filtered_labeled, region_props = region_filter.filter_regions(labeled)
            n_candidates = int(labeled.max())
            n_valid = len(region_props)
            self.emit_log(
                f"区域筛选: 候选 {n_candidates} 个 → 有效种子 {n_valid} 个", "INFO"
            )

            if not region_props:
                self.error.emit("图像中未检测到有效种子区域")
                return

            sorter = RegionSorter(items_per_row=10)
            sorted_props = sorter.sort(region_props)

            # 重建排序后的标记图
            sorted_labeled = np.zeros_like(filtered_labeled)
            for new_idx, prop in enumerate(sorted_props, 1):
                old_mask = (filtered_labeled == prop["id"])
                sorted_labeled[old_mask] = new_idx
                prop["sorted_id"] = new_idx

            if self.is_cancelled():
                return

            self.emit_progress(55, "映射全波段并分块提取光谱...")
            cube = reader.open_cube_memmap(data_file)
            try:
                extractor = SpectrumExtractor()
                spectra = extractor.extract(
                    cube, sorted_labeled, sorted_props
                )
            finally:
                reader.close_cube_memmap(cube)

            self.emit_progress(70, "预测每个种子的类别...")
            # 校正包（可选）：先把图像光谱(目标域B)迁移到源域A
            spectra, src_wl_override = self._apply_calibration_package(
                pipeline, spectra, list(wavelengths) if wavelengths is not None else None,
                pipeline.metadata.wavelengths or []
            )
            if src_wl_override is not None:
                src_wl = src_wl_override
            else:
                src_wl = wavelengths if self.config.get("align_wavelength", True) else None
            y_pred = pipeline.predict(spectra, source_wavelengths=src_wl)
            if y_pred is None:
                self.error.emit("预测失败：模型未包含分类器")
                return
            y_pred = np.array([str(v) for v in y_pred])

            seed_ids = [
                int(prop.get("sorted_id", i + 1))
                for i, prop in enumerate(sorted_props)
            ]
            y_pred, review_overridden, model_predictions = (
                pipeline.apply_review_overrides(
                    y_pred,
                    source_file=str(hdr_path),
                    seed_ids=seed_ids,
                )
            )
            if any(review_overridden):
                corrections = [
                    f"种子{seed_ids[i]}: "
                    f"{model_predictions[i]}→{y_pred[i]}"
                    for i, flag in enumerate(review_overridden)
                    if flag and model_predictions[i] != y_pred[i]
                ]
                if corrections:
                    self.emit_log(
                        "已应用人工审阅修正: "
                        + "，".join(corrections),
                        "SUCCESS",
                    )

            y_proba = None
            if self.config.get("output_probability", True):
                try:
                    y_proba = pipeline.predict_proba(spectra, source_wavelengths=src_wl)
                except Exception:
                    y_proba = None

            review_data = None
            if self.config.get("review_mode", False):
                try:
                    review_wavelengths = (
                        src_wl if self.config.get("align_wavelength", True)
                        or src_wl_override is not None else None
                    )
                    review_spectra = pipeline.prepare_source_data(
                        spectra, review_wavelengths
                    )
                    review_data = {
                        "spectra": review_spectra,
                        "source_wavelengths": (
                            [float(w) for w in review_wavelengths]
                            if review_wavelengths is not None else None
                        ),
                        "seed_ids": seed_ids,
                        "centroids": [
                            (float(prop["centroid"][1]),
                             float(prop["centroid"][0]))
                            for prop in sorted_props
                        ],
                        "predicted_labels": [str(v) for v in y_pred],
                        "source_file": str(hdr_path),
                        "model_dir": str(self.config.get("model_dir", "")),
                        "already_in_source_space": True,
                    }
                except Exception as e:
                    self.emit_log(
                        f"审阅数据准备失败，仍可查看预测结果: {e}", "WARNING"
                    )

            self.emit_log(f"预测完成: {len(y_pred)}个种子", "SUCCESS")

            self.emit_progress(85, "生成分类掩膜图...")
            # 类别→颜色映射（固定顺序，保证同类同色）
            labels_order = list(class_labels) if class_labels else sorted(set(y_pred))
            palette = [
                (228, 26, 28), (55, 126, 184), (77, 175, 74),
                (152, 78, 163), (255, 127, 0), (255, 255, 51),
                (166, 86, 40), (247, 129, 191), (153, 153, 153), (0, 0, 0),
            ]
            color_map = {
                str(lbl): palette[i % len(palette)]
                for i, lbl in enumerate(labels_order)
            }

            # 背景灰度图转RGB
            bg = ImageReader.normalize_for_display(band_image)
            if bg.ndim == 2:
                rgb = np.stack([bg, bg, bg], axis=-1).astype(np.uint8)
            else:
                rgb = bg.astype(np.uint8).copy()

            # 每个种子按类别着色 + 记录标注位置
            annotations = []
            for i, prop in enumerate(sorted_props):
                sid = prop.get("sorted_id", i + 1)
                mask = (sorted_labeled == sid)
                cls = str(y_pred[i])
                color = np.array(color_map.get(cls, (255, 255, 255)), dtype=np.uint8)
                rgb[mask] = (rgb[mask] * 0.35 + color * 0.65).astype(np.uint8)
                cy, cx = prop["centroid"]
                annotations.append((int(cx), int(cy), sid, cls))

            # 保存结果表 + 分类图
            output_dir = Path(self.output_dir)
            (output_dir / "tables").mkdir(parents=True, exist_ok=True)
            (output_dir / "figures").mkdir(parents=True, exist_ok=True)

            rows = []
            for i, prop in enumerate(sorted_props):
                row = {
                    "种子编号": prop.get("sorted_id", i + 1),
                    "预测类别": str(y_pred[i]),
                    "模型原始类别": str(model_predictions[i]),
                    "审阅修正": (
                        "是" if review_overridden[i] else "否"
                    ),
                }
                if y_proba is not None and labels_order:
                    row["最大概率"] = float(y_proba[i].max())
                    for j, lbl in enumerate(labels_order):
                        if j < y_proba.shape[1]:
                            row[f"概率_{lbl}"] = float(y_proba[i, j])
                rows.append(row)
            result_df = pd.DataFrame(rows)
            result_df.to_excel(
                str(output_dir / "tables" / "image_prediction.xlsx"),
                index=False, engine="openpyxl"
            )
            result_df.to_csv(
                str(output_dir / "tables" / "image_prediction.csv"),
                index=False, encoding="utf-8-sig"
            )

            # 用 matplotlib 渲染带编号与类别标注的分类图并保存
            classification_png = str(output_dir / "figures" / "classification_map.png")
            try:
                import matplotlib
                matplotlib.use("Agg")
                import matplotlib.pyplot as plt
                from matplotlib.patches import Patch

                matplotlib.rcParams["font.sans-serif"] = [
                    "Microsoft YaHei",
                    "SimHei",
                    "Arial Unicode MS",
                    "DejaVu Sans",
                ]
                matplotlib.rcParams["axes.unicode_minus"] = False
                fig, ax = plt.subplots(figsize=(12, 10))
                ax.imshow(rgb)
                for (cx, cy, sid, cls) in annotations:
                    ax.text(cx, cy, f"{sid}:{cls}", color="white", fontsize=7,
                            ha="center", va="center",
                            bbox=dict(facecolor="black", alpha=0.5,
                                      pad=0.5, edgecolor="none"))
                legend_handles = [
                    Patch(facecolor=np.array(color_map[str(lbl)]) / 255.0,
                          label=f"类别 {lbl}")
                    for lbl in labels_order
                ]
                ax.legend(handles=legend_handles, loc="upper right", fontsize=9)
                ax.set_title("分类效果图（种子编号:预测类别）")
                ax.axis("off")
                fig.savefig(classification_png, dpi=150, bbox_inches="tight")
                plt.close(fig)
            except Exception as e:
                self.emit_log(f"渲染分类图失败: {e}", "WARNING")
                classification_png = None

            # 类别统计
            from collections import Counter
            dist = Counter(str(v) for v in y_pred)
            dist_str = ", ".join(f"类别{k}: {v}个" for k, v in
                                 sorted(dist.items(),
                                        key=lambda x: (int(x[0]) if x[0].lstrip('-').isdigit()
                                                       else float('inf'), x[0])))
            self.emit_log(f"分类统计: {dist_str}", "INFO")

            self.emit_progress(100, "完成")
            self.emit_log(f"图像预测结果已保存到: {output_dir}", "SUCCESS")

            # 通过 result 信号把分类图 + 表格回传给控制器（在模型判断右侧空白区显示）
            self.result.emit({
                "mode": "image",
                "predictions_df": result_df,
                "classification_image": rgb,
                "classification_png": classification_png,
                "class_distribution": dict(dist),
                "n_regions": len(sorted_props),
                "class_labels": labels_order,
                "review_data": review_data,
            })

        except Exception as e:
            import traceback
            logger.error(traceback.format_exc())
            self.error.emit(f"图像预测失败: {e}")
