"""模型训练工作线程"""
import numpy as np
import pandas as pd
from pathlib import Path
from .base_worker import BaseWorker
from core.models.trainer import ModelTrainer
from core.evaluation.plots import PlotGenerator
from core.wavelength_selection import select_from_config
import logging

logger = logging.getLogger(__name__)


class TrainingWorker(BaseWorker):
    """模型训练后台线程"""

    def __init__(self, input_file: str, output_dir: str, config: dict, parent=None):
        super().__init__(parent)
        self.input_file = input_file
        self.output_dir = output_dir
        self.config = config

    def do_work(self):
        self.emit_log("开始模型训练...", "INFO")
        self.emit_progress(0, "加载数据...")

        try:
            # 读取数据
            if self.input_file.endswith('.csv'):
                df = pd.read_csv(self.input_file, encoding='utf-8-sig')
            else:
                df = pd.read_excel(self.input_file)

            # 确定分类目标列：优先使用分组列，其次标签列
            group_col = self.config.get("group_column", "")
            label_col = self.config.get("label_column", "")

            # 分组列作为分类目标
            target_col = ""
            if group_col and group_col != "(无)" and group_col in df.columns:
                target_col = group_col
                self.emit_log(f"使用分组列 '{group_col}' 作为分类目标", "INFO")
            elif label_col and label_col in df.columns:
                target_col = label_col
                self.emit_log(f"使用标签列 '{label_col}' 作为分类目标", "INFO")
            else:
                self.error.emit(f"未找到有效的分类目标列（分组列:'{group_col}', 标签列:'{label_col}'）")
                return

            # 分离标签和光谱数据
            y = df[target_col].values

            # 识别波长列（数值型列名）
            wavelength_cols = []
            wavelengths = []
            for col in df.columns:
                try:
                    wl = float(col)
                    wavelength_cols.append(col)
                    wavelengths.append(wl)
                except (ValueError, TypeError):
                    pass

            if not wavelength_cols:
                self.error.emit("未检测到波长列（数值列名）")
                return

            X = df[wavelength_cols].values.astype(np.float64)
            selection = select_from_config(X, wavelengths, self.config)
            X = selection.X
            wavelengths = selection.wavelengths.tolist()
            self.emit_log(selection.summary, "INFO")

            # 统一为字符串标签，全程不做整数编码（保证预测输出与训练集标签一致）
            from collections import Counter
            y = np.array([str(v) for v in y])
            class_names = sorted(
                set(y),
                key=lambda x: (int(x) if x.lstrip('-').isdigit() else float('inf'), x)
            )

            # 显示各类别样本数
            class_dist = Counter(y)
            dist_str = ", ".join(f"{k}:{v}" for k, v in sorted(class_dist.items(), key=lambda x: -x[1]))
            self.emit_log(
                f"数据: {X.shape[0]}样本, {X.shape[1]}波段, "
                f"{len(class_names)}类别", "INFO")
            self.emit_log(f"各类别样本分布: {dist_str}", "INFO")

            # 检查是否有样本数不足的类
            min_samples = min(class_dist.values())
            if min_samples < 2:
                small_classes = [f"{k}({v})" for k, v in class_dist.items() if v < 2]
                self.emit_log(
                    f"警告: 以下类别样本数<2将被排除: {', '.join(small_classes)}",
                    "WARNING")

            if self.is_cancelled():
                return

            # 构建训练器
            trainer = ModelTrainer(
                cv_folds=self.config.get("cv_folds", 5),
                random_seed=self.config.get("random_seed", 42),
                top_n=self.config.get("top_n", 10)
            )

            self.emit_progress(10, "开始组合遍历...")

            # 执行训练
            rankings = trainer.train(
                X, y, wavelengths,
                preprocessing_methods=self.config.get("preprocessing", ["none"]),
                selection_methods=self.config.get("band_selection", ["full_band"]),
                model_names=self.config.get("models", ["PLS-DA"]),
                output_dir=self.output_dir,
                progress_callback=lambda p, m: self.emit_progress(10 + int(p * 0.8), m),
                cancel_check=self.is_cancelled,
                training_context=selection.metadata(),
            )

            if self.is_cancelled():
                self.emit_log("训练已取消", "WARNING")
                return

            self.emit_progress(90, "生成报告...")

            # 保存结果
            results_dir = Path(self.output_dir) / "results"
            results_dir.mkdir(parents=True, exist_ok=True)

            if isinstance(rankings, pd.DataFrame) and not rankings.empty:
                # 保存结果（使用openpyxl引擎确保UTF-8编码）
                rankings.to_excel(str(results_dir / "rankings.xlsx"),
                                 index=False, engine='openpyxl')
                rankings.to_csv(str(results_dir / "rankings.csv"),
                               index=False, encoding='utf-8-sig')
                result_data = {"rankings": rankings.to_dict('records'),
                              "rankings_df": rankings}
            elif isinstance(rankings, list):
                result_data = {"rankings": rankings}
                if rankings:
                    pd.DataFrame(rankings).to_excel(
                        str(results_dir / "rankings.xlsx"), index=False)
            else:
                result_data = {"rankings": []}

            # 生成参数结果表
            if isinstance(rankings, pd.DataFrame) and not rankings.empty:
                params_df = rankings[["预处理", "波段筛选", "模型", "Composite",
                                     "筛选波段数", "最优参数"]].copy()
                params_df.to_excel(str(results_dir / "params.xlsx"),
                                  index=False, engine='openpyxl')
                result_data["params_df"] = params_df

            # 生成图表
            plots_dir = Path(self.output_dir) / "plots"
            plots_dir.mkdir(parents=True, exist_ok=True)
            try:
                if isinstance(rankings, pd.DataFrame) and not rankings.empty:
                    PlotGenerator.ranking_plot(
                        rankings, save_path=str(plots_dir / "ranking.png"))
            except Exception as e:
                self.emit_log(f"生成排行图时出错: {e}", "WARNING")

            # 生成Top1混淆矩阵
            cm_paths = []
            if trainer.results:
                top_result = sorted(trainer.results,
                                   key=lambda r: r.get("Composite", 0),
                                   reverse=True)[0]
                try:
                    prep = top_result["_preprocessor"]
                    sel = top_result["_selector"]
                    clf = top_result["_classifier"]

                    X_cm = getattr(trainer, "X_train_filtered", X)
                    y_cm = getattr(trainer, "y_train_filtered", y)
                    # y_cm 已是字符串标签，直接排序作为类别顺序
                    cm_class_names = sorted(
                        np.unique(y_cm),
                        key=lambda v: (int(v) if str(v).lstrip('-').isdigit() else float('inf'), str(v))
                    )

                    X_p = prep.fit_transform(X_cm.copy())
                    sel.fit(X_p, y_cm)
                    X_s = sel.transform(X_p)
                    clf.fit(X_s, y_cm)
                    y_pred_all = clf.predict(X_s)

                    cm_path = str(plots_dir / "confusion_matrix_top1.png")
                    PlotGenerator.confusion_matrix_plot(
                        y_cm, y_pred_all,
                        class_names=cm_class_names,
                        title=f"Top1: {top_result['模型']}|{top_result['预处理']}|{top_result['波段筛选']}",
                        save_path=cm_path)
                    cm_paths.append(cm_path)
                    self.emit_log("已生成Top1混淆矩阵", "INFO")
                except Exception as e:
                    self.emit_log(f"生成混淆矩阵出错: {e}", "WARNING")

            result_data["cm_paths"] = cm_paths

            self.emit_progress(100, "完成")
            self.emit_log(f"训练完成: {len(result_data.get('rankings', []))}个组合", "SUCCESS")
            self.result.emit(result_data)

        except Exception as e:
            import traceback
            logger.error(traceback.format_exc())
            self.error.emit(str(e))
