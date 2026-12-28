"""校正评估器 - 先源域建模，再目标域迁移，再预测评估"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from typing import List, Dict, Callable, Optional
from pathlib import Path
import logging
import json
import joblib

from core.constants import (
    CV_FOLDS,
    COMPOSITE_WEIGHTS,
    IS_PAT_CV_REPEATS,
    RANDOM_SEED,
    calibration_method_label,
)
from core.preprocessing.registry import PreprocessorRegistry
from core.selection.registry import BandSelectorRegistry
from core.models.classifier_factory import ClassifierFactory
from core.pipeline.full_pipeline import FullPipeline
from core.pipeline.wavelength_aligner import WavelengthAligner
from core.pipeline.metadata import PipelineMetadata
from .registry import CalibrationRegistry

logger = logging.getLogger(__name__)


class CalibrationEvaluator:
    """校正方法评估器
    
    流程: 源域建模 -> 目标域迁移 -> 源域模型预测目标域 -> 评估
    """
    
    def __init__(
        self,
        cv_folds=CV_FOLDS,
        random_seed=RANDOM_SEED,
        top_n=10,
        auto_select_k=True,
        cv_repeats=IS_PAT_CV_REPEATS,
    ):
        self.cv_folds = cv_folds
        self.random_seed = random_seed
        self.top_n = top_n
        self.auto_select_k = bool(auto_select_k)
        self.cv_repeats = int(cv_repeats)
        self.prep_registry = PreprocessorRegistry()
        self.selector_registry = BandSelectorRegistry()
        self.calibration_registry = CalibrationRegistry(
            cv_folds=self.cv_folds,
            cv_repeats=self.cv_repeats,
            auto_select_k=self.auto_select_k,
            random_state=self.random_seed,
        )
        self.results: List[Dict] = []
    
    def evaluate(self, X_source: np.ndarray, y_source: np.ndarray,
                X_target1: np.ndarray, y_target1: np.ndarray,
                X_target2: np.ndarray = None, y_target2: np.ndarray = None,
                X_paired_source: np.ndarray = None,
                X_paired_target: np.ndarray = None,
                preprocessing_methods: List[str] = None,
                selection_methods: List[str] = None,
                model_names: List[str] = None,
                calibration_methods: List[str] = None,
                output_dir: str = "",
                progress_callback: Optional[Callable] = None,
                cancel_check: Optional[Callable] = None) -> pd.DataFrame:
        """执行校正评估"""
        
        if preprocessing_methods is None:
            preprocessing_methods = ["none", "SNV"]
        if selection_methods is None:
            selection_methods = ["full_band"]
        if model_names is None:
            model_names = ["SVM_RBF", "RandomForest"]
        if calibration_methods is None:
            calibration_methods = ["none", "mean_std", "coral"]
        
        self.results = []
        total = (len(preprocessing_methods) * len(selection_methods) * 
                len(model_names) * len(calibration_methods))
        current = 0
        run_id = 0
        
        for prep_name in preprocessing_methods:
            preprocessor = self.prep_registry.get(prep_name)
            if preprocessor is None:
                current += len(selection_methods) * len(model_names) * len(calibration_methods)
                continue
            
            try:
                X_src_prep = preprocessor.fit_transform(X_source.copy())
            except Exception as e:
                logger.warning(f"预处理失败 [{prep_name}]: {e}")
                current += len(selection_methods) * len(model_names) * len(calibration_methods)
                continue
            
            for sel_name in selection_methods:
                selector = self.selector_registry.get(sel_name)
                if selector is None:
                    current += len(model_names) * len(calibration_methods)
                    continue
                
                try:
                    selector.fit(X_src_prep, y_source)
                    X_src_sel = selector.transform(X_src_prep)
                except Exception as e:
                    logger.warning(f"波段筛选失败 [{sel_name}]: {e}")
                    current += len(model_names) * len(calibration_methods)
                    continue
                
                for model_name in model_names:
                    if cancel_check and cancel_check():
                        return self._build_results_df()
                    
                    # 源域建模
                    classifier = ClassifierFactory.create(model_name, self.random_seed)
                    if classifier is None:
                        current += len(calibration_methods)
                        continue
                    
                    try:
                        # 源域CV
                        cv_metrics = self._source_cv(X_src_sel, y_source, classifier)
                        # 训练完整源域模型
                        classifier.fit(X_src_sel, y_source)
                    except Exception as e:
                        logger.warning(f"源域建模失败: {e}")
                        current += len(calibration_methods)
                        continue
                    
                    for cal_name in calibration_methods:
                        current += 1
                        run_id += 1
                        method_label = calibration_method_label(cal_name)
                        
                        if progress_callback:
                            pct = int(current / total * 100)
                            progress_callback(
                                pct,
                                f"[{current}/{total}] {prep_name}|"
                                f"{sel_name}|{model_name}|{method_label}",
                            )
                        
                        if cancel_check and cancel_check():
                            return self._build_results_df()
                        
                        # 对目标域进行迁移
                        try:
                            calibrator = self.calibration_registry.get(cal_name)
                            if calibrator is None:
                                continue
                            
                            fit_kwargs = {}
                            if (
                                cal_name == "ispat"
                                and self.auto_select_k
                                and X_paired_source is not None
                                and len(X_paired_source) == len(y_source)
                            ):
                                def cv_score(calibrated, labels):
                                    prepared = preprocessor.transform(
                                        calibrated
                                    )
                                    selected = selector.transform(prepared)
                                    return accuracy_score(
                                        labels,
                                        classifier.predict(selected),
                                    )

                                fit_kwargs.update(
                                    y_paired_source=y_source,
                                    cv_evaluator=cv_score,
                                )

                            calibrator.fit(
                                X_source,
                                X_target1,
                                X_paired_source,
                                X_paired_target,
                                **fit_kwargs,
                            )
                            
                            # 目标域1迁移 -> 预处理 -> 波段筛选 -> 预测
                            X_t1_cal = calibrator.transform(X_target1)
                            X_t1_prep = preprocessor.transform(X_t1_cal)
                            X_t1_sel = selector.transform(X_t1_prep)
                            y_t1_pred = classifier.predict(X_t1_sel)
                            
                            ext1_metrics = self._compute_metrics(y_target1, y_t1_pred)
                            
                            # 目标域2（可选）
                            ext2_metrics = {"accuracy": 0, "balanced_accuracy": 0,
                                          "f1_macro": 0, "composite": 0}
                            if X_target2 is not None and y_target2 is not None:
                                X_t2_cal = calibrator.transform(X_target2)
                                X_t2_prep = preprocessor.transform(X_t2_cal)
                                X_t2_sel = selector.transform(X_t2_prep)
                                y_t2_pred = classifier.predict(X_t2_sel)
                                ext2_metrics = self._compute_metrics(y_target2, y_t2_pred)
                            
                            # 综合评分
                            overall = (cv_metrics["composite"] * 0.3 +
                                     ext1_metrics["composite"] * 0.5 +
                                     ext2_metrics["composite"] * 0.2)
                            
                            result = {
                                "Run_ID": run_id,
                                "波段方案": sel_name,
                                "预处理": prep_name,
                                "模型": model_name,
                                "迁移方法": method_label,
                                "CV_Accuracy": cv_metrics["accuracy"],
                                "CV_BalAcc_Mean": cv_metrics["balanced_accuracy"],
                                "CV_F1_Macro": cv_metrics["f1_macro"],
                                "CV_Composite": cv_metrics["composite"],
                                "Ext1_Accuracy": ext1_metrics["accuracy"],
                                "Ext1_BalAcc": ext1_metrics["balanced_accuracy"],
                                "Ext1_F1_Macro": ext1_metrics["f1_macro"],
                                "Ext1_Composite": ext1_metrics["composite"],
                                "Ext2_Accuracy": ext2_metrics["accuracy"],
                                "Ext2_BalAcc": ext2_metrics["balanced_accuracy"],
                                "Ext2_F1_Macro": ext2_metrics["f1_macro"],
                                "Ext2_Composite": ext2_metrics["composite"],
                                "Overall": round(overall, 4),
                                "_calibrator": calibrator,
                                "_classifier": classifier,
                                "_preprocessor": preprocessor,
                                "_selector": selector,
                            }
                            self.results.append(result)
                            
                        except Exception as e:
                            logger.warning(
                                f"校正评估失败 [{method_label}]: {e}"
                            )
                            continue
        
        # 保存Top N
        if output_dir:
            self._save_top_n(output_dir)
        
        return self._build_results_df()
    
    def _source_cv(self, X, y, classifier) -> dict:
        """源域交叉验证"""
        skf = StratifiedKFold(n_splits=self.cv_folds, shuffle=True,
                             random_state=self.random_seed)
        accs, bals, f1s = [], [], []
        
        for train_idx, val_idx in skf.split(X, y):
            try:
                classifier.fit(X[train_idx], y[train_idx])
                y_pred = classifier.predict(X[val_idx])
                accs.append(accuracy_score(y[val_idx], y_pred))
                bals.append(balanced_accuracy_score(y[val_idx], y_pred))
                f1s.append(f1_score(y[val_idx], y_pred, average='macro', zero_division=0))
            except Exception:
                continue
        
        if not accs:
            return {"accuracy": 0, "balanced_accuracy": 0, "f1_macro": 0, "composite": 0}
        
        acc, bal, f1 = np.mean(accs), np.mean(bals), np.mean(f1s)
        comp = (COMPOSITE_WEIGHTS["Accuracy"] * acc +
               COMPOSITE_WEIGHTS["Balanced_Accuracy"] * bal +
               COMPOSITE_WEIGHTS["F1_Macro"] * f1)
        return {"accuracy": round(acc, 4), "balanced_accuracy": round(bal, 4),
                "f1_macro": round(f1, 4), "composite": round(comp, 4)}
    
    def _compute_metrics(self, y_true, y_pred) -> dict:
        """计算指标"""
        acc = accuracy_score(y_true, y_pred)
        bal = balanced_accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        comp = (COMPOSITE_WEIGHTS["Accuracy"] * acc +
               COMPOSITE_WEIGHTS["Balanced_Accuracy"] * bal +
               COMPOSITE_WEIGHTS["F1_Macro"] * f1)
        return {"accuracy": round(acc, 4), "balanced_accuracy": round(bal, 4),
                "f1_macro": round(f1, 4), "composite": round(comp, 4)}
    
    def _save_top_n(self, output_dir: str):
        """保存Top N结果"""
        sorted_results = sorted(self.results, key=lambda r: r.get("Overall", 0), reverse=True)
        top = sorted_results[:self.top_n]
        
        out_path = Path(output_dir)
        (out_path / "models").mkdir(parents=True, exist_ok=True)
        (out_path / "calibration").mkdir(parents=True, exist_ok=True)
        
        for rank, result in enumerate(top, 1):
            model_dir = out_path / "models" / f"rank_{rank:02d}"
            model_dir.mkdir(parents=True, exist_ok=True)
            
            try:
                joblib.dump(result["_calibrator"], str(model_dir / "calibrator.joblib"))
                joblib.dump(result["_classifier"], str(model_dir / "classifier.joblib"))
                joblib.dump(result["_preprocessor"], str(model_dir / "preprocessor.joblib"))
                joblib.dump(result["_selector"], str(model_dir / "band_selector.joblib"))
                
                meta = {k: v for k, v in result.items() if not k.startswith("_")}
                with open(str(model_dir / "metadata.json"), 'w', encoding='utf-8') as f:
                    json.dump(meta, f, ensure_ascii=False, indent=2, default=str)
            except Exception as e:
                logger.error(f"保存校正结果失败 [rank {rank}]: {e}")
    
    def _build_results_df(self) -> pd.DataFrame:
        """构建结果表"""
        display_cols = ["Run_ID", "波段方案", "预处理", "模型", "迁移方法",
                       "CV_Accuracy", "CV_BalAcc_Mean", "CV_F1_Macro", "CV_Composite",
                       "Ext1_Accuracy", "Ext1_BalAcc", "Ext1_F1_Macro", "Ext1_Composite",
                       "Ext2_Accuracy", "Ext2_BalAcc", "Ext2_F1_Macro", "Ext2_Composite",
                       "Overall"]
        rows = [{k: r.get(k, "") for k in display_cols} for r in self.results]
        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("Overall", ascending=False).reset_index(drop=True)
        return df
