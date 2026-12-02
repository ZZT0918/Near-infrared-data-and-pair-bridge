"""核心训练器"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from typing import List, Dict, Callable, Optional
from pathlib import Path
import logging
import json
import joblib

from core.constants import RANDOM_SEED, CV_FOLDS, COMPOSITE_WEIGHTS
from core.preprocessing.registry import PreprocessorRegistry
from core.selection.registry import BandSelectorRegistry
from .classifier_factory import ClassifierFactory
from .search_spaces import get_search_space

logger = logging.getLogger(__name__)


class ModelTrainer:
    """组合遍历训练器"""
    
    def __init__(self, cv_folds=CV_FOLDS, random_seed=RANDOM_SEED, top_n=10,
                 n_iter_search=10):
        self.cv_folds = cv_folds
        self.random_seed = random_seed
        self.top_n = top_n
        self.n_iter_search = n_iter_search
        self.prep_registry = PreprocessorRegistry()
        self.selector_registry = BandSelectorRegistry()
        self.results: List[Dict] = []
    
    def train(self, X: np.ndarray, y: np.ndarray, wavelengths: List[float],
              preprocessing_methods: List[str],
              selection_methods: List[str],
              model_names: List[str],
              output_dir: str,
              progress_callback: Optional[Callable] = None,
              cancel_check: Optional[Callable] = None,
              training_context: Optional[Dict] = None) -> pd.DataFrame:
        """
        执行组合遍历训练: 预处理 × 波段筛选 × 模型
        """
        self.results = []
        total_combos = len(preprocessing_methods) * len(selection_methods) * len(model_names)
        current = 0

        from collections import Counter

        # ============ 第一步：过滤样本数不足的类别 ============
        class_counts = Counter(y)
        min_required = min(self.cv_folds, 2)  # CV至少需要2个样本

        # 找出样本数 >= min_required 的类
        valid_classes = [cls for cls, cnt in class_counts.items() if cnt >= min_required]
        removed_classes = [cls for cls, cnt in class_counts.items() if cnt < min_required]

        if removed_classes:
            logger.info(f"以下类别样本数不足(< {min_required})已被排除: {removed_classes}")
            # 过滤数据
            mask = np.isin(y, valid_classes)
            X = X[mask]
            y = y[mask]
            # 重新计算
            class_counts = Counter(y)

        if len(class_counts) < 2:
            logger.error("有效类别数不足2，无法进行分类训练")
            return self._build_results_df()

        if len(y) == 0:
            logger.error("过滤后无有效样本")
            return self._build_results_df()

        # 保存实际参与训练的数据，供后续生成混淆矩阵/报告使用
        self.X_train_filtered = X
        self.y_train_filtered = y

        # ============ 第二步：自动调整CV折数 ============
        min_class_count = min(class_counts.values())
        actual_cv_folds = min(self.cv_folds, min_class_count)
        if actual_cv_folds < 2:
            actual_cv_folds = 2
        if actual_cv_folds < self.cv_folds:
            logger.info(f"最小类别样本数为{min_class_count}，CV折数自动调整为{actual_cv_folds}")

        logger.info(f"训练数据: {len(y)}样本, {len(class_counts)}类别, "
                   f"各类样本数: {dict(class_counts)}, CV={actual_cv_folds}折")

        out_path = Path(output_dir)
        (out_path / "models").mkdir(parents=True, exist_ok=True)

        for prep_name in preprocessing_methods:
            # 预处理
            try:
                preprocessor = self.prep_registry.get(prep_name)
            except (KeyError, Exception) as e:
                logger.warning(f"预处理方法不存在 [{prep_name}]: {e}")
                current += len(selection_methods) * len(model_names)
                continue

            try:
                X_prep = preprocessor.fit_transform(X.copy())
            except Exception as e:
                logger.warning(f"预处理失败 [{prep_name}]: {e}")
                current += len(selection_methods) * len(model_names)
                continue

            for sel_name in selection_methods:
                # 波段筛选
                try:
                    selector = self.selector_registry.get(sel_name)
                except (KeyError, Exception) as e:
                    logger.warning(f"波段筛选方法不存在 [{sel_name}]: {e}")
                    current += len(model_names)
                    continue

                try:
                    selector.fit(X_prep, y)
                    X_sel = selector.transform(X_prep)
                    selected_indices = selector.get_selected_indices()
                    selected_wavelengths = selector.get_selected_wavelengths(wavelengths)
                    n_selected = selector.get_n_bands()
                except Exception as e:
                    logger.warning(f"波段筛选失败 [{sel_name}]: {e}")
                    current += len(model_names)
                    continue

                for model_name in model_names:
                    if cancel_check and cancel_check():
                        return self._build_results_df()

                    current += 1
                    if progress_callback:
                        pct = int(current / total_combos * 100)
                        progress_callback(pct, f"[{current}/{total_combos}] {prep_name}|{sel_name}|{model_name}")

                    # 创建分类器
                    try:
                        classifier = ClassifierFactory.create(model_name, self.random_seed)
                    except Exception as e:
                        logger.warning(f"创建模型失败 [{model_name}]: {e}")
                        continue

                    # 交叉验证
                    try:
                        metrics, best_params = self._cross_validate(
                            X_sel, y, classifier, model_name, actual_cv_folds
                        )
                    except Exception as e:
                        logger.warning(f"训练失败 [{prep_name}|{sel_name}|{model_name}]: {e}")
                        continue

                    # 记录结果
                    result = {
                        "预处理": prep_name,
                        "波段筛选": sel_name,
                        "模型": model_name,
                        "Accuracy": metrics["accuracy"],
                        "Balanced_Accuracy": metrics["balanced_accuracy"],
                        "F1_Macro": metrics["f1_macro"],
                        "Composite": metrics["composite"],
                        "最优参数": json.dumps(best_params, ensure_ascii=False, default=str),
                        "搜索空间": json.dumps(get_search_space(model_name), default=str),
                        "筛选波段索引": str(selected_indices[:20]) + ("..." if len(selected_indices) > 20 else ""),
                        "筛选波长": str([f"{w:.1f}" for w in selected_wavelengths[:10]]) + ("..." if len(selected_wavelengths) > 10 else ""),
                        "筛选波段数": n_selected,
                        "预处理链": prep_name,
                        "_preprocessor": preprocessor,
                        "_selector": selector,
                        "_classifier": classifier,
                        "_best_params": best_params,
                        "_selected_indices": selected_indices,
                        "_selected_wavelengths": selected_wavelengths,
                    }
                    self.results.append(result)

        # 排序并保存Top N
        self._save_top_n(
            output_dir, wavelengths, X, y,
            training_context=training_context,
        )

        return self._build_results_df()
    
    def _cross_validate(self, X: np.ndarray, y: np.ndarray,
                       classifier, model_name: str, cv_folds: int = None) -> tuple:
        """交叉验证"""
        from collections import Counter

        n_splits = cv_folds if cv_folds else self.cv_folds

        # 再次确认n_splits不超过最小类别数
        class_counts = Counter(y)
        min_class_count = min(class_counts.values())
        if n_splits > min_class_count:
            n_splits = min_class_count

        # 确保至少2折
        if n_splits < 2:
            raise ValueError(f"最小类别样本数为{min_class_count}，无法进行交叉验证(需>=2)")

        skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                             random_state=self.random_seed)

        accuracies = []
        bal_accs = []
        f1s = []

        # 参数搜索
        search_space = self._sanitize_search_space(
            model_name, get_search_space(model_name), X, y, n_splits)
        best_params = {}

        if search_space:
            if model_name == "PLS-DA":
                # PLS-DA特殊处理：手动网格搜索n_components
                best_score = -1
                n_components_list = search_space.get("n_components", [5])
                for n_comp in n_components_list:
                    try:
                        from .classifier_factory import ClassifierFactory
                        test_clf = ClassifierFactory.create(model_name, self.random_seed,
                                                           n_components=n_comp)
                        fold_scores = []
                        test_skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                                   random_state=self.random_seed)
                        for tr_idx, va_idx in test_skf.split(X, y):
                            try:
                                test_clf.fit(X[tr_idx], y[tr_idx])
                                pred = test_clf.predict(X[va_idx])
                                fold_scores.append(accuracy_score(y[va_idx], pred))
                            except Exception:
                                pass
                        if fold_scores:
                            avg_score = np.mean(fold_scores)
                            if avg_score > best_score:
                                best_score = avg_score
                                best_params = {"n_components": n_comp}
                    except Exception:
                        pass
                # 将最优参数写回当前classifier，保证后续保存/混淆矩阵使用同一参数
                if best_params and hasattr(classifier, "n_components"):
                    classifier.n_components = best_params["n_components"]
            elif hasattr(classifier, '_model') and classifier._model is not None:
                try:
                    search_cv = min(3, n_splits)
                    search = RandomizedSearchCV(
                        classifier._model, search_space,
                        n_iter=min(self.n_iter_search, self._count_combinations(search_space)),
                        cv=search_cv,
                        scoring='accuracy', random_state=self.random_seed,
                        n_jobs=-1, error_score=0
                    )
                    search.fit(X, y)
                    best_params = search.best_params_
                    classifier._model = search.best_estimator_
                    classifier._best_params = best_params
                except Exception as e:
                    logger.debug(f"参数搜索失败[{model_name}]: {e}")
                    pass

        # 正式CV
        for train_idx, val_idx in skf.split(X, y):
            X_train, X_val = X[train_idx], X[val_idx]
            y_train, y_val = y[train_idx], y[val_idx]

            try:
                classifier.fit(X_train, y_train)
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
        composite = (COMPOSITE_WEIGHTS["Accuracy"] * acc +
                    COMPOSITE_WEIGHTS["Balanced_Accuracy"] * bal +
                    COMPOSITE_WEIGHTS["F1_Macro"] * f1)
        
        metrics = {
            "accuracy": round(acc, 4),
            "balanced_accuracy": round(bal, 4),
            "f1_macro": round(f1, 4),
            "composite": round(composite, 4)
        }
        
        return metrics, best_params
    
    def _sanitize_search_space(self, model_name: str, search_space: dict,
                               X: np.ndarray, y: np.ndarray,
                               n_splits: int) -> dict:
        """根据当前数据规模清洗参数搜索空间，避免小样本下出现非法参数"""
        if not search_space:
            return {}

        clean = {k: list(v) if isinstance(v, list) else v
                 for k, v in search_space.items()}

        # CV训练折中的最小训练样本数，用于限制KNN邻居数
        min_train_samples = None
        try:
            skf = StratifiedKFold(n_splits=n_splits, shuffle=True,
                                  random_state=self.random_seed)
            fold_train_sizes = [len(tr_idx) for tr_idx, _ in skf.split(X, y)]
            min_train_samples = min(fold_train_sizes) if fold_train_sizes else len(y)
        except Exception:
            min_train_samples = len(y)

        if model_name == "KNN" and "n_neighbors" in clean:
            max_k = max(1, min_train_samples)
            clean["n_neighbors"] = [k for k in clean["n_neighbors"] if k <= max_k]
            if not clean["n_neighbors"]:
                clean["n_neighbors"] = [1]

        if model_name == "PLS-DA" and "n_components" in clean:
            max_comp = max(1, min(X.shape[1], min_train_samples - 1))
            clean["n_components"] = [c for c in clean["n_components"] if c <= max_comp]
            if not clean["n_components"]:
                clean["n_components"] = [max_comp]

        return clean

    def _count_combinations(self, space: dict) -> int:
        """计算搜索空间组合数"""
        count = 1
        for v in space.values():
            if isinstance(v, list):
                count *= len(v)
        return count
    
    def _save_top_n(self, output_dir: str, wavelengths: List[float],
                    X: np.ndarray, y: np.ndarray,
                    training_context: Optional[Dict] = None):
        """保存Top N模型"""
        sorted_results = sorted(self.results, key=lambda r: r.get("Composite", 0), reverse=True)
        top_results = sorted_results[:self.top_n]
        
        out_path = Path(output_dir)

        # 统一类别顺序（字符串标签，1/2/3 而非 0/1/2）
        class_labels = sorted(
            np.unique(y),
            key=lambda v: (int(v) if str(v).lstrip('-').isdigit() else float('inf'), str(v))
        )
        class_labels = [str(c) for c in class_labels]

        # 波长对齐器（记录训练波长轴，预测时自动插值对齐）
        from core.pipeline.full_pipeline import FullPipeline
        from core.pipeline.wavelength_aligner import WavelengthAligner
        from datetime import datetime

        for rank, result in enumerate(top_results, 1):
            model_dir = out_path / "models" / f"rank_{rank:02d}_{result['模型']}"
            model_dir.mkdir(parents=True, exist_ok=True)

            # 重新训练完整模型（字符串标签）
            try:
                preprocessor = result["_preprocessor"]
                selector = result["_selector"]
                classifier = result["_classifier"]

                X_prep = preprocessor.fit_transform(X.copy())
                selector.fit(X_prep, y)
                X_sel = selector.transform(X_prep)
                classifier.fit(X_sel, y)

                # 组装 FullPipeline（与预测端 FullPipeline.load 完全一致）
                aligner = WavelengthAligner()
                aligner.fit(wavelengths)

                pipeline = FullPipeline()
                pipeline.wavelength_aligner = aligner
                pipeline.preprocessor = preprocessor
                pipeline.band_selector = selector
                pipeline.calibrator = None
                pipeline.classifier = classifier

                meta = pipeline.metadata
                meta.created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                meta.model_name = result["模型"]
                meta.preprocessing_name = result["预处理"]
                meta.preprocessing_chain = [result["预处理"]]
                meta.selection_name = result["波段筛选"]
                meta.calibration_name = "none"
                meta.wavelengths = [float(w) for w in wavelengths]
                meta.n_wavelengths = len(wavelengths)
                for key, value in (training_context or {}).items():
                    if hasattr(meta, key):
                        setattr(meta, key, value)
                meta.selected_band_indices = [int(i) for i in result["_selected_indices"]]
                meta.selected_wavelengths = [float(w) for w in result["_selected_wavelengths"]]
                meta.n_selected_bands = len(result["_selected_indices"])
                meta.class_labels = class_labels
                meta.class_mapping = {c: i for i, c in enumerate(class_labels)}
                meta.cv_folds = self.cv_folds
                meta.random_seed = self.random_seed
                meta.accuracy = result["Accuracy"]
                meta.balanced_accuracy = result["Balanced_Accuracy"]
                meta.f1_macro = result["F1_Macro"]
                meta.composite = result["Composite"]
                # 清洗为 JSON 安全类型（metadata.save 不带 default=str）
                meta.best_params = json.loads(
                    json.dumps(result.get("_best_params", {}), default=str))
                meta.search_space = json.loads(
                    json.dumps(get_search_space(result["模型"]), default=str))

                # 保存原始训练样本，供“模型判断-审阅”增量修订后重新拟合。
                pipeline.set_training_data(X, y, wavelengths)

                # 保存为统一 FullPipeline 格式（含 metadata.json）
                pipeline.save(model_dir)

            except Exception as e:
                logger.error(f"保存模型失败 [rank {rank}]: {e}")

    def _build_results_df(self) -> pd.DataFrame:
        """构建结果DataFrame"""
        display_cols = ["预处理", "波段筛选", "模型", "Accuracy", "Balanced_Accuracy",
                       "F1_Macro", "Composite", "筛选波段数", "预处理链", "最优参数"]

        rows = []
        for r in self.results:
            row = {k: r.get(k, "") for k in display_cols}
            rows.append(row)

        df = pd.DataFrame(rows)
        if not df.empty:
            df = df.sort_values("Composite", ascending=False).reset_index(drop=True)
        return df
