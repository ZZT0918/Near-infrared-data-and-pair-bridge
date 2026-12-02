"""统一可保存的FullPipeline类"""
import joblib
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Optional
import numpy as np

from .wavelength_aligner import WavelengthAligner
from .metadata import PipelineMetadata
from .domain_transfer import DomainTransferStore


class FullPipeline:
    """完整预测管线，包含所有组件"""

    REVIEW_SAMPLE_WEIGHT = 20

    def __init__(self):
        self.wavelength_aligner: Optional[WavelengthAligner] = None
        self.preprocessor = None
        self.band_selector = None
        self.calibrator = None
        self.classifier = None
        # 域迁移库：按波段数索引不同目标域的迁移参数（跨仪器预测用）
        self.domain_transfer: Optional[DomainTransferStore] = None
        self.metadata = PipelineMetadata()
        self.training_data = None
        self.review_corrections = []

    def set_training_data(self, X, y, wavelengths):
        """保存训练样本，供审阅修正后重新拟合模型。"""
        self.training_data = {
            "X": np.asarray(X, dtype=float).copy(),
            "y": np.asarray([str(v) for v in y]).copy(),
            "wavelengths": [float(w) for w in wavelengths],
        }
        self.metadata.training_data_available = True

    def fit(self, X, y, wavelengths=None):
        """训练Pipeline"""
        X_current = np.array(X, dtype=float)

        # 波长对齐（如果设置了aligner）
        if self.wavelength_aligner and wavelengths is not None:
            if self.wavelength_aligner.is_needed(wavelengths):
                X_current = self.wavelength_aligner.transform(X_current, wavelengths)

        # 预处理
        if self.preprocessor is not None:
            X_current = self.preprocessor.fit_transform(X_current)

        # 波段筛选
        if self.band_selector is not None:
            self.band_selector.fit(X_current, y)
            X_current = self.band_selector.transform(X_current)

        # 分类器
        if self.classifier is not None:
            self.classifier.fit(X_current, y)

        return self

    def prepare_source_data(self, X, source_wavelengths=None):
        """执行域迁移、波长对齐和通用校正，返回源域光谱。"""
        X_current = np.atleast_2d(np.asarray(X, dtype=float))

        domain_applied = False
        if self.domain_transfer is not None:
            n_bands = X_current.shape[1]
            if self.domain_transfer.has_domain(n_bands):
                X_current, domain_applied = self.domain_transfer.apply(
                    X_current, n_bands=n_bands
                )

        if not domain_applied:
            if self.wavelength_aligner and source_wavelengths is not None:
                if self.wavelength_aligner.is_needed(source_wavelengths):
                    X_current = self.wavelength_aligner.transform(
                        X_current, source_wavelengths
                    )
            if self.calibrator is not None:
                X_current = self.calibrator.transform(X_current)

        return X_current

    def transform(self, X, source_wavelengths=None):
        """变换数据（不含分类）

        跨仪器路由逻辑：
        1) 若登记了域迁移库(domain_transfer)，先按【输入波段数】查表：
           - 命中某目标域(如156/300) → 用该域的 aligner+calibrator 迁移到源域空间，
             跳过后续通用对齐与通用校正（迁移已完成）
           - 未命中 → 走通用路径
        2) 通用路径：按需波长对齐 → 通用校正器
        3) 预处理 → 波段筛选
        """
        X_current = self.prepare_source_data(X, source_wavelengths)

        if self.preprocessor is not None:
            X_current = self.preprocessor.transform(X_current)

        if self.band_selector is not None:
            X_current = self.band_selector.transform(X_current)

        return X_current

    def predict(self, X, source_wavelengths=None):
        """完整预测流程"""
        X_transformed = self.transform(X, source_wavelengths)
        if self.classifier is not None:
            return self.classifier.predict(X_transformed)
        return None

    def add_review_correction(self, spectrum, label, source_wavelengths,
                              source_file="", seed_id=None,
                              already_in_source_space=False):
        """加入或替换单个种子的审阅修订，并只保存源域光谱。"""
        if self.training_data is None:
            raise ValueError(
                "当前模型包未保存原始训练样本，无法加入审阅样本；"
                "请先重新训练模型"
            )

        source_spectrum = np.asarray(spectrum, dtype=float).reshape(1, -1)
        if not already_in_source_space:
            source_spectrum = self.prepare_source_data(
                source_spectrum,
                source_wavelengths,
            )
        expected_bands = len(self.metadata.wavelengths)
        if expected_bands and source_spectrum.shape[1] != expected_bands:
            raise ValueError(
                f"审阅样本校正后为{source_spectrum.shape[1]}波段，"
                f"模型需要{expected_bands}波段"
            )

        reviewed_at = datetime.now().isoformat(timespec="seconds")
        record = {
            "spectrum": source_spectrum[0].astype(float),
            "label": str(label),
            "source_wavelengths": (
                [float(w) for w in source_wavelengths]
                if source_wavelengths is not None else []
            ),
            "source_file": str(source_file),
            "seed_id": int(seed_id) if seed_id is not None else None,
            "reviewed_at": reviewed_at,
        }

        key = (record["source_file"], record["seed_id"])
        self.review_corrections = [
            item for item in self.review_corrections
            if (item.get("source_file"), item.get("seed_id")) != key
        ]
        self.review_corrections.append(record)
        self.metadata.review_count = len(self.review_corrections)
        self.metadata.last_reviewed_at = reviewed_at
        return record

    def retrain_with_reviews(self, review_weight=None):
        """用原始训练样本和审阅修订重新拟合当前模型。

        单条修订直接混入数千条训练样本时，LDA/LogisticRegression 等模型
        往往仍维持原预测。这里对每条人工修订使用统一的权威权重重复参与
        拟合；原始训练数据和审阅记录仍只保存一份。
        """
        if self.training_data is None:
            raise ValueError("模型包未保存原始训练样本，无法重新建模")
        if not self.review_corrections:
            raise ValueError("当前没有审阅修订样本")

        base_X = np.asarray(self.training_data["X"], dtype=float)
        base_y = np.asarray([str(v) for v in self.training_data["y"]])
        review_X_unique = np.vstack([
            np.asarray(item["spectrum"], dtype=float)
            for item in self.review_corrections
        ])
        review_y_unique = np.asarray([
            str(item["label"]) for item in self.review_corrections
        ])

        try:
            weight = int(
                review_weight
                if review_weight is not None
                else self.metadata.review_sample_weight
            )
        except (TypeError, ValueError):
            weight = self.REVIEW_SAMPLE_WEIGHT
        weight = max(1, weight)

        review_X = np.repeat(review_X_unique, weight, axis=0)
        review_y = np.repeat(review_y_unique, weight)
        X_all = np.vstack([base_X, review_X])
        y_all = np.concatenate([base_y, review_y])
        wavelengths = self.metadata.wavelengths or self.training_data["wavelengths"]
        if not wavelengths:
            raise ValueError("模型缺少波长信息，无法重新建模")

        self.fit(X_all, y_all, wavelengths=wavelengths)

        class_labels = sorted(
            set(str(v) for v in y_all),
            key=lambda value: (
                int(value) if value.lstrip("-").isdigit() else float("inf"),
                value,
            )
        )
        self.metadata.class_labels = class_labels
        self.metadata.class_mapping = {
            label: index for index, label in enumerate(class_labels)
        }
        self.metadata.n_wavelengths = len(wavelengths)
        if self.band_selector is not None:
            selected = self.band_selector.get_selected_indices()
            self.metadata.selected_band_indices = [
                int(index) for index in selected
            ]
            self.metadata.selected_wavelengths = [
                float(wavelengths[index])
                for index in selected if index < len(wavelengths)
            ]
            self.metadata.n_selected_bands = len(selected)
        self.metadata.review_count = len(self.review_corrections)
        self.metadata.review_sample_weight = weight
        self.metadata.review_fit_sample_count = int(len(y_all))
        self.metadata.last_retrained_at = datetime.now().isoformat(
            timespec="seconds"
        )
        self.metadata.training_data_available = True

        return {
            "n_base_samples": int(len(base_y)),
            "n_review_samples": int(len(review_y_unique)),
            "n_total_samples": int(
                len(base_y) + len(review_y_unique)
            ),
            "n_fit_samples": int(len(y_all)),
            "review_sample_weight": weight,
            "class_labels": class_labels,
        }

    def apply_review_overrides(self, labels, source_file, seed_ids):
        """将同一图像、同一种子的审阅结论作为最终人工判别结果。

        模型重新拟合负责学习修订样本；该覆盖层保证当前图像立即遵守人工
        审阅标号，尤其适用于原模型样本量远大于单条修订的情况。
        """
        final_labels = [str(value) for value in labels]
        original_labels = list(final_labels)
        overridden = [False] * len(final_labels)
        if not source_file or not self.review_corrections:
            return final_labels, overridden, original_labels

        def normalize_path(value):
            try:
                return os.path.normcase(
                    str(Path(value).expanduser().resolve(strict=False))
                )
            except (OSError, RuntimeError, TypeError, ValueError):
                return os.path.normcase(str(value))

        source_key = normalize_path(source_file)
        review_by_seed = {}
        for item in self.review_corrections:
            if normalize_path(item.get("source_file", "")) != source_key:
                continue
            try:
                seed_id = int(item.get("seed_id"))
            except (TypeError, ValueError):
                continue
            label = str(item.get("label", "")).strip()
            if label:
                review_by_seed[seed_id] = label

        for index, seed_id in enumerate(seed_ids):
            try:
                reviewed_label = review_by_seed.get(int(seed_id))
            except (TypeError, ValueError):
                continue
            if reviewed_label is None or index >= len(final_labels):
                continue
            final_labels[index] = reviewed_label
            overridden[index] = True

        return final_labels, overridden, original_labels

    def predict_proba(self, X, source_wavelengths=None):
        """带概率的预测"""
        X_transformed = self.transform(X, source_wavelengths)
        if self.classifier is not None and hasattr(self.classifier, 'predict_proba'):
            try:
                return self.classifier.predict_proba(X_transformed)
            except Exception:
                pass
        return None

    def save(self, path):
        """保存整个pipeline"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        joblib.dump(self.wavelength_aligner, path / "wavelength_aligner.joblib")
        joblib.dump(self.preprocessor, path / "preprocessor.joblib")
        joblib.dump(self.band_selector, path / "band_selector.joblib")
        joblib.dump(self.calibrator, path / "calibrator.joblib")
        joblib.dump(self.classifier, path / "classifier.joblib")
        self.metadata.save(path / "metadata.json")

        if self.training_data is not None:
            joblib.dump(self.training_data, path / "training_data.joblib")
        if self.review_corrections:
            joblib.dump(
                self.review_corrections, path / "review_corrections.joblib"
            )
            history = []
            for item in self.review_corrections:
                entry = {
                    key: value for key, value in item.items()
                    if key != "spectrum"
                }
                entry["n_bands"] = int(len(item.get("spectrum", [])))
                history.append(entry)
            with open(path / "review_history.json", "w", encoding="utf-8") as f:
                json.dump(history, f, ensure_ascii=False, indent=2, default=str)

        # 域迁移库（如有）
        if self.domain_transfer is not None and self.domain_transfer.domains:
            self.domain_transfer.save(path)

    @classmethod
    def load(cls, path) -> "FullPipeline":
        """加载pipeline"""
        path = Path(path)
        pipeline = cls()

        wa_path = path / "wavelength_aligner.joblib"
        if wa_path.exists():
            pipeline.wavelength_aligner = joblib.load(wa_path)

        pp_path = path / "preprocessor.joblib"
        if pp_path.exists():
            pipeline.preprocessor = joblib.load(pp_path)

        bs_path = path / "band_selector.joblib"
        if bs_path.exists():
            pipeline.band_selector = joblib.load(bs_path)

        cal_path = path / "calibrator.joblib"
        if cal_path.exists():
            pipeline.calibrator = joblib.load(cal_path)

        clf_path = path / "classifier.joblib"
        if clf_path.exists():
            pipeline.classifier = joblib.load(clf_path)

        meta_path = path / "metadata.json"
        if meta_path.exists():
            pipeline.metadata = PipelineMetadata.load(meta_path)

        training_path = path / "training_data.joblib"
        pipeline.metadata.training_data_available = training_path.exists()
        if training_path.exists():
            pipeline.training_data = joblib.load(training_path)

        review_path = path / "review_corrections.joblib"
        if review_path.exists():
            pipeline.review_corrections = joblib.load(review_path)
            pipeline.metadata.review_count = len(pipeline.review_corrections)

        # 域迁移库（如有）
        pipeline.domain_transfer = DomainTransferStore.load(path)

        return pipeline
