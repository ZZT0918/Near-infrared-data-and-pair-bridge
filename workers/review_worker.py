"""模型判断审阅线程：加入单个种子修订并重新拟合模型"""
import shutil
from datetime import datetime
from pathlib import Path

from .base_worker import BaseWorker


class ReviewUpdateWorker(BaseWorker):
    """将审阅样本写入模型包、重新建模并自动重判当前图像。"""

    MODEL_STATE_ENTRIES = (
        "metadata.json",
        "manifest.json",
        "wavelength_aligner.joblib",
        "classifier.joblib",
        "preprocessor.joblib",
        "band_selector.joblib",
        "calibrator.joblib",
        "training_data.joblib",
        "review_corrections.joblib",
        "review_history.json",
        "domain_transfer",
    )

    def __init__(self, config: dict, review_sample: dict,
                 output_dir: str, parent=None):
        super().__init__(parent)
        self.config = config
        self.review_sample = review_sample
        self.output_dir = output_dir

    def _backup_model_state(self, model_dir: Path, backup_dir: Path) -> dict:
        """备份审阅会改写的文件，返回每一项原先是否存在。"""
        existed = {}
        for name in self.MODEL_STATE_ENTRIES:
            source = model_dir / name
            existed[name] = source.exists()
            if source.is_dir():
                shutil.copytree(source, backup_dir / name)
            elif source.exists():
                shutil.copy2(source, backup_dir / name)
        return existed

    @staticmethod
    def _restore_model_state(model_dir: Path, backup_dir: Path,
                             existed: dict):
        """恢复保存前的模型文件状态。"""
        for name, originally_existed in existed.items():
            target = model_dir / name
            backup = backup_dir / name

            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()

            if not originally_existed:
                continue
            if backup.is_dir():
                shutil.copytree(backup, target)
            elif backup.exists():
                shutil.copy2(backup, target)

    @staticmethod
    def _update_manifest(model_dir: Path, pipeline):
        """同步包清单中的审阅状态与类别。"""
        manifest_path = model_dir / "manifest.json"
        if not manifest_path.exists():
            return

        from core.persistence.manifest import PackageManifest

        manifest = PackageManifest.load(str(manifest_path))
        manifest.review_count = pipeline.metadata.review_count
        manifest.last_reviewed_at = pipeline.metadata.last_reviewed_at
        manifest.last_retrained_at = pipeline.metadata.last_retrained_at
        manifest.class_labels = list(pipeline.metadata.class_labels)
        manifest.wavelengths = list(pipeline.metadata.wavelengths)
        manifest.files = sorted(
            path.name for path in model_dir.iterdir() if path.is_file()
        )
        manifest.save(str(manifest_path))

    def do_work(self):
        model_dir = Path(self.config.get("model_dir", ""))
        if not model_dir.exists():
            self.error.emit(f"模型目录不存在: {model_dir}")
            return

        data_file = str(self.config.get("data_file", ""))
        if not data_file.lower().endswith(".hdr"):
            self.error.emit("审阅模式仅支持ENVI高光谱图像(.hdr)")
            return

        backup_dir = None
        backup_state = None
        try:
            from core.pipeline.full_pipeline import FullPipeline

            self.emit_progress(10, "加载模型与训练样本...")
            pipeline = FullPipeline.load(model_dir)
            if pipeline.training_data is None:
                self.error.emit(
                    "当前模型包未保存原始训练样本，无法加入审阅样本；"
                    "请使用新版程序重新训练模型"
                )
                return

            self.emit_progress(25, "加入种子修订...")
            pipeline.add_review_correction(
                spectrum=self.review_sample["spectrum"],
                label=self.review_sample["label"],
                source_wavelengths=self.review_sample.get(
                    "source_wavelengths"
                ),
                source_file=self.review_sample.get("source_file", ""),
                seed_id=self.review_sample.get("seed_id"),
                already_in_source_space=bool(
                    self.review_sample.get("already_in_source_space", False)
                ),
            )

            self.emit_progress(40, "重新建模...")
            self.emit_log(
                f"种子 {self.review_sample.get('seed_id')} 标记为 "
                f"{self.review_sample['label']}，开始重新拟合",
                "INFO",
            )
            summary = pipeline.retrain_with_reviews()

            backup_dir = (
                model_dir / "review_backups"
                / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            )
            backup_dir.mkdir(parents=True, exist_ok=True)
            backup_state = self._backup_model_state(model_dir, backup_dir)

            self.emit_progress(65, "保存更新后的模型...")
            try:
                pipeline.save(model_dir)
                self._update_manifest(model_dir, pipeline)
            except Exception:
                self._restore_model_state(
                    model_dir, backup_dir, backup_state
                )
                backup_state = None
                raise
            backup_state = None
            self.emit_log(
                f"模型已更新: 原训练{summary['n_base_samples']}个样本，"
                f"审阅修订{summary['n_review_samples']}个，"
                f"合计{summary['n_total_samples']}个；"
                f"每条修订按{summary['review_sample_weight']}倍权重参与拟合",
                "SUCCESS",
            )

            if self.is_cancelled():
                return

            self.emit_progress(75, "自动重新判别当前图像...")
            from .prediction_worker import PredictionWorker

            runner = PredictionWorker(self.config, self.output_dir)
            captured = {}
            failures = []

            runner.log.connect(
                lambda message, level="INFO": self.emit_log(
                    f"重判: {message}", level
                )
            )
            runner.progress.connect(
                lambda percent, message: self.emit_progress(
                    75 + int(percent * 0.2), f"重判: {message}"
                )
            )
            runner.result.connect(lambda result: captured.setdefault(
                "result", result
            ))
            runner.error.connect(failures.append)
            runner.do_work()

            if failures:
                raise RuntimeError(failures[-1])
            result = captured.get("result")
            if result is None:
                raise RuntimeError("模型已更新，但自动重新判别未返回结果")

            result["review_updated"] = True
            result["review_summary"] = summary
            self.emit_progress(100, "完成")
            self.result.emit(result)

        except Exception as e:
            import traceback
            import logging
            logging.getLogger(__name__).error(traceback.format_exc())
            if backup_dir is not None and backup_state is not None:
                try:
                    self._restore_model_state(
                        model_dir, backup_dir, backup_state
                    )
                except Exception as restore_error:
                    logging.getLogger(__name__).error(
                        "审阅模型回滚失败: %s", restore_error
                    )
            self.error.emit(f"审阅更新失败: {e}")
