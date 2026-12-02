"""单张提取与模型审阅工作流测试。"""
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier

from core.extraction.extraction_config import ExtractionParams
from core.pipeline.full_pipeline import FullPipeline
from core.persistence.manifest import PackageManifest
from core.prediction.result_exporter import PredictionResultExporter
import workers.extraction_worker as extraction_worker_module
import workers.prediction_worker as prediction_worker_module
from workers.review_worker import ReviewUpdateWorker


class _CountingCalibrator:
    def __init__(self):
        self.calls = 0

    def transform(self, X):
        self.calls += 1
        return np.asarray(X, dtype=float)


def _make_pipeline(calibrator=None):
    pipeline = FullPipeline()
    pipeline.calibrator = calibrator
    pipeline.classifier = KNeighborsClassifier(n_neighbors=1)
    pipeline.metadata.wavelengths = [900.0, 1000.0]
    pipeline.metadata.n_wavelengths = 2
    return pipeline


def _training_data():
    X = np.asarray([
        [0.0, 0.0],
        [0.1, 0.0],
        [0.0, 0.1],
        [10.0, 10.0],
        [10.1, 10.0],
        [10.0, 10.1],
    ])
    y = np.asarray(["0", "0", "0", "1", "1", "1"])
    return X, y


def test_review_correction_retrains_and_survives_save_load(tmp_path):
    X, y = _training_data()
    pipeline = _make_pipeline()
    pipeline.set_training_data(X, y, [900.0, 1000.0])
    pipeline.fit(X, y, wavelengths=[900.0, 1000.0])

    seed_spectrum = np.asarray([[9.0, 9.0]])
    assert pipeline.predict(seed_spectrum)[0] == "1"

    pipeline.add_review_correction(
        spectrum=seed_spectrum[0],
        label="0",
        source_wavelengths=[900.0, 1000.0],
        source_file="sample.hdr",
        seed_id=7,
        already_in_source_space=True,
    )
    summary = pipeline.retrain_with_reviews()

    assert summary == {
        "n_base_samples": 6,
        "n_review_samples": 1,
        "n_total_samples": 7,
        "n_fit_samples": 26,
        "review_sample_weight": 20,
        "class_labels": ["0", "1"],
    }
    assert pipeline.predict(seed_spectrum)[0] == "0"

    model_dir = tmp_path / "model"
    pipeline.save(model_dir)
    loaded = FullPipeline.load(model_dir)

    assert loaded.training_data["X"].shape == (6, 2)
    assert loaded.review_corrections[0]["seed_id"] == 7
    assert loaded.metadata.review_count == 1
    assert loaded.metadata.training_data_available is True
    assert loaded.predict(seed_spectrum)[0] == "0"
    assert (model_dir / "training_data.joblib").exists()
    assert (model_dir / "review_corrections.joblib").exists()
    assert (model_dir / "review_history.json").exists()

    history = json.loads(
        (model_dir / "review_history.json").read_text(encoding="utf-8")
    )
    assert history[0]["seed_id"] == 7
    assert history[0]["n_bands"] == 2


def test_review_weight_prevents_lda_from_ignoring_correction():
    from core.models.classifier_factory import ClassifierFactory

    rng = np.random.RandomState(0)
    X_1 = rng.normal([0.0, 0.0], [1.0, 1.0], (20, 2))
    X_3 = rng.normal([2.0, 0.0], [1.0, 1.0], (20, 2))
    X_2 = rng.normal([1.5, 2.5], [0.8, 0.8], (20, 2))
    X = np.vstack([X_1, X_3, X_2])
    y = np.asarray(["1"] * 20 + ["3"] * 20 + ["2"] * 20)
    seed_spectrum = np.asarray([[1.1, 0.0]])

    pipeline = FullPipeline()
    pipeline.classifier = ClassifierFactory.create("LDA")
    pipeline.metadata.wavelengths = [900.0, 1000.0]
    pipeline.metadata.n_wavelengths = 2
    pipeline.set_training_data(X, y, [900.0, 1000.0])
    pipeline.fit(X, y, wavelengths=[900.0, 1000.0])
    assert pipeline.predict(seed_spectrum)[0] == "3"

    pipeline.add_review_correction(
        spectrum=seed_spectrum[0],
        label="1",
        source_wavelengths=[900.0, 1000.0],
        source_file="sample.hdr",
        seed_id=94,
        already_in_source_space=True,
    )
    summary = pipeline.retrain_with_reviews()

    assert summary["review_sample_weight"] == 20
    assert summary["n_fit_samples"] == 80
    assert pipeline.predict(seed_spectrum)[0] == "1"


def test_review_override_matches_same_source_and_seed():
    pipeline = _make_pipeline()
    pipeline.metadata.class_labels = ["1", "2", "3"]
    pipeline.review_corrections = [{
        "source_file": "F:/实验数据/XHBTX/REFLECTANCE_ZGW11.hdr",
        "seed_id": 94,
        "label": "1",
    }]

    labels, overridden, original = pipeline.apply_review_overrides(
        ["3", "3", "2"],
        source_file=r"F:\实验数据\XHBTX\REFLECTANCE_ZGW11.hdr",
        seed_ids=[94, 95, 94],
    )

    assert labels == ["1", "3", "1"]
    assert overridden == [True, False, True]
    assert original == ["3", "3", "2"]


def test_already_source_space_review_skips_second_calibration():
    X, y = _training_data()
    calibrator = _CountingCalibrator()
    pipeline = _make_pipeline(calibrator=calibrator)
    pipeline.set_training_data(X, y, [900.0, 1000.0])
    pipeline.fit(X, y, wavelengths=[900.0, 1000.0])

    pipeline.add_review_correction(
        spectrum=[9.0, 9.0],
        label="0",
        source_wavelengths=[900.0, 1000.0],
        source_file="sample.hdr",
        seed_id=1,
        already_in_source_space=True,
    )

    assert calibrator.calls == 0


def test_single_image_worker_uses_supplied_pair_without_scanning(
    monkeypatch, tmp_path
):
    scanned = {"called": False}
    received = {}

    def fail_scan(self, input_dir, recursive=True):
        scanned["called"] = True
        raise AssertionError("单张提取不应扫描输入目录")

    class _FakeRunner:
        def __init__(self, params):
            self.params = params

        def run_batch(self, file_pairs, output_dir, **kwargs):
            received["file_pairs"] = file_pairs
            received["output_dir"] = output_dir
            return {"total_seeds": 4}

    monkeypatch.setattr(
        extraction_worker_module.FileScanner, "scan", fail_scan
    )
    monkeypatch.setattr(
        extraction_worker_module, "ExtractionRunner", _FakeRunner
    )

    file_pairs = {
        "single": [
            (
                str(tmp_path / "sample.hdr"),
                str(tmp_path / "sample.raw"),
            )
        ]
    }
    worker = extraction_worker_module.ExtractionWorker(
        ExtractionParams(),
        input_dir=str(tmp_path),
        output_dir=str(tmp_path / "output"),
        recursive=False,
        file_pairs=file_pairs,
    )
    emitted = []
    worker.result.connect(emitted.append)
    worker.do_work()

    assert scanned["called"] is False
    assert received["file_pairs"] == file_pairs
    assert emitted == [{"total_seeds": 4}]


def test_extraction_defaults_match_configuration():
    from PySide6.QtWidgets import QApplication
    from types import SimpleNamespace

    from gui.pages.extraction_page import ExtractionPage

    app = QApplication.instance() or QApplication([])
    page = ExtractionPage(SimpleNamespace(outputs_dir=Path("outputs")))

    assert page.ref_band_spin.value() == 800.0
    assert page.threshold_combo.currentText() == "Otsu"
    assert page.fixed_threshold_spin.value() == pytest.approx(0.10)
    assert page.min_area_spin.value() == 100
    assert page.max_area_spin.value() == 50000
    assert page.open_kernel_spin.value() == 0
    assert page.close_kernel_spin.value() == 0
    assert page.fill_holes_check.isChecked() is False
    assert page.remove_edge_check.isChecked() is False
    assert page.distance_spin.value() == pytest.approx(0.50)
    assert page.items_per_row_spin.value() == 10
    assert page.allow_gaps_check.isChecked() is False
    assert page.preview_mode_combo.currentText() == "单波段"
    assert page.downsample_spin.value() == pytest.approx(0.50)
    assert page.fast_preview_check.isChecked() is True
    assert page.single_extract_btn.text() == "提取单张图像"

    config = json.loads(
        (Path(__file__).parents[1] / "config" / "default_config.json")
        .read_text(encoding="utf-8")
    )
    assert config["extraction"]["allow_gaps"] is False
    assert config["extraction"]["items_per_row"] == 10
    app.processEvents()


def test_prediction_entry_tabs_switch_review_mode():
    from PySide6.QtWidgets import QApplication
    from types import SimpleNamespace

    from gui.pages.prediction_page import PredictionPage

    app = QApplication.instance() or QApplication([])
    page = PredictionPage(SimpleNamespace(outputs_dir=Path("outputs")))

    assert page.entry_tabs.count() == 3
    assert page.entry_tabs.tabText(0) == "查看"
    assert page.entry_tabs.tabText(1) == "审阅"
    assert page.entry_tabs.tabText(2) == "快速判断"
    assert page.review_group.isHidden() is True
    assert page.export_btn.isEnabled() is False

    page.entry_tabs.setCurrentIndex(1)
    app.processEvents()
    assert page.mode_combo.currentText() == "图像预测"
    assert page.mode_combo.isEnabled() is False
    assert page.start_btn.text() == "开始审阅"
    assert page.review_group.isHidden() is False

    page.entry_tabs.setCurrentIndex(0)
    app.processEvents()
    assert page.mode_combo.isEnabled() is True
    assert page.start_btn.text() == "开始查看"
    assert page.review_group.isHidden() is True

    page.entry_tabs.setCurrentIndex(2)
    app.processEvents()
    assert page.mode_combo.currentText() == "自动识别"
    assert page.mode_combo.isEnabled() is False
    assert page.data_selector.mode == "directory"
    assert page.quick_recursive_check.isHidden() is False
    assert page.start_btn.text() == "开始快速判断"
    assert page.review_group.isHidden() is True
    assert page.display_stack.currentWidget() is page.quick_widget
    assert page.image_viewer.isHidden() is True

    page.entry_tabs.setCurrentIndex(0)
    app.processEvents()
    assert page.mode_combo.isEnabled() is True
    assert page.data_selector.mode == "open"
    assert page.display_stack.currentWidget() is page.image_viewer

    page.controller._on_result({
        "predictions_df": pd.DataFrame({
            "样本ID": [1],
            "预测类别": ["0"],
        }),
        "class_labels": ["0", "1"],
    })
    assert page.export_btn.isEnabled() is True


def test_review_worker_retrains_saves_and_uses_public_prediction_path(
    monkeypatch, tmp_path
):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    X, y = _training_data()
    pipeline = _make_pipeline()
    pipeline.set_training_data(X, y, [900.0, 1000.0])
    pipeline.fit(X, y, wavelengths=[900.0, 1000.0])
    model_dir = tmp_path / "model"
    pipeline.save(model_dir)
    PackageManifest(
        package_type="model",
        class_labels=["0", "1"],
        wavelengths=[900.0, 1000.0],
    ).save(str(model_dir / "manifest.json"))

    called = {"do_work": 0}

    def fake_do_work(self):
        called["do_work"] += 1
        self.result.emit({
            "mode": "image",
            "predictions_df": None,
            "class_labels": ["0", "1"],
            "review_data": {
                "seed_ids": [7],
                "predicted_labels": ["0"],
                "centroids": [(10.0, 20.0)],
                "spectra": np.asarray([[9.0, 9.0]]),
                "source_wavelengths": [900.0, 1000.0],
                "source_file": "sample.hdr",
                "already_in_source_space": True,
            },
        })

    monkeypatch.setattr(
        prediction_worker_module.PredictionWorker,
        "do_work",
        fake_do_work,
    )

    worker = ReviewUpdateWorker(
        config={
            "model_dir": str(model_dir),
            "data_file": "sample.hdr",
            "mode": "图像预测",
            "review_mode": True,
            "align_wavelength": True,
            "output_probability": True,
        },
        review_sample={
            "spectrum": np.asarray([9.0, 9.0]),
            "source_wavelengths": [900.0, 1000.0],
            "source_file": "sample.hdr",
            "seed_id": 7,
            "label": "0",
            "already_in_source_space": True,
        },
        output_dir=str(tmp_path / "output"),
    )
    results = []
    errors = []
    worker.result.connect(results.append)
    worker.error.connect(errors.append)
    worker.do_work()
    app.processEvents()

    assert errors == []
    assert called["do_work"] == 1
    assert results[0]["review_updated"] is True
    assert results[0]["review_summary"]["n_review_samples"] == 1

    loaded = FullPipeline.load(model_dir)
    assert loaded.metadata.review_count == 1
    assert loaded.predict([[9.0, 9.0]])[0] == "0"
    assert (model_dir / "review_backups").is_dir()

    manifest = PackageManifest.load(str(model_dir / "manifest.json"))
    assert manifest.review_count == 1
    assert manifest.last_retrained_at


def test_quick_prediction_folder_writes_combined_excel(
    monkeypatch, tmp_path
):
    from PySide6.QtCore import QObject, Signal
    from PySide6.QtWidgets import QApplication

    import workers.quick_prediction_worker as quick_worker_module

    class _FakePredictionWorker(QObject):
        log = Signal(str, str)
        progress = Signal(int, str)
        result = Signal(object)
        error = Signal(str)

        def __init__(self, config, output_dir):
            super().__init__()
            self.config = config
            self.output_dir = Path(output_dir)

        def do_work(self):
            if self.config["mode"] == "图像预测":
                self.result.emit({
                    "mode": "image",
                    "predictions_df": pd.DataFrame({
                        "种子编号": [1, 2],
                        "预测类别": ["0", "1"],
                        "最大概率": [0.9, 0.8],
                        "概率_0": [0.9, 0.2],
                        "概率_1": [0.1, 0.8],
                    }),
                    "probabilities_df": None,
                })
            else:
                self.result.emit({
                    "mode": "table",
                    "predictions_df": pd.DataFrame({
                        "样本ID": [101, 102],
                        "预测类别": ["1", "0"],
                        "原始值": [1.2, 3.4],
                    }),
                    "probabilities_df": pd.DataFrame({
                        "样本ID": [101, 102],
                        "概率_0": [0.2, 0.9],
                        "概率_1": [0.8, 0.1],
                    }),
                })

    monkeypatch.setattr(
        quick_worker_module,
        "PredictionWorker",
        _FakePredictionWorker,
    )
    QApplication.instance() or QApplication([])

    input_dir = tmp_path / "input"
    nested_dir = input_dir / "nested"
    nested_dir.mkdir(parents=True)
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (nested_dir / "plot.hdr").write_text("header", encoding="utf-8")
    (input_dir / "seeds.xlsx").write_bytes(b"placeholder")
    (input_dir / "ignore.txt").write_text("ignore", encoding="utf-8")

    worker = quick_worker_module.QuickPredictionWorker(
        config={
            "quick_input_dir": str(input_dir),
            "quick_recursive": True,
            "model_dir": str(model_dir),
            "calibration_dir": "",
            "align_wavelength": True,
            "output_probability": True,
        },
        output_dir=str(tmp_path / "output"),
    )
    results = []
    errors = []
    worker.result.connect(results.append)
    worker.error.connect(errors.append)
    worker.do_work()

    assert errors == []
    assert results[0]["mode"] == "quick"
    assert results[0]["n_files"] == 2
    assert results[0]["successful_files"] == 2
    assert results[0]["n_samples"] == 4
    assert len(results[0]["quick_detail_df"]) == 2
    assert not results[0]["quick_statistics_df"].empty
    assert not results[0]["quick_condition_df"].empty
    output_path = Path(results[0]["quick_output_path"])
    assert output_path.is_file()
    assert output_path.name.startswith("快速判断结果_")

    from openpyxl import load_workbook

    workbook = load_workbook(output_path, read_only=True)
    assert workbook.sheetnames == [
        "识别汇总", "类别统计", "处理明细", "判断条件"
    ]
    summary_sheet = workbook["识别汇总"]
    headers = [
        cell.value for cell in next(summary_sheet.iter_rows(max_row=1))
    ]
    assert "概率_0" in headers
    assert "概率_1" in headers
    assert summary_sheet.max_row == 5


def test_quick_result_panel_displays_data_instead_of_image():
    from PySide6.QtWidgets import QApplication
    from types import SimpleNamespace

    from gui.pages.prediction_page import PredictionPage

    app = QApplication.instance() or QApplication([])
    page = PredictionPage(SimpleNamespace(outputs_dir=Path("outputs")))
    page.entry_tabs.setCurrentIndex(2)
    app.processEvents()

    result = {
        "mode": "quick",
        "predictions_df": pd.DataFrame({
            "文件": ["a.xlsx", "b.hdr"],
            "预测类别": ["0", "1"],
        }),
        "quick_detail_df": pd.DataFrame({
            "文件": ["a.xlsx", "b.hdr"],
            "状态": ["成功", "成功"],
        }),
        "quick_statistics_df": pd.DataFrame({
            "预测类别": ["0", "1"],
            "数量": [1, 1],
        }),
        "quick_condition_df": pd.DataFrame({
            "项目": ["包含子文件夹"],
            "内容": ["是"],
        }),
        "n_files": 2,
        "successful_files": 2,
        "failed_files": 0,
        "n_samples": 2,
        "quick_output_path": "D:/results/quick.xlsx",
    }
    page.controller._on_result(result)
    app.processEvents()

    assert page.display_stack.currentWidget() is page.quick_widget
    assert page.quick_files_value.text() == "2"
    assert page.quick_records_value.text() == "2"
    assert page.quick_output_value.text() == "D:/results/quick.xlsx"
    assert page.quick_summary_table.rowCount() == 2
    assert page.quick_detail_table.rowCount() == 2
    assert page.quick_statistics_table.rowCount() == 2
    assert page.quick_condition_table.rowCount() == 1


def test_quick_prediction_real_excel_uses_full_pipeline(tmp_path):
    from PySide6.QtWidgets import QApplication

    from workers.quick_prediction_worker import QuickPredictionWorker

    QApplication.instance() or QApplication([])
    X, y = _training_data()
    pipeline = _make_pipeline()
    pipeline.fit(X, y, wavelengths=[900.0, 1000.0])
    pipeline.metadata.class_labels = ["0", "1"]
    pipeline.metadata.class_mapping = {"0": 0, "1": 1}
    model_dir = tmp_path / "model"
    pipeline.save(model_dir)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    pd.DataFrame({
        "样本ID": [1, 2],
        "900.0": [0.0, 10.0],
        "1000.0": [0.0, 10.0],
    }).to_excel(input_dir / "seeds.xlsx", index=False)

    worker = QuickPredictionWorker(
        config={
            "quick_input_dir": str(input_dir),
            "quick_recursive": False,
            "model_dir": str(model_dir),
            "calibration_dir": "",
            "align_wavelength": True,
            "output_probability": True,
        },
        output_dir=str(tmp_path / "output"),
    )
    results = []
    errors = []
    worker.result.connect(results.append)
    worker.error.connect(errors.append)
    worker.do_work()

    assert errors == []
    assert results[0]["successful_files"] == 1
    assert results[0]["n_samples"] == 2
    assert results[0]["predictions_df"]["预测类别"].tolist() == ["0", "1"]


def test_quick_discovery_skips_its_output_folder(tmp_path):
    from workers.quick_prediction_worker import QuickPredictionWorker

    input_dir = tmp_path / "input"
    output_dir = input_dir / "generated"
    detail_dir = output_dir / "quick_details"
    detail_dir.mkdir(parents=True)
    input_dir.mkdir(exist_ok=True)
    (input_dir / "source.xlsx").write_bytes(b"placeholder")
    (output_dir / "old_result.xlsx").write_bytes(b"placeholder")
    (detail_dir / "detail.xlsx").write_bytes(b"placeholder")

    files = QuickPredictionWorker._discover_files(
        input_dir, recursive=True, output_dir=output_dir
    )

    assert [path.name for path in files] == ["source.xlsx"]


def test_prediction_result_exports_excel_and_csv(tmp_path):
    result = {
        "mode": "image",
        "predictions_df": pd.DataFrame({
            "种子编号": [1, 2],
            "预测类别": ["0", "1"],
            "最大概率": [0.95, 0.88],
        }),
        "probabilities_df": pd.DataFrame({
            "样本ID": [0, 1],
            "概率_0": [0.95, 0.12],
            "概率_1": [0.05, 0.88],
        }),
        "classification_image": np.asarray([
            [[255, 0, 0], [0, 255, 0]],
            [[0, 0, 255], [255, 255, 255]],
        ], dtype=np.uint8),
        "class_distribution": {"0": 1, "1": 1},
        "n_regions": 2,
    }
    context = {
        "review_mode": False,
        "mode": "图像预测",
        "data_file": "sample.hdr",
        "model_dir": "model",
        "calibration_dir": "",
    }

    excel_path = tmp_path / "judgement.xlsx"
    exported_excel = PredictionResultExporter.export(
        result, str(excel_path), context
    )
    assert exported_excel == [excel_path]

    from openpyxl import load_workbook

    workbook = load_workbook(excel_path)
    assert workbook.sheetnames == [
        "判断结果", "类别概率", "判断说明", "分类图"
    ]
    assert len(workbook["分类图"]._images) == 1
    assert workbook["判断结果"]["A1"].value == "种子编号"

    csv_path = tmp_path / "judgement.csv"
    exported_csv = PredictionResultExporter.export(
        result, str(csv_path), context
    )
    assert set(path.name for path in exported_csv) == {
        "judgement.csv",
        "judgement_类别概率.csv",
        "judgement_分类图.png",
        "judgement_判断说明.json",
    }
    assert all(path.exists() for path in exported_csv)

    csv_result = pd.read_csv(csv_path)
    assert csv_result["预测类别"].tolist() == [0, 1]
