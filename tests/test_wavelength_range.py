"""自定义波段范围训练、校正与页面配置测试。"""
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pandas as pd
import pytest
from sklearn.neighbors import KNeighborsClassifier

from core.pipeline.full_pipeline import FullPipeline
from core.pipeline.wavelength_aligner import WavelengthAligner
from core.wavelength_selection import select_wavelength_bands


def _sample_spectra(n_samples=8, n_bands=5):
    X = np.arange(n_samples * n_bands, dtype=float).reshape(n_samples, n_bands)
    y = np.asarray(["0", "1"] * (n_samples // 2))
    return X, y


def test_wavelength_selection_exact_approximate_and_unordered():
    wavelengths = np.asarray([1200.0, 800.0, 1000.0, 1100.0, 900.0])
    X = np.arange(10, dtype=float).reshape(2, 5)

    exact = select_wavelength_bands(
        X, wavelengths, 800.0, 1200.0, enabled=True
    )
    assert exact.wavelengths.tolist() == [800.0, 900.0, 1000.0, 1100.0, 1200.0]
    assert exact.lower_exact is True
    assert exact.upper_exact is True
    assert exact.X[0].tolist() == [1.0, 4.0, 2.0, 3.0, 0.0]

    approximate = select_wavelength_bands(
        X, wavelengths, 910.0, 1040.0, enabled=True
    )
    assert approximate.wavelengths.tolist() == [900.0, 1000.0]
    assert approximate.lower_exact is False
    assert approximate.upper_exact is False
    assert approximate.metadata()["requested_wavelength_min"] == 910.0
    assert approximate.metadata()["matched_wavelength_max"] == 1000.0


def test_wavelength_selection_disabled_and_invalid_range():
    wavelengths = np.asarray([900.0, 1000.0, 1100.0])
    X = np.arange(6, dtype=float).reshape(2, 3)

    disabled = select_wavelength_bands(X, wavelengths, enabled=False)
    assert disabled.X.tolist() == X.tolist()
    assert disabled.wavelengths.tolist() == wavelengths.tolist()

    with pytest.raises(ValueError, match="下限不能大于上限"):
        select_wavelength_bands(X, wavelengths, 1100.0, 900.0, enabled=True)
    with pytest.raises(ValueError, match="不足两个"):
        select_wavelength_bands(X, wavelengths, 10.0, 20.0, enabled=True)


def test_custom_range_model_survives_save_load_and_review_retrain(tmp_path):
    full_wavelengths = np.asarray([800.0, 900.0, 1000.0, 1100.0, 1200.0])
    full_X = np.asarray([
        [0.0, 0.1, 0.2, 0.3, 0.4],
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.2, 0.3, 0.4, 0.5, 0.6],
        [10.0, 10.1, 10.2, 10.3, 10.4],
        [10.1, 10.2, 10.3, 10.4, 10.5],
        [10.2, 10.3, 10.4, 10.5, 10.6],
    ])
    y = np.asarray(["0", "0", "0", "1", "1", "1"])
    selection = select_wavelength_bands(
        full_X, full_wavelengths, 910.0, 1090.0, enabled=True
    )

    pipeline = FullPipeline()
    pipeline.classifier = KNeighborsClassifier(n_neighbors=1)
    pipeline.wavelength_aligner = WavelengthAligner().fit(
        selection.wavelengths
    )
    pipeline.metadata.wavelengths = selection.wavelengths.tolist()
    pipeline.metadata.n_wavelengths = selection.n_bands
    pipeline.metadata.class_labels = ["0", "1"]
    pipeline.metadata.class_mapping = {"0": 0, "1": 1}
    for key, value in selection.metadata().items():
        setattr(pipeline.metadata, key, value)
    pipeline.set_training_data(selection.X, y, selection.wavelengths)
    pipeline.fit(selection.X, y, wavelengths=selection.wavelengths)

    model_dir = tmp_path / "model"
    pipeline.save(model_dir)
    loaded = FullPipeline.load(model_dir)

    assert loaded.metadata.wavelengths == [900.0, 1000.0, 1100.0]
    assert loaded.metadata.wavelength_range_enabled is True
    assert loaded.metadata.requested_wavelength_min == 910.0
    assert loaded.transform(
        full_X[:1], source_wavelengths=full_wavelengths
    ).shape == (1, 3)

    loaded.add_review_correction(
        spectrum=[9.0, 9.0, 9.0],
        label="0",
        source_wavelengths=[900.0, 1000.0, 1100.0],
        source_file="review.hdr",
        seed_id=9,
        already_in_source_space=True,
    )
    loaded.retrain_with_reviews()

    assert loaded.metadata.wavelengths == [900.0, 1000.0, 1100.0]
    assert loaded.metadata.requested_wavelength_min == 910.0
    assert loaded.predict([[9.0, 9.0, 9.0]]).tolist() == ["0"]
    predictions = loaded.predict(
        full_X[:1], source_wavelengths=full_wavelengths
    )
    assert predictions.tolist() == ["0"]


def test_training_worker_passes_selected_axis_to_trainer(monkeypatch, tmp_path):
    from workers import training_worker as module

    captured = {}

    class _FakeTrainer:
        def __init__(self, **kwargs):
            self.results = []

        def train(self, X, y, wavelengths, **kwargs):
            captured["X"] = np.asarray(X)
            captured["wavelengths"] = list(wavelengths)
            captured["context"] = kwargs.get("training_context")
            return pd.DataFrame()

    monkeypatch.setattr(module, "ModelTrainer", _FakeTrainer)

    input_file = tmp_path / "train.xlsx"
    pd.DataFrame({
        "label": ["0", "0", "0", "1", "1", "1"],
        "800": [0, 1, 2, 10, 11, 12],
        "900": [0, 1, 2, 10, 11, 12],
        "1000": [0, 1, 2, 10, 11, 12],
        "1100": [0, 1, 2, 10, 11, 12],
        "1200": [0, 1, 2, 10, 11, 12],
    }).to_excel(input_file, index=False)

    worker = module.TrainingWorker(
        str(input_file),
        str(tmp_path / "output"),
        {
            "label_column": "label",
            "group_column": "",
            "cv_folds": 2,
            "wavelength_range_enabled": True,
            "wavelength_min": 910.0,
            "wavelength_max": 1090.0,
            "preprocessing": ["none"],
            "band_selection": ["full_band"],
            "models": ["KNN"],
        },
    )
    errors = []
    worker.error.connect(errors.append)
    worker.do_work()

    assert errors == []
    assert captured["X"].shape == (6, 3)
    assert captured["wavelengths"] == [900.0, 1000.0, 1100.0]
    assert captured["context"]["requested_wavelength_min"] == 910.0
    assert captured["context"]["matched_wavelength_max"] == 1100.0


def test_calibration_package_matches_a_and_b_ranges_independently(tmp_path):
    from PySide6.QtWidgets import QApplication

    from core.calibration.calibration_package import CalibrationPackage
    from workers.calibration_package_worker import CalibrationPackageWorker

    QApplication.instance() or QApplication([])
    source_file = tmp_path / "a.xlsx"
    target_file = tmp_path / "b.xlsx"
    pd.DataFrame({
        "800": [0.0, 1.0],
        "900": [1.0, 2.0],
        "1000": [2.0, 3.0],
        "1100": [3.0, 4.0],
        "1200": [4.0, 5.0],
    }).to_excel(source_file, index=False)
    pd.DataFrame({
        "805": [0.0, 1.0],
        "905": [1.0, 2.0],
        "1005": [2.0, 3.0],
        "1105": [3.0, 4.0],
    }).to_excel(target_file, index=False)

    worker = CalibrationPackageWorker(
        str(source_file),
        str(target_file),
        str(tmp_path / "output"),
        {
            "calibration_method": "none",
            "paired": False,
            "n_components": 2,
            "pds_window": 3,
            "wavelength_range_enabled": True,
            "wavelength_min": 860.0,
            "wavelength_max": 1140.0,
        },
    )
    results = []
    errors = []
    worker.result.connect(results.append)
    worker.error.connect(errors.append)
    worker.do_work()

    assert errors == []
    package = CalibrationPackage.load(results[0]["package_dir"])
    assert package.source_wavelengths == [900.0, 1000.0, 1100.0]
    assert package.target_wavelengths == [905.0, 1005.0, 1105.0]
    assert package.metadata["source_selection"]["matched_wavelength_max"] == 1100.0
    assert package.metadata["target_selection"]["matched_wavelength_max"] == 1105.0

    transformed = package.apply(
        np.asarray([[0.0, 1.0, 2.0, 3.0]]),
        source_wavelengths=[805.0, 905.0, 1005.0, 1105.0],
    )
    assert transformed.shape == (1, 3)


def test_calibration_worker_saves_only_selected_model_axis(tmp_path):
    from PySide6.QtWidgets import QApplication

    from workers.calibration_worker import CalibrationWorker

    QApplication.instance() or QApplication([])
    source_file = tmp_path / "source.xlsx"
    target_file = tmp_path / "target.xlsx"
    pd.DataFrame({
        "label": ["0", "0", "0", "1", "1", "1"],
        "800": [0, 1, 2, 10, 11, 12],
        "900": [1, 2, 3, 11, 12, 13],
        "1000": [2, 3, 4, 12, 13, 14],
        "1100": [3, 4, 5, 13, 14, 15],
        "1200": [4, 5, 6, 14, 15, 16],
    }).to_excel(source_file, index=False)
    pd.DataFrame({
        "label": ["0", "0", "0", "1", "1", "1"],
        "805": [0, 1, 2, 10, 11, 12],
        "905": [1, 2, 3, 11, 12, 13],
        "1005": [2, 3, 4, 12, 13, 14],
        "1105": [3, 4, 5, 13, 14, 15],
    }).to_excel(target_file, index=False)

    output_dir = tmp_path / "calibration_output"
    config = {
        "label_column": "label",
        "calibration_methods": ["none"],
        "preprocessing_methods": ["none"],
        "models": ["KNN"],
        "cv_folds": 2,
        "topn": 1,
        "pds_window": 3,
        "external_test_per_class": 0,
        "calibration_per_class": 0,
        "auto_align": True,
        "wavelength_range_enabled": True,
        "wavelength_min": 860.0,
        "wavelength_max": 1140.0,
    }
    worker = CalibrationWorker(
        str(source_file),
        [str(target_file)],
        str(output_dir),
        config,
    )
    results = []
    errors = []
    worker.result.connect(results.append)
    worker.error.connect(errors.append)
    worker.do_work()

    assert errors == []
    assert results
    model_dirs = list((output_dir / "models").glob("**/metadata.json"))
    assert model_dirs
    model = FullPipeline.load(model_dirs[0].parent)
    assert model.metadata.wavelengths == [900.0, 1000.0, 1100.0]
    assert model.metadata.wavelength_range_enabled is True
    assert model.metadata.wavelength_range_details["source"][
        "requested_wavelength_max"
    ] == 1140.0


def test_prediction_and_quick_judgement_use_custom_range_model(tmp_path):
    from PySide6.QtWidgets import QApplication

    from workers.prediction_worker import PredictionWorker
    from workers.quick_prediction_worker import QuickPredictionWorker

    QApplication.instance() or QApplication([])
    full_wavelengths = np.asarray([800.0, 900.0, 1000.0, 1100.0, 1200.0])
    X = np.asarray([
        [0.0, 0.1, 0.2, 0.3, 0.4],
        [0.1, 0.2, 0.3, 0.4, 0.5],
        [0.2, 0.3, 0.4, 0.5, 0.6],
        [10.0, 10.1, 10.2, 10.3, 10.4],
        [10.1, 10.2, 10.3, 10.4, 10.5],
        [10.2, 10.3, 10.4, 10.5, 10.6],
    ])
    y = np.asarray(["0", "0", "0", "1", "1", "1"])
    selection = select_wavelength_bands(
        X, full_wavelengths, 910.0, 1090.0, enabled=True
    )
    pipeline = FullPipeline()
    pipeline.wavelength_aligner = WavelengthAligner().fit(
        selection.wavelengths
    )
    pipeline.classifier = KNeighborsClassifier(n_neighbors=1)
    pipeline.set_training_data(selection.X, y, selection.wavelengths)
    pipeline.fit(selection.X, y, wavelengths=selection.wavelengths)
    pipeline.metadata.wavelengths = selection.wavelengths.tolist()
    pipeline.metadata.n_wavelengths = selection.n_bands
    pipeline.metadata.class_labels = ["0", "1"]
    pipeline.metadata.class_mapping = {"0": 0, "1": 1}
    model_dir = tmp_path / "model"
    pipeline.save(model_dir)

    input_dir = tmp_path / "input"
    input_dir.mkdir()
    data_file = input_dir / "seeds.xlsx"
    pd.DataFrame({
        "样本ID": ["a", "b"],
        "800": [0.0, 10.0],
        "900": [0.1, 10.1],
        "1000": [0.2, 10.2],
        "1100": [0.3, 10.3],
        "1200": [0.4, 10.4],
    }).to_excel(data_file, index=False)

    worker = PredictionWorker(
        {
            "model_dir": str(model_dir),
            "data_file": str(data_file),
            "mode": "表格预测",
            "align_wavelength": True,
            "output_probability": True,
        },
        str(tmp_path / "prediction"),
    )
    results = []
    errors = []
    worker.result.connect(results.append)
    worker.error.connect(errors.append)
    worker.do_work()
    assert errors == []
    assert results[0]["predictions_df"]["预测类别"].tolist() == ["0", "1"]

    quick = QuickPredictionWorker(
        {
            "quick_input_dir": str(input_dir),
            "quick_recursive": False,
            "model_dir": str(model_dir),
            "calibration_dir": "",
            "align_wavelength": True,
            "output_probability": True,
        },
        str(tmp_path / "quick"),
    )
    quick_results = []
    quick_errors = []
    quick.result.connect(quick_results.append)
    quick.error.connect(quick_errors.append)
    quick.do_work()
    assert quick_errors == []
    assert quick_results[0]["successful_files"] == 1
    assert quick_results[0]["predictions_df"]["预测类别"].tolist() == ["0", "1"]


def test_three_pages_expose_wavelength_range_configuration(tmp_path):
    from PySide6.QtWidgets import QApplication

    from gui.pages.calibration_package_page import CalibrationPackagePage
    from gui.pages.calibration_page import CalibrationPage
    from gui.pages.training_page import TrainingPage

    QApplication.instance() or QApplication([])
    ctx = SimpleNamespace(outputs_dir=Path("outputs"))
    pages = [
        TrainingPage(ctx),
        CalibrationPage(ctx),
        CalibrationPackagePage(ctx),
    ]

    for page in pages:
        assert page.wavelength_range.is_enabled() is False
        page.wavelength_range.set_config(True, 900.0, 1100.0)
        config = page.controller._get_config()
        assert config["wavelength_range_enabled"] is True
        assert config["wavelength_min"] == 900.0
        assert config["wavelength_max"] == 1100.0

    data_file = tmp_path / "data.xlsx"
    pd.DataFrame({
        "label": ["0", "1"],
        "900": [0.0, 1.0],
        "1000": [1.0, 2.0],
        "1100": [2.0, 3.0],
    }).to_excel(data_file, index=False)

    training_sent = []
    pages[0].send_to_calibration.connect(training_sent.append)
    pages[0].set_data_file(str(data_file))
    pages[0].controller._send_to_calibration()
    assert training_sent[0]["data_file"] == str(data_file)
    assert training_sent[0]["wavelength_range_enabled"] is True
    assert training_sent[0]["wavelength_min"] == 900.0

    pages[1].set_from_training(training_sent[0])
    assert pages[1].source_selector.get_path() == str(data_file)
    assert pages[1].label_col_combo.currentText() == "label"

    model_dir = tmp_path / "models" / "top_平均准确率" / "rank_01_KNN"
    model_dir.mkdir(parents=True)
    pages[1].controller._output_dir = str(tmp_path)
    pages[1].controller._on_result({"n_samples": 1})
    prediction_sent = []
    pages[1].send_to_prediction.connect(
        lambda model, calibration: prediction_sent.append(
            (model, calibration)
        )
    )
    pages[1].controller._send_to_prediction()
    assert prediction_sent == [(str(model_dir), "")]
