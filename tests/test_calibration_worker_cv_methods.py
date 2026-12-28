from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QCoreApplication

from workers.calibration_worker import CalibrationWorker


@pytest.fixture(scope="module")
def qt_app():
    return QCoreApplication.instance() or QCoreApplication([])


def _write_calibration_files(tmp_path):
    rng = np.random.default_rng(33)
    wavelengths = np.linspace(900, 1700, 12)
    columns = [str(float(value)) for value in wavelengths]
    labels = np.repeat(["A", "B", "C"], 20)
    source = rng.normal(size=(60, len(columns)))
    target = source @ rng.normal(size=(len(columns), len(columns)))
    target += rng.normal(scale=0.05, size=target.shape)

    source_df = pd.DataFrame(source, columns=columns)
    source_df.insert(0, "label", labels)
    target_df = pd.DataFrame(target[:30], columns=columns)
    target_df.insert(0, "label", labels[:30])
    source_file = tmp_path / "source.csv"
    target_file = tmp_path / "target.csv"
    source_df.to_csv(source_file, index=False, encoding="utf-8-sig")
    target_df.to_csv(target_file, index=False, encoding="utf-8-sig")
    return source_file, target_file


@pytest.mark.parametrize(
    ("method", "selected_key"),
    [
        ("ispat", "selected_n_components"),
        ("ds_ridge_cv", "selected_alpha"),
        ("ds_pcr_cv", "selected_n_components"),
    ],
)
def test_calibration_worker_selects_and_saves_method(
    qt_app, tmp_path, method, selected_key
):
    source_file, target_file = _write_calibration_files(tmp_path)
    output_dir = tmp_path / "calibration_output"
    worker = CalibrationWorker(
        str(source_file),
        [str(target_file)],
        str(output_dir),
        {
            "label_column": "label",
            "calibration_methods": [method],
            "preprocessing_methods": ["none"],
            "models": ["LDA"],
            "cv_folds": 3,
            "cv_repeats": 1,
            "auto_select_k": method == "ispat",
            "n_components": 10,
            "pds_window": 5,
            "topn": 1,
            "external_test_per_class": 2,
            "calibration_per_class": 8,
            "auto_align": True,
        },
    )
    results = []
    errors = []
    worker.result.connect(results.append)
    worker.error.connect(errors.append)

    worker.do_work()

    assert not errors
    assert results
    model_files = list(
        Path(output_dir, "models", "top_平均准确率").glob(
            "rank_01_*/calibrator.joblib"
        )
    )
    assert model_files
    calibrator = joblib.load(model_files[0])
    assert calibrator.get_params()[selected_key] is not None
    if method == "ispat":
        assert calibrator.get_params()["name"] == "IS-PAT"
        assert calibrator.get_params()[
            "selection_metric"
        ] == "classification_accuracy"
