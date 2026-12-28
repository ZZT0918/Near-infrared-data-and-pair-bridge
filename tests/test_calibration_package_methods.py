import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PySide6.QtCore import QCoreApplication

from core.calibration.calibration_package import CalibrationPackage
from workers.calibration_package_worker import CalibrationPackageWorker


@pytest.fixture(scope="module")
def qt_app():
    return QCoreApplication.instance() or QCoreApplication([])


def _write_pair_files(tmp_path):
    rng = np.random.default_rng(21)
    wavelengths = np.linspace(900, 1700, 12)
    source = rng.normal(size=(60, len(wavelengths)))
    target = source @ rng.normal(size=(len(wavelengths), len(wavelengths)))
    target += rng.normal(scale=0.05, size=target.shape)

    columns = [str(float(value)) for value in wavelengths]
    source_df = pd.DataFrame(source, columns=columns)
    target_df = pd.DataFrame(target, columns=columns)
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
def test_package_worker_fits_and_saves_cv_method(
    qt_app, tmp_path, method, selected_key
):
    source_file, target_file = _write_pair_files(tmp_path)
    output_dir = tmp_path / "output"
    worker = CalibrationPackageWorker(
        str(source_file),
        str(target_file),
        str(output_dir),
        {
            "calibration_method": method,
            "paired": True,
            "auto_select_k": True,
            "n_components": 10,
            "pds_window": 5,
            "cv_folds": 3,
            "cv_repeats": 1,
        },
    )
    results = []
    errors = []
    worker.result.connect(results.append)
    worker.error.connect(errors.append)

    worker.do_work()

    assert not errors
    assert results
    package = CalibrationPackage.load(output_dir)
    assert package is not None
    assert package.calibration_name == method
    assert package.calibration_params[selected_key] is not None
    if method == "ispat":
        assert package.calibration_params["name"] == "IS-PAT"
        assert package.calibration_params["auto_select_k"] is True

    index_file = output_dir / "calibration_package" / "index.json"
    index = json.loads(index_file.read_text(encoding="utf-8"))
    assert index["calibration_params"][selected_key] is not None
    assert Path(results[0]["package_dir"]).exists()
