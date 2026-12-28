import tempfile

import numpy as np

from core.calibration.calibration_package import CalibrationPackage
from core.calibration.paired_cv_methods import (
    DSPCRTransfer,
    RidgeDSTransfer,
)
from core.calibration.registry import CalibrationRegistry
from core.constants import CALIBRATION_METHODS, CALIBRATION_METHOD_LABELS


def _paired_data(seed=7):
    rng = np.random.default_rng(seed)
    source = rng.normal(size=(36, 8))
    target = source @ rng.normal(size=(8, 8)) + 0.4
    labels = np.repeat([0, 1, 2], 12)
    return source, target, labels


def test_registry_exposes_new_methods():
    assert len(CALIBRATION_METHODS) == 14
    registry = CalibrationRegistry(cv_folds=3)
    assert set(registry.list_all()) == set(CALIBRATION_METHODS)
    assert registry.get("ds_ridge_cv") is not None
    assert registry.get("ds_pcr_cv") is not None
    assert "ds_ridge_cv" in CALIBRATION_METHOD_LABELS
    assert "ds_pcr_cv" in CALIBRATION_METHOD_LABELS
    assert CALIBRATION_METHOD_LABELS["ispat"] == "IS-PAT"


def test_ridge_ds_matches_closed_form_and_uses_cv():
    source, target, labels = _paired_data()
    calibrator = RidgeDSTransfer(
        alpha_grid=(0.01,),
        cv_folds=3,
    ).fit(
        source,
        target,
        X_paired_source=source,
        X_paired_target=target,
        y_paired_source=labels,
        cv_evaluator=lambda _calibrated, _labels: 0.75,
    )

    augmented = np.hstack([target, np.ones((len(target), 1))])
    expected = np.linalg.solve(
        augmented.T @ augmented + 0.01 * np.eye(augmented.shape[1]),
        augmented.T @ source,
    )
    np.testing.assert_allclose(calibrator.B_, expected)
    assert calibrator.selected_alpha_ == 0.01
    assert calibrator.selection_metric_ == "classification_accuracy"
    assert calibrator.get_params()["cv_score"] == 0.75


def test_ds_pcr_maps_target_scores_to_source():
    source, target, labels = _paired_data()
    calibrator = DSPCRTransfer(
        component_grid=(3,),
        cv_folds=3,
    ).fit(
        source,
        target,
        X_paired_source=source,
        X_paired_target=target,
        y_paired_source=labels,
        cv_evaluator=lambda _calibrated, _labels: 0.6,
    )

    scores = calibrator.pca_.transform(target)
    augmented = np.hstack([scores, np.ones((len(scores), 1))])
    expected_b = np.linalg.lstsq(augmented, source, rcond=None)[0]
    np.testing.assert_allclose(calibrator.B_, expected_b)
    assert calibrator.selected_n_components_ == 3
    assert calibrator.get_params()["selected_n_components"] == 3


def test_calibration_package_round_trip_preserves_predictions_and_params():
    source, target, labels = _paired_data()
    calibrator = DSPCRTransfer(
        component_grid=(3,),
        cv_folds=3,
    ).fit(
        source,
        target,
        X_paired_source=source,
        X_paired_target=target,
        y_paired_source=labels,
        cv_evaluator=lambda _calibrated, _labels: 0.6,
    )
    expected = calibrator.transform(target[:5])
    package = CalibrationPackage(
        source_wavelengths=np.arange(source.shape[1]),
        target_wavelengths=np.arange(target.shape[1]),
        calibrator=calibrator,
        calibration_name="ds_pcr_cv",
        paired=True,
        calibration_params=calibrator.get_params(),
        metadata={"n_target_bands": target.shape[1]},
    )

    with tempfile.TemporaryDirectory() as tmpdir:
        package.save(tmpdir)
        loaded = CalibrationPackage.load(tmpdir)

    assert loaded is not None
    assert loaded.calibration_name == "ds_pcr_cv"
    assert loaded.calibration_params["selected_n_components"] == 3
    np.testing.assert_allclose(loaded.apply(target[:5]), expected)
