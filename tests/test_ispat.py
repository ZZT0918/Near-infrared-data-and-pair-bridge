import numpy as np

from core.calibration.pca_methods import ISPATCalibrator


def test_paired_mode_uses_pairs_for_pca_and_inverse_mapping():
    rng = np.random.default_rng(42)
    source_pairs = rng.normal(size=(12, 5))
    target_pairs = source_pairs @ rng.normal(size=(5, 5)) + 0.3
    source_full = rng.normal(loc=5.0, size=(80, 5))
    target_full = rng.normal(loc=-5.0, size=(60, 5))

    calibrator = ISPATCalibrator(n_components=3).fit(
        source_full,
        target_full,
        X_paired_source=source_pairs,
        X_paired_target=target_pairs,
    )

    np.testing.assert_allclose(calibrator._pca_source.mean_, source_pairs.mean(axis=0))
    np.testing.assert_allclose(calibrator._pca_target.mean_, target_pairs.mean(axis=0))

    target_new = rng.normal(size=(4, 5))
    target_scores = calibrator._pca_target.transform(target_new)
    augmented = np.hstack([target_scores, np.ones((len(target_scores), 1))])
    expected = (
        (augmented @ calibrator._W) @ calibrator._pca_source.components_
        + calibrator._pca_source.mean_
    )
    np.testing.assert_allclose(calibrator.transform(target_new), expected)


def test_default_components_match_paper():
    assert ISPATCalibrator().n_components == 20


def test_auto_k_uses_repeated_cv_and_prefers_smaller_k_on_ties():
    rng = np.random.default_rng(7)
    source = rng.normal(size=(24, 6))
    target = source @ rng.normal(size=(6, 6)) + 0.2
    labels = np.repeat([0, 1, 2], 8)
    calls = []

    def tied_evaluator(_calibrated, _labels):
        calls.append(1)
        return 0.75

    calibrator = ISPATCalibrator(
        auto_select_k=True,
        component_grid=(2, 3),
        cv_folds=3,
        cv_repeats=2,
        random_state=42,
    ).fit(
        source,
        target,
        X_paired_source=source,
        X_paired_target=target,
        y_paired_source=labels,
        cv_evaluator=tied_evaluator,
    )

    params = calibrator.get_params()
    assert params["name"] == "IS-PAT"
    assert params["selected_n_components"] == 2
    assert params["selection_metric"] == "classification_accuracy"
    assert params["selection_scores"] == {"2": 0.75, "3": 0.75}
    assert params["cv_folds"] == 3
    assert params["cv_repeats"] == 2
    assert len(calls) == 2 * 3 * 2
