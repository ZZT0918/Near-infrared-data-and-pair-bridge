import numpy as np

from core.calibration.pca_methods import PCAPairedCalibrator


def test_paired_mode_uses_pairs_for_pca_and_inverse_mapping():
    rng = np.random.default_rng(42)
    source_pairs = rng.normal(size=(12, 5))
    target_pairs = source_pairs @ rng.normal(size=(5, 5)) + 0.3
    source_full = rng.normal(loc=5.0, size=(80, 5))
    target_full = rng.normal(loc=-5.0, size=(60, 5))

    calibrator = PCAPairedCalibrator(n_components=3).fit(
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
    assert PCAPairedCalibrator().n_components == 20
