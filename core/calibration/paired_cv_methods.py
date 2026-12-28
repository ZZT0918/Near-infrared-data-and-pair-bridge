"""Paired calibration methods with internal cross-validation."""

from __future__ import annotations

from typing import Callable, Iterable, Optional

import numpy as np
from sklearn.decomposition import PCA
from sklearn.model_selection import (
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedKFold,
)

from .base import BaseCalibrator


RIDGE_ALPHA_GRID = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0)
DSPCR_COMPONENT_GRID = (10, 20, 30, 40, 50)


def _paired_matrices(X_paired_source, X_paired_target):
    if X_paired_source is None or X_paired_target is None:
        raise ValueError(
            "该方法需要逐行一一对应的源域和目标域配对样本"
        )
    Xs = np.atleast_2d(np.asarray(X_paired_source, dtype=float))
    Xt = np.atleast_2d(np.asarray(X_paired_target, dtype=float))
    n = min(len(Xs), len(Xt))
    if n < 2:
        raise ValueError("逐行配对样本少于 2 个，无法进行交叉验证")
    if Xs.shape[1] != Xt.shape[1]:
        raise ValueError(
            f"配对样本波段数不一致: 源域 {Xs.shape[1]}，目标域 {Xt.shape[1]}"
        )
    return Xs[:n], Xt[:n]


def _make_folds(X_target, y, n_splits, random_state, cv_repeats=1):
    n_splits = max(2, min(int(n_splits), len(X_target)))
    cv_repeats = max(1, int(cv_repeats))
    if y is not None:
        y = np.asarray(y)
        if len(y) != len(X_target):
            raise ValueError("配对标签数与配对样本数不一致")
        class_counts = [int(np.sum(y == cls)) for cls in np.unique(y)]
        if class_counts and min(class_counts) >= 2:
            n_splits = min(n_splits, min(class_counts))
            if cv_repeats > 1:
                splitter = RepeatedStratifiedKFold(
                    n_splits=n_splits,
                    n_repeats=cv_repeats,
                    random_state=random_state,
                )
            else:
                splitter = StratifiedKFold(
                    n_splits=n_splits,
                    shuffle=True,
                    random_state=random_state,
                )
            return list(splitter.split(X_target, y))
    if cv_repeats > 1:
        splitter = RepeatedKFold(
            n_splits=n_splits,
            n_repeats=cv_repeats,
            random_state=random_state,
        )
    else:
        splitter = KFold(
            n_splits=n_splits, shuffle=True, random_state=random_state
        )
    return list(splitter.split(X_target))


class _PairableCVCalibrator(BaseCalibrator):
    def __init__(self, cv_folds=5, cv_repeats=1, random_state=42):
        super().__init__()
        self.cv_folds = int(cv_folds)
        self.cv_repeats = max(1, int(cv_repeats))
        self.random_state = int(random_state)
        self.candidate_grid_ = []
        self.selection_scores_ = {}
        self.selection_metric_ = ""
        self.cv_score_ = None
        self.paired_n_ = 0

    def _select_parameter(
        self,
        candidates: Iterable,
        Xs: np.ndarray,
        Xt: np.ndarray,
        y_paired_source=None,
        cv_evaluator: Optional[Callable[[np.ndarray, np.ndarray], float]] = None,
    ):
        y = None if y_paired_source is None else np.asarray(y_paired_source)
        if y is not None and len(y) != len(Xs):
            raise ValueError("配对标签数与配对样本数不一致")

        folds = _make_folds(
            Xt,
            y,
            self.cv_folds,
            self.random_state,
            cv_repeats=self.cv_repeats,
        )
        scores = {}
        use_classifier = y is not None and cv_evaluator is not None
        self.selection_metric_ = (
            "classification_accuracy" if use_classifier else "negative_rmse"
        )

        for candidate in candidates:
            fold_scores = []
            valid = True
            for train_idx, valid_idx in folds:
                try:
                    fold_model = self._new_for_candidate(candidate)
                    fold_model._fit_fixed(
                        Xs[train_idx], Xt[train_idx], candidate
                    )
                    transformed = fold_model.transform(Xt[valid_idx])
                    if use_classifier:
                        score = float(
                            cv_evaluator(transformed, y[valid_idx])
                        )
                    else:
                        rmse = float(
                            np.sqrt(
                                np.mean(
                                    (transformed - Xs[valid_idx]) ** 2
                                )
                            )
                        )
                        score = -rmse
                    if not np.isfinite(score):
                        valid = False
                        break
                    fold_scores.append(score)
                except Exception:
                    valid = False
                    break
            if valid and fold_scores:
                scores[candidate] = float(np.mean(fold_scores))

        if not scores:
            raise ValueError("所有候选超参数均未通过交叉验证")

        ordered = sorted(scores)
        best_score = max(scores.values())
        selected = min(
            candidate
            for candidate in ordered
            if scores[candidate] == best_score
        )
        self.candidate_grid_ = list(ordered)
        self.selection_scores_ = {
            str(candidate): round(scores[candidate], 6)
            for candidate in ordered
        }
        self.cv_score_ = round(float(best_score), 6)
        return selected

    def _fit_fixed(self, Xs, Xt, candidate):
        raise NotImplementedError

    def _new_for_candidate(self, candidate):
        raise NotImplementedError

    def _selection_params(self):
        return {
            "candidate_grid": list(self.candidate_grid_),
            "selection_scores": dict(self.selection_scores_),
            "selection_metric": self.selection_metric_,
            "cv_score": self.cv_score_,
            "cv_folds": self.cv_folds,
            "cv_repeats": self.cv_repeats,
            "paired_n": self.paired_n_,
        }


class RidgeDSTransfer(_PairableCVCalibrator):
    """Direct standardization with ridge CV over the penalty strength."""

    def __init__(
        self,
        alpha=1.0,
        alpha_grid=None,
        cv_folds=5,
        random_state=42,
    ):
        super().__init__(cv_folds=cv_folds, random_state=random_state)
        self._name = "ds_ridge_cv"
        self.alpha = float(alpha)
        self.alpha_grid = tuple(alpha_grid or RIDGE_ALPHA_GRID)
        self.selected_alpha_ = None
        self.B_ = None

    def _fit_fixed(self, Xs, Xt, alpha):
        A = np.hstack([Xt, np.ones((len(Xt), 1))])
        gram = A.T @ A + float(alpha) * np.eye(A.shape[1])
        rhs = A.T @ Xs
        try:
            self.B_ = np.linalg.solve(gram, rhs)
        except np.linalg.LinAlgError:
            self.B_ = np.linalg.lstsq(gram, rhs, rcond=None)[0]
        self.alpha = float(alpha)
        self._fitted = True
        return self

    def _new_for_candidate(self, candidate):
        return RidgeDSTransfer(
            alpha=candidate,
            alpha_grid=(candidate,),
            cv_folds=self.cv_folds,
            random_state=self.random_state,
        )

    def fit(
        self,
        X_source,
        X_target,
        X_paired_source=None,
        X_paired_target=None,
        y_paired_source=None,
        cv_evaluator=None,
    ):
        Xs, Xt = _paired_matrices(X_paired_source, X_paired_target)
        self.paired_n_ = len(Xs)
        selected = self._select_parameter(
            self.alpha_grid,
            Xs,
            Xt,
            y_paired_source=y_paired_source,
            cv_evaluator=cv_evaluator,
        )
        self.selected_alpha_ = float(selected)
        return self._fit_fixed(Xs, Xt, selected)

    def transform(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if self.B_ is None:
            raise RuntimeError("岭正则DS尚未拟合")
        A = np.hstack([X, np.ones((len(X), 1))])
        return A @ self.B_

    def get_params(self):
        return {
            "name": self._name,
            "selected_alpha": self.selected_alpha_,
            "alpha_grid": list(self.alpha_grid),
            **self._selection_params(),
        }


class DSPCRTransfer(_PairableCVCalibrator):
    """DS-PCR: target-domain PCA scores mapped to source spectra."""

    def __init__(
        self,
        n_components=20,
        component_grid=None,
        cv_folds=5,
        random_state=42,
    ):
        super().__init__(cv_folds=cv_folds, random_state=random_state)
        self._name = "ds_pcr_cv"
        self.n_components = int(n_components)
        self.component_grid = tuple(
            component_grid or DSPCR_COMPONENT_GRID
        )
        self.selected_n_components_ = None
        self.pca_ = None
        self.B_ = None

    def _fit_fixed(self, Xs, Xt, n_components):
        k = int(n_components)
        max_k = min(len(Xt) - 1, Xt.shape[1], Xs.shape[1])
        if k < 1 or k > max_k:
            raise ValueError(
                f"DS-PCR主成分数K={k}不适用于当前配对样本"
                f"（允许范围1-{max_k}）"
            )
        self.pca_ = PCA(n_components=k)
        scores = self.pca_.fit_transform(Xt)
        A = np.hstack([scores, np.ones((len(scores), 1))])
        self.B_ = np.linalg.lstsq(A, Xs, rcond=None)[0]
        self.n_components = int(n_components)
        self._fitted = True
        return self

    def _new_for_candidate(self, candidate):
        return DSPCRTransfer(
            n_components=candidate,
            component_grid=(candidate,),
            cv_folds=self.cv_folds,
            random_state=self.random_state,
        )

    def fit(
        self,
        X_source,
        X_target,
        X_paired_source=None,
        X_paired_target=None,
        y_paired_source=None,
        cv_evaluator=None,
    ):
        Xs, Xt = _paired_matrices(X_paired_source, X_paired_target)
        self.paired_n_ = len(Xs)
        candidates = [
            int(k)
            for k in self.component_grid
            if 1 <= int(k) < len(Xt)
        ]
        if not candidates:
            raise ValueError("DS-PCR没有适用于当前配对样本数的候选主成分数")
        selected = self._select_parameter(
            candidates,
            Xs,
            Xt,
            y_paired_source=y_paired_source,
            cv_evaluator=cv_evaluator,
        )
        self.selected_n_components_ = int(selected)
        return self._fit_fixed(Xs, Xt, selected)

    def transform(self, X):
        X = np.atleast_2d(np.asarray(X, dtype=float))
        if self.pca_ is None or self.B_ is None:
            raise RuntimeError("DS-PCR尚未拟合")
        scores = self.pca_.transform(X)
        A = np.hstack([scores, np.ones((len(scores), 1))])
        return A @ self.B_

    def get_params(self):
        return {
            "name": self._name,
            "selected_n_components": self.selected_n_components_,
            "component_grid": list(self.component_grid),
            **self._selection_params(),
        }
