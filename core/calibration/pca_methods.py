"""PCA校正方法: pca_source、IS-PAT、pca_coral"""
import numpy as np
from sklearn.decomposition import PCA
from .base import BaseCalibrator
from .paired_cv_methods import _PairableCVCalibrator
from core.constants import IS_PAT_K_MAX, IS_PAT_K_MIN
import logging

logger = logging.getLogger(__name__)

IS_PAT_COMPONENT_GRID = tuple(
    range(IS_PAT_K_MIN, IS_PAT_K_MAX + 1)
)


class PCASourceCalibrator(BaseCalibrator):
    """PCA源域投影"""
    def __init__(self, n_components=10):
        super().__init__()
        self._name = "pca_source"
        self.n_components = n_components
        self._pca = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        n_comp = min(self.n_components, X_source.shape[1], X_source.shape[0])
        self._pca = PCA(n_components=n_comp)
        self._pca.fit(X_source)
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X_pca = self._pca.transform(X)
        return self._pca.inverse_transform(X_pca)


class ISPATCalibrator(_PairableCVCalibrator):
    """IS-PAT 配对仿射迁移校正。

    两种模式：
    1) 有配对样本 (X_paired_source / X_paired_target 一一对应，逐行同一样品)：
       用配对样本分别拟合源域和目标域 PCA，并在得分空间用最小二乘学习
       目标域得分 -> 源域得分 的仿射映射 (含偏置)。
       启用自动选参时，在候选 K 上执行重复交叉验证，并优先选择同分中的
       较小 K。
    2) 无配对样本：退回 Procrustes 旋转对齐（无监督，仅按主成分方向对齐）。

    方法键为 ``ispat``。
    """
    def __init__(
        self,
        n_components=20,
        auto_select_k=False,
        component_grid=None,
        cv_folds=5,
        cv_repeats=5,
        random_state=42,
    ):
        super().__init__(
            cv_folds=cv_folds,
            cv_repeats=cv_repeats,
            random_state=random_state,
        )
        self._name = "IS-PAT"
        self.n_components = int(n_components)
        self.auto_select_k = bool(auto_select_k)
        self.component_grid = tuple(
            int(value)
            for value in (
                component_grid
                if component_grid is not None
                else IS_PAT_COMPONENT_GRID
            )
        )
        self.selected_n_components_ = None
        self._pca_source = None
        self._pca_target = None
        self._rotation = None      # 无监督模式：旋转矩阵
        self._W = None             # 配对模式：得分线性映射 (n_comp+1, n_comp)
        self._paired_mode = False

    def _fit_fixed(self, Xs, Xt, candidate):
        k = int(candidate)
        max_k = min(len(Xs), Xs.shape[1], Xt.shape[1])
        if k < 1 or k > max_k:
            raise ValueError(
                f"IS-PAT 主成分数 K={k} 不适用于当前配对样本"
                f"（允许范围 1-{max_k}）"
            )

        self._pca_source = PCA(n_components=k)
        self._pca_target = PCA(n_components=k)
        self._pca_source.fit(Xs)
        self._pca_target.fit(Xt)

        S_scores = self._pca_source.transform(Xs)
        T_scores = self._pca_target.transform(Xt)
        T_aug = np.hstack([T_scores, np.ones((T_scores.shape[0], 1))])
        self._W = np.linalg.lstsq(T_aug, S_scores, rcond=None)[0]
        self.n_components = k
        self._paired_mode = True
        self._fitted = True
        return self

    def _new_for_candidate(self, candidate):
        return ISPATCalibrator(
            n_components=int(candidate),
            auto_select_k=False,
            component_grid=(int(candidate),),
            cv_folds=self.cv_folds,
            cv_repeats=self.cv_repeats,
            random_state=self.random_state,
        )

    def _valid_auto_candidates(self, Xs, Xt):
        max_k = min(len(Xs), Xs.shape[1], Xt.shape[1])
        return sorted({
            int(k)
            for k in self.component_grid
            if 1 <= int(k) <= max_k
        })

    def fit(
        self,
        X_source,
        X_target,
        X_paired_source=None,
        X_paired_target=None,
        y_paired_source=None,
        cv_evaluator=None,
    ):
        # ---- 配对模式：逐行一一对应的监督映射 ----
        use_paired = (
            X_paired_source is not None and X_paired_target is not None
            and len(X_paired_source) > 0 and len(X_paired_target) > 0
        )
        if use_paired:
            Xps = np.atleast_2d(np.asarray(X_paired_source, dtype=float))
            Xpt = np.atleast_2d(np.asarray(X_paired_target, dtype=float))
            n = min(len(Xps), len(Xpt))  # 保证逐行一一对应
            Xps, Xpt = Xps[:n], Xpt[:n]
            X_fit_source, X_fit_target = Xps, Xpt
            self.paired_n_ = n

            if self.auto_select_k:
                candidates = self._valid_auto_candidates(Xps, Xpt)
                if not candidates:
                    raise ValueError(
                        "IS-PAT 自动 K 没有可用候选值；"
                        f"候选范围 {list(self.component_grid)} "
                        f"超出当前样本/波段上限 {min(n, Xps.shape[1], Xpt.shape[1])}"
                    )
                selected = self._select_parameter(
                    candidates,
                    Xps,
                    Xpt,
                    y_paired_source=y_paired_source,
                    cv_evaluator=cv_evaluator,
                )
                self.selected_n_components_ = int(selected)
                return self._fit_fixed(Xps, Xpt, selected)

            self.selected_n_components_ = None
            self._fit_fixed(Xps, Xpt, self.n_components)
            return self
        else:
            X_fit_source = np.atleast_2d(np.asarray(X_source, dtype=float))
            X_fit_target = np.atleast_2d(np.asarray(X_target, dtype=float))
            self.paired_n_ = 0
            self.selected_n_components_ = None

        n_comp = min(
            self.n_components,
            X_fit_source.shape[1],
            X_fit_target.shape[1],
            X_fit_source.shape[0],
            X_fit_target.shape[0],
        )
        n_comp = max(1, n_comp)

        self._pca_source = PCA(n_components=n_comp)
        self._pca_target = PCA(n_components=n_comp)
        self._pca_source.fit(X_fit_source)
        self._pca_target.fit(X_fit_target)

        # ---- 无监督模式：Procrustes 旋转对齐 ----
        S = self._pca_source.components_  # (n_comp, n_features)
        T = self._pca_target.components_
        M = S @ T.T
        U, _, Vt = np.linalg.svd(M)
        self._rotation = U @ Vt
        self._paired_mode = False
        self._fitted = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, dtype=float))
        scores = self._pca_target.transform(X)
        if self._paired_mode and self._W is not None:
            # 目标域得分 -> 源域得分（含偏置）-> 逆投影回源域光谱
            scores_aug = np.hstack([scores, np.ones((scores.shape[0], 1))])
            scores_mapped = scores_aug @ self._W
            return self._pca_source.inverse_transform(scores_mapped)
        # 无监督：旋转后逆投影
        scores_rotated = scores @ self._rotation.T
        return self._pca_source.inverse_transform(scores_rotated)

    def get_params(self):
        auto_select_k = bool(getattr(self, "auto_select_k", False))
        selected_k = getattr(
            self, "selected_n_components_", None
        )
        params = {
            "name": "IS-PAT",
            "method_key": "ispat",
            "n_components": int(
                getattr(self, "n_components", 20)
            ),
            "auto_select_k": auto_select_k,
            "selected_n_components": selected_k,
            "component_grid": list(
                getattr(
                    self,
                    "component_grid",
                    IS_PAT_COMPONENT_GRID,
                )
            ),
            "paired_mode": self._paired_mode,
        }
        if self._paired_mode:
            selected_k_for_count = int(
                selected_k
                if selected_k is not None
                else getattr(self, "n_components", 20)
            )
            params["n_parameters"] = int(
                selected_k_for_count**2 + selected_k_for_count
            )
        if hasattr(self, "candidate_grid_"):
            params.update(self._selection_params())
        else:
            params.update({
                "candidate_grid": [],
                "selection_scores": {},
                "selection_metric": "",
                "cv_score": None,
                "cv_folds": int(getattr(self, "cv_folds", 5)),
                "cv_repeats": int(getattr(self, "cv_repeats", 5)),
                "paired_n": int(getattr(self, "paired_n_", 0)),
            })
        return params

class PCACoralCalibrator(BaseCalibrator):
    """PCA + CORAL"""
    def __init__(self, n_components=10):
        super().__init__()
        self._name = "pca_coral"
        self.n_components = n_components
        self._pca = None
        self._A = None
        self._source_mean_pca = None
        self._target_mean_pca = None
    
    def fit(self, X_source, X_target, X_paired_source=None, X_paired_target=None):
        n_comp = min(self.n_components, X_source.shape[1], X_source.shape[0], X_target.shape[0])
        
        # 在PCA空间做CORAL
        self._pca = PCA(n_components=n_comp)
        all_data = np.vstack([X_source, X_target])
        self._pca.fit(all_data)
        
        S_pca = self._pca.transform(X_source)
        T_pca = self._pca.transform(X_target)
        
        self._source_mean_pca = S_pca.mean(axis=0)
        self._target_mean_pca = T_pca.mean(axis=0)
        
        Cs = np.cov(S_pca, rowvar=False) + np.eye(n_comp) * 1e-6
        Ct = np.cov(T_pca, rowvar=False) + np.eye(n_comp) * 1e-6
        
        from scipy.linalg import sqrtm, inv
        try:
            Ct_inv_sqrt = np.real(inv(sqrtm(Ct)))
            Cs_sqrt = np.real(sqrtm(Cs))
            self._A = Ct_inv_sqrt @ Cs_sqrt
        except Exception:
            self._A = np.eye(n_comp)
        
        self._fitted = True
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        X_pca = self._pca.transform(X)
        X_centered = X_pca - self._target_mean_pca
        X_aligned = X_centered @ self._A + self._source_mean_pca
        return self._pca.inverse_transform(X_aligned)
