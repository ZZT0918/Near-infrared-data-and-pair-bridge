"""波段选择方法单元测试"""
import numpy as np
import pytest
from core.selection.filter_methods import (
    FullBandSelector, VarianceSelector, CorrelationSelector, MutualInfoSelector
)
from core.selection.wrapper_methods import CARSSelector, SPASelector, UVESelector
from core.selection.embedded_methods import (
    RFImportanceSelector, LassoSelector, PLSVIPSelector
)


class TestFilterMethods:
    def setup_method(self):
        np.random.seed(42)
        self.X = np.random.randn(50, 200)
        self.y = np.random.randint(0, 3, 50)
        self.n_bands = 20
    
    def test_full_band(self):
        sel = FullBandSelector()
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) == self.X.shape[1]
    
    def test_variance_selector(self):
        sel = VarianceSelector(n_bands=self.n_bands)
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) == self.n_bands
        assert all(0 <= i < self.X.shape[1] for i in indices)
    
    def test_correlation_selector(self):
        sel = CorrelationSelector(n_bands=self.n_bands)
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) == self.n_bands
    
    def test_mutual_info_selector(self):
        sel = MutualInfoSelector(n_bands=self.n_bands)
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) == self.n_bands


class TestWrapperMethods:
    def setup_method(self):
        np.random.seed(42)
        self.X = np.random.randn(50, 100)
        self.y = np.random.randint(0, 2, 50)
        self.n_bands = 15
    
    def test_cars_selector(self):
        sel = CARSSelector(n_bands=self.n_bands)
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) > 0
        assert len(indices) <= self.X.shape[1]
    
    def test_spa_selector(self):
        sel = SPASelector(n_bands=self.n_bands)
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) == self.n_bands
    
    def test_uve_selector(self):
        sel = UVESelector(n_bands=self.n_bands)
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) > 0


class TestEmbeddedMethods:
    def setup_method(self):
        np.random.seed(42)
        self.X = np.random.randn(50, 80)
        self.y = np.random.randint(0, 3, 50)
        self.n_bands = 10
    
    def test_rf_importance(self):
        sel = RFImportanceSelector(n_bands=self.n_bands)
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) == self.n_bands
    
    def test_lasso_selector(self):
        sel = LassoSelector(n_bands=self.n_bands)
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) > 0
    
    def test_pls_vip(self):
        sel = PLSVIPSelector(n_bands=self.n_bands)
        sel.fit(self.X, self.y)
        indices = sel.get_selected_indices()
        assert len(indices) == self.n_bands


class TestSelectorTransform:
    def test_transform_reduces_bands(self):
        np.random.seed(42)
        X = np.random.randn(30, 100)
        y = np.random.randint(0, 2, 30)
        
        sel = VarianceSelector(n_bands=10)
        sel.fit(X, y)
        X_selected = sel.transform(X)
        assert X_selected.shape == (30, 10)
