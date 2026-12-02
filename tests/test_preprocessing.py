"""预处理方法单元测试"""
import numpy as np
import pytest
from core.preprocessing.registry import PreprocessorRegistry


class TestPreprocessorRegistry:
    def setup_method(self):
        self.registry = PreprocessorRegistry()
        np.random.seed(42)
        self.X = np.random.randn(20, 100)
    
    def test_list_all(self):
        methods = self.registry.list_all()
        assert "none" in methods
        assert "SNV" in methods
        assert "MSC" in methods
        assert "SG" in methods
        assert "SG1" in methods
        assert "SG2" in methods
        for alias in ("snv", "msc", "sg", "sg1", "sg2"):
            assert self.registry.get(alias) is not None
    
    def test_none_preprocessor(self):
        prep = self.registry.get("none")
        result = prep.transform(self.X)
        np.testing.assert_array_equal(result, self.X)
    
    def test_snv(self):
        prep = self.registry.get("snv")
        result = prep.transform(self.X)
        assert result.shape == self.X.shape
        # SNV: each row should have mean ~0 and std ~1
        means = result.mean(axis=1)
        stds = result.std(axis=1)
        np.testing.assert_allclose(means, 0, atol=1e-10)
        np.testing.assert_allclose(stds, 1, atol=1e-10)
    
    def test_msc(self):
        prep = self.registry.get("msc")
        result = prep.fit_transform(self.X)
        assert result.shape == self.X.shape
        assert not np.allclose(result, self.X)
    
    def test_sg_smoothing(self):
        prep = self.registry.get("sg")
        result = prep.transform(self.X)
        assert result.shape == self.X.shape
    
    def test_sg1_derivative(self):
        prep = self.registry.get("sg1")
        result = prep.transform(self.X)
        assert result.shape == self.X.shape
    
    def test_sg2_derivative(self):
        prep = self.registry.get("sg2")
        result = prep.transform(self.X)
        assert result.shape == self.X.shape
    
    def test_detrend(self):
        prep = self.registry.get("detrend")
        result = prep.transform(self.X)
        assert result.shape == self.X.shape
    
    def test_composite_preprocessor(self):
        prep = self.registry.get("snv+sg")
        result = prep.transform(self.X)
        assert result.shape == self.X.shape
    
    def test_unknown_method_raises(self):
        with pytest.raises(KeyError):
            self.registry.get("nonexistent_method")


class TestPreprocessorEdgeCases:
    def test_single_sample(self):
        registry = PreprocessorRegistry()
        X = np.random.randn(1, 50)
        prep = registry.get("snv")
        result = prep.transform(X)
        assert result.shape == X.shape
    
    def test_constant_spectrum(self):
        registry = PreprocessorRegistry()
        X = np.ones((5, 50))
        prep = registry.get("sg")
        result = prep.transform(X)
        assert result.shape == X.shape
        assert np.isfinite(result).all()
