"""流水线单元测试"""
import numpy as np
import tempfile
import os
from core.pipeline.full_pipeline import FullPipeline
from core.preprocessing.registry import PreprocessorRegistry
from core.selection.filter_methods import VarianceSelector
from core.models.classifier_factory import ClassifierFactory


class TestFullPipeline:
    def setup_method(self):
        np.random.seed(42)
        self.X_train = np.random.randn(60, 100)
        self.y_train = np.random.randint(0, 3, 60)
        self.X_test = np.random.randn(20, 100)
        self.wavelengths = np.linspace(900, 1700, 100)
    
    def test_pipeline_creation(self):
        pipe = FullPipeline()
        assert pipe.preprocessor is None
        assert pipe.band_selector is None
        assert pipe.classifier is None
    
    def test_pipeline_fit_predict(self):
        registry = PreprocessorRegistry()
        prep = registry.get("snv")
        selector = VarianceSelector(n_bands=20)
        classifier = ClassifierFactory.create("PLS-DA")
        
        pipe = FullPipeline()
        pipe.preprocessor = prep
        pipe.band_selector = selector
        pipe.classifier = classifier
        
        pipe.fit(self.X_train, self.y_train)
        predictions = pipe.predict(self.X_test)
        assert predictions.shape == (20,)
        assert all(p in [0, 1, 2] for p in predictions)
    
    def test_pipeline_save_load(self):
        registry = PreprocessorRegistry()
        prep = registry.get("sg")
        selector = VarianceSelector(n_bands=15)
        classifier = ClassifierFactory.create("SVM_RBF")
        
        pipe = FullPipeline()
        pipe.preprocessor = prep
        pipe.band_selector = selector
        pipe.classifier = classifier
        pipe.metadata.preprocessing_name = "sg"
        pipe.metadata.selection_name = "variance"
        pipe.metadata.model_name = "SVM_RBF"
        pipe.fit(self.X_train, self.y_train)
        
        with tempfile.TemporaryDirectory() as tmpdir:
            pipe.save(tmpdir)
            
            loaded = FullPipeline.load(tmpdir)
            assert loaded.metadata.preprocessing_name == "sg"
            assert loaded.metadata.selection_name == "variance"
            assert loaded.metadata.model_name == "SVM_RBF"
            
            preds_orig = pipe.predict(self.X_test)
            preds_loaded = loaded.predict(self.X_test)
            np.testing.assert_array_equal(preds_orig, preds_loaded)


class TestClassifierFactory:
    def setup_method(self):
        np.random.seed(42)
        self.X = np.random.randn(40, 20)
        self.y = np.random.randint(0, 2, 40)
    
    def test_create_all_basic_models(self):
        basic_models = [
            "PLS-DA", "SVM_RBF", "SVM_Linear", "RandomForest",
            "ExtraTrees", "KNN", "LDA", "LogisticRegression"
        ]
        for name in basic_models:
            clf = ClassifierFactory.create(name)
            assert clf is not None
            clf.fit(self.X, self.y)
            preds = clf.predict(self.X)
            assert len(preds) == len(self.y)
    
    def test_create_gbdt(self):
        clf = ClassifierFactory.create("GBDT")
        clf.fit(self.X, self.y)
        preds = clf.predict(self.X)
        assert len(preds) == len(self.y)
    
    def test_unknown_model_raises(self):
        assert ClassifierFactory.create("unknown_model_xyz") is None
