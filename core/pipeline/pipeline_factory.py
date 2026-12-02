"""根据配置构建Pipeline"""
from .full_pipeline import FullPipeline
from .wavelength_aligner import WavelengthAligner
from .metadata import PipelineMetadata


class PipelineFactory:
    """Pipeline工厂"""
    
    @staticmethod
    def create(preprocessor=None, band_selector=None, calibrator=None,
               classifier=None, wavelengths=None, metadata=None) -> FullPipeline:
        """创建pipeline"""
        pipeline = FullPipeline()
        
        if wavelengths is not None:
            aligner = WavelengthAligner()
            aligner.fit(wavelengths)
            pipeline.wavelength_aligner = aligner
        
        pipeline.preprocessor = preprocessor
        pipeline.band_selector = band_selector
        pipeline.calibrator = calibrator
        pipeline.classifier = classifier
        
        if metadata:
            pipeline.metadata = metadata
        
        return pipeline
