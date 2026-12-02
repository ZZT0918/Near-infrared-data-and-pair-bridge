"""总预测入口"""
import pandas as pd
from pathlib import Path
from typing import Optional
import logging

from core.pipeline.full_pipeline import FullPipeline
from .table_predictor import TablePredictor
from .image_predictor import ImagePredictor

logger = logging.getLogger(__name__)


class Predictor:
    """统一预测入口"""
    
    def __init__(self, pipeline: FullPipeline):
        self.pipeline = pipeline
        self.table_predictor = TablePredictor(pipeline)
        self.image_predictor = ImagePredictor(pipeline)
    
    def predict_table(self, file_path: str, output_dir: str = None) -> pd.DataFrame:
        """表格预测"""
        return self.table_predictor.predict(file_path, output_dir)
    
    def predict_image(self, hdr_path: str, data_path: str,
                     output_dir: str = None, **kwargs) -> dict:
        """图像预测"""
        return self.image_predictor.predict(hdr_path, data_path, output_dir, **kwargs)
