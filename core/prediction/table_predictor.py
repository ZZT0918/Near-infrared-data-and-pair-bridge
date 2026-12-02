"""表格预测"""
import numpy as np
import pandas as pd
from typing import Optional
from pathlib import Path
import logging

from core.io.table_reader import TableReader
from core.pipeline.full_pipeline import FullPipeline
from .result_formatter import ResultFormatter

logger = logging.getLogger(__name__)


class TablePredictor:
    """表格模式预测器"""
    
    def __init__(self, pipeline: FullPipeline):
        self.pipeline = pipeline
        self.reader = TableReader()
        self.formatter = ResultFormatter()
    
    def predict(self, file_path: str, output_dir: str = None) -> pd.DataFrame:
        """执行表格预测"""
        # 读取数据
        df = self.reader.read(file_path)
        wavelength_cols, wavelengths = self.reader.detect_wavelength_columns(df)
        
        if not wavelength_cols:
            raise ValueError("未检测到波长列")
        
        X = self.reader.get_spectral_data(df, wavelength_cols)
        
        # 预测
        predictions = self.pipeline.predict(X, source_wavelengths=wavelengths)
        probabilities = self.pipeline.predict_proba(X, source_wavelengths=wavelengths)
        
        # 格式化结果
        class_labels = self.pipeline.metadata.class_labels if self.pipeline.metadata else None
        result_df = self.formatter.format_table_results(
            predictions, probabilities, class_labels
        )
        
        # 保存
        if output_dir:
            out = Path(output_dir) / "tables"
            out.mkdir(parents=True, exist_ok=True)
            result_df.to_excel(str(out / "prediction_results.xlsx"), index=False)
            result_df.to_csv(str(out / "prediction_results.csv"), index=False, encoding='utf-8-sig')
        
        return result_df
