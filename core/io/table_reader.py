"""表格数据读取"""
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Optional, Tuple
import logging

logger = logging.getLogger(__name__)


class TableReader:
    """读取Excel/CSV，自动识别波长列"""
    
    def read(self, file_path: str) -> pd.DataFrame:
        """读取表格文件"""
        path = Path(file_path)
        if path.suffix.lower() in ['.xlsx', '.xls']:
            df = pd.read_excel(file_path)
        elif path.suffix.lower() == '.csv':
            try:
                df = pd.read_csv(file_path, encoding='utf-8')
            except UnicodeDecodeError:
                df = pd.read_csv(file_path, encoding='gbk')
        else:
            raise ValueError(f"不支持的文件格式: {path.suffix}")
        
        logger.info(f"读取数据: {df.shape[0]}行 × {df.shape[1]}列")
        return df
    
    def detect_wavelength_columns(self, df: pd.DataFrame) -> Tuple[List[str], List[float]]:
        """自动识别波长列（数值型列名）"""
        wavelength_cols = []
        wavelengths = []
        
        for col in df.columns:
            try:
                wl = float(str(col).strip())
                wavelength_cols.append(col)
                wavelengths.append(wl)
            except (ValueError, TypeError):
                continue
        
        if not wavelength_cols:
            # 尝试查找以数字开头的列
            for col in df.columns:
                col_str = str(col).strip()
                if col_str and col_str[0].isdigit():
                    try:
                        wl = float(col_str.split()[0])
                        wavelength_cols.append(col)
                        wavelengths.append(wl)
                    except (ValueError, TypeError):
                        continue
        
        logger.info(f"识别到{len(wavelength_cols)}个波长列")
        return wavelength_cols, wavelengths
    
    def detect_label_columns(self, df: pd.DataFrame) -> List[str]:
        """检测可能的标签列（非数值列名的列）"""
        label_cols = []
        for col in df.columns:
            try:
                float(str(col).strip())
            except (ValueError, TypeError):
                label_cols.append(col)
        return label_cols
    
    def get_spectral_data(self, df: pd.DataFrame, wavelength_cols: List[str]) -> np.ndarray:
        """获取光谱矩阵"""
        return df[wavelength_cols].values.astype(np.float64)
    
    def get_labels(self, df: pd.DataFrame, label_col: str) -> np.ndarray:
        """获取标签"""
        return df[label_col].values
    
    def preview(self, file_path: str, n_rows: int = 20) -> pd.DataFrame:
        """预览前N行"""
        df = self.read(file_path)
        return df.head(n_rows)
