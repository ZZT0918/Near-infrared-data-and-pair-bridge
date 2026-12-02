"""统一数据导出"""
import pandas as pd
import numpy as np
import json
from pathlib import Path
from typing import List, Optional
import logging

from core.io.output_paths import next_numbered_output_path

logger = logging.getLogger(__name__)


class DataWriter:
    """统一导出CSV/Excel/JSON/图片"""
    
    @staticmethod
    def write_excel(df: pd.DataFrame, path: str, sheet_name: str = "Sheet1"):
        """导出Excel"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_excel(path, sheet_name=sheet_name, index=False)
        logger.info(f"已导出Excel: {path}")
    
    @staticmethod
    def write_csv(df: pd.DataFrame, path: str):
        """导出CSV"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False, encoding='utf-8-sig')
        logger.info(f"已导出CSV: {path}")
    
    @staticmethod
    def write_json(data: dict, path: str):
        """导出JSON"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"已导出JSON: {path}")
    
    @staticmethod
    def write_extraction_result(groups: List[str], file_names: List[str],
                               ids: List[int], spectra: np.ndarray,
                               wavelengths: List[float], output_dir: str,
                               prefix: str = "extraction_result"):
        """导出提取结果表：分组|文件名|编号|各波长反射率"""
        cols = ["分组", "文件名", "编号"] + [str(w) for w in wavelengths]

        df = pd.DataFrame(columns=cols)
        if len(groups) > 0:
            df["分组"] = groups
            df["文件名"] = file_names
            df["编号"] = ids
            for i, w in enumerate(wavelengths):
                df[str(w)] = spectra[:, i] if i < spectra.shape[1] else 0.0

        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)

        excel_path = next_numbered_output_path(
            out_path,
            prefix,
            ".xlsx",
            occupied_extensions=(".csv",),
        )
        csv_path = str(Path(excel_path).with_suffix(".csv"))

        DataWriter.write_excel(df, excel_path)
        DataWriter.write_csv(df, csv_path)
        df.attrs["excel_path"] = excel_path
        df.attrs["csv_path"] = csv_path

        return df
    
    @staticmethod
    def save_figure(fig, path: str, dpi: int = 150):
        """保存matplotlib图表"""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=dpi, bbox_inches='tight')
        logger.info(f"已保存图表: {path}")
