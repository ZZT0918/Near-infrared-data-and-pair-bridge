"""报告组装"""
import pandas as pd
from pathlib import Path
import json


class ReportBuilder:
    """构建训练/校正/预测报告"""
    
    @staticmethod
    def save_training_report(results_df: pd.DataFrame, output_dir: str):
        """保存训练报告"""
        out = Path(output_dir) / "tables"
        out.mkdir(parents=True, exist_ok=True)
        results_df.to_excel(str(out / "training_results.xlsx"), index=False)
        results_df.to_csv(str(out / "training_results.csv"), index=False, encoding='utf-8-sig')
    
    @staticmethod
    def save_calibration_report(results_df: pd.DataFrame, output_dir: str):
        """保存校正报告"""
        out = Path(output_dir) / "tables"
        out.mkdir(parents=True, exist_ok=True)
        results_df.to_excel(str(out / "calibration_results.xlsx"), index=False)
        results_df.to_csv(str(out / "calibration_results.csv"), index=False, encoding='utf-8-sig')
