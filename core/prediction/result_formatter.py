"""预测结果格式化"""
import pandas as pd
import numpy as np
from typing import List, Dict


class ResultFormatter:
    """格式化预测输出"""
    
    @staticmethod
    def format_table_results(predictions, probabilities=None,
                            class_labels=None, sample_ids=None) -> pd.DataFrame:
        """格式化表格预测结果"""
        data = {"编号": sample_ids if sample_ids is not None else list(range(1, len(predictions)+1)),
                "预测类别": predictions}
        
        if probabilities is not None and class_labels is not None:
            for i, label in enumerate(class_labels):
                if i < probabilities.shape[1]:
                    data[f"概率_{label}"] = probabilities[:, i]
        
        return pd.DataFrame(data)
    
    @staticmethod
    def format_image_results(region_predictions: List[Dict]) -> pd.DataFrame:
        """格式化图像预测结果"""
        rows = []
        for rp in region_predictions:
            row = {
                "区域编号": rp.get("id", 0),
                "预测类别": rp.get("predicted_class", ""),
                "最大概率": rp.get("max_probability", 0),
            }
            # 添加各类概率
            for cls, prob in rp.get("probabilities", {}).items():
                row[f"概率_{cls}"] = prob
            rows.append(row)
        return pd.DataFrame(rows)
