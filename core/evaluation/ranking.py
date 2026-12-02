"""结果排序"""
import pandas as pd
from typing import List


def rank_results(df: pd.DataFrame, score_col: str = "Composite",
                top_n: int = 10) -> pd.DataFrame:
    """结果排序并截取Top N"""
    if df.empty:
        return df
    return df.nlargest(top_n, score_col).reset_index(drop=True)
