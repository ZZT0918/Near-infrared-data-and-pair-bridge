"""数据工具"""
import numpy as np
import pandas as pd
from typing import Dict, List


def create_label_mapping(labels) -> Dict[str, int]:
    unique = sorted(set(str(l) for l in labels))
    return {l: i for i, l in enumerate(unique)}


def get_unique_labels(y) -> List[str]:
    return sorted(set(str(l) for l in y))
