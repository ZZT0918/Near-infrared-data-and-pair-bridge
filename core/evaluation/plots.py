"""可视化图表生成"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


class PlotGenerator:
    """图表生成器"""

    @staticmethod
    def confusion_matrix_plot(y_true, y_pred, class_names=None,
                             title: str = "混淆矩阵", save_path: str = None):
        """生成混淆矩阵图"""
        cm = confusion_matrix(y_true, y_pred)
        fig, ax = plt.subplots(figsize=(8, 6))

        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                      display_labels=class_names)
        disp.plot(ax=ax, cmap='Blues', values_format='d')
        ax.set_title(title)
        plt.tight_layout()

        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        return save_path
    
    @staticmethod
    def ranking_plot(df: pd.DataFrame, score_col: str = "Composite",
                   top_n: int = 20, title: str = "模型排行",
                   save_path: str = None):
        """生成排行图"""
        plot_df = df.nlargest(top_n, score_col).copy()
        if plot_df.empty:
            return
        
        # 构建标签
        if "模型" in plot_df.columns and "预处理" in plot_df.columns:
            labels = [f"{r['模型']}|{r['预处理']}" for _, r in plot_df.iterrows()]
        else:
            labels = [str(i) for i in range(len(plot_df))]
        
        fig, ax = plt.subplots(figsize=(12, max(6, top_n * 0.3)))
        y_pos = range(len(plot_df))
        
        bars = ax.barh(y_pos, plot_df[score_col].values, color='steelblue', alpha=0.8)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels[::-1] if len(labels) > 0 else [], fontsize=8)
        ax.set_xlabel(score_col)
        ax.set_title(title)
        ax.invert_yaxis()
        
        plt.tight_layout()
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    @staticmethod
    def model_comparison_plot(df: pd.DataFrame, group_col: str = "模型",
                            score_col: str = "Composite",
                            title: str = "模型对比",
                            save_path: str = None):
        """模型对比箱线图"""
        if df.empty or group_col not in df.columns:
            return
        
        groups = df[group_col].unique()
        data = [df[df[group_col] == g][score_col].values for g in groups]
        
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.boxplot(data, labels=groups)
        ax.set_ylabel(score_col)
        ax.set_title(title)
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
    
    @staticmethod
    def calibration_comparison_plot(df: pd.DataFrame, save_path: str = None):
        """迁移方法对比图"""
        if df.empty or "迁移方法" not in df.columns:
            return
        
        grouped = df.groupby("迁移方法")["Overall"].mean().sort_values(ascending=False)
        
        fig, ax = plt.subplots(figsize=(10, 6))
        grouped.plot(kind='bar', ax=ax, color='teal', alpha=0.8)
        ax.set_ylabel("Overall Score")
        ax.set_title("迁移方法对比")
        plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
        plt.tight_layout()
        
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
