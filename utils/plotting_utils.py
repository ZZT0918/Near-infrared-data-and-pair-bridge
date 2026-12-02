"""绘图工具"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False


def create_figure(figsize=(10, 6), dpi=100):
    return plt.subplots(figsize=figsize, dpi=dpi)
