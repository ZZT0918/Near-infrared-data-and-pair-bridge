#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""光谱数据提取与跨仪器建模分析系统V1.0 - 程序入口"""
import sys
import os

# 确保matplotlib使用Agg后端
import matplotlib
matplotlib.use('Agg')

from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QFont

from app import AppContext
from core.constants import APP_NAME
from gui.i18n import get_language_manager
from gui.main_window import MainWindow
from gui.styles import load_stylesheet


def main():
    """主入口函数"""
    # 高DPI支持
    os.environ["QT_ENABLE_HIGHDPI_SCALING"] = "1"
    
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion("1.0.0")
    app.setOrganizationName("HyperSpec NIR Lab")

    # Initialize language persistence before constructing GUI widgets.
    get_language_manager()
    
    # 设置字体
    font = QFont("Microsoft YaHei", 9)
    app.setFont(font)
    
    # 初始化应用上下文
    ctx = AppContext()
    ctx.initialize()
    
    # 加载样式
    stylesheet = load_stylesheet("light")
    if stylesheet:
        app.setStyleSheet(stylesheet)
    
    # 创建主窗口
    window = MainWindow(ctx)
    window.show()
    
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
