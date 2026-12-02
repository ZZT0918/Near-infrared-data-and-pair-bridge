"""DataFrame表格控件"""
import pandas as pd
from PySide6.QtWidgets import QTableWidget, QTableWidgetItem, QHeaderView
from PySide6.QtCore import Qt
from gui.i18n import tr


_SOURCE_ROLE = int(Qt.UserRole) + 201


class PandasTableWidget(QTableWidget):
    """显示DataFrame的表格"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        self.dataframe = pd.DataFrame()
        self._i18n_headers = []
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.horizontalHeader().setStretchLastSection(True)
        self.setAlternatingRowColors(True)
        self.setSelectionBehavior(QTableWidget.SelectRows)
        self.verticalHeader().setDefaultSectionSize(24)
    
    def set_dataframe(self, df: pd.DataFrame, max_rows: int = 500):
        """设置DataFrame数据"""
        self.dataframe = (
            df.copy() if isinstance(df, pd.DataFrame) else pd.DataFrame()
        )
        if df is None or df.empty:
            self.clear()
            self.setRowCount(0)
            self.setColumnCount(0)
            self._i18n_headers = []
            return
        
        display_df = df.head(max_rows)
        self.setRowCount(len(display_df))
        self.setColumnCount(len(display_df.columns))
        self._i18n_headers = [
            str(c) for c in display_df.columns
        ]
        self.setHorizontalHeaderLabels(
            [tr(header) for header in self._i18n_headers]
        )
        
        for row in range(len(display_df)):
            for col in range(len(display_df.columns)):
                value = display_df.iloc[row, col]
                if isinstance(value, float):
                    text = f"{value:.4f}"
                else:
                    text = str(value)
                item = QTableWidgetItem(text)
                item.setData(_SOURCE_ROLE, text)
                item.setText(tr(text))
                item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                self.setItem(row, col, item)

    def retranslate_language(self):
        """Refresh translated headers and cell values."""
        if self._i18n_headers:
            self.setHorizontalHeaderLabels(
                [tr(header) for header in self._i18n_headers]
            )
        for row in range(self.rowCount()):
            for column in range(self.columnCount()):
                item = self.item(row, column)
                if item is None:
                    continue
                source = item.data(_SOURCE_ROLE)
                if source is None:
                    source = item.text()
                    item.setData(_SOURCE_ROLE, source)
                item.setText(tr(str(source)))
    
    def clear_table(self):
        """清空表格"""
        self.dataframe = pd.DataFrame()
        self._i18n_headers = []
        self.clear()
        self.setRowCount(0)
        self.setColumnCount(0)
