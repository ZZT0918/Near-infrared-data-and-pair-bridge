"""IO模块单元测试"""
import numpy as np
import tempfile
import os
import pytest
from core.io.table_reader import TableReader


class TestTableReader:
    def setup_method(self):
        self.reader = TableReader()
    
    def test_read_csv(self):
        import pandas as pd
        
        # 创建测试CSV
        wavelengths = [f"{w:.1f}" for w in np.linspace(900, 1700, 50)]
        data = np.random.randn(10, 50)
        labels = np.random.randint(0, 3, 10)
        
        df = pd.DataFrame(data, columns=wavelengths)
        df.insert(0, "label", labels)
        df.insert(0, "sample_id", [f"S{i}" for i in range(10)])
        
        with tempfile.NamedTemporaryFile(suffix=".csv", delete=False, mode='w') as f:
            df.to_csv(f, index=False)
            path = f.name
        
        try:
            frame = self.reader.read(path)
            wavelength_cols, wavelengths = self.reader.detect_wavelength_columns(frame)
            assert len(wavelength_cols) == 50
            assert len(wavelengths) == 50
            assert "sample_id" in self.reader.detect_label_columns(frame)
            assert self.reader.get_spectral_data(frame, wavelength_cols).shape == (10, 50)
        finally:
            os.unlink(path)
    
    def test_detect_wavelength_columns(self):
        import pandas as pd
        
        cols = ["name", "class"] + [str(i) for i in range(900, 951)]
        df = pd.DataFrame(np.random.randn(5, len(cols)), columns=cols)
        
        wl_cols, wavelengths = self.reader.detect_wavelength_columns(df)
        meta_cols = self.reader.detect_label_columns(df)
        assert len(wl_cols) == 51
        assert len(wavelengths) == 51
        assert "name" in meta_cols
        assert "class" in meta_cols
    
    def test_read_xlsx(self):
        import pandas as pd
        
        wavelengths = [f"{w:.1f}" for w in np.linspace(1000, 1600, 30)]
        data = np.random.randn(8, 30)
        labels = ["A", "A", "B", "B", "C", "C", "A", "B"]
        
        df = pd.DataFrame(data, columns=wavelengths)
        df.insert(0, "品种", labels)
        
        with tempfile.NamedTemporaryFile(suffix=".xlsx", delete=False) as f:
            path = f.name
        
        try:
            df.to_excel(path, index=False)
            frame = self.reader.read(path)
            wavelength_cols, _ = self.reader.detect_wavelength_columns(frame)
            assert self.reader.get_spectral_data(frame, wavelength_cols).shape == (8, 30)
        finally:
            os.unlink(path)


class TestExtractionSorter:
    def test_sort_10_per_row(self):
        from core.extraction.sorter import RegionSorter
        
        # 模拟25个区域的质心坐标
        props = []
        for row in range(3):
            for col in range(10 if row < 2 else 5):
                props.append({
                    "centroid": (
                        row * 100 + 50 + np.random.randint(-5, 5),
                        col * 80 + 40 + np.random.randint(-5, 5),
                    ),
                    "label": row * 10 + col + 1
                })
        
        sorter = RegionSorter(items_per_row=10)
        sorted_props = sorter.sort(props)
        
        assert len(sorted_props) == 25
        # 前10个应来自第一行
        first_row_rows = [p["centroid"][0] for p in sorted_props[:10]]
        assert max(first_row_rows) - min(first_row_rows) < 50
