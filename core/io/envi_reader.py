"""ENVI格式高光谱数据读取"""
import numpy as np
from pathlib import Path
from typing import Optional, List, Tuple, Dict
import logging
import os
import struct

from core.io.envi_header import repair_envi_header_if_needed

logger = logging.getLogger(__name__)


class EnviReader:
    """读取ENVI风格的.hdr+.spe数据"""
    
    DTYPE_MAP = {
        1: np.uint8,
        2: np.int16,
        3: np.int32,
        4: np.float32,
        5: np.float64,
        12: np.uint16,
        13: np.uint32,
        14: np.int64,
        15: np.uint64,
    }
    
    def __init__(self):
        self.header_info = {}
        self.wavelengths = []
        self.n_rows = 0
        self.n_cols = 0
        self.n_bands = 0
        self.dtype = np.float32
        self.interleave = "bsq"
        self.byte_order = 0
        self.header_offset = 0
        self.effective_header_path = None
        self.last_data_issue = None
    
    def read_header(
        self,
        hdr_path: str,
        data_path: Optional[str] = None,
    ) -> Dict:
        """解析.hdr文件"""
        if data_path:
            hdr_path = repair_envi_header_if_needed(
                hdr_path,
                data_path,
                logger.info,
            )
        info = {}
        hdr_path = Path(hdr_path)
        self.effective_header_path = str(hdr_path)
        
        with open(hdr_path, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
        
        # 解析ENVI header
        lines = content.replace('\r\n', '\n').split('\n')
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip().lower()
                value = value.strip()
                
                # 处理多行值 (大括号)
                if '{' in value and '}' not in value:
                    while '}' not in value and i + 1 < len(lines):
                        i += 1
                        value += ' ' + lines[i].strip()
                
                # 清理大括号
                if value.startswith('{') and value.endswith('}'):
                    value = value[1:-1].strip()
                
                info[key] = value
            i += 1
        
        # 解析关键参数
        self.n_rows = int(info.get('lines', 0))
        self.n_cols = int(info.get('samples', 0))
        self.n_bands = int(info.get('bands', 0))
        self.interleave = info.get('interleave', 'bsq').lower()
        self.byte_order = int(info.get('byte order', 0))
        self.header_offset = int(info.get('header offset', 0))
        
        data_type = int(info.get('data type', 4))
        self.dtype = self.DTYPE_MAP.get(data_type, np.float32)
        
        # 解析波长
        if 'wavelength' in info:
            wl_str = info['wavelength']
            self.wavelengths = [float(x.strip()) for x in wl_str.split(',') if x.strip()]
        else:
            self.wavelengths = list(range(self.n_bands))
        
        self.header_info = info
        return info

    @staticmethod
    def _sample_file_chunks(data_path: str, chunk_size: int = 256 * 1024):
        """Read aligned chunks spread across a large data file."""
        size = os.path.getsize(data_path)
        if size <= 0:
            return

        chunk_size = min(chunk_size, size)
        last_offset = max(0, size - chunk_size)
        fractions = (0.0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.0)
        offsets = sorted({
            min(last_offset, int(size * fraction) // 4 * 4)
            for fraction in fractions
        })

        with open(data_path, "rb") as data_file:
            for offset in offsets:
                data_file.seek(offset)
                chunk = data_file.read(chunk_size)
                if chunk:
                    yield chunk

    def inspect_data_file(self, data_path: str) -> Optional[Dict]:
        """
        Detect a data/header type mismatch before displaying or extracting.

        Some acquisition/export tools write two 16-bit samples into each
        32-bit slot while leaving the ENVI header as float32. The resulting
        values are non-physical (usually near 1e-36), so the preview becomes
        black even though the original bytes still contain valid left and
        right 16-bit lanes.
        """
        self.last_data_issue = None
        if not np.issubdtype(self.dtype, np.floating):
            return None

        data_path = Path(data_path)
        if not data_path.exists():
            return None

        try:
            chunks = list(self._sample_file_chunks(str(data_path)))
        except OSError as exc:
            logger.warning("无法检查数据文件格式: %s", exc)
            return None

        if not chunks:
            return None

        plausible_float = 0
        total_float = 0
        packed_u16_pattern = True

        for chunk in chunks:
            usable = len(chunk) // 4 * 4
            if usable == 0:
                continue

            float_values = np.frombuffer(chunk[:usable], dtype=self.dtype)
            finite = np.isfinite(float_values)
            magnitude = np.zeros_like(float_values)
            magnitude[finite] = np.abs(float_values[finite])
            plausible = finite & (
                (float_values == 0) |
                ((magnitude >= 1e-8) & (magnitude <= 1e6))
            )
            plausible_float += int(plausible.sum())
            total_float += int(float_values.size)

            u16_values = np.frombuffer(chunk[:usable], dtype=np.uint16)
            if u16_values.size:
                nonzero_ratio = float(np.count_nonzero(u16_values)) / u16_values.size
                median_value = float(np.median(u16_values))
                if nonzero_ratio < 0.95 or not (16 <= median_value <= 65535):
                    packed_u16_pattern = False

        if total_float == 0:
            return None

        plausible_ratio = plausible_float / total_float
        if plausible_ratio >= 0.20 or not packed_u16_pattern:
            return None

        self.last_data_issue = {
            "code": "packed_u16_float_header",
            "severity": "warning",
            "fallback": "packed_u16",
            "plausible_float_ratio": plausible_ratio,
            "message": (
                "HDR 声明为 float32，但数据内容与双 16 位打包格式一致，"
                "不能作为反射率直接提取"
            ),
        }
        return self.last_data_issue

    def _packed_u16_memmap(self, data_path: str) -> np.memmap:
        """Map a packed two-lane uint16 data file without loading the cube."""
        if self.interleave == "bsq":
            shape = (self.n_bands, self.n_rows, self.n_cols, 2)
        elif self.interleave == "bip":
            shape = (self.n_rows, self.n_cols, self.n_bands, 2)
        else:
            shape = (self.n_rows, self.n_bands, self.n_cols, 2)
        return np.memmap(
            str(data_path),
            dtype="<u2",
            mode="r",
            offset=self.header_offset,
            shape=shape,
        )

    def _read_packed_u16_band(self, data_path: str, band_index: int) -> np.ndarray:
        """Read the primary 16-bit lane while keeping the secondary lane intact."""
        mapped = self._packed_u16_memmap(data_path)
        try:
            if self.interleave == "bsq":
                band = mapped[band_index, :, :, 0]
            elif self.interleave == "bip":
                band = mapped[:, :, band_index, 0]
            else:
                band = mapped[:, band_index, :, 0]
            return np.array(band, dtype=np.uint16, copy=True)
        finally:
            mapped._mmap.close()

    def _read_packed_u16_bands(self, data_path: str,
                               band_indices: List[int]) -> np.ndarray:
        """Read several primary-lane bands from a packed uint16 file."""
        bands = [
            self._read_packed_u16_band(data_path, band_index)
            for band_index in band_indices
        ]
        return np.stack(bands, axis=2)
    
    def read_band(self, data_path: str, band_index: int) -> np.ndarray:
        """只读取指定波段"""
        data_path = Path(data_path)
        pixel_size = np.dtype(self.dtype).itemsize
        n_pixels = self.n_rows * self.n_cols
        
        if self.interleave == 'bsq':
            offset = self.header_offset + band_index * n_pixels * pixel_size
            band_data = np.fromfile(str(data_path), dtype=self.dtype,
                                   count=n_pixels, offset=offset)
            return band_data.reshape(self.n_rows, self.n_cols)
        
        elif self.interleave == 'bil':
            band_data = np.zeros((self.n_rows, self.n_cols), dtype=self.dtype)
            with open(data_path, 'rb') as f:
                f.seek(self.header_offset)
                for row in range(self.n_rows):
                    row_offset = self.header_offset + row * self.n_bands * self.n_cols * pixel_size
                    band_offset = row_offset + band_index * self.n_cols * pixel_size
                    f.seek(band_offset)
                    band_data[row] = np.frombuffer(f.read(self.n_cols * pixel_size), dtype=self.dtype)
            return band_data
        
        elif self.interleave == 'bip':
            band_data = np.zeros((self.n_rows, self.n_cols), dtype=self.dtype)
            with open(data_path, 'rb') as f:
                for row in range(self.n_rows):
                    for col in range(self.n_cols):
                        pixel_offset = self.header_offset + (row * self.n_cols + col) * self.n_bands * pixel_size
                        f.seek(pixel_offset + band_index * pixel_size)
                        band_data[row, col] = np.frombuffer(f.read(pixel_size), dtype=self.dtype)[0]
            return band_data
        
        return np.zeros((self.n_rows, self.n_cols))
    
    def read_bands(self, data_path: str, band_indices: List[int]) -> np.ndarray:
        """读取多个指定波段，返回(H, W, len(band_indices))"""
        result = np.zeros((self.n_rows, self.n_cols, len(band_indices)), dtype=np.float32)
        for i, bi in enumerate(band_indices):
            bi = min(bi, self.n_bands - 1)
            result[:, :, i] = self.read_band(data_path, bi).astype(np.float32)
        return result
    
    def read_full_cube(self, data_path: str) -> np.ndarray:
        """Memory-map the complete cube as a read-only (H, W, B) view."""
        return self.open_cube_memmap(data_path)

    def open_cube_memmap(self, data_path: str) -> np.ndarray:
        """
        Open a complete ENVI cube without loading it into RAM.

        The returned view is read-only and uses the declared byte order.
        Call ``close_cube_memmap`` when processing is complete so Windows can
        release the underlying file handle.
        """
        data_path = Path(data_path)
        if not data_path.is_file():
            raise FileNotFoundError(f"数据文件不存在: {data_path}")
        if not self.n_rows or not self.n_cols or not self.n_bands:
            raise ValueError("HDR 尺寸不完整，无法映射数据文件")

        dtype = np.dtype(self.dtype)
        if self.byte_order == 1:
            dtype = dtype.newbyteorder(">")

        expected_bytes = (
            self.n_rows
            * self.n_cols
            * self.n_bands
            * dtype.itemsize
        )
        actual_bytes = data_path.stat().st_size - self.header_offset
        if actual_bytes < expected_bytes:
            raise ValueError(
                "数据文件小于 HDR 声明尺寸: "
                f"需要 {expected_bytes} 字节，实际 {actual_bytes} 字节"
            )
        if actual_bytes > expected_bytes:
            logger.warning(
                "数据文件比 HDR 声明尺寸多出 %d 字节，将忽略尾部数据",
                actual_bytes - expected_bytes,
            )

        if self.interleave == "bsq":
            mapped = np.memmap(
                str(data_path),
                dtype=dtype,
                mode="r",
                offset=self.header_offset,
                shape=(self.n_bands, self.n_rows, self.n_cols),
            )
            return mapped.transpose(1, 2, 0)
        if self.interleave == "bil":
            mapped = np.memmap(
                str(data_path),
                dtype=dtype,
                mode="r",
                offset=self.header_offset,
                shape=(self.n_rows, self.n_bands, self.n_cols),
            )
            return mapped.transpose(0, 2, 1)
        if self.interleave == "bip":
            return np.memmap(
                str(data_path),
                dtype=dtype,
                mode="r",
                offset=self.header_offset,
                shape=(self.n_rows, self.n_cols, self.n_bands),
            )

        raise ValueError(f"不支持的 ENVI interleave: {self.interleave}")

    @staticmethod
    def close_cube_memmap(cube):
        """Close the mmap behind a possibly transposed cube view."""
        current = cube
        visited = set()
        while current is not None and id(current) not in visited:
            visited.add(id(current))
            if isinstance(current, np.memmap):
                try:
                    current._mmap.close()
                except (AttributeError, BufferError):
                    pass
                return
            current = getattr(current, "base", None)
    
    def read_preview(self, data_path: str, band_index: int = None,
                    rgb_indices: List[int] = None,
                    downsample: float = 1.0,
                    allow_format_fallback: bool = True) -> np.ndarray:
        """快速预览读取，仅读取需要的波段"""
        issue = self.inspect_data_file(data_path)
        use_fallback = (
            allow_format_fallback
            and issue is not None
            and issue.get("fallback") == "packed_u16"
        )

        if use_fallback and rgb_indices and len(rgb_indices) == 3:
            valid_bands = [min(b, self.n_bands - 1) for b in rgb_indices]
            img = self._read_packed_u16_bands(data_path, valid_bands)
        elif use_fallback:
            fallback_band = band_index if band_index is not None else 0
            fallback_band = min(fallback_band, self.n_bands - 1)
            img = self._read_packed_u16_band(data_path, fallback_band)
        elif rgb_indices and len(rgb_indices) == 3:
            img = self.read_bands(data_path, rgb_indices)
        elif band_index is not None:
            img = self.read_band(data_path, band_index)
        else:
            img = self.read_band(data_path, 0)
        
        # 下采样
        if downsample < 1.0 and downsample > 0:
            h, w = img.shape[0], img.shape[1]
            new_h, new_w = int(h * downsample), int(w * downsample)
            if len(img.shape) == 3:
                from scipy.ndimage import zoom
                img = zoom(img, (downsample, downsample, 1), order=1)
            else:
                from scipy.ndimage import zoom
                img = zoom(img, (downsample, downsample), order=1)
        
        return img
    
    def get_info(self) -> Dict:
        """获取图像信息"""
        info = {
            "行数": self.n_rows,
            "列数": self.n_cols,
            "波段数": self.n_bands,
            "数据类型": str(self.dtype),
            "交叉方式": self.interleave,
            "波长范围": f"{self.wavelengths[0]:.1f}-{self.wavelengths[-1]:.1f}" if self.wavelengths else "N/A"
        }
        if self.last_data_issue:
            info["数据格式"] = self.last_data_issue["message"]
        return info
