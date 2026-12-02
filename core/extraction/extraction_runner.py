"""提取流程串联"""
import numpy as np
from pathlib import Path
from typing import Dict, List, Callable, Optional
import logging

from core.io.envi_reader import EnviReader
from core.io.writer import DataWriter
from .segmentation import Segmenter
from .region_filter import RegionFilter
from .sorter import RegionSorter
from .spectrum_extractor import SpectrumExtractor
from .visualization import ExtractionVisualizer
from .extraction_config import ExtractionParams

logger = logging.getLogger(__name__)


class ExtractionRunner:
    """数据提取流程编排"""
    
    def __init__(self, params: ExtractionParams):
        self.params = params
        self.reader = EnviReader()
        self.segmenter = Segmenter(
            threshold_method=params.threshold_method,
            fixed_threshold=params.fixed_threshold,
            open_kernel=params.open_kernel,
            close_kernel=params.close_kernel,
            fill_holes=params.fill_holes,
            distance_threshold=params.distance_threshold
        )
        self.filter = RegionFilter(
            min_area=params.min_area,
            max_area=params.max_area,
            remove_edge=params.remove_edge
        )
        self.sorter = RegionSorter(
            items_per_row=params.items_per_row,
            allow_gaps=params.allow_gaps
        )
        self.extractor = SpectrumExtractor()
        self.visualizer = ExtractionVisualizer()
    
    def run_single(self, hdr_path: str, data_path: str, group_name: str,
                   output_dir: str, progress_callback: Optional[Callable] = None,
                   cancel_check: Optional[Callable] = None,
                   log_callback: Optional[Callable] = None) -> Optional[Dict]:
        """处理单个文件"""
        file_stem = Path(hdr_path).stem

        def _log(msg, level="INFO"):
            if log_callback:
                log_callback(msg, level)

        try:
            # 读取header
            self.reader.read_header(hdr_path, data_path=data_path)
            wavelengths = self.reader.wavelengths

            n_bands = self.reader.n_bands
            wl_info = ""
            if wavelengths is not None and len(wavelengths) > 0:
                wl_info = f", 波长范围 [{wavelengths[0]:.1f}-{wavelengths[-1]:.1f}]"
            _log(f"正在提取图像: {file_stem} (分组: {group_name})", "INFO")
            _log(f"  图像波段数: {n_bands}{wl_info}", "INFO")

            if progress_callback:
                progress_callback(10, f"读取图像: {file_stem}")

            # 读取参考波段用于分割
            ref_band = min(self.params.reference_band, self.reader.n_bands - 1)
            data_issue = self.reader.inspect_data_file(data_path)
            if data_issue:
                _log(
                    f"  [格式错误] {file_stem}: {data_issue['message']}。"
                    "为避免把相机 DN 当作反射率写出，该文件已跳过；"
                    "请从原始采集数据重新导出 float32 ENVI 文件。",
                    "ERROR"
                )
                return None
            band_image = self.reader.read_band(data_path, ref_band)

            if cancel_check and cancel_check():
                return None

            if progress_callback:
                progress_callback(20, "执行分割...")

            # 分割
            binary, labeled = self.segmenter.segment(band_image)

            if progress_callback:
                progress_callback(40, "筛选区域...")

            # 区域筛选
            n_candidates = int(labeled.max())
            filtered_labeled, region_props = self.filter.filter_regions(labeled)
            n_valid = len(region_props)
            _log(f"  区域筛选: 候选区域 {n_candidates} 个 → 有效区域 {n_valid} 个", "INFO")

            if not region_props:
                logger.warning(f"未检测到有效区域: {hdr_path}")
                _log(f"  [警告] {file_stem} 未检测到有效区域，已跳过", "WARNING")
                return None

            # 排序
            sorted_props = self.sorter.sort(region_props)

            # 重建标记图以匹配排序
            sorted_labeled = np.zeros_like(filtered_labeled)
            for new_idx, prop in enumerate(sorted_props, 1):
                old_mask = (filtered_labeled == prop["id"])
                sorted_labeled[old_mask] = new_idx
                prop["sorted_id"] = new_idx

            if cancel_check and cancel_check():
                return None

            if progress_callback:
                progress_callback(50, "读取全波段数据...")

            # 内存映射全波段数据，避免复制数 GiB 的立方体。
            cube = self.reader.open_cube_memmap(data_path)

            if progress_callback:
                progress_callback(70, "提取光谱...")

            try:
                spectra = self.extractor.extract(
                    cube, sorted_labeled, sorted_props
                )
            finally:
                self.reader.close_cube_memmap(cube)

            if progress_callback:
                progress_callback(85, "保存结果...")

            # 保存可视化 —— 每个文件保存独立的可视化图（按文件名区分）
            vis_dir = str(Path(output_dir) / "preview" / file_stem)
            self.visualizer.save_all_figures(band_image, binary, sorted_labeled,
                                           sorted_props, vis_dir)

            # 构建结果
            n_seeds = len(sorted_props)
            groups = [group_name] * n_seeds
            file_names = [file_stem] * n_seeds
            ids = list(range(1, n_seeds + 1))

            result = {
                "group": group_name,
                "file": file_stem,
                "spectra": spectra,
                "wavelengths": wavelengths,
                "groups": groups,
                "file_names": file_names,
                "ids": ids,
                "n_candidates": labeled.max(),
                "n_valid": n_seeds,
                "region_props": sorted_props,
                "band_image": band_image,
                "binary": binary,
                "labeled": sorted_labeled
            }

            _log(f"  [完成] {file_stem}: 提取 {n_seeds} 个区域, {len(wavelengths)} 个波段", "SUCCESS")

            if progress_callback:
                progress_callback(100, f"完成: {n_seeds}个种子")

            return result

        except Exception as e:
            logger.error(f"提取失败 [{hdr_path}]: {e}")
            _log(f"  [错误] {file_stem} 提取失败: {e}", "ERROR")
            return None
    
    def run_batch(self, file_pairs: Dict[str, List],
                  output_dir: str,
                  progress_callback: Optional[Callable] = None,
                  cancel_check: Optional[Callable] = None,
                  log_callback: Optional[Callable] = None) -> Dict:
        """批量提取"""
        all_groups = []
        all_file_names = []
        all_ids = []
        all_spectra = []
        wavelengths = None
        results = []
        table_paths = []

        total_files = sum(len(v) for v in file_pairs.values())
        processed = 0

        for group_name, pairs in file_pairs.items():
            for hdr_path, data_path in pairs:
                if cancel_check and cancel_check():
                    break

                result = self.run_single(
                    hdr_path, data_path, group_name, output_dir,
                    progress_callback=None, cancel_check=cancel_check,
                    log_callback=log_callback
                )

                if result:
                    results.append(result)
                    all_groups.extend(result["groups"])
                    all_file_names.extend(result["file_names"])
                    all_ids.extend(result["ids"])
                    all_spectra.append(result["spectra"])
                    if wavelengths is None:
                        wavelengths = result["wavelengths"]

                processed += 1
                if progress_callback:
                    pct = int(processed / total_files * 100)
                    progress_callback(pct, f"已处理 {processed}/{total_files}")

        # 汇总导出
        if all_spectra and wavelengths:
            combined_spectra = np.vstack(all_spectra)
            tables_dir = str(Path(output_dir) / "tables")
            table_df = DataWriter.write_extraction_result(
                all_groups, all_file_names, all_ids,
                combined_spectra, wavelengths, tables_dir
            )
            table_paths = [
                table_df.attrs["excel_path"],
                table_df.attrs["csv_path"],
            ]

        return {
            "total_files": total_files,
            "processed": processed,
            "total_seeds": len(all_groups),
            "results": results,
            "wavelengths": wavelengths,
            "table_paths": table_paths,
        }
