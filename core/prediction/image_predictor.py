"""图像预测"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
from typing import List, Dict, Optional
import logging

from core.io.envi_reader import EnviReader
from core.extraction.segmentation import Segmenter
from core.extraction.region_filter import RegionFilter
from core.extraction.sorter import RegionSorter
from core.extraction.spectrum_extractor import SpectrumExtractor
from core.pipeline.full_pipeline import FullPipeline
from .result_formatter import ResultFormatter

logger = logging.getLogger(__name__)


class ImagePredictor:
    """图像模式预测器"""
    
    def __init__(self, pipeline: FullPipeline):
        self.pipeline = pipeline
        self.reader = EnviReader()
        self.formatter = ResultFormatter()
    
    def predict(self, hdr_path: str, data_path: str,
               output_dir: str = None,
               rgb_bands: List[int] = None,
               extraction_params: dict = None) -> dict:
        """执行图像预测"""
        # 读取header
        self.reader.read_header(hdr_path, data_path=data_path)
        wavelengths = self.reader.wavelengths
        data_issue = self.reader.inspect_data_file(data_path)
        if data_issue:
            raise ValueError(
                f"{data_issue['message']}，不能用于正式图像预测"
            )
        
        # 生成RGB预览
        if rgb_bands is None:
            rgb_bands = [30, 60, 90]
        rgb_bands = [min(b, self.reader.n_bands - 1) for b in rgb_bands]
        rgb_img = self.reader.read_bands(data_path, rgb_bands)
        
        # 分割
        params = extraction_params or {}
        ref_band = params.get("reference_band", min(50, self.reader.n_bands - 1))
        band_image = self.reader.read_band(data_path, ref_band)
        
        segmenter = Segmenter(
            threshold_method=params.get("threshold_method", "otsu"),
            min_area=params.get("min_area", 100)
        )
        binary, labeled = segmenter.segment(band_image)
        
        region_filter = RegionFilter(
            min_area=params.get("min_area", 100),
            max_area=params.get("max_area", 50000)
        )
        filtered_labeled, region_props = region_filter.filter_regions(labeled)
        
        sorter = RegionSorter(items_per_row=params.get("items_per_row", 10))
        sorted_props = sorter.sort(region_props)
        
        # 重建标记图
        sorted_labeled = np.zeros_like(filtered_labeled)
        for new_idx, prop in enumerate(sorted_props, 1):
            old_mask = (filtered_labeled == prop["id"])
            sorted_labeled[old_mask] = new_idx
            prop["sorted_id"] = new_idx
        
        # 内存映射全波段并分块提取光谱
        cube = self.reader.open_cube_memmap(data_path)
        try:
            extractor = SpectrumExtractor()
            spectra = extractor.extract(cube, sorted_labeled, sorted_props)
        finally:
            self.reader.close_cube_memmap(cube)
        
        # 预测
        predictions = self.pipeline.predict(spectra, source_wavelengths=wavelengths)
        probabilities = self.pipeline.predict_proba(spectra, source_wavelengths=wavelengths)
        
        # 构建结果
        class_labels = self.pipeline.metadata.class_labels if self.pipeline.metadata else []
        region_results = []
        for i, prop in enumerate(sorted_props):
            rr = {
                "id": prop.get("sorted_id", i + 1),
                "predicted_class": str(predictions[i]) if predictions is not None else "",
                "max_probability": float(probabilities[i].max()) if probabilities is not None else 0,
                "probabilities": {},
                "centroid": prop["centroid"],
                "spectrum": spectra[i].tolist()
            }
            if probabilities is not None and class_labels:
                for j, cl in enumerate(class_labels):
                    if j < probabilities.shape[1]:
                        rr["probabilities"][cl] = float(probabilities[i, j])
            region_results.append(rr)
        
        # 生成分类效果图
        classification_img = self._generate_classification_image(
            band_image, sorted_labeled, sorted_props, predictions, class_labels
        )
        
        # 保存
        if output_dir:
            self._save_results(output_dir, region_results, classification_img, rgb_img)
        
        return {
            "region_results": region_results,
            "rgb_image": rgb_img,
            "classification_image": classification_img,
            "n_regions": len(sorted_props)
        }
    
    def _generate_classification_image(self, band_image, labeled, props,
                                      predictions, class_labels):
        """生成分类着色图"""
        from core.io.image_reader import ImageReader
        bg = ImageReader.normalize_for_display(band_image)
        if len(bg.shape) == 2:
            rgb = np.stack([bg, bg, bg], axis=-1)
        else:
            rgb = bg.copy()
        
        # 颜色映射
        colors = plt.cm.tab10(np.linspace(0, 1, 10))[:, :3] * 255
        
        if predictions is not None:
            unique_classes = np.unique(predictions)
            for i, prop in enumerate(props):
                sid = prop.get("sorted_id", i + 1)
                mask = (labeled == sid)
                cls_idx = np.where(unique_classes == predictions[i])[0]
                if len(cls_idx) > 0:
                    color = colors[cls_idx[0] % len(colors)].astype(np.uint8)
                    rgb[mask] = (rgb[mask] * 0.4 + color * 0.6).astype(np.uint8)
        
        return rgb
    
    def _save_results(self, output_dir, region_results, classification_img, rgb_img):
        """保存预测结果"""
        out = Path(output_dir)
        (out / "figures").mkdir(parents=True, exist_ok=True)
        (out / "tables").mkdir(parents=True, exist_ok=True)
        
        # 保存分类图
        fig, ax = plt.subplots(figsize=(12, 10))
        ax.imshow(classification_img)
        ax.set_title("分类效果图")
        ax.axis('off')
        fig.savefig(str(out / "figures" / "classification_map.png"), dpi=150)
        plt.close(fig)
        
        # 保存结果表
        result_df = self.formatter.format_image_results(region_results)
        result_df.to_excel(str(out / "tables" / "image_prediction_results.xlsx"), index=False)
