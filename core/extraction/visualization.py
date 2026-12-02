"""可视化生成"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from typing import List, Dict
import logging

logger = logging.getLogger(__name__)


class ExtractionVisualizer:
    """生成提取过程的可视化图像"""
    
    def generate_reference_image(self, band_image: np.ndarray) -> np.ndarray:
        """生成参考波段图"""
        img = band_image.astype(np.float64)
        if img.max() > img.min():
            img = (img - img.min()) / (img.max() - img.min())
        return (img * 255).astype(np.uint8)
    
    def generate_binary_image(self, binary: np.ndarray) -> np.ndarray:
        """生成二值图"""
        return (binary * 255).astype(np.uint8)
    
    def generate_contour_image(self, band_image: np.ndarray,
                              labeled: np.ndarray) -> np.ndarray:
        """生成轮廓图（在参考图上叠加轮廓）"""
        from scipy import ndimage
        
        # 背景图
        bg = self.generate_reference_image(band_image)
        if len(bg.shape) == 2:
            rgb = np.stack([bg, bg, bg], axis=-1)
        else:
            rgb = bg.copy()
        
        # 绘制轮廓
        for region_id in range(1, labeled.max() + 1):
            mask = (labeled == region_id)
            # 获取边界
            eroded = ndimage.binary_erosion(mask)
            contour = mask & ~eroded
            rgb[contour] = [0, 255, 0]  # 绿色轮廓
        
        return rgb
    
    def generate_numbered_image(self, band_image: np.ndarray,
                               labeled: np.ndarray,
                               region_props: List[Dict],
                               dpi: int = 150) -> np.ndarray:
        """生成高清编号图"""
        fig, ax = plt.subplots(1, 1, figsize=(12, 10), dpi=dpi)
        
        # 背景
        bg = self.generate_reference_image(band_image)
        ax.imshow(bg, cmap='gray')
        
        # 绘制编号和边框
        for prop in region_props:
            idx = prop.get("sorted_id", prop.get("id", 0))
            cy, cx = prop["centroid"]
            bbox = prop.get("bbox", None)
            
            # 绘制文字编号
            ax.text(cx, cy, str(idx), color='red', fontsize=8,
                   ha='center', va='center', fontweight='bold',
                   bbox=dict(boxstyle='round,pad=0.2', facecolor='yellow',
                           alpha=0.7, edgecolor='red', linewidth=0.5))
            
            # 绘制边框
            if bbox:
                y1, x1, y2, x2 = bbox
                rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                                linewidth=1, edgecolor='cyan',
                                facecolor='none', linestyle='-')
                ax.add_patch(rect)
        
        ax.set_title(f"编号结果 (共{len(region_props)}个)", fontsize=12)
        ax.axis('off')
        
        # 转为numpy数组
        fig.canvas.draw()
        w, h = fig.canvas.get_width_height()
        img = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8).reshape(h, w, 3)
        plt.close(fig)
        
        return img
    
    def save_all_figures(self, band_image: np.ndarray, binary: np.ndarray,
                        labeled: np.ndarray, region_props: List[Dict],
                        output_dir: str):
        """保存所有可视化图"""
        from pathlib import Path
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        
        # 参考波段图
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(band_image, cmap='gray')
        ax.set_title("参考波段图")
        ax.axis('off')
        fig.savefig(str(out / "reference_band.png"), dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        # 二值图
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(binary, cmap='gray')
        ax.set_title("二值化结果")
        ax.axis('off')
        fig.savefig(str(out / "binary.png"), dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        # 轮廓图
        contour_img = self.generate_contour_image(band_image, labeled)
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.imshow(contour_img)
        ax.set_title("分割轮廓图")
        ax.axis('off')
        fig.savefig(str(out / "contour.png"), dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        # 编号图（高清）
        numbered = self.generate_numbered_image(band_image, labeled, region_props, dpi=200)
        fig, ax = plt.subplots(figsize=(14, 12))
        ax.imshow(numbered)
        ax.axis('off')
        fig.savefig(str(out / "numbered.png"), dpi=200, bbox_inches='tight')
        plt.close(fig)
        
        logger.info(f"可视化图已保存到: {output_dir}")
