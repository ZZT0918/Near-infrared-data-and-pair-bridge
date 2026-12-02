"""文件扫描器"""
import os
from pathlib import Path
from typing import List, Dict, Tuple
import logging

from core.io.envi_header import repair_envi_header_if_needed

logger = logging.getLogger(__name__)


class FileScanner:
    """扫描输入目录，查找.hdr+.spe配对文件"""
    
    def scan(self, root_dir: str, recursive: bool = True) -> Dict[str, List[Tuple[str, str]]]:
        """
        扫描目录，返回 {分组名: [(hdr路径, 数据路径), ...]}
        子文件夹名即分组名；根目录自身的文件也会被扫描
        """
        root = Path(root_dir)
        if not root.exists():
            logger.error(f"目录不存在: {root_dir}")
            return {}

        results = {}

        # 始终扫描根目录本身
        pairs = self._find_pairs(root)
        if pairs:
            results[root.name] = pairs

        if recursive:
            # 也遍历子目录
            subdirs = [d for d in root.iterdir() if d.is_dir()]
            for subdir in sorted(subdirs):
                sub_pairs = self._find_pairs(subdir)
                if sub_pairs:
                    results[subdir.name] = sub_pairs

        total = sum(len(v) for v in results.values())
        logger.info(f"扫描完成: {len(results)}个分组, {total}个文件对")
        return results
    
    # 支持的数据文件扩展名（按优先级排序）
    DATA_EXTENSIONS = [".spe", ".raw", ".dat", ".img", ".bin", ".hyp", ".bsq", ".bil", ".bip", ""]

    def _find_pairs(self, directory: Path) -> List[Tuple[str, str]]:
        """在目录中查找.hdr+数据文件配对"""
        pairs = []

        # 收集所有文件，按stem分组（不区分大小写扩展名）
        all_files = [f for f in directory.iterdir() if f.is_file()]
        hdr_files = sorted([f for f in all_files if f.suffix.lower() == ".hdr"])

        # 构建 stem -> [文件列表] 映射（用于快速查找配对）
        stem_map: Dict[str, List[Path]] = {}
        for f in all_files:
            stem_map.setdefault(f.stem, []).append(f)

        for hdr in hdr_files:
            data_file = None
            stem = hdr.stem

            # 在同名文件中查找数据文件
            candidates = stem_map.get(stem, [])
            for candidate in candidates:
                if candidate.suffix.lower() != ".hdr":
                    # 按优先级选择
                    data_file = candidate
                    break

            # 如果同stem没找到，按扩展名优先级逐个尝试
            if data_file is None:
                for ext in self.DATA_EXTENSIONS:
                    if ext == "":
                        continue
                    candidate = hdr.with_suffix(ext)
                    if candidate.exists():
                        data_file = candidate
                        break

            if data_file is not None:
                effective_hdr = repair_envi_header_if_needed(
                    hdr,
                    data_file,
                    logger.info,
                )
                pairs.append((effective_hdr, str(data_file)))
            else:
                logger.warning(f"未找到匹配数据文件: {hdr.name}")

        return pairs
    
    def get_file_list(self, scan_results: Dict) -> List[Dict]:
        """将扫描结果转为文件列表"""
        file_list = []
        for group, pairs in scan_results.items():
            for hdr, spe in pairs:
                file_list.append({
                    "分组": group,
                    "HDR文件": os.path.basename(hdr),
                    "数据文件": os.path.basename(spe),
                    "HDR路径": hdr,
                    "数据路径": spe
                })
        return file_list
