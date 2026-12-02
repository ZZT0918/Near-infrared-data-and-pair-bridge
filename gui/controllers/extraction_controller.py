"""提取页控制器"""
import os
import numpy as np
from pathlib import Path
from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import QListWidgetItem, QFileDialog
from core.extraction.extraction_config import ExtractionParams
from core.io.file_scanner import FileScanner
from core.io.envi_reader import EnviReader
from core.extraction.preview_loader import PreviewLoader
from core.extraction.segmentation import Segmenter
from core.extraction.region_filter import RegionFilter
from core.extraction.sorter import RegionSorter
from core.extraction.visualization import ExtractionVisualizer
from core.io.image_reader import ImageReader
from gui.i18n import tr
from workers.extraction_worker import ExtractionWorker
from utils.paths import create_task_output_dir
import logging

logger = logging.getLogger(__name__)


class ExtractionController(QObject):
    """提取页与后台任务联动"""

    task_finished = Signal(bool, str)

    def __init__(self, page, ctx):
        super().__init__(page)
        self.page = page
        self.ctx = ctx
        self.worker = None
        self.scan_results = {}
        self._wavelengths = []  # 当前文件的波长列表
        self._current_reader = None
        self.last_success = False
        self.last_message = ""
        self._latest_result = None

        # 连接按钮
        page.scan_btn.clicked.connect(self._scan_files)
        page.single_extract_btn.clicked.connect(self._start_single_extraction)
        page.preview_btn.clicked.connect(self._preview)
        page.start_btn.clicked.connect(self._start_extraction)
        page.stop_btn.clicked.connect(self._stop)
        page.send_btn.clicked.connect(self._send_to_training)

        self._output_dir = ""

    def _wavelength_to_band_index(self, wavelength_nm: float) -> int:
        """将波长(nm)转换为最近的波段索引"""
        if not self._wavelengths:
            # 无波长信息时直接当作索引用
            return int(wavelength_nm)
        wl_array = np.array(self._wavelengths, dtype=float)
        idx = int(np.argmin(np.abs(wl_array - wavelength_nm)))
        return idx

    def _get_params(self) -> ExtractionParams:
        """从GUI获取参数"""
        p = self.page

        # 波长转波段索引
        ref_wavelength = p.ref_band_spin.value()
        ref_band_index = self._wavelength_to_band_index(ref_wavelength)

        return ExtractionParams(
            reference_band=ref_band_index,
            threshold_method=(
                p.threshold_combo.currentData() or "otsu"
            ),
            fixed_threshold=p.fixed_threshold_spin.value(),
            min_area=p.min_area_spin.value(),
            max_area=p.max_area_spin.value(),
            open_kernel=p.open_kernel_spin.value(),
            close_kernel=p.close_kernel_spin.value(),
            fill_holes=p.fill_holes_check.isChecked(),
            remove_edge=p.remove_edge_check.isChecked(),
            distance_threshold=p.distance_spin.value(),
            items_per_row=p.items_per_row_spin.value(),
            allow_gaps=p.allow_gaps_check.isChecked(),
            preview_mode="rgb" if p.preview_mode_combo.currentIndex() == 1 else "single_band",
            downsample_ratio=p.downsample_spin.value(),
            fast_preview=p.fast_preview_check.isChecked()
        )

    def _scan_files(self):
        """扫描文件"""
        input_dir = self.page.input_selector.get_path()
        if not input_dir:
            self.page.log_edit.append_log("请先选择输入目录", "WARNING")
            return

        scanner = FileScanner()
        self.scan_results = scanner.scan(input_dir, self.page.recursive_check.isChecked())

        # 更新文件列表（中间面板），存储路径到UserRole
        self.page.file_list.clear()
        file_list = scanner.get_file_list(self.scan_results)
        for f in file_list:
            item = QListWidgetItem(f"{f['分组']} / {f['HDR文件']}")
            item.setData(Qt.UserRole, (f['HDR路径'], f['数据路径']))
            self.page.file_list.addItem(item)

        total = sum(len(v) for v in self.scan_results.values())
        self.page.log_edit.append_log(
            f"扫描完成: {len(self.scan_results)}组, {total}个文件对", "SUCCESS")

        # 如果有文件，自动读取第一个的波长信息
        if file_list:
            first = file_list[0]
            self._load_wavelengths(first['HDR路径'])

    def _load_wavelengths(self, hdr_path: str):
        """读取HDR文件的波长信息"""
        try:
            reader = EnviReader()
            reader.read_header(hdr_path)
            self._wavelengths = reader.wavelengths
            self._current_reader = reader
            if self._wavelengths:
                wl_min = min(self._wavelengths)
                wl_max = max(self._wavelengths)
                self.page.log_edit.append_log(
                    f"波长范围: {wl_min:.1f} - {wl_max:.1f} nm, "
                    f"共{len(self._wavelengths)}个波段", "INFO")
        except Exception as e:
            self.page.log_edit.append_log(f"读取波长信息失败: {e}", "WARNING")
            self._wavelengths = []

    def _preview_file(self, hdr_path: str, data_path: str):
        """预览指定文件（由文件列表点击触发）"""
        # 先读取该文件的波长
        self._load_wavelengths(hdr_path)
        # 执行预览
        self._do_preview(hdr_path, data_path)

    def _preview(self):
        """预览分割（按钮触发，取当前选中或第一个文件）"""
        if not self.scan_results:
            self.page.log_edit.append_log("请先扫描文件", "WARNING")
            return

        # 优先使用列表中选中的文件
        current_item = self.page.file_list.currentItem()
        if current_item:
            data = current_item.data(Qt.UserRole)
            if data:
                hdr_path, data_path = data
                self._load_wavelengths(hdr_path)
                self._do_preview(hdr_path, data_path)
                return

        # 否则取第一个
        for group, pairs in self.scan_results.items():
            if pairs:
                hdr_path, data_path = pairs[0]
                self._load_wavelengths(hdr_path)
                self._do_preview(hdr_path, data_path)
                return

    def _do_preview(self, hdr_path: str, data_path: str):
        """执行预览分割的核心逻辑"""
        params = self._get_params()

        # 日志显示实际使用的波段
        ref_wl = self.page.ref_band_spin.value()
        if self._wavelengths:
            actual_wl = self._wavelengths[params.reference_band] if params.reference_band < len(self._wavelengths) else ref_wl
            self.page.log_edit.append_log(
                f"参考波长 {ref_wl:.1f}nm → 匹配波段索引 {params.reference_band} "
                f"(实际 {actual_wl:.1f}nm)", "INFO")

        try:
            # 加载预览
            loader = PreviewLoader()
            preview_img = loader.load_preview(
                hdr_path, data_path,
                mode=params.preview_mode,
                reference_band=params.reference_band,
                downsample_ratio=params.downsample_ratio
            )
            data_issue = loader.get_data_issue()
            if data_issue:
                self.page.log_edit.append_log(
                    f"[格式警告] {Path(hdr_path).stem}: {data_issue['message']}。"
                    "参考图已按第 1 路 16 位数据恢复；请从原始采集文件重新导出"
                    "该样本后再做光谱提取。",
                    "WARNING"
                )

            # 显示参考波段
            display_img = ImageReader.normalize_for_display(preview_img)
            self.page.image_grid.set_image(0, display_img)

            # 分割
            if len(preview_img.shape) == 3:
                gray = preview_img.mean(axis=2)
            else:
                gray = preview_img

            segmenter = Segmenter(
                threshold_method=params.threshold_method,
                fixed_threshold=params.fixed_threshold,
                open_kernel=params.open_kernel,
                close_kernel=params.close_kernel,
                fill_holes=params.fill_holes,
                distance_threshold=params.distance_threshold
            )
            binary, labeled = segmenter.segment(gray)

            # 显示二值图
            self.page.image_grid.set_image(1, (binary * 255).astype('uint8'))

            # 筛选 - 面积阈值需按下采样比例缩放
            ds = params.downsample_ratio
            scale_factor = ds * ds  # 面积按比例的平方缩放
            scaled_min_area = max(1, int(params.min_area * scale_factor))
            scaled_max_area = int(params.max_area * scale_factor)
            region_filter = RegionFilter(scaled_min_area, scaled_max_area, params.remove_edge)
            filtered, props = region_filter.filter_regions(labeled)

            # 排序
            sorter = RegionSorter(
                params.items_per_row,
                allow_gaps=params.allow_gaps
            )
            sorted_props = sorter.sort(props)

            # 可视化
            viz = ExtractionVisualizer()
            contour_img = viz.generate_contour_image(gray, filtered)
            self.page.image_grid.set_image(2, contour_img)

            numbered_img = viz.generate_numbered_image(gray, filtered, sorted_props)
            self.page.image_grid.set_image(3, numbered_img)

            # 更新状态
            info = loader.get_image_info()
            group_name = Path(hdr_path).parent.name
            self.page.status_panel.update_info({
                "文件": Path(hdr_path).stem,
                "尺寸": f"{info.get('行数', 0)}×{info.get('列数', 0)}",
                "波段数": str(info.get('波段数', len(self._wavelengths))),
                "候选区域": str(labeled.max()),
                "有效种子": str(len(sorted_props)),
                "分组": group_name
            })

            self.page.log_edit.append_log(
                f"预览完成: 检测到{len(sorted_props)}个有效区域 "
                f"(下采样{ds:.0%}预览，实际提取数量以全分辨率为准)", "SUCCESS")

        except Exception as e:
            import traceback
            self.page.log_edit.append_log(f"预览失败: {e}", "ERROR")
            logger.error(traceback.format_exc())

    def _start_extraction(self):
        """开始批量提取"""
        if not self.scan_results:
            self.page.log_edit.append_log("请先扫描文件", "WARNING")
            return

        output_dir = self.page.output_selector.get_path()
        if not output_dir:
            output_dir = str(create_task_output_dir(str(self.ctx.outputs_dir), "extraction"))
            self.page.output_selector.set_path(output_dir)

        self._output_dir = output_dir
        params = self._get_params()
        input_dir = self.page.input_selector.get_path()

        self._start_extraction_worker(
            params, input_dir, output_dir,
            self.page.recursive_check.isChecked()
        )

    def _start_single_extraction(self):
        """选择并提取单张ENVI图像"""
        hdr_path, _ = QFileDialog.getOpenFileName(
            self.page,
            tr("选择单张ENVI图像"),
            "",
            tr("ENVI头文件 (*.hdr);;所有文件 (*)")
        )
        if not hdr_path:
            return

        data_path = self._find_image_data_file(hdr_path)
        if data_path is None:
            self.page.log_edit.append_log(
                f"未找到 {Path(hdr_path).name} 对应的数据文件", "ERROR"
            )
            return

        output_dir = self.page.output_selector.get_path()
        if not output_dir:
            output_dir = str(create_task_output_dir(
                str(self.ctx.outputs_dir), "extraction"
            ))
            self.page.output_selector.set_path(output_dir)

        self._output_dir = output_dir
        self._load_wavelengths(hdr_path)

        group_name = Path(hdr_path).parent.name or "单张图像"
        self.scan_results = {group_name: [(hdr_path, data_path)]}
        self.page.file_list.clear()
        item = QListWidgetItem(f"{group_name} / {Path(hdr_path).name}")
        item.setData(Qt.UserRole, (hdr_path, data_path))
        self.page.file_list.addItem(item)
        self.page.file_list.setCurrentItem(item)

        params = self._get_params()
        self.page.log_edit.append_log(
            f"单张图像提取: {Path(hdr_path).name}", "INFO"
        )
        self._start_extraction_worker(
            params, str(Path(hdr_path).parent), output_dir,
            False, {group_name: [(hdr_path, data_path)]}
        )

    @staticmethod
    def _find_image_data_file(hdr_path: str):
        """查找与ENVI头文件同名的数据文件"""
        header = Path(hdr_path)
        for ext in [".spe", ".raw", ".dat", ".img", ".bin", ".hyp",
                    ".bsq", ".bil", ".bip"]:
            candidate = header.with_suffix(ext)
            if candidate.exists():
                return str(candidate)
        for candidate in header.parent.iterdir():
            if (candidate.is_file() and candidate.stem == header.stem
                    and candidate.suffix.lower() != ".hdr"):
                return str(candidate)
        return None

    def _start_extraction_worker(self, params, input_dir, output_dir,
                                 recursive, file_pairs=None):
        """启动提取线程，供目录批量和单张提取共用"""
        self.last_success = False
        self.last_message = "提取未完成"
        self._latest_result = None
        self._output_dir = output_dir
        self.page.send_btn.setEnabled(False)
        self.worker = ExtractionWorker(
            params, input_dir, output_dir, recursive,
            file_pairs=file_pairs
        )
        self.worker.progress.connect(lambda p, m: self.page.log_edit.append_log(f"[{p}%] {m}", "INFO"))
        self.worker.log.connect(self.page.log_edit.append_log)
        self.worker.result.connect(self._on_result)
        self.worker.error.connect(self._on_error)
        self.worker.finished_signal.connect(self._on_finished)

        self.page.start_btn.setEnabled(False)
        self.page.single_extract_btn.setEnabled(False)
        self.page.stop_btn.setEnabled(True)
        self.worker.start()
        return True

    def run_task(self, config):
        """供任务队列按保存的提取参数直接启动。"""
        config = dict(config or {})
        input_dir = config.get("input_dir", "")
        output_dir = config.get("output_dir") or str(
            create_task_output_dir(
                str(self.ctx.outputs_dir), "extraction"
            )
        )
        if not input_dir or not Path(input_dir).is_dir():
            self.page.log_edit.append_log(
                "队列任务缺少有效的提取输入目录", "ERROR"
            )
            return False
        try:
            params = ExtractionParams(**config.get("params", {}))
        except TypeError as exc:
            self.page.log_edit.append_log(
                f"提取任务参数无效: {exc}", "ERROR"
            )
            return False
        self.page.input_selector.set_path(input_dir)
        self.page.output_selector.set_path(output_dir)
        self.page.recursive_check.setChecked(
            bool(config.get("recursive", True))
        )
        self.page.log_edit.clear()
        self.page.log_edit.append_log("队列提取任务开始...", "INFO")
        return self._start_extraction_worker(
            params,
            input_dir,
            output_dir,
            bool(config.get("recursive", True)),
        )

    def _on_error(self, message):
        self.last_success = False
        self.last_message = str(message)
        self.page.log_edit.append_log(f"错误: {message}", "ERROR")

    def _stop(self):
        if self.worker:
            self.worker.cancel()

    def _on_result(self, result):
        if result:
            self._latest_result = result
            self.last_success = True
            self.last_message = "提取完成"
            table_paths = result.get("table_paths") or []
            self.page.log_edit.append_log(
                f"提取完成: {result.get('total_seeds', 0)}个种子", "SUCCESS")
            if table_paths:
                self.page.log_edit.append_log(
                    f"结果表已保存: {Path(table_paths[0]).name}", "SUCCESS"
                )
            self.page.send_btn.setEnabled(True)

            # 加载结果表预览
            csv_path = next(
                (path for path in table_paths
                 if str(path).lower().endswith(".csv")),
                "",
            )
            if csv_path and Path(csv_path).is_file():
                import pandas as pd
                df = pd.read_csv(csv_path, nrows=50)
                self.page.result_table.set_dataframe(df)

    def _on_finished(self):
        self.page.start_btn.setEnabled(True)
        self.page.single_extract_btn.setEnabled(True)
        self.page.stop_btn.setEnabled(False)
        self.task_finished.emit(self.last_success, self.last_message)

    def _send_to_training(self):
        table_paths = []
        if isinstance(self._latest_result, dict):
            table_paths = self._latest_result.get("table_paths") or []
        for suffix in (".xlsx", ".csv"):
            for path in table_paths:
                if str(path).lower().endswith(suffix) and Path(path).is_file():
                    self.page.send_to_training.emit(str(path))
                    return

        tables_dir = Path(self._output_dir) / "tables"
        for pattern in ("*.xlsx", "*.csv"):
            files = sorted(
                tables_dir.glob(pattern),
                key=lambda path: path.stat().st_mtime,
                reverse=True,
            )
            if files:
                self.page.send_to_training.emit(str(files[0]))
                return
