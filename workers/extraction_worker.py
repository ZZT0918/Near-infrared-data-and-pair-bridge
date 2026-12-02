"""数据提取工作线程"""
from .base_worker import BaseWorker
from core.extraction.extraction_runner import ExtractionRunner
from core.extraction.extraction_config import ExtractionParams
from core.io.file_scanner import FileScanner
from typing import Dict, List, Optional


class ExtractionWorker(BaseWorker):
    """数据提取后台线程"""
    
    def __init__(self, params: ExtractionParams, input_dir: str, output_dir: str,
                 recursive: bool = True,
                 file_pairs: Optional[Dict[str, List]] = None,
                 parent=None):
        super().__init__(parent)
        self.params = params
        self.input_dir = input_dir
        self.output_dir = output_dir
        self.recursive = recursive
        self.file_pairs = file_pairs
    
    def do_work(self):
        self.emit_log("开始数据提取...", "INFO")
        self.emit_progress(0, "扫描文件...")
        
        if self.file_pairs is not None:
            file_pairs = self.file_pairs
        else:
            # 扫描文件
            scanner = FileScanner()
            file_pairs = scanner.scan(self.input_dir, self.recursive)
        
        if not file_pairs:
            self.emit_log("未找到有效文件", "WARNING")
            self.result.emit(None)
            return
        
        total = sum(len(v) for v in file_pairs.values())
        self.emit_log(f"找到 {len(file_pairs)} 个分组，共 {total} 个文件", "INFO")
        
        # 执行提取
        runner = ExtractionRunner(self.params)
        batch_result = runner.run_batch(
            file_pairs, self.output_dir,
            progress_callback=lambda p, m: self.emit_progress(p, m),
            cancel_check=self.is_cancelled,
            log_callback=lambda msg, level="INFO": self.emit_log(msg, level)
        )
        
        if self.is_cancelled():
            self.emit_log("任务已取消", "WARNING")
            return
        
        self.emit_log(f"提取完成: {batch_result['total_seeds']}个种子", "SUCCESS")
        self.result.emit(batch_result)
